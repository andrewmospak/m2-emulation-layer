// exec.c - running other programs from the guest.
//
// The guest's execve/execv/execvp/execvP/execl*/posix_spawn/posix_spawnp go
// through here. A target that is an arm64-only Mach-O cannot be started by the
// Intel kernel ("bad CPU type in executable"), so it is started under a64run
// instead: argv becomes [a64run, <target>, argv[1..]] and A64RUN_ARGV0 carries
// the original argv[0] into the new process (main.c consumes it). An arm64
// tool inside a JDK/JRE home is first swapped for the same tool of a native
// x86_64 Java with the same JAVA_VERSION, if one is installed; a "-jar X.jar"
// program with a java-compat profile (a directory named X) then also gets
// -Dos.arch=aarch64 and the profile on the boot class path, so it finds the
// profile's x86_64 native libraries under its arm64 resource names (see
// "java-compat profiles" below). Scripts, x86_64 and universal binaries with
// an x86_64 slice are left to the native call, as is every error (ENOENT,
// EACCES, ...): the native call then fails the same way.
//
// Limitation: only calls the guest makes through its imports are seen. Native
// code that starts processes itself (NSTask, which uses posix_spawn inside
// Foundation; system() and popen(), which run the x86_64 /bin/sh) is not.
#include "a64.h"
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <limits.h>
#include <dirent.h>
#include <spawn.h>
#include <paths.h>
#include <sys/stat.h>
#include <crt_externs.h>
#include <mach-o/loader.h>
#include <mach-o/fat.h>
#include <libkern/OSByteOrder.h>
#include <CoreFoundation/CoreFoundation.h>

static char g_self_exe[PATH_MAX];

void exec_set_self(const char *path) { snprintf(g_self_exe, sizeof g_self_exe, "%s", path); }

enum { BIN_OTHER = 0, BIN_X86 = 1, BIN_ARM64_ONLY = 2 };

// A runnable arm64 program: an MH_EXECUTE (not a dylib/bundle), not arm64e-only (which
// a64run rejects), and complete (the load commands and every segment fit in the file).
// Anything else is left to the native call so the caller gets the kernel's error.
static int arm64_exe_ok(const char *path, uint64_t base, const uint8_t *h, size_t n) {
    if (n < sizeof(struct mach_header_64)) return 0;
    struct mach_header_64 mh; memcpy(&mh, h, sizeof mh);
    if (mh.magic != MH_MAGIC_64 || mh.filetype != MH_EXECUTE) return 0;
    if ((mh.cpusubtype & ~CPU_SUBTYPE_MASK) == CPU_SUBTYPE_ARM64E) return 0;
    struct stat st; if (stat(path, &st) != 0) return 0;
    uint64_t end = base + sizeof mh + mh.sizeofcmds;
    if (end > (uint64_t)st.st_size) return 0;
    if (sizeof mh + mh.sizeofcmds > n) return 1;          // commands beyond what we read: trust the size check
    const uint8_t *lc = h + sizeof mh, *lim = lc + mh.sizeofcmds;
    for (uint32_t i = 0; i < mh.ncmds && lc + 8 <= lim; i++) {
        struct load_command l; memcpy(&l, lc, sizeof l);
        if (l.cmdsize < 8 || lc + l.cmdsize > lim) return 0;
        if (l.cmd == LC_SEGMENT_64) {
            struct segment_command_64 sg; memcpy(&sg, lc, sizeof sg);
            if (base + sg.fileoff + sg.filesize > (uint64_t)st.st_size) return 0;
        }
        lc += l.cmdsize;
    }
    return 1;
}

// What kind of program is the file at path? Anything unreadable or not a
// Mach-O is BIN_OTHER (left to the kernel / the native call).
static int bin_kind(const char *path) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return BIN_OTHER;
    uint8_t buf[4096];
    ssize_t n = pread(fd, buf, sizeof buf, 0);
    close(fd);
    if (n < 8) return BIN_OTHER;
    uint32_t magic; memcpy(&magic, buf, 4);
    if (magic == MH_MAGIC_64 || magic == MH_MAGIC) {
        uint32_t cpu; memcpy(&cpu, buf + 4, 4);
        if ((cpu_type_t)cpu == CPU_TYPE_X86_64 || (cpu_type_t)cpu == CPU_TYPE_X86) return BIN_X86;
        return (cpu_type_t)cpu == CPU_TYPE_ARM64 && arm64_exe_ok(path, 0, buf, (size_t)n) ? BIN_ARM64_ONLY : BIN_OTHER;
    }
    uint32_t bm = OSSwapBigToHostInt32(magic);
    if (bm != FAT_MAGIC && bm != FAT_MAGIC_64) return BIN_OTHER;
    uint32_t nfat; memcpy(&nfat, buf + 4, 4); nfat = OSSwapBigToHostInt32(nfat);
    size_t esz = bm == FAT_MAGIC ? sizeof(struct fat_arch) : sizeof(struct fat_arch_64);
    if (nfat == 0 || nfat > 32 || 8 + nfat * esz > (size_t)n) return BIN_OTHER;  // Java class files share 0xcafebabe
    int arm = 0;
    for (uint32_t i = 0; i < nfat; i++) {
        uint32_t cpu; memcpy(&cpu, buf + 8 + i * esz, 4); cpu = OSSwapBigToHostInt32(cpu);
        if ((cpu_type_t)cpu == CPU_TYPE_X86_64 || (cpu_type_t)cpu == CPU_TYPE_X86) return BIN_X86;
        if ((cpu_type_t)cpu == CPU_TYPE_ARM64) {
            uint64_t off;
            if (bm == FAT_MAGIC) { uint32_t o; memcpy(&o, buf + 8 + i * esz + 8, 4); off = OSSwapBigToHostInt32(o); }
            else { uint64_t o; memcpy(&o, buf + 8 + i * esz + 8, 8); off = OSSwapBigToHostInt64(o); }
            uint8_t h[4096]; int fd2 = open(path, O_RDONLY | O_CLOEXEC); ssize_t hn = -1;
            if (fd2 >= 0) { hn = pread(fd2, h, sizeof h, (off_t)off); close(fd2); }
            if (hn > 0 && arm64_exe_ok(path, off, h, (size_t)hn)) arm = 1;
        }
    }
    return arm ? BIN_ARM64_ONLY : BIN_OTHER;
}

static int is_exec_file(const char *p) {
    struct stat st;
    return stat(p, &st) == 0 && S_ISREG(st.st_mode) && access(p, X_OK) == 0;
}

// ---------------------------------------------------------------- JDK substitution
// Value of KEY="..." in <home>/release, or 0.
static int release_value(const char *home, const char *key, char *out, size_t outlen) {
    char p[PATH_MAX + 16]; snprintf(p, sizeof p, "%s/release", home);
    FILE *f = fopen(p, "r");
    if (!f) return 0;
    char line[4096]; size_t kl = strlen(key); int found = 0;
    while (!found && fgets(line, sizeof line, f)) {
        if (strncmp(line, key, kl) || line[kl] != '=') continue;
        char *v = line + kl + 1, *e;
        if (*v == '"') { v++; e = strchr(v, '"'); } else e = v + strcspn(v, "\r\n");
        if (!e) continue;
        *e = 0; snprintf(out, outlen, "%s", v); found = 1;
    }
    fclose(f);
    return found;
}

typedef struct { char ver[256], impl[256], tool[NAME_MAX + 1]; char best[PATH_MAX]; int best_score; } JdkSearch;

static void jdk_consider(JdkSearch *s, const char *home) {
    char ver[256], impl[256] = "";
    if (!release_value(home, "JAVA_VERSION", ver, sizeof ver) || strcmp(ver, s->ver)) return;
    release_value(home, "IMPLEMENTOR", impl, sizeof impl);
    char tool[PATH_MAX];
    if (snprintf(tool, sizeof tool, "%s/bin/%s", home, s->tool) >= (int)sizeof tool) return;
    if (!is_exec_file(tool) || bin_kind(tool) != BIN_X86) return;
    int score = 1 + (impl[0] && !strcmp(impl, s->impl));
    if (score > s->best_score) { s->best_score = score; snprintf(s->best, sizeof s->best, "%s", tool); }
}

// Java homes directly in dir: dir/*/ and dir/*/Contents/Home (with_plain), or only the latter.
static void jdk_scan(JdkSearch *s, const char *dir, int with_plain) {
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        char home[PATH_MAX];
        if (with_plain) { snprintf(home, sizeof home, "%s/%s", dir, e->d_name); jdk_consider(s, home); }
        snprintf(home, sizeof home, "%s/%s/Contents/Home", dir, e->d_name); jdk_consider(s, home);
    }
    closedir(d);
}

// If target is <home>/bin/<tool> of an arm64 Java, the same tool of a native
// Java with the same JAVA_VERSION (preferring the same IMPLEMENTOR).
static int native_jdk_tool(const char *target, char *out, size_t outlen) {
    char real[PATH_MAX];
    if (!realpath(target, real)) return 0;
    char *sl = strrchr(real, '/');
    if (!sl || sl == real) return 0;
    JdkSearch s; memset(&s, 0, sizeof s);
    snprintf(s.tool, sizeof s.tool, "%s", sl + 1);
    *sl = 0;                                   // real = <home>/bin
    sl = strrchr(real, '/');
    if (!sl || strcmp(sl + 1, "bin")) return 0;
    *sl = 0;                                   // real = <home>
    if (!release_value(real, "JAVA_VERSION", s.ver, sizeof s.ver)) return 0;
    release_value(real, "IMPLEMENTOR", s.impl, sizeof s.impl);

    const char *home = getenv("HOME");
    const char *jd = getenv("A64RUN_JDK_DIR");
    char buf[PATH_MAX];
    if (jd && *jd) {
        char list[4 * PATH_MAX]; snprintf(list, sizeof list, "%s", jd);
        for (char *save = NULL, *p = strtok_r(list, ":", &save); p; p = strtok_r(NULL, ":", &save)) jdk_scan(&s, p, 1);
    } else if (home) { snprintf(buf, sizeof buf, "%s/.a64run/jdk", home); jdk_scan(&s, buf, 1); }
    jdk_scan(&s, "/Library/Java/JavaVirtualMachines", 0);
    if (home) { snprintf(buf, sizeof buf, "%s/Library/Java/JavaVirtualMachines", home); jdk_scan(&s, buf, 0); }
    if (!s.best_score) {
        if (g_log_calls) fprintf(stderr, "a64run: no native x86_64 Java %s found for %s\n", s.ver, target);
        return 0;
    }
    snprintf(out, outlen, "%s", s.best);
    return 1;
}

// ---------------------------------------------------------------- java-compat profiles
// A Java program started as "java [opts] -jar <dir>/<name>.jar ..." whose jar
// bundles native libraries only for osx-arm64 (found by os.arch and resource
// paths) can run on the native x86_64 Java with x86_64 builds of them: a
// profile directory <name> in $A64RUN_JAVA_COMPAT_DIR (':'-separated; when set,
// instead of ~/.a64run/java-compat) holds them at the jar's resource paths.
// Only bin/java started with "-jar" (directly or from an @argfile) gets one;
// "-cp <jar> <main class>" does not. The profile (made absolute) is
// appended to the boot class path, whose resources are found before the jar's,
// and os.arch is set to aarch64 so the program picks its arm64 resource names.
// The JDK's own foreign-function linker would also go by that os.arch and use
// the arm64 calling convention (a crash on the first downcall), so it is pinned
// to the x86_64 one with jdk.internal.foreign.CABI=SYS_V.
// <profile>/jvm-options may list more JVM options, one per line ('#' comments).

static size_t vlen(char *const *v) { size_t n = 0; if (v) while (v[n]) n++; return n; }

// Finding "-jar <file>" in a java command line. Scanning stops at the main class
// (the first argument that is not an option or an option's value). @argfiles
// are read as the launcher reads them, so "-jar" may come from one; the profile's
// options then go in before that @argfile.
typedef struct { int skip, want_jar, done, no_argfiles; size_t at; char jar[PATH_MAX]; } JarScan;

// One token; 0 when the scan is over.
static int jar_tok(JarScan *s, const char *a, size_t argi) {
    static const char *const with_value[] = { "-cp", "-classpath", "--class-path", "-p", "--module-path",
        "--upgrade-module-path", "--add-modules", "--limit-modules", "--enable-native-access",
        "--add-reads", "--add-exports", "--add-opens", "--patch-module", "--source", "-d",
        "--describe-module", "-addmods", "--add-enable-native-access", NULL };
    if (s->want_jar) { if (snprintf(s->jar, sizeof s->jar, "%s", a) < (int)sizeof s->jar) s->done = 1; return 0; }
    if (s->skip) { s->skip = 0; return 1; }
    if (!strcmp(a, "-jar")) { s->want_jar = 1; s->at = argi; return 1; }
    if (a[0] != '-' || !strcmp(a, "-m") || !strcmp(a, "--module") || !strncmp(a, "--module=", 9)) return 0;
    if (!strcmp(a, "--disable-@files")) s->no_argfiles = 1;
    for (const char *const *w = with_value; *w; w++)
        if (!strcmp(a, *w)) { s->skip = 1; break; }
    return 1;
}

// Feeds the tokens of an @argfile (the JDK launcher's syntax: white space
// separates, '#' starts a comment line, '...' and "..." quote, and in quotes
// \n \t \r \f \\ escape and a '\' at the end of a line continues it).
// 0 when the scan is over (or the file cannot be read: no profile then).
static int jar_argfile(JarScan *s, const char *path, size_t argi) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char *tok = malloc(PATH_MAX); size_t tl = 0, cap = PATH_MAX;
    int c, q = 0, in = 0, go = 1;
    if (!tok) { fclose(f); return 0; }
    while (go && (c = getc(f)) != EOF) {
        if (q) {
            if (c == q) { q = 0; continue; }
            if (c == '\\') {
                int d = getc(f);
                if (d == '\n' || d == '\r') {           // continuation: skip the next line's leading space
                    if (d == '\r' && (d = getc(f)) != '\n' && d != EOF) ungetc(d, f);
                    while ((d = getc(f)) == ' ' || d == '\t') ;
                    if (d != EOF) ungetc(d, f);
                    continue;
                }
                c = d == 'n' ? '\n' : d == 't' ? '\t' : d == 'r' ? '\r' : d == 'f' ? '\f' : d;
                if (c == EOF) break;
            }
        } else if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f') {
            if (in) { tok[tl] = 0; go = jar_tok(s, tok, argi); tl = 0; in = 0; }
            continue;
        } else if (!in && c == '#') {
            while ((c = getc(f)) != EOF && c != '\n') ;
            continue;
        } else if (c == '"' || c == '\'') { q = c; in = 1; continue; }
        in = 1;
        if (tl + 2 > cap) { char *nt = realloc(tok, cap * 2); if (!nt) { go = 0; s->want_jar = 0; break; } tok = nt; cap *= 2; }
        tok[tl++] = (char)c;
    }
    if (go && in) { tok[tl] = 0; go = jar_tok(s, tok, argi); }
    free(tok); fclose(f);
    return go;
}

// Index at which to insert the profile's options and the jar's path in s->jar,
// or 0 when the command line has no "-jar <file>" before its main class.
static size_t java_jar_index(char *const *argv, JarScan *s) {
    memset(s, 0, sizeof *s);
    for (size_t i = 1; argv && argv[i] && !s->done; i++) {
        const char *a = argv[i];
        if (a[0] == '@' && !s->no_argfiles && !s->skip && !s->want_jar) {
            if (a[1] == '@') { if (!jar_tok(s, a + 1, i)) break; continue; }   // "@@x" is the argument "@x"
            if (!jar_argfile(s, a + 1, i)) break;
            continue;
        }
        if (!jar_tok(s, a, i)) break;
    }
    return s->done ? s->at : 0;
}

static int compat_dir_in(const char *root, const char *name, char *out, size_t outlen) {
    struct stat st;
    char p[PATH_MAX];
    if (snprintf(p, sizeof p, "%s/%s", root, name) >= (int)sizeof p) return 0;
    if (stat(p, &st) || !S_ISDIR(st.st_mode)) return 0;
    // absolute: the child may start in another directory (a spawn chdir action)
    char real[PATH_MAX];
    if (!realpath(p, real) || strlen(real) >= outlen) return 0;
    strcpy(out, real);
    return 1;
}

// The profile directory for jar (by its file name without ".jar"), or 0. Only
// $A64RUN_JAVA_COMPAT_DIR is searched when it is set, else ~/.a64run/java-compat.
static int java_compat_dir(const char *jar, char *out, size_t outlen) {
    const char *b = strrchr(jar, '/'); b = b ? b + 1 : jar;
    size_t n = strlen(b);
    if (n <= 4 || strcasecmp(b + n - 4, ".jar")) return 0;
    char name[NAME_MAX + 1];
    if (n - 4 > NAME_MAX) return 0;
    memcpy(name, b, n - 4); name[n - 4] = 0;
    if (!strcmp(name, ".") || !strcmp(name, "..")) return 0;
    const char *cd = getenv("A64RUN_JAVA_COMPAT_DIR"), *home = getenv("HOME");
    if (cd && *cd) {
        char *list = strdup(cd);
        if (!list) return 0;
        int found = 0;
        for (char *save = NULL, *p = strtok_r(list, ":", &save); p && !found; p = strtok_r(NULL, ":", &save))
            found = compat_dir_in(p, name, out, outlen);
        free(list);
        return found;
    }
    if (!home) return 0;
    char root[PATH_MAX]; snprintf(root, sizeof root, "%s/.a64run/java-compat", home);
    return compat_dir_in(root, name, out, outlen);
}

// New argv with the profile's options inserted before "-jar" (or the @argfile
// holding it); the strings live in *strs (one block). tool is the native Java
// tool's path: only bin/java gets a profile. Returns NULL when there is no
// profile (or out of memory).
static char **java_compat_argv(const char *tool, char *const *argv, char **strs) {
    *strs = NULL;
    const char *tb = strrchr(tool, '/');
    if (strcmp(tb ? tb + 1 : tool, "java")) return NULL;
    JarScan *js = malloc(sizeof *js);
    if (!js) return NULL;
    size_t ji = java_jar_index(argv, js);
    char dir[PATH_MAX];
    int have = ji && java_compat_dir(js->jar, dir, sizeof dir);
    if (have && strchr(dir, ':')) {                // would split the boot class path
        if (g_log_calls) fprintf(stderr, "a64run: java-compat profile %s for %s not used: its path has a ':'\n", dir, js->jar);
        have = 0;
    }
    if (!have) { free(js); return NULL; }
    char *opts = NULL; size_t olen = 0;           // jvm-options, trimmed lines joined by NULs
    char p[PATH_MAX + 16]; snprintf(p, sizeof p, "%s/jvm-options", dir);
    FILE *f = fopen(p, "r");
    size_t nopt = 0;
    if (f) {
        char *line = NULL; size_t cap = 0; ssize_t len;
        while ((len = getline(&line, &cap, f)) > 0) {
            char *a = line, *e = line + len;
            while (*a == ' ' || *a == '\t') a++;
            while (e > a && (e[-1] == '\n' || e[-1] == '\r' || e[-1] == ' ' || e[-1] == '\t')) e--;
            if (e == a || *a == '#') continue;
            char *no = realloc(opts, olen + (size_t)(e - a) + 1);
            if (!no) break;
            opts = no; memcpy(opts + olen, a, (size_t)(e - a)); olen += (size_t)(e - a); opts[olen++] = 0; nopt++;
        }
        free(line);
        fclose(f);
    }
    static const char arch[] = "-Dos.arch=aarch64", cabi[] = "-Djdk.internal.foreign.CABI=SYS_V", bcp[] = "-Xbootclasspath/a:";
    size_t dl = strlen(dir), total = sizeof arch + sizeof cabi + sizeof bcp - 1 + dl + 1 + olen;
    char *blk = malloc(total);
    size_t na = vlen(argv);
    char **nv = malloc((na + nopt + 4) * sizeof *nv);
    if (!blk || !nv) { free(blk); free(nv); free(opts); free(js); return NULL; }
    char *w = blk, *a_arch = w; memcpy(w, arch, sizeof arch); w += sizeof arch;
    char *a_cabi = w; memcpy(w, cabi, sizeof cabi); w += sizeof cabi;
    char *a_bcp = w; memcpy(w, bcp, sizeof bcp - 1); w += sizeof bcp - 1; memcpy(w, dir, dl + 1); w += dl + 1;
    if (olen) memcpy(w, opts, olen);
    free(opts);
    size_t k = 0;
    for (size_t i = 0; i < ji; i++) nv[k++] = argv[i];
    nv[k++] = a_arch; nv[k++] = a_cabi; nv[k++] = a_bcp;
    for (size_t i = 0, off = 0; i < nopt; i++) { nv[k++] = w + off; off += strlen(w + off) + 1; }
    for (size_t i = ji; i < na; i++) nv[k++] = argv[i];
    nv[k] = NULL;
    if (g_log_calls) {
        fprintf(stderr, "a64run: java-compat profile %s for %s:", dir, js->jar);
        for (size_t i = ji; i < ji + 3 + nopt; i++) fprintf(stderr, " %s", nv[i]);
        fprintf(stderr, "\n");
    }
    free(js);
    *strs = blk;
    return nv;
}

// ---------------------------------------------------------------- rewriting
static __thread int g_force;
typedef struct { const char *path; char *const *argv, *const *envp; char **mem[2]; char *rel, *strs; char pathbuf[PATH_MAX]; } Exec;

static int is_open_tool(const char *path);
static int rewrite_open(Exec *x, char *const *argv, char *const *envp);

// Decide how to start path (already resolved; NULL argv/envp allowed as in libc).
// Returns 1 if x was rewritten (x->path/argv/envp), 0 to leave the call alone.
static int rewrite(Exec *x, const char *path, char *const *argv, char *const *envp) {
    x->mem[0] = x->mem[1] = NULL; x->rel = x->strs = NULL;
    if (!path) return 0;
    if (!g_force && is_open_tool(path)) return rewrite_open(x, argv, envp);
    if (!g_force && (!is_exec_file(path) || bin_kind(path) != BIN_ARM64_ONLY)) return 0;
    if (!g_force && native_jdk_tool(path, x->pathbuf, sizeof x->pathbuf)) {
        if (g_log_calls) fprintf(stderr, "a64run: exec %s -> native %s\n", path, x->pathbuf);
        x->path = x->pathbuf; x->argv = argv; x->envp = envp;
        char **nv = java_compat_argv(x->pathbuf, argv, &x->strs);
        if (nv) { x->mem[0] = nv; x->argv = nv; }
        return 1;
    }
    if (!g_self_exe[0]) return 0;
    size_t na = vlen(argv), ne = vlen(envp);
    char **nv = malloc((na + 3) * sizeof *nv), **nenv = malloc((ne + 2) * sizeof *nenv);
    if (!nv || !nenv) { free(nv); free(nenv); return 0; }
    size_t k = 0;
    nv[k++] = g_self_exe;
    char *rel = NULL;                     // "./name": a target like "-h" must not read as an option
    if (path[0] != '/' && asprintf(&rel, "./%s", path) >= 0) nv[k++] = rel; else nv[k++] = (char *)path;
    for (size_t i = 1; i < na; i++) nv[k++] = argv[i];
    nv[k] = NULL;
    k = 0;
    for (size_t i = 0; i < ne; i++) if (strncmp(envp[i], "A64RUN_ARGV0=", 13)) nenv[k++] = envp[i];
    char *a0 = NULL;
    if (na && asprintf(&a0, "A64RUN_ARGV0=%s", argv[0]) >= 0) nenv[k++] = a0;
    nenv[k] = NULL;
    x->mem[0] = nv; x->mem[1] = nenv; x->rel = rel; x->path = g_self_exe; x->argv = nv; x->envp = nenv;
    x->pathbuf[0] = 0;
    if (g_log_calls) fprintf(stderr, "a64run: exec %s (arm64) under %s\n", path, g_self_exe);
    return 1;
}

// ---------------------------------------------------------------- /usr/bin/open
// "open [-W] [-n] [-g] [-j] [-F] [--env V=X] [--stdin/--stdout/--stderr P] [-a] X.app [--args ...]"
// hands the app to LaunchServices, which refuses an arm64-only app ("incorrect executable
// format"). When the app's executable is arm64-only, start it under a64run instead:
// directly with -W (open then waits for the app, so the caller sees its exit status),
// otherwise in the background through /bin/sh, as open returns at once.
static int app_executable(const char *app, char *out, size_t outlen) {
    struct stat st; char real[PATH_MAX];
    if (stat(app, &st) != 0 || !S_ISDIR(st.st_mode) || !realpath(app, real)) return 0;
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)real, (CFIndex)strlen(real), true);
    if (!url) return 0;
    CFBundleRef b = CFBundleCreate(NULL, url); CFRelease(url);
    if (!b) return 0;
    CFURLRef ex = CFBundleCopyExecutableURL(b); CFRelease(b);
    if (!ex) return 0;
    int ok = CFURLGetFileSystemRepresentation(ex, true, (UInt8 *)out, (CFIndex)outlen); CFRelease(ex);
    return ok && is_exec_file(out) && bin_kind(out) == BIN_ARM64_ONLY;
}

static const char *find_app_by_name(const char *name, char *buf, size_t n) {
    struct stat st0;
    if (strchr(name, '/') || stat(name, &st0) == 0) return name;
    const char *home = getenv("HOME");
    const char *dirs[] = { "/Applications", "/Applications/Utilities", home ? home : NULL };
    for (size_t i = 0; i < 3; i++) {
        if (!dirs[i]) continue;
        snprintf(buf, n, i == 2 ? "%s/Applications/%s%s" : "%s/%s%s", dirs[i], name,
                 strlen(name) > 4 && !strcmp(name + strlen(name) - 4, ".app") ? "" : ".app");
        struct stat st; if (stat(buf, &st) == 0) return buf;
    }
    return NULL;
}

static int is_open_tool(const char *path) {
    char real[PATH_MAX];
    return path && realpath(path, real) && !strcmp(real, "/usr/bin/open");
}

static int rewrite_open(Exec *x, char *const *argv, char *const *envp) {
    size_t na = vlen(argv), ne = vlen(envp);
    const char *app = NULL, *in = "", *outp = "", *errp = "";
    int wait = 0; size_t args_at = na, nenv_extra = 0;
    const char **envx = calloc(na + 1, sizeof *envx);
    if (!envx) return 0;
    for (size_t i = 1; i < na; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--args")) { args_at = i + 1; break; }
        if (!strcmp(a, "-W") || !strcmp(a, "--wait-apps")) wait = 1;
        else if (!strcmp(a, "-n") || !strcmp(a, "--new") || !strcmp(a, "-g") || !strcmp(a, "--background") ||
                 !strcmp(a, "-j") || !strcmp(a, "--hide") || !strcmp(a, "-F") || !strcmp(a, "--fresh")) {}
        else if ((!strcmp(a, "-a")) && i + 1 < na) { if (app) goto native; app = argv[++i]; }
        else if (!strcmp(a, "--env") && i + 1 < na) envx[nenv_extra++] = argv[++i];
        else if (!strcmp(a, "--stdin") && i + 1 < na) in = argv[++i];
        else if (!strcmp(a, "--stdout") && i + 1 < na) outp = argv[++i];
        else if (!strcmp(a, "--stderr") && i + 1 < na) errp = argv[++i];
        else if (a[0] == '-') goto native;                         // -b, -e, -t, -f, -R, -h, -u, ...: leave to open
        else { if (app) goto native; app = a; }                    // the app as a path; documents are not handled
    }
    if (!app || !g_self_exe[0]) goto native;
    char abuf[PATH_MAX], exe[PATH_MAX];
    const char *ap = find_app_by_name(app, abuf, sizeof abuf);
    if (!ap || !app_executable(ap, exe, sizeof exe)) goto native;

    int direct = wait && !*in && !*outp && !*errp;
    size_t nargs = na > args_at ? na - args_at : 0;
    char **nv = malloc((nargs + 13) * sizeof *nv), **nenv = malloc((ne + nenv_extra + 2) * sizeof *nenv);
    if (!nv || !nenv) { free(nv); free(nenv); goto native; }
    // An app started in the background with no --stderr: its error output (a64run's own messages
    // included, such as an unimplemented instruction) is appended to
    // ~/Library/Logs/a64run/<app name>.log rather than thrown away.
    char logp[PATH_MAX] = "";
    const char *home = getenv("HOME");
    if (!wait && !*errp && home && *home) {
        const char *b = strrchr(ap, '/'); b = b ? b + 1 : ap;
        size_t bl = strlen(b); if (bl > 4 && !strcmp(b + bl - 4, ".app")) bl -= 4;
        if (snprintf(logp, sizeof logp, "%s/Library/Logs/a64run/%.*s.log", home, (int)bl, b) >= (int)sizeof logp) logp[0] = 0;
    }
    if (logp[0]) x->strs = strdup(logp);
    size_t k = 0;
    if (!direct) {
        nv[k++] = "/bin/sh"; nv[k++] = "-c";
        nv[k++] = "i=$1 o=$2 e=$3 w=$4 l=$5; shift 5; "
                  "if [ \"$w\" = 1 ]; then exec <\"${i:-/dev/stdin}\" >\"${o:-/dev/stdout}\" 2>\"${e:-/dev/stderr}\" \"$@\"; fi; "
                  "if [ -z \"$e\" ] && [ -n \"$l\" ] && mkdir -p \"${l%/*}\" 2>/dev/null && "
                  "{ echo \"--- $(date '+%Y-%m-%d %H:%M:%S') a64run $2\" >>\"$l\"; } 2>/dev/null; then e=$l; "
                  "\"$@\" <\"${i:-/dev/null}\" >\"${o:-/dev/null}\" 2>>\"$e\" & else "
                  "\"$@\" <\"${i:-/dev/null}\" >\"${o:-/dev/null}\" 2>\"${e:-/dev/null}\" & fi";
        nv[k++] = "sh"; nv[k++] = (char *)in; nv[k++] = (char *)outp; nv[k++] = (char *)errp; nv[k++] = wait ? "1" : "0";
        nv[k++] = x->strs ? x->strs : "";
    }
    nv[k++] = g_self_exe; nv[k++] = exe;
    for (size_t i = 0; i < nargs; i++) nv[k++] = argv[args_at + i];
    nv[k] = NULL;
    k = 0;
    for (size_t i = 0; i < ne; i++) {
        if (!strncmp(envp[i], "A64RUN_ARGV0=", 13)) continue;
        int over = 0;                                              // --env wins over an inherited value
        for (size_t j = 0; j < nenv_extra && !over; j++) {
            const char *eq = strchr(envx[j], '='); size_t l = eq ? (size_t)(eq - envx[j]) : strlen(envx[j]);
            over = !strncmp(envp[i], envx[j], l) && envp[i][l] == '=';
        }
        if (!over) nenv[k++] = envp[i];
    }
    for (size_t j = 0; j < nenv_extra; j++) if (strchr(envx[j], '=')) nenv[k++] = (char *)envx[j];
    nenv[k] = NULL;
    free(envx);
    x->mem[0] = nv; x->mem[1] = nenv; x->rel = NULL; x->argv = nv; x->envp = nenv;
    x->path = direct ? g_self_exe : "/bin/sh";
    if (g_log_calls) fprintf(stderr, "a64run: open %s (arm64 app) -> a64run %s%s\n", ap, exe, direct ? "" : " via /bin/sh");
    return 1;
native:
    free(envx);
    return 0;
}

static int force_rewrite(Exec *x, const char *path, char *const *argv, char *const *envp) {
    g_force = 1; int r = rewrite(x, path, argv, envp); g_force = 0; return r;
}

static void rewrite_free(Exec *x) {
    if (x->mem[1]) for (char **e = x->mem[1]; *e; e++) if (!strncmp(*e, "A64RUN_ARGV0=", 13)) { free(*e); break; }
    free(x->mem[0]); free(x->mem[1]); free(x->rel); free(x->strs);
}

// PATH search as execvp/posix_spawnp do: the first executable regular file.
// Returns 1 with out set when found; a name with '/' is used as is.
static int path_search(const char *file, const char *search, char *out, size_t outlen) {
    if (!file || !*file) return 0;
    if (strchr(file, '/')) { snprintf(out, outlen, "%s", file); return 1; }
    if (!search) search = getenv("PATH");
    if (!search) search = _PATH_DEFPATH;
    const char *p = search;
    for (;;) {
        const char *e = strchr(p, ':'); size_t l = e ? (size_t)(e - p) : strlen(p);
        if (l == 0) snprintf(out, outlen, "%s", file);            // empty element: current directory
        else snprintf(out, outlen, "%.*s/%s", (int)l, p, file);
        if (is_exec_file(out)) return 1;
        if (!e) break;
        p = e + 1;
    }
    return 0;
}

// ---------------------------------------------------------------- the calls
int a64_execve(const char *path, char *const argv[], char *const envp[]) {
    Exec x;
    if (!rewrite(&x, path, argv, envp)) return execve(path, argv, envp);
    int r = execve(x.path, x.argv, x.envp);
    int e = errno; rewrite_free(&x); errno = e;
    return r;
}

int a64_execv(const char *path, char *const argv[]) { return a64_execve(path, argv, *_NSGetEnviron()); }

int a64_execvP(const char *file, const char *search, char *const argv[]) {
    char p[PATH_MAX];
    if (path_search(file, search, p, sizeof p) && (bin_kind(p) == BIN_ARM64_ONLY || is_open_tool(p))) return a64_execve(p, argv, *_NSGetEnviron());
    return execvP(file, search, argv);
}

int a64_execvp(const char *file, char *const argv[]) {
    char p[PATH_MAX];
    if (path_search(file, NULL, p, sizeof p) && (bin_kind(p) == BIN_ARM64_ONLY || is_open_tool(p))) return a64_execve(p, argv, *_NSGetEnviron());
    return execvp(file, argv);
}

static int spawn_common(pid_t *pid, const char *file, int search, const posix_spawn_file_actions_t *fa,
                        const posix_spawnattr_t *attr, char *const argv[], char *const envp[]) {
    char p[PATH_MAX];
    const char *path = file;
    if (search) {
        if (!path_search(file, NULL, p, sizeof p) || (bin_kind(p) != BIN_ARM64_ONLY && !is_open_tool(p)))
            return posix_spawnp(pid, file, fa, attr, argv, envp);
        path = p;
    }
    Exec x;
    if (!rewrite(&x, path, argv, envp)) {
        int r = search ? posix_spawnp(pid, file, fa, attr, argv, envp) : posix_spawn(pid, path, fa, attr, argv, envp);
        // A relative path may name a different file after a chdir file action (addchdir_np):
        // the kernel then refuses an arm64 program with EBADARCH, so start it under a64run,
        // which resolves the path in the child's directory.
        if (r != EBADARCH || search || !path || path[0] == '/' || !force_rewrite(&x, path, argv, envp)) return r;
    }
    int r = posix_spawn(pid, x.path, fa, attr, x.argv, x.envp);
    rewrite_free(&x);
    return r;
}

static void h_execve(CPU *c)  { c->x[0] = (uint64_t)(int64_t)a64_execve((const char *)c->x[0], (char *const *)c->x[1], (char *const *)c->x[2]); }
static void h_execv(CPU *c)   { c->x[0] = (uint64_t)(int64_t)a64_execv((const char *)c->x[0], (char *const *)c->x[1]); }
static void h_execvp(CPU *c)  { c->x[0] = (uint64_t)(int64_t)a64_execvp((const char *)c->x[0], (char *const *)c->x[1]); }
static void h_execvP(CPU *c)  { c->x[0] = (uint64_t)(int64_t)a64_execvP((const char *)c->x[0], (const char *)c->x[1], (char *const *)c->x[2]); }
static void h_posix_spawn(CPU *c) {
    c->x[0] = (uint64_t)(int64_t)spawn_common((pid_t *)c->x[0], (const char *)c->x[1], 0, (const posix_spawn_file_actions_t *)c->x[2],
                                              (const posix_spawnattr_t *)c->x[3], (char *const *)c->x[4], (char *const *)c->x[5]);
}
static void h_posix_spawnp(CPU *c) {
    c->x[0] = (uint64_t)(int64_t)spawn_common((pid_t *)c->x[0], (const char *)c->x[1], 1, (const posix_spawn_file_actions_t *)c->x[2],
                                              (const posix_spawnattr_t *)c->x[3], (char *const *)c->x[4], (char *const *)c->x[5]);
}

void exec_register(void (*reg)(const char *name, void (*fn)(CPU *))) {
    reg("execve", h_execve); reg("execv", h_execv); reg("execvp", h_execvp); reg("execvP", h_execvP);
    reg("posix_spawn", h_posix_spawn); reg("posix_spawnp", h_posix_spawnp);
}
