#include <CoreFoundation/CoreFoundation.h>
// a64run: run arm64 (Apple silicon) macOS command-line programs on an Intel Mac.
#include "a64.h"
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <signal.h>
#include <limits.h>
#include <sys/stat.h>
#include <crt_externs.h>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <sys/ucontext.h>

static void crash_handler(int sig, siginfo_t *si, void *uc) {
    if ((sig == SIGSEGV || sig == SIGBUS) && bridge_fault(sig, si, uc)) return;
    CPU *c = cur_cpu;
    ucontext_t *u = uc;
    if (sig == SIGILL && u && u->uc_mcontext && *(const uint16_t *)u->uc_mcontext->__ss.__rip == 0x0b0f) {
        // ud2 in a native library: a deliberate trap (Swift runtime checks, __builtin_trap),
        // which has normally printed its own message
        Dl_info hd; uint64_t rip = u->uc_mcontext->__ss.__rip;
        if (g_log_calls) fprintf(stderr, "a64run: native code trapped in %s (%s)\n", dladdr((void *)rip, &hd) && hd.dli_sname ? hd.dli_sname : "?", hd.dli_fname ? hd.dli_fname : "?");
        signal(sig, SIG_DFL);   // returning re-runs the ud2, which now ends the process as natively
        return;
    }
    fprintf(stderr, "\na64run: guest crashed (signal %d, fault address %p)\n", sig, si->si_addr);
    if (u && u->uc_mcontext) {
        uint64_t rip = u->uc_mcontext->__ss.__rip; Dl_info hd;
        fprintf(stderr, "  native rip=0x%llx", (unsigned long long)rip);
        if (dladdr((void *)rip, &hd) && hd.dli_sname) fprintf(stderr, " (%s+0x%llx in %s)", hd.dli_sname, (unsigned long long)(rip - (uint64_t)hd.dli_saddr), hd.dli_fname);
        fprintf(stderr, " rsp=0x%llx rbp=0x%llx\n", (unsigned long long)u->uc_mcontext->__ss.__rsp, (unsigned long long)u->uc_mcontext->__ss.__rbp);
    }
    if (c) {
        Image *im = image_for_addr(c->pc - 4);
        fprintf(stderr, "  guest pc=0x%llx", (unsigned long long)(c->pc - 4));
        if (im) {
            const char *b = strrchr(im->path, '/'); uint64_t st = 0; const char *sn = guest_symbol_at(c->pc - 4, &st);
            fprintf(stderr, " (%s+0x%llx", b ? b + 1 : im->path, (unsigned long long)(c->pc - 4 - im->header));
            if (sn) fprintf(stderr, ", %s+0x%llx", sn, (unsigned long long)(c->pc - 4 - st));
            fputc(')', stderr);
        }
        fprintf(stderr, " lr=0x%llx sp=0x%llx\n", (unsigned long long)c->x[30], (unsigned long long)c->sp);
        Dl_info di;
        if (!im && dladdr((void *)c->pc, &di) && di.dli_sname) fprintf(stderr, "  inside native function %s (%s)\n", di.dli_sname, di.dli_fname);
        Image *lim = image_for_addr(c->x[30]);
        if (lim) { const char *b = strrchr(lim->path, '/'); fprintf(stderr, "  called from %s+0x%llx\n", b ? b + 1 : lim->path, (unsigned long long)(c->x[30] - 4 - lim->header)); }
        for (int i = 0; i < 31; i += 4)
            fprintf(stderr, "  x%-2d=%016llx x%-2d=%016llx x%-2d=%016llx x%-2d=%016llx\n",
                    i, (unsigned long long)c->x[i], i + 1, (unsigned long long)c->x[i + 1],
                    i + 2, (unsigned long long)c->x[i + 2], i + 3, (unsigned long long)(i + 3 < 31 ? c->x[i + 3] : 0));
        uint64_t fp = c->x[29];   // the guest's frame chain (x29 records), while it stays in the guest stack
        for (int k = 0; k < 24 && fp >= c->stack_lo && fp + 16 <= c->stack_hi && !(fp & 7); k++) {
            uint64_t ra = ((uint64_t *)fp)[1]; Image *ri = image_for_addr(ra);
            uint64_t st = 0; const char *sn = ri ? guest_symbol_at(ra, &st) : NULL;
            const char *base = ri ? strrchr(ri->path, '/') : NULL;
            fprintf(stderr, "  #%-2d %s+0x%llx", k, ri ? (base ? base + 1 : ri->path) : "?", (unsigned long long)(ri ? ra - ri->header : ra));
            if (sn) fprintf(stderr, " (%s+0x%llx)", sn, (unsigned long long)(ra - st));
            fputc('\n', stderr);
            if (((uint64_t *)fp)[0] <= fp) break;
            fp = ((uint64_t *)fp)[0];
        }
    }
    signal(sig, SIG_DFL);
    raise(sig);
}

// The native Swift runtime reads the process arguments once and caches them
// (CommandLine.unsafeArgv, .argc, .arguments); native frameworks already read them
// at a64run's start-up. Store the guest's through the stdlib's own setters. These
// swiftcc functions take and return at most two plain words, like C.
static void swift_set_arguments(char **argv, int argc) {
    typedef struct { uint64_t a, b; } W2;
    void (*ovr)(char **, int) = dlsym(RTLD_DEFAULT, "_swift_stdlib_overrideUnsafeArgvArgc");
    void (*set_uargv)(char **) = dlsym(RTLD_DEFAULT, "$ss11CommandLineO11_unsafeArgvSpySpys4Int8VGSgGvsZ");
    void (*set_argc)(int32_t) = dlsym(RTLD_DEFAULT, "$ss11CommandLineO5_argcs5Int32VvsZ");
    void (*set_args)(uint64_t) = dlsym(RTLD_DEFAULT, "$ss11CommandLineO9argumentsSaySSGvsZ");
    W2 (*mkstr)(const char *) = dlsym(RTLD_DEFAULT, "$sSS7cStringSSSPys4Int8VG_tcfC");
    W2 (*alloc)(intptr_t, const void *) = dlsym(RTLD_DEFAULT, "$ss27_allocateUninitializedArrayySayxG_BptBwlF");
    const void *string_meta = dlsym(RTLD_DEFAULT, "$sSSN");
    if (ovr) ovr(argv, argc);
    if (!set_uargv || !set_argc || !set_args || !mkstr || !alloc || !string_meta) return;
    set_uargv(argv);
    set_argc(argc);
    W2 arr = alloc(argc, string_meta);          // (array, element storage)
    W2 *elts = (W2 *)arr.b;
    for (int i = 0; i < argc; i++) elts[i] = mkstr(argv[i]);
    set_args(arr.a);                            // takes ownership
}

// Given a .app bundle, find Contents/MacOS/<executable>.
static const char *resolve_target(const char *arg, char *out, size_t outlen) {
    struct stat st;
    size_t n = strlen(arg);
    if (stat(arg, &st) == 0 && S_ISDIR(st.st_mode)) {
        char base[PATH_MAX]; strncpy(base, arg, sizeof base - 1); base[sizeof base - 1] = 0;
        if (n && base[n - 1] == '/') base[n - 1] = 0;
        const char *slash = strrchr(base, '/');
        const char *name = slash ? slash + 1 : base;
        char stem[PATH_MAX]; strncpy(stem, name, sizeof stem - 1); stem[sizeof stem - 1] = 0;
        char *dot = strstr(stem, ".app"); if (dot) *dot = 0;
        // Info.plist's CFBundleExecutable names the binary
        char plist[PATH_MAX + 32]; snprintf(plist, sizeof plist, "%s/Contents/Info.plist", base);
        CFURLRef u = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)plist, strlen(plist), false);
        CFDataRef d = NULL;
        if (u) { CFReadStreamRef rs = CFReadStreamCreateWithFile(NULL, u); if (rs && CFReadStreamOpen(rs)) {
            CFMutableDataRef md = CFDataCreateMutable(NULL, 0); UInt8 buf[4096]; CFIndex k;
            while ((k = CFReadStreamRead(rs, buf, sizeof buf)) > 0) CFDataAppendBytes(md, buf, k);
            d = md; CFReadStreamClose(rs); }
            if (rs) CFRelease(rs); CFRelease(u); }
        if (d) {
            CFPropertyListRef pl = CFPropertyListCreateWithData(NULL, d, 0, NULL, NULL);
            if (pl && CFGetTypeID(pl) == CFDictionaryGetTypeID()) {
                CFStringRef exe = CFDictionaryGetValue(pl, CFSTR("CFBundleExecutable"));
                char e[PATH_MAX];
                if (exe && CFGetTypeID(exe) == CFStringGetTypeID() && CFStringGetCString(exe, e, sizeof e, kCFStringEncodingUTF8)) {
                    snprintf(out, outlen, "%s/Contents/MacOS/%s", base, e);
                    if (access(out, X_OK) == 0) { CFRelease(pl); CFRelease(d); return out; }
                }
            }
            if (pl) CFRelease(pl); CFRelease(d);
        }
        snprintf(out, outlen, "%s/Contents/MacOS/%s", base, stem);
        if (access(out, X_OK) == 0) return out;
        fprintf(stderr, "a64run: could not find the executable inside %s\n", arg);
        exit(127);
    }
    if (!realpath(arg, out)) { fprintf(stderr, "a64run: %s: not found\n", arg); exit(127); }
    return out;
}

// ~/.a64run/env: settings for apps started from Finder or by another program, which inherit
// no terminal environment. One NAME=value per line; # starts a comment. Only A64RUN_* names are
// taken, and a variable already in the environment wins.
static void load_env_file(void) {
    const char *home = getenv("HOME");
    if (!home || !*home || getenv("A64RUN_NO_ENV_FILE")) return;
    char p[PATH_MAX], line[1024];
    if (snprintf(p, sizeof p, "%s/.a64run/env", home) >= (int)sizeof p) return;
    FILE *f = fopen(p, "r");
    if (!f) return;
    while (fgets(line, sizeof line, f)) {
        char *s = line; while (*s == ' ' || *s == '\t') s++;
        if (*s == '#' || strncmp(s, "A64RUN_", 7)) continue;
        s[strcspn(s, "\r\n")] = 0;
        char *eq = strchr(s, '=');
        if (!eq) continue;
        *eq = 0;
        char *e = eq; while (e > s && (e[-1] == ' ' || e[-1] == '\t')) *--e = 0;
        char *v = eq + 1; while (*v == ' ' || *v == '\t') v++;
        setenv(s, v, 0);
    }
    fclose(f);
}

int main(int argc, char **argv, char **envp) {
    if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
        fprintf(stderr,
                "usage: a64run <arm64 program or App.app> [args...]\n"
                "  A64RUN_LOG=1    log calls into native libraries (2: registers, 3: also string arguments)\n"
                "  A64RUN_TRACE=1  trace every guest instruction (very slow)\n"
                "  A64RUN_NOJIT=1  use only the plain interpreter\n"
                "  A64RUN_HOSTLIBS=0  emulate app-bundled libraries even when a native build exists\n"
                "  A64RUN_JDK_DIR  where to look for native x86_64 Java homes (default ~/.a64run/jdk)\n"
                "Settings can also go in ~/.a64run/env, one A64RUN_NAME=value per line.\n");
        return 2;
    }
    load_env_file();
    a64_watch_init();
    g_log_calls = getenv("A64RUN_LOG") ? (atoi(getenv("A64RUN_LOG")) > 2 ? 3 : atoi(getenv("A64RUN_LOG")) > 1 ? 2 : 1) : 0;
    g_trace = getenv("A64RUN_TRACE") != NULL;
    const char *nj = getenv("A64RUN_NOJIT");
    g_nojit = nj && *nj && strcmp(nj, "0") != 0;   // set, and neither empty nor "0"

    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = crash_handler; sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    stack_t ss; ss.ss_sp = malloc(1 << 16); ss.ss_size = 1 << 16; ss.ss_flags = 0; sigaltstack(&ss, NULL);
    sigaction(SIGSEGV, &sa, NULL); sigaction(SIGBUS, &sa, NULL); sigaction(SIGILL, &sa, NULL);

    char path[PATH_MAX];
    resolve_target(argv[1], path, sizeof path);

    // The main bundle (NSBundle.mainBundle, CFBundleGetMainBundle, Bundle.main) of a guest app
    // must be the app's own, not a64run's directory: resources, Info.plist, bundle identifier and
    // defaults domain come from it. CoreFoundation takes the process path from $CFProcessPath,
    // read once while it initializes, before main. So a64run starts itself again once with it
    // set (only for programs inside a bundle), and removes it before the guest's environment is
    // built, so neither the guest nor its children see it.
    if (getenv("A64RUN_CFPP")) {
        unsetenv("A64RUN_CFPP"); unsetenv("CFProcessPath");
    } else if (strstr(path, ".app/Contents/MacOS/") && !getenv("CFProcessPath") && !getenv("A64RUN_NO_BUNDLE_PATH")) {
        char self[PATH_MAX]; uint32_t sz = sizeof self;
        if (_NSGetExecutablePath(self, &sz) == 0) {
            setenv("CFProcessPath", path, 1); setenv("A64RUN_CFPP", "1", 1);
            execv(self, argv);
            unsetenv("CFProcessPath"); unsetenv("A64RUN_CFPP");   // exec failed: carry on without
        }
    }

    // Where this a64run lives, for starting arm64 children under it (exec.c).
    // The guest's _NSGetExecutablePath reports the guest program instead.
    {
        char self[PATH_MAX], selfreal[PATH_MAX]; uint32_t sz = sizeof self;
        if (_NSGetExecutablePath(self, &sz) == 0 && realpath(self, selfreal)) exec_set_self(selfreal);
    }
    // A parent a64run that started us for a guest exec passes the argv[0] the
    // guest asked for; it is not part of the guest's environment.
    static char argv0_buf[PATH_MAX];
    const char *argv0 = NULL;
    if (getenv("A64RUN_ARGV0")) {
        snprintf(argv0_buf, sizeof argv0_buf, "%s", getenv("A64RUN_ARGV0"));
        argv0 = argv0_buf;
        unsetenv("A64RUN_ARGV0");
    }

    // arm64 C++ runtime (libc++, libc++abi, libunwind) built from LLVM. Looked for in order:
    // $A64RUN_RUNTIME, ../runtime/lib (and the other layouts) next to the binary, then
    // ~/.a64run/runtime/lib (the installed copy's). A directory counts only if it holds libc++.1.dylib;
    // with none, $A64RUN_RUNTIME (or nothing) is kept and macho.c warns at the first C++ library.
    {
        char cands[6][PATH_MAX + 64]; int nc = 0;
        const char *rt = getenv("A64RUN_RUNTIME");
        if (rt && *rt) snprintf(cands[nc++], sizeof cands[0], "%s", rt);
        char self[PATH_MAX], selfreal[PATH_MAX]; uint32_t sz = sizeof self;
        if (_NSGetExecutablePath(self, &sz) == 0 && realpath(self, selfreal)) {
            char *sl = strrchr(selfreal, '/'); if (sl) *sl = 0;
            const char *tries[] = { "/../runtime/lib", "/../lib/a64run", "/runtime/lib" };
            for (int i = 0; i < 3; i++) snprintf(cands[nc++], sizeof cands[0], "%s%s", selfreal, tries[i]);
        }
        const char *home = getenv("HOME");
        if (home && *home) snprintf(cands[nc++], sizeof cands[0], "%s/.a64run/runtime/lib", home);
        for (int i = 0; i < nc && !g_runtime_dir[0]; i++) {
            char r2[PATH_MAX], lib[PATH_MAX + 32];
            if (!realpath(cands[i], r2)) continue;
            snprintf(lib, sizeof lib, "%s/libc++.1.dylib", r2);
            if (access(lib, R_OK) == 0) snprintf(g_runtime_dir, sizeof g_runtime_dir, "%s", r2);
        }
        if (!g_runtime_dir[0] && rt && *rt) snprintf(g_runtime_dir, sizeof g_runtime_dir, "%s", rt);
    }

    bridge_init();
    CPU *c = cpu_new(8 << 20);
    cur_cpu = c;
    Image *im = macho_load(path, NULL);
    if (!im->entry) { fprintf(stderr, "a64run: %s has no entry point (is it a library?)\n", path); return 127; }

    // Present the guest's argv to the host runtime (getprogname, _NSGetArgv, ...)
    // Laid out as the kernel does: argv, NULL, envp, NULL, apple, NULL in one
    // array. Some runtimes (Go's) find envp and executable_path by walking past
    // the end of argv instead of using main's other arguments.
    int gargc = argc - 1;
    char **env = *_NSGetEnviron();   // A64RUN_ARGV0 may have been removed above
    int nenv = 0; while (env[nenv]) nenv++;
    char **block = calloc(gargc + nenv + 5, sizeof *block);
    char **gargv = block;
    for (int i = 0; i < gargc; i++) gargv[i] = argv[i + 1];
    gargv[0] = argv0 ? argv0_buf : path;
    envp = gargv + gargc + 1;
    for (int i = 0; i < nenv; i++) envp[i] = env[i];
    char **apple = envp + nenv + 1;
    *_NSGetArgc() = gargc;
    *_NSGetArgv() = gargv;
    const char *prog = strrchr(gargv[0], '/'); setprogname(prog ? prog + 1 : gargv[0]);
    static char exe_path[PATH_MAX + 32];
    snprintf(exe_path, sizeof exe_path, "executable_path=%s", path);
    apple[0] = exe_path;

    swift_set_arguments(gargv, gargc);
    objc_set_process_arguments(gargv, gargc);

    struct { uint64_t mh; int *argc; char ***argv; char ***envp; char **prog; } progvars =
        { im->header, _NSGetArgc(), _NSGetArgv(), _NSGetEnviron(), _NSGetProgname() };

    macho_set_init_args(gargc, gargv, envp, apple, &progvars);
    macho_run_initializers(im, c, gargc, gargv, envp, apple, &progvars);

    GuestArgs a; memset(&a, 0, sizeof a);
    a.i[0] = gargc; a.i[1] = (uint64_t)gargv; a.i[2] = (uint64_t)envp; a.i[3] = (uint64_t)apple;
    guest_invoke(c, im->entry, &a);
    exit((int)a.ret[0]);
}
