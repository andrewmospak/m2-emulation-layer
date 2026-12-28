// java-compat profiles: when an arm64 java is swapped for a native x86_64 one
// and runs "-jar <name>.jar" with a profile directory <name>, the profile's
// options (-Dos.arch=aarch64, -Djdk.internal.foreign.CABI=SYS_V,
// -Xbootclasspath/a:<profile>, then the lines of
// <profile>/jvm-options) go in before -jar; everything else is unchanged.
//
// The "native java" is a link to /bin/echo (it has an x86_64 slice) in a fake
// x86_64 Java home, so the command line it is given comes back on stdout. The
// arm64 java is this test itself in a fake Java home of the same JAVA_VERSION.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <spawn.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/wait.h>
#include <sys/stat.h>
#include <mach-o/dyld.h>
#pragma clang diagnostic ignored "-Wdeprecated-declarations"   // posix_spawn_file_actions_addchdir_np

extern char **environ;
static int fails;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } else { printf("ok: " __VA_ARGS__); printf("\n"); } } while (0)

static char self[PATH_MAX];

static int wait_status(pid_t pid) {
    int st; if (waitpid(pid, &st, 0) != pid) return -1;
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}

// posix_spawn (or posix_spawnp with use_path) argv, capturing stdout, in
// directory cwd if given; returns exit status, or -errno
static int spawn_capture_in(const char *path, char *const argv[], char *out, size_t outlen, int use_path, const char *cwd) {
    int fds[2]; if (pipe(fds)) return -errno;
    posix_spawn_file_actions_t fa; posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fds[1], 1);
    posix_spawn_file_actions_addclose(&fa, fds[0]);
    if (cwd) posix_spawn_file_actions_addchdir_np(&fa, cwd);
    pid_t pid;
    int r = (use_path ? posix_spawnp : posix_spawn)(&pid, path, &fa, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(fds[1]);
    if (r) { close(fds[0]); return -r; }
    size_t n = 0; ssize_t k;
    while (n + 1 < outlen && (k = read(fds[0], out + n, outlen - 1 - n)) > 0) n += k;
    out[n] = 0; close(fds[0]);
    return wait_status(pid);
}
static int spawn_capture(const char *path, char *const argv[], char *out, size_t outlen) {
    return spawn_capture_in(path, argv, out, outlen, 0, NULL);
}

// fork + execv (or execvp with use_path), capturing stdout
static int fork_exec_capture(const char *path, char *const argv[], char *out, size_t outlen, int use_path) {
    int fds[2]; if (pipe(fds)) return -errno;
    pid_t pid = fork();
    if (pid == 0) { dup2(fds[1], 1); close(fds[0]); if (use_path) execvp(path, argv); else execv(path, argv); _exit(99); }
    close(fds[1]);
    size_t n = 0; ssize_t k;
    while (n + 1 < outlen && (k = read(fds[0], out + n, outlen - 1 - n)) > 0) n += k;
    out[n] = 0; close(fds[0]);
    return wait_status(pid);
}

static void write_file(const char *path, const char *text) {
    FILE *f = fopen(path, "w"); fputs(text, f); fclose(f);
}

static int copy_file(const char *from, const char *to) {
    int in = open(from, O_RDONLY), o = open(to, O_WRONLY | O_CREAT | O_TRUNC, 0755);
    if (in < 0 || o < 0) return -1;
    char buf[65536]; ssize_t k;
    while ((k = read(in, buf, sizeof buf)) > 0) if (write(o, buf, k) != k) return -1;
    close(in); close(o); return 0;
}

// java_from is copied, or symlinked with link set (a copied /bin/echo is killed);
// bin/java and bin/keytool
static void make_home(const char *root, const char *java_from, int link) {
    char p[PATH_MAX];
    mkdir(root, 0755);
    snprintf(p, sizeof p, "%s/bin", root); mkdir(p, 0755);
    snprintf(p, sizeof p, "%s/bin/java", root);
    if (link) symlink(java_from, p); else copy_file(java_from, p);
    snprintf(p, sizeof p, "%s/bin/keytool", root);
    if (link) symlink(java_from, p); else copy_file(java_from, p);
    snprintf(p, sizeof p, "%s/release", root);
    FILE *f = fopen(p, "w"); fprintf(f, "IMPLEMENTOR=\"Test\"\nJAVA_VERSION=\"98.7.6.5\"\n"); fclose(f);
}

int main(int argc, char **argv) {
    if (argc > 1) { printf("arm64-java-ran\n"); return 7; }   // started without substitution
    uint32_t sz = sizeof self;
    if (_NSGetExecutablePath(self, &sz)) { printf("FAIL: no executable path\n"); return 1; }

    char dir[] = "/tmp/a64run-jcompat-XXXXXX";
    if (!mkdtemp(dir)) { printf("FAIL: mkdtemp\n"); return 1; }
    char p[PATH_MAX], arm[PATH_MAX], jdks[PATH_MAX], compat[PATH_MAX], prof[PATH_MAX];
    snprintf(jdks, sizeof jdks, "%s/jdks", dir); mkdir(jdks, 0755);
    snprintf(p, sizeof p, "%s/native98", jdks); make_home(p, "/bin/echo", 1);
    snprintf(p, sizeof p, "%s/arm98", dir); make_home(p, self, 0);
    snprintf(arm, sizeof arm, "%s/arm98/bin/java", dir);
    snprintf(compat, sizeof compat, "%s/compat", dir); mkdir(compat, 0755);
    snprintf(p, sizeof p, "%s/MyServer", compat); mkdir(p, 0755);
    if (!realpath(p, prof)) { printf("FAIL: realpath\n"); return 1; }   // /tmp is a link
    setenv("A64RUN_JDK_DIR", jdks, 1);
    setenv("A64RUN_JAVA_COMPAT_DIR", compat, 1);

    char out[8192], want[4 * PATH_MAX];
    // profile without jvm-options
    char *const a1[] = { "java", "-Xmx1g", "-jar", "/some where/MyServer.jar", "--bind", "localhost:1", NULL };
    int r = spawn_capture(arm, a1, out, sizeof out);
    snprintf(want, sizeof want, "-Xmx1g -Dos.arch=aarch64 -Djdk.internal.foreign.CABI=SYS_V -Xbootclasspath/a:%s -jar /some where/MyServer.jar --bind localhost:1\n", prof);
    CHECK(r == 0 && !strcmp(out, want), "profile options go before -jar (status %d)\n got  '%s'\n want '%s'", r, out, want);

    // jvm-options lines (blank lines, comments and surrounding space ignored)
    snprintf(p, sizeof p, "%s/jvm-options", prof);
    FILE *f = fopen(p, "w"); fprintf(f, "# comment\n  -Dextra=1  \n\n-XX:+UseSerialGC\r\n"); fclose(f);
    char *const a2[] = { "java", "-cp", "x.jar", "-jar", "MyServer.jar", NULL };
    r = spawn_capture(arm, a2, out, sizeof out);
    snprintf(want, sizeof want, "-cp x.jar -Dos.arch=aarch64 -Djdk.internal.foreign.CABI=SYS_V -Xbootclasspath/a:%s -Dextra=1 -XX:+UseSerialGC -jar MyServer.jar\n", prof);
    CHECK(r == 0 && !strcmp(out, want), "jvm-options are added (status %d)\n got  '%s'\n want '%s'", r, out, want);

    // no profile for this jar: the native java gets the arguments unchanged
    char *const a3[] = { "java", "-jar", "/x/Other.jar", "a", NULL };
    r = spawn_capture(arm, a3, out, sizeof out);
    CHECK(r == 0 && !strcmp(out, "-jar /x/Other.jar a\n"), "no profile: arguments unchanged (status %d, '%s')", r, out);

    // "-jar" after the main class is a program argument, not the java option
    char *const a4[] = { "java", "-cp", "MyServer.jar", "Main", "-jar", "MyServer.jar", NULL };
    r = spawn_capture(arm, a4, out, sizeof out);
    CHECK(r == 0 && !strcmp(out, "-cp MyServer.jar Main -jar MyServer.jar\n"), "-jar after the main class is left alone (status %d, '%s')", r, out);

    // the value of -cp is not taken for "-jar"
    char *const a5[] = { "java", "-cp", "-jar", "Main", NULL };
    r = spawn_capture(arm, a5, out, sizeof out);
    CHECK(r == 0 && !strcmp(out, "-cp -jar Main\n"), "-jar as the value of -cp is left alone (status %d, '%s')", r, out);

    // fork + execv goes the same way
    r = fork_exec_capture(arm, a1, out, sizeof out, 0);
    char opts[2 * PATH_MAX];
    snprintf(opts, sizeof opts, "-Dos.arch=aarch64 -Djdk.internal.foreign.CABI=SYS_V -Xbootclasspath/a:%s -Dextra=1 -XX:+UseSerialGC", prof);
    snprintf(want, sizeof want, "-Xmx1g %s -jar /some where/MyServer.jar --bind localhost:1\n", opts);
    CHECK(r == 0 && !strcmp(out, want), "fork+execv gets the profile too (status %d)\n got  '%s'", r, out);

    // posix_spawnp and execvp, finding java through PATH
    char path_env[PATH_MAX]; snprintf(path_env, sizeof path_env, "%s/arm98/bin:/usr/bin:/bin", dir);
    char *old_path = getenv("PATH") ? strdup(getenv("PATH")) : NULL;
    setenv("PATH", path_env, 1);
    r = spawn_capture_in("java", a1, out, sizeof out, 1, NULL);
    CHECK(r == 0 && !strcmp(out, want), "posix_spawnp gets the profile (status %d)\n got  '%s'", r, out);
    r = fork_exec_capture("java", a1, out, sizeof out, 1);
    CHECK(r == 0 && !strcmp(out, want), "execvp gets the profile (status %d)\n got  '%s'", r, out);
    if (old_path) { setenv("PATH", old_path, 1); free(old_path); } else unsetenv("PATH");

    // -jar from an @argfile: the options go in before the @argfile
    char af[PATH_MAX], af_arg[PATH_MAX + 1];
    snprintf(af, sizeof af, "%s/args one.txt", dir);
    write_file(af, "# java options\n-Xmx2g \"-Dq=a b\"\n  -jar 'dir with space/MyServer.jar'\n");
    snprintf(af_arg, sizeof af_arg, "@%s", af);
    char *const a6[] = { "java", "-Xss1m", af_arg, "--bind", "x", NULL };
    r = spawn_capture(arm, a6, out, sizeof out);
    snprintf(want, sizeof want, "-Xss1m %s %s --bind x\n", opts, af_arg);
    CHECK(r == 0 && !strcmp(out, want), "-jar in an @argfile (status %d)\n got  '%s'\n want '%s'", r, out, want);
    // an @argfile of options before -jar
    write_file(af, "-Xmx2g\n-cp \"a.jar:\\\n  b.jar\"\n");
    char *const a7[] = { "java", af_arg, "-jar", "MyServer.jar", NULL };
    r = spawn_capture(arm, a7, out, sizeof out);
    snprintf(want, sizeof want, "%s %s -jar MyServer.jar\n", af_arg, opts);
    CHECK(r == 0 && !strcmp(out, want), "@argfile before -jar (status %d)\n got  '%s'\n want '%s'", r, out, want);
    // an @argfile ending in -jar, the jar after it
    write_file(af, "-jar");
    char *const a8[] = { "java", af_arg, "MyServer.jar", NULL };
    r = spawn_capture(arm, a8, out, sizeof out);
    snprintf(want, sizeof want, "%s %s MyServer.jar\n", opts, af_arg);
    CHECK(r == 0 && !strcmp(out, want), "@argfile ending in -jar (status %d)\n got  '%s'", r, out);
    // a main class in the @argfile ends the scan; "@@x" is an argument, not a file
    write_file(af, "Main -jar MyServer.jar");
    char *const a9[] = { "java", af_arg, NULL };
    r = spawn_capture(arm, a9, out, sizeof out);
    snprintf(want, sizeof want, "%s\n", af_arg);
    CHECK(r == 0 && !strcmp(out, want), "main class in an @argfile: no profile (status %d, '%s')", r, out);
    char *const a10[] = { "java", "@@x", "-jar", "MyServer.jar", NULL };
    r = spawn_capture(arm, a10, out, sizeof out);
    CHECK(r == 0 && !strcmp(out, "@@x -jar MyServer.jar\n"), "@@x is the main class: no profile (status %d, '%s')", r, out);

    // a relative A64RUN_JAVA_COMPAT_DIR is made absolute (the child starts in /)
    char cwd[PATH_MAX]; getcwd(cwd, sizeof cwd);
    chdir(dir); setenv("A64RUN_JAVA_COMPAT_DIR", "compat", 1);
    r = spawn_capture_in(arm, a1, out, sizeof out, 0, "/");
    snprintf(want, sizeof want, "-Xmx1g %s -jar /some where/MyServer.jar --bind localhost:1\n", opts);
    CHECK(r == 0 && !strcmp(out, want), "relative compat dir is made absolute (status %d)\n got  '%s'", r, out);
    chdir(cwd);

    // a profile path with a space; a path with ':' (it would split the boot
    // class path) is not used
    char sp[PATH_MAX], sprof[PATH_MAX];
    snprintf(sp, sizeof sp, "%s/compat with space", dir); mkdir(sp, 0755);
    snprintf(p, sizeof p, "%s/MyServer", sp); mkdir(p, 0755); realpath(p, sprof);
    setenv("A64RUN_JAVA_COMPAT_DIR", sp, 1);
    char *const a11[] = { "java", "-jar", "MyServer.jar", NULL };
    r = spawn_capture(arm, a11, out, sizeof out);
    snprintf(want, sizeof want, "-Dos.arch=aarch64 -Djdk.internal.foreign.CABI=SYS_V -Xbootclasspath/a:%s -jar MyServer.jar\n", sprof);
    CHECK(r == 0 && !strcmp(out, want), "profile path with a space (status %d)\n got  '%s'", r, out);
    char colon[PATH_MAX], linkdir[PATH_MAX];
    snprintf(colon, sizeof colon, "%s/co:lon", dir); mkdir(colon, 0755);
    snprintf(p, sizeof p, "%s/MyServer", colon); mkdir(p, 0755);
    snprintf(linkdir, sizeof linkdir, "%s/linked", dir); mkdir(linkdir, 0755);
    snprintf(want, sizeof want, "%s/MyServer", linkdir); symlink(p, want);
    setenv("A64RUN_JAVA_COMPAT_DIR", linkdir, 1);
    r = spawn_capture(arm, a11, out, sizeof out);
    CHECK(r == 0 && !strcmp(out, "-jar MyServer.jar\n"), "profile path with ':' is not used (status %d, '%s')", r, out);
    setenv("A64RUN_JAVA_COMPAT_DIR", compat, 1);

    // a jvm-options line longer than 4096 bytes stays one option
    char *big = malloc(6001); memcpy(big, "-Dbig=", 6); memset(big + 6, 'x', 5994); big[6000] = 0;
    snprintf(p, sizeof p, "%s/jvm-options", prof);
    FILE *bf = fopen(p, "w"); fprintf(bf, "%s\n", big); fclose(bf);
    r = spawn_capture(arm, a11, out, sizeof out);
    char *bigwant = malloc(8192);
    snprintf(bigwant, 8192, "-Dos.arch=aarch64 -Djdk.internal.foreign.CABI=SYS_V -Xbootclasspath/a:%s %s -jar MyServer.jar\n", prof, big);
    CHECK(r == 0 && !strcmp(out, bigwant), "a long jvm-options line is one option (status %d, %zu bytes)", r, strlen(out));
    free(big); free(bigwant);

    // only bin/java gets a profile, not other tools of the Java home
    char kt[PATH_MAX]; snprintf(kt, sizeof kt, "%s/arm98/bin/keytool", dir);
    r = spawn_capture(kt, a11, out, sizeof out);
    CHECK(r == 0 && !strcmp(out, "-jar MyServer.jar\n"), "keytool gets no profile (status %d, '%s')", r, out);

    // no native java of this version: the arm64 java runs under a64run, untouched
    unsetenv("A64RUN_JDK_DIR"); setenv("A64RUN_JDK_DIR", compat, 1);
    r = spawn_capture(arm, a1, out, sizeof out);
    CHECK(r == 7 && !strcmp(out, "arm64-java-ran\n"), "without a native java the profile is not used (status %d, '%s')", r, out);

    char cmd[PATH_MAX + 16]; snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir); system(cmd);
    printf("%s\n", fails ? "exec_java_compat: FAILED" : "exec_java_compat: all passed");
    return fails ? 1 : 0;
}
