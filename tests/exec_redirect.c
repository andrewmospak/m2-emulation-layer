// Guest exec/spawn of arm64-only programs: they must run under a64run with the
// original argv[0], arguments and environment; x86_64/universal programs and
// scripts run natively; errors stay the native ones; an arm64 tool in a JDK
// home is swapped for a native Java of the same JAVA_VERSION.
//
// The arm64-only helper is this test itself (an arm64 build): started with
// argv[1] == "--child" it checks what it was given and exits 42.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <spawn.h>
#include <fcntl.h>
#include <limits.h>
#include <libgen.h>
#include <sys/wait.h>
#include <sys/stat.h>
#include <mach-o/dyld.h>

extern char **environ;
static int fails;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } else { printf("ok: " __VA_ARGS__); printf("\n"); } } while (0)

static int child_main(int argc, char **argv) {
    int bad = 0;
    if (argc != 4) { fprintf(stderr, "child: argc %d\n", argc); bad = 1; }
    if (strcmp(argv[0], "custom0")) { fprintf(stderr, "child: argv[0] '%s'\n", argv[0]); bad = 1; }
    if (argc > 3 && (strcmp(argv[2], "a b") || strcmp(argv[3], "c"))) { fprintf(stderr, "child: args\n"); bad = 1; }
    const char *v = getenv("EXEC_TEST_VAR");
    if (!v || strcmp(v, "hello")) { fprintf(stderr, "child: EXEC_TEST_VAR '%s'\n", v ? v : "(unset)"); bad = 1; }
    if (getenv("A64RUN_ARGV0")) { fprintf(stderr, "child: A64RUN_ARGV0 leaked\n"); bad = 1; }
    return bad ? 1 : 42;
}

static char self[PATH_MAX], selfdir[PATH_MAX], selfbase[PATH_MAX];
static char *const cargv[] = { "custom0", "--child", "a b", "c", NULL };
static char *const cenv[] = { "EXEC_TEST_VAR=hello", "A64RUN_ARGV0=stale", NULL };

static int wait_status(pid_t pid) {
    int st; if (waitpid(pid, &st, 0) != pid) return -1;
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}

// fork, run fn in the child (it execs), exit 99 if the exec returned
static int forked(int which) {
    pid_t pid = fork();
    if (pid == 0) {
        switch (which) {
        case 0: execve(self, cargv, cenv); break;
        case 1: execv(self, cargv); break;
        case 2: execvp(selfbase, cargv); break;
        case 3: execvP(selfbase, selfdir, cargv); break;
        case 4: execl(self, "custom0", "--child", "a b", "c", (char *)NULL); break;
        case 5: execlp(selfbase, "custom0", "--child", "a b", "c", (char *)NULL); break;
        case 6: execle(self, "custom0", "--child", "a b", "c", (char *)NULL, cenv); break;
        }
        _exit(99);
    }
    return wait_status(pid);
}

// run argv with posix_spawn(p), capture stdout into out; returns exit status, or -errno
static int spawn_capture(int usep, const char *path, char *const argv[], char *const envp[], char *out, size_t outlen) {
    int fds[2]; if (pipe(fds)) return -errno;
    posix_spawn_file_actions_t fa; posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fds[1], 1);
    posix_spawn_file_actions_adddup2(&fa, fds[1], 2);
    posix_spawn_file_actions_addclose(&fa, fds[0]);
    pid_t pid;
    int r = usep ? posix_spawnp(&pid, path, &fa, NULL, argv, envp) : posix_spawn(&pid, path, &fa, NULL, argv, envp);
    posix_spawn_file_actions_destroy(&fa);
    close(fds[1]);
    if (r) { close(fds[0]); return -r; }
    size_t n = 0; ssize_t k;
    while (n + 1 < outlen && (k = read(fds[0], out + n, outlen - 1 - n)) > 0) n += k;
    out[n] = 0; close(fds[0]);
    return wait_status(pid);
}

static int read_release(const char *home, const char *key, char *out, size_t outlen) {
    char p[PATH_MAX]; snprintf(p, sizeof p, "%s/release", home);
    FILE *f = fopen(p, "r"); if (!f) return 0;
    char line[4096]; int ok = 0; size_t kl = strlen(key);
    while (fgets(line, sizeof line, f)) if (!strncmp(line, key, kl) && line[kl] == '=' && line[kl + 1] == '"') {
        char *v = line + kl + 2, *e = strchr(v, '"'); if (e) { *e = 0; snprintf(out, outlen, "%s", v); ok = 1; break; } }
    fclose(f); return ok;
}

static int copy_file(const char *from, const char *to) {
    int in = open(from, O_RDONLY), o = open(to, O_WRONLY | O_CREAT | O_TRUNC, 0755);
    if (in < 0 || o < 0) return -1;
    char buf[65536]; ssize_t k;
    while ((k = read(in, buf, sizeof buf)) > 0) if (write(o, buf, k) != k) return -1;
    close(in); close(o); return 0;
}

static void make_fake_jdk(const char *root, const char *ver, const char *impl) {
    char p[PATH_MAX];
    mkdir(root, 0755);
    snprintf(p, sizeof p, "%s/bin", root); mkdir(p, 0755);
    snprintf(p, sizeof p, "%s/bin/java", root); copy_file(self, p);
    snprintf(p, sizeof p, "%s/release", root);
    FILE *f = fopen(p, "w"); fprintf(f, "IMPLEMENTOR=\"%s\"\nJAVA_VERSION=\"%s\"\n", impl, ver); fclose(f);
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--child")) return child_main(argc, argv);
    if (argc > 1 && !strcmp(argv[1], "-version")) { printf("fake-arm64-java\n"); return 7; }

    uint32_t sz = sizeof self;
    if (_NSGetExecutablePath(self, &sz)) { printf("FAIL: no executable path\n"); return 1; }
    char tmp[PATH_MAX]; snprintf(tmp, sizeof tmp, "%s", self); snprintf(selfdir, sizeof selfdir, "%s", dirname(tmp));
    snprintf(tmp, sizeof tmp, "%s", self); snprintf(selfbase, sizeof selfbase, "%s", basename(tmp));
    setenv("EXEC_TEST_VAR", "hello", 1);
    char path[PATH_MAX * 2]; snprintf(path, sizeof path, "%s:/usr/bin:/bin", selfdir); setenv("PATH", path, 1);

    const char *names[] = { "fork+execve", "fork+execv", "fork+execvp", "fork+execvP", "fork+execl", "fork+execlp", "fork+execle" };
    for (int i = 0; i < 7; i++) { int r = forked(i); CHECK(r == 42, "%s of arm64-only program (status %d)", names[i], r); }

    char out[8192];
    int r = spawn_capture(0, self, cargv, cenv, out, sizeof out);
    CHECK(r == 42, "posix_spawn of arm64-only program (status %d) %s", r, r == 42 ? "" : out);
    r = spawn_capture(1, selfbase, cargv, environ, out, sizeof out);
    CHECK(r == 42, "posix_spawnp of arm64-only program (status %d) %s", r, r == 42 ? "" : out);

    // native programs and scripts are left alone
    char *const echo[] = { "echo", "native", "echo", NULL };
    r = spawn_capture(0, "/bin/echo", echo, environ, out, sizeof out);
    CHECK(r == 0 && !strcmp(out, "native echo\n"), "posix_spawn /bin/echo (status %d, '%s')", r, out);
    r = spawn_capture(1, "echo", echo, environ, out, sizeof out);
    CHECK(r == 0 && !strcmp(out, "native echo\n"), "posix_spawnp echo (status %d, '%s')", r, out);
    char dir[] = "/tmp/a64run-exec-XXXXXX";
    if (!mkdtemp(dir)) { printf("FAIL: mkdtemp\n"); return 1; }
    char script[PATH_MAX]; snprintf(script, sizeof script, "%s/script.sh", dir);
    FILE *f = fopen(script, "w"); fprintf(f, "#!/bin/sh\necho \"script $0 $1\"\n"); fclose(f); chmod(script, 0755);
    char *const sargv[] = { script, "arg", NULL };
    r = spawn_capture(0, script, sargv, environ, out, sizeof out);
    char want[PATH_MAX + 32]; snprintf(want, sizeof want, "script %s arg\n", script);
    CHECK(r == 0 && !strcmp(out, want), "posix_spawn of #! script (status %d, '%s')", r, out);

    // errors are the native ones
    char *const nargv[] = { "nope", NULL };
    pid_t pid;
    r = posix_spawn(&pid, "/nonexistent/a64run-nope", NULL, NULL, nargv, environ);
    CHECK(r == ENOENT, "posix_spawn of missing file gives ENOENT (%d)", r);
    r = posix_spawnp(&pid, "a64run-nope-missing", NULL, NULL, nargv, environ);
    CHECK(r == ENOENT, "posix_spawnp of missing name gives ENOENT (%d)", r);
    errno = 0; r = execve("/nonexistent/a64run-nope", nargv, environ);
    CHECK(r == -1 && errno == ENOENT, "execve of missing file gives -1/ENOENT (%d/%d)", r, errno);
    errno = 0; r = execvp("a64run-nope-missing", nargv);
    CHECK(r == -1 && errno == ENOENT, "execvp of missing name gives -1/ENOENT (%d/%d)", r, errno);
    char noexec[PATH_MAX]; snprintf(noexec, sizeof noexec, "%s/noexec", dir); copy_file(self, noexec); chmod(noexec, 0644);
    errno = 0; r = execve(noexec, nargv, environ);
    CHECK(r == -1 && errno == EACCES, "execve of non-executable arm64 file gives -1/EACCES (%d/%d)", r, errno);

    // JDK substitution
    const char *home = getenv("HOME");
    char real[PATH_MAX], ver[256], impl[256] = "";
    snprintf(real, sizeof real, "%s/Library/Java/JavaVirtualMachines/ms-11.0.33.1/Contents/Home", home ? home : "");
    char fake[PATH_MAX], fakejava[PATH_MAX];
    char *const jargv[] = { "java", "-version", NULL };
    if (read_release(real, "JAVA_VERSION", ver, sizeof ver)) {
        read_release(real, "IMPLEMENTOR", impl, sizeof impl);
        snprintf(fake, sizeof fake, "%s/fakejdk", dir); make_fake_jdk(fake, ver, impl);
        snprintf(fakejava, sizeof fakejava, "%s/bin/java", fake);
        char empty[PATH_MAX]; snprintf(empty, sizeof empty, "%s/emptyjdkdir", dir); mkdir(empty, 0755);
        setenv("A64RUN_JDK_DIR", empty, 1);
        r = spawn_capture(0, fakejava, jargv, environ, out, sizeof out);
        CHECK(r == 0 && strstr(out, ver) && !strstr(out, "fake-arm64-java"),
              "arm64 java %s replaced by native %s (status %d)\n%s", ver, real, r, out);
        pid = fork();
        if (pid == 0) { int fd = open("/dev/null", O_WRONLY); dup2(fd, 1); dup2(fd, 2); execv(fakejava, jargv); _exit(99); }
        r = wait_status(pid);
        CHECK(r == 0, "fork+execv of arm64 java replaced by native (status %d)", r);
        unsetenv("A64RUN_JDK_DIR");
    } else printf("skip: no native JDK at %s\n", real);

    // a JDK of another version is not substituted: the arm64 tool runs under a64run
    snprintf(fake, sizeof fake, "%s/fakejdk99", dir); make_fake_jdk(fake, "99.0.0.0", "Nobody");
    snprintf(fakejava, sizeof fakejava, "%s/bin/java", fake);
    r = spawn_capture(0, fakejava, jargv, environ, out, sizeof out);
    CHECK(r == 7 && !strcmp(out, "fake-arm64-java\n"), "arm64 java of unknown version runs under a64run (status %d, '%s')", r, out);

    char cmd[PATH_MAX + 16]; snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir); system(cmd);
    printf("%s\n", fails ? "exec_redirect: FAILED" : "exec_redirect: all passed");
    return fails ? 1 : 0;
}
