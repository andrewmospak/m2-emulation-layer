// Launcher for the a64run scan LaunchAgent.
//
// macOS doesn't let a plain /bin/bash started by launchd read ~/Desktop or
// ~/Downloads, and it has nobody to ask for consent. Started from inside an
// app bundle ("a64run Scanner.app"), this program becomes the process that
// macOS asks about, once, and the script it spawns inherits the answer.
//
// usage: a64run-scanner /bin/bash /path/to/a64run-scan.sh [args...]
#include <errno.h>
#include <spawn.h>
#include <stdio.h>
#include <sys/wait.h>

extern char **environ;

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s program [args...]\n", argv[0]); return 2; }
    pid_t pid;
    int err = posix_spawn(&pid, argv[1], NULL, NULL, argv + 1, environ);
    if (err) { errno = err; perror(argv[1]); return 1; }
    int st;
    while (waitpid(pid, &st, 0) < 0)
        if (errno != EINTR) { perror("waitpid"); return 1; }
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}
