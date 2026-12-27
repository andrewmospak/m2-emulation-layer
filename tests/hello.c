#include <stdio.h>
int main(int argc, char **argv) {
    printf("Hello from arm64! argc=%d argv[0]=%s pi=%.5f %s\n", argc, argv[0], 3.14159265, "ok");
    puts("puts works");
    return 0;
}
