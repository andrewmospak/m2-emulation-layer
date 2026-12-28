// Threads that run guest code and exit must leave nothing behind: a64run gives each such thread a
// CPU struct and an 8 MB guest stack, which are freed when the thread ends. Also checks that each
// new thread starts with fresh thread-local values. (Passes natively too.)
#include <mach/mach.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
static _Thread_local int tl = 5;
static void *fn(void *a) { tl += (int)(long)a; return (void *)(long)(tl - (int)(long)a); }
static uint64_t vsize(void) {
    task_vm_info_data_t vi; mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &n) != KERN_SUCCESS) return 0;
    return vi.virtual_size;
}
static int spawn(int n) {
    int bad = 0;
    for (int i = 0; i < n; i++) {
        pthread_t t; void *v;
        if (pthread_create(&t, NULL, fn, (void *)(long)i)) return -1;
        pthread_join(t, &v);
        if ((long)v != 5) bad++;
    }
    return bad;
}
int main(void) {
    if (spawn(50)) { printf("thread-local value not fresh\n"); return 1; }   // warm up
    uint64_t v0 = vsize();
    int bad = spawn(400);
    uint64_t v1 = vsize();
    long long grow = (long long)(v1 - v0) / (1 << 20);
    printf("400 threads: %d bad, virtual size grew %lld MB\n", bad, grow);
    if (bad || grow > 400) { printf("FAIL\n"); return 1; }   // a leaked guest stack is 8 MB each
    return 0;
}
