// libsodium data symbols and a struct of guest function pointers handed to the native library:
// randombytes_set_implementation with a deterministic guest implementation (native libsodium
// calls guest code through the struct, not through a typed callback parameter), and the
// library's own implementation structs (data symbols) read and called from the guest.
#include <sodium.h>
#include "hl.h"

DECL(sodium_init); DECL(randombytes_set_implementation); DECL(randombytes_buf); DECL(randombytes_random); DECL(randombytes_uniform);
DECL(randombytes_implementation_name); DECL(crypto_box_keypair); DECL(randombytes_close); DECL(randombytes_stir); DECL(crypto_generichash);
DECL(sodium_bin2hex); DECL(randombytes_buf_deterministic);

static uint32_t state = 12345;
static int calls_name, calls_random, calls_stir, calls_uniform, calls_buf, calls_close;
static const char *my_name(void) { calls_name++; return "guest-det"; }
static uint32_t my_random(void) { calls_random++; state = state * 1664525u + 1013904223u; return state; }
static void my_stir(void) { calls_stir++; }
static uint32_t my_uniform(const uint32_t ub) { calls_uniform++; return ub ? my_random() % ub : 0; }
static void my_buf(void *const b, const size_t n) { calls_buf++; for (size_t i = 0; i < n; i++) ((unsigned char *)b)[i] = (unsigned char)(my_random() >> 24); }
static int my_close(void) { calls_close++; return 0; }
static randombytes_implementation impl = { my_name, my_random, my_stir, my_uniform, my_buf, my_close };

int main(void) {
    void *h = hl_open("libsodium.dylib");
    FN(h, sodium_init); FN(h, randombytes_set_implementation); FN(h, randombytes_buf); FN(h, randombytes_random); FN(h, randombytes_uniform);
    FN(h, randombytes_implementation_name); FN(h, crypto_box_keypair); FN(h, randombytes_close); FN(h, randombytes_stir); FN(h, crypto_generichash);
    FN(h, sodium_bin2hex); FN(h, randombytes_buf_deterministic);
    // data symbols: the library's own implementations
    randombytes_implementation *sys = dlsym(h, "randombytes_sysrandom_implementation");
    randombytes_implementation *in = dlsym(h, "randombytes_internal_implementation");
    printf("data symbols %d %d\n", sys != NULL, in != NULL);
    if (sys && sys->implementation_name) printf("sysrandom name %s\n", sys->implementation_name());
    if (in && in->implementation_name) printf("internal name %s\n", in->implementation_name());
    if (sys && sys->random) { uint32_t a = sys->random(), b = sys->random(); printf("sysrandom random differs %d\n", a != b); }
    if (sys && sys->uniform) { int ok = 1; for (int i = 0; i < 100; i++) if (sys->uniform(10) >= 10) ok = 0; printf("sysrandom uniform ok %d\n", ok); }
    // a guest implementation, before sodium_init
    printf("set %d\n", p_randombytes_set_implementation(&impl));
    printf("init %d\n", p_sodium_init());
    printf("name %s\n", p_randombytes_implementation_name());
    unsigned char b[32]; p_randombytes_buf(b, sizeof b); hl_hex("buf", b, sizeof b);
    printf("random %u uniform %u\n", p_randombytes_random(), p_randombytes_uniform(1000));
    unsigned char pk[32], sk[32]; p_crypto_box_keypair(pk, sk); hl_hex("pk", pk, 32);
    p_randombytes_stir();
    printf("calls name>0 %d random>0 %d stir>0 %d uniform>0 %d buf>0 %d\n", calls_name > 0, calls_random > 0, calls_stir > 0, calls_uniform > 0, calls_buf > 0);
    printf("close %d calls %d\n", p_randombytes_close(), calls_close);
    unsigned char seed[32] = {1, 2, 3}; unsigned char det[16]; p_randombytes_buf_deterministic(det, 16, seed); hl_hex("det", det, 16);
    return 0;
}
