// libsodium through dlopen: fixed keys and nonces, so every result is reproducible.
#include <sodium.h>
#include "hl.h"

DECL(sodium_init); DECL(sodium_version_string); DECL(sodium_library_version_major);
DECL(crypto_box_seed_keypair); DECL(crypto_box_easy); DECL(crypto_box_open_easy);
DECL(crypto_secretbox_easy); DECL(crypto_secretbox_open_easy);
DECL(crypto_generichash); DECL(crypto_hash_sha256); DECL(crypto_hash_sha512); DECL(crypto_auth_hmacsha256);
DECL(crypto_sign_seed_keypair); DECL(crypto_sign_detached); DECL(crypto_sign_verify_detached);
DECL(crypto_aead_xchacha20poly1305_ietf_encrypt); DECL(crypto_aead_xchacha20poly1305_ietf_decrypt);
DECL(crypto_scalarmult_base); DECL(crypto_kdf_derive_from_key); DECL(crypto_shorthash);
DECL(sodium_bin2hex); DECL(sodium_memcmp); DECL(sodium_increment); DECL(crypto_stream_chacha20_xor_ic);
DECL(crypto_pwhash); DECL(crypto_generichash_init); DECL(crypto_generichash_update); DECL(crypto_generichash_final);
DECL(sodium_base642bin); DECL(sodium_bin2base64); DECL(randombytes_buf_deterministic); DECL(crypto_core_ed25519_is_valid_point);

int main(void) {
    void *h = hl_open("libsodium.dylib");
    FN(h, sodium_init); FN(h, sodium_version_string); FN(h, sodium_library_version_major);
    FN(h, crypto_box_seed_keypair); FN(h, crypto_box_easy); FN(h, crypto_box_open_easy);
    FN(h, crypto_secretbox_easy); FN(h, crypto_secretbox_open_easy);
    FN(h, crypto_generichash); FN(h, crypto_hash_sha256); FN(h, crypto_hash_sha512); FN(h, crypto_auth_hmacsha256);
    FN(h, crypto_sign_seed_keypair); FN(h, crypto_sign_detached); FN(h, crypto_sign_verify_detached);
    FN(h, crypto_aead_xchacha20poly1305_ietf_encrypt); FN(h, crypto_aead_xchacha20poly1305_ietf_decrypt);
    FN(h, crypto_scalarmult_base); FN(h, crypto_kdf_derive_from_key); FN(h, crypto_shorthash);
    FN(h, sodium_bin2hex); FN(h, sodium_memcmp); FN(h, sodium_increment); FN(h, crypto_stream_chacha20_xor_ic);
    FN(h, crypto_pwhash); FN(h, crypto_generichash_init); FN(h, crypto_generichash_update); FN(h, crypto_generichash_final);
    FN(h, sodium_base642bin); FN(h, sodium_bin2base64); FN(h, randombytes_buf_deterministic); FN(h, crypto_core_ed25519_is_valid_point);

    printf("init %d\n", p_sodium_init() >= 0);
    printf("# version %s\n", p_sodium_version_string());
    printf("major %d\n", p_sodium_library_version_major() >= 10);

    unsigned char seed_a[32], seed_b[32];
    for (int i = 0; i < 32; i++) { seed_a[i] = (unsigned char)i; seed_b[i] = (unsigned char)(200 - i); }
    unsigned char pka[32], ska[32], pkb[32], skb[32];
    p_crypto_box_seed_keypair(pka, ska, seed_a); p_crypto_box_seed_keypair(pkb, skb, seed_b);
    hl_hex("box pk a", pka, 32);
    const char *msg = "The quick brown fox jumps over the lazy dog";
    size_t mlen = strlen(msg);
    unsigned char nonce[24]; for (int i = 0; i < 24; i++) nonce[i] = (unsigned char)(i * 7);
    unsigned char c[256], m[256];
    p_crypto_box_easy(c, (const unsigned char *)msg, mlen, nonce, pkb, ska);
    hl_hex("box", c, mlen + 16);
    int r = p_crypto_box_open_easy(m, c, mlen + 16, nonce, pka, skb);
    printf("box open %d %.*s\n", r, (int)mlen, m);
    c[3] ^= 1;
    printf("box tampered %d\n", p_crypto_box_open_easy(m, c, mlen + 16, nonce, pka, skb));

    unsigned char key[32]; for (int i = 0; i < 32; i++) key[i] = (unsigned char)(0x40 + i);
    p_crypto_secretbox_easy(c, (const unsigned char *)msg, mlen, nonce, key);
    hl_hex("secretbox", c, mlen + 16);
    r = p_crypto_secretbox_open_easy(m, c, mlen + 16, nonce, key);
    printf("secretbox open %d %.*s\n", r, (int)mlen, m);

    unsigned char hsh[64];
    p_crypto_generichash(hsh, 32, (const unsigned char *)msg, mlen, NULL, 0); hl_hex("blake2b", hsh, 32);
    p_crypto_generichash(hsh, 64, (const unsigned char *)msg, mlen, key, 32); hl_hex("blake2b keyed", hsh, 64);
    crypto_generichash_state st;
    p_crypto_generichash_init(&st, NULL, 0, 32);
    for (size_t i = 0; i < mlen; i += 5) p_crypto_generichash_update(&st, (const unsigned char *)msg + i, mlen - i < 5 ? mlen - i : 5);
    p_crypto_generichash_final(&st, hsh, 32); hl_hex("blake2b stream", hsh, 32);
    p_crypto_hash_sha256(hsh, (const unsigned char *)msg, mlen); hl_hex("sha256", hsh, 32);
    p_crypto_hash_sha512(hsh, (const unsigned char *)msg, mlen); hl_hex("sha512", hsh, 64);
    p_crypto_auth_hmacsha256(hsh, (const unsigned char *)msg, mlen, key); hl_hex("hmac", hsh, 32);

    unsigned char spk[32], ssk[64], sig[64];
    p_crypto_sign_seed_keypair(spk, ssk, seed_a);
    unsigned long long siglen = 0;
    p_crypto_sign_detached(sig, &siglen, (const unsigned char *)msg, mlen, ssk);
    hl_hex("ed25519 sig", sig, (size_t)siglen);
    printf("verify %d\n", p_crypto_sign_verify_detached(sig, (const unsigned char *)msg, mlen, spk));
    printf("valid point %d\n", p_crypto_core_ed25519_is_valid_point(spk));

    unsigned long long clen = 0, dlen = 0;
    const unsigned char ad[] = "header";
    p_crypto_aead_xchacha20poly1305_ietf_encrypt(c, &clen, (const unsigned char *)msg, mlen, ad, 6, NULL, nonce, key);
    hl_hex("xchacha", c, (size_t)clen);
    r = p_crypto_aead_xchacha20poly1305_ietf_decrypt(m, &dlen, NULL, c, clen, ad, 6, nonce, key);
    printf("xchacha open %d %llu\n", r, dlen);

    unsigned char q[32]; p_crypto_scalarmult_base(q, ska); hl_hex("x25519", q, 32);
    unsigned char sub[40]; p_crypto_kdf_derive_from_key(sub, 40, 12345678901234ull, "context!", key); hl_hex("kdf", sub, 40);
    unsigned char sh[8], shk[16]; memcpy(shk, key, 16); p_crypto_shorthash(sh, (const unsigned char *)msg, mlen, shk); hl_hex("siphash", sh, 8);
    p_crypto_stream_chacha20_xor_ic(c, (const unsigned char *)msg, mlen, nonce, 7, key); hl_hex("chacha20 ic", c, mlen);
    char hex[129]; p_sodium_bin2hex(hex, sizeof hex, key, 16); printf("bin2hex %s\n", hex);
    char b64[128]; p_sodium_bin2base64(b64, sizeof b64, (const unsigned char *)msg, mlen, sodium_base64_VARIANT_URLSAFE_NO_PADDING);
    printf("base64 %s\n", b64);
    size_t binlen = 0; unsigned char bin[128];
    r = p_sodium_base642bin(bin, sizeof bin, b64, strlen(b64), NULL, &binlen, NULL, sodium_base64_VARIANT_URLSAFE_NO_PADDING);
    printf("base64 back %d %.*s\n", r, (int)binlen, bin);
    unsigned char ctr[8] = {0xff, 0xff, 0, 0, 0, 0, 0, 0}; p_sodium_increment(ctr, 8); hl_hex("increment", ctr, 8);
    printf("memcmp %d %d\n", p_sodium_memcmp(pka, pka, 32), p_sodium_memcmp(pka, pkb, 32));
    unsigned char det[48]; p_randombytes_buf_deterministic(det, sizeof det, key); hl_hex("deterministic", det, 48);
    unsigned char pw[32]; unsigned char salt[crypto_pwhash_SALTBYTES]; memset(salt, 0x5a, sizeof salt);
    r = p_crypto_pwhash(pw, 32, "password", 8, salt, crypto_pwhash_OPSLIMIT_MIN, crypto_pwhash_MEMLIMIT_MIN, crypto_pwhash_ALG_ARGON2ID13);
    printf("pwhash %d\n", r); hl_hex("argon2id", pw, 32);
    return 0;
}
