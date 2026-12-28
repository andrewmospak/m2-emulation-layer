// Opus through dlopen: encoder/decoder round trip of an integer-generated signal, the variadic
// ctl calls (integer and pointer arguments), packet inspection, the non-variadic ctl wrappers some
// apps' builds export (opus_encoder_ctl_nv: a64run provides them for the native library), and
// the float API.
#include <opus/opus.h>
#include "hl.h"

DECL(opus_get_version_string); DECL(opus_encoder_create); DECL(opus_encoder_ctl); DECL(opus_encode); DECL(opus_encode_float);
DECL(opus_encoder_destroy); DECL(opus_decoder_create); DECL(opus_decoder_ctl); DECL(opus_decode); DECL(opus_decode_float);
DECL(opus_decoder_destroy); DECL(opus_packet_get_nb_samples); DECL(opus_packet_get_bandwidth); DECL(opus_packet_get_nb_channels);
DECL(opus_strerror); DECL(opus_encoder_get_size); DECL(opus_packet_get_nb_frames);
typedef int (*ctl_nv_fn)(void *, int, intptr_t);

static int16_t pcm[960 * 2], out[960 * 2];
static float fpcm[960 * 2], fout[960 * 2];

int main(void) {
    void *h = hl_open("libopus.dylib");
    FN(h, opus_get_version_string); FN(h, opus_encoder_create); FN(h, opus_encoder_ctl); FN(h, opus_encode); FN(h, opus_encode_float);
    FN(h, opus_encoder_destroy); FN(h, opus_decoder_create); FN(h, opus_decoder_ctl); FN(h, opus_decode); FN(h, opus_decode_float);
    FN(h, opus_decoder_destroy); FN(h, opus_packet_get_nb_samples); FN(h, opus_packet_get_bandwidth); FN(h, opus_packet_get_nb_channels);
    FN(h, opus_strerror); FN(h, opus_encoder_get_size); FN(h, opus_packet_get_nb_frames);
    ctl_nv_fn enc_nv = (ctl_nv_fn)dlsym(h, "opus_encoder_ctl_nv"), enc_get_nv = (ctl_nv_fn)dlsym(h, "opus_encoder_ctl_get_nv");
    ctl_nv_fn dec_get_nv = (ctl_nv_fn)dlsym(h, "opus_decoder_ctl_get_nv");

    printf("# %s\n", p_opus_get_version_string());
    printf("strerror %s | %s\n", p_opus_strerror(OPUS_BAD_ARG), p_opus_strerror(OPUS_OK));
    printf("encoder size>0 %d\n", p_opus_encoder_get_size(2) > 0);
    int err = 0;
    OpusEncoder *enc = p_opus_encoder_create(48000, 2, OPUS_APPLICATION_AUDIO, &err);
    printf("encoder %d\n", err);
    printf("set bitrate %d\n", p_opus_encoder_ctl(enc, OPUS_SET_BITRATE(64000)));
    printf("set complexity %d\n", p_opus_encoder_ctl(enc, OPUS_SET_COMPLEXITY(5)));
    printf("set vbr %d\n", p_opus_encoder_ctl(enc, OPUS_SET_VBR(0)));
    opus_int32 br = 0, cx = 0, la = 0, vbr = -1;
    p_opus_encoder_ctl(enc, OPUS_GET_BITRATE(&br)); p_opus_encoder_ctl(enc, OPUS_GET_COMPLEXITY(&cx));
    p_opus_encoder_ctl(enc, OPUS_GET_LOOKAHEAD(&la)); p_opus_encoder_ctl(enc, OPUS_GET_VBR(&vbr));
    printf("get bitrate %d complexity %d lookahead %d vbr %d\n", br, cx, la, vbr);
    // the wrappers (or their plain ctl equivalent), for an app that uses them
    opus_int32 sig = 0;
    int r1 = enc_nv ? enc_nv(enc, OPUS_SET_SIGNAL_REQUEST, OPUS_SIGNAL_MUSIC) : p_opus_encoder_ctl(enc, OPUS_SET_SIGNAL(OPUS_SIGNAL_MUSIC));
    int r2 = enc_get_nv ? enc_get_nv(enc, OPUS_GET_SIGNAL_REQUEST, (intptr_t)&sig) : p_opus_encoder_ctl(enc, OPUS_GET_SIGNAL(&sig));
    printf("signal %d %d %d\n", r1, r2, sig);

    OpusDecoder *dec = p_opus_decoder_create(48000, 2, &err);
    printf("decoder %d\n", err);
    uint32_t seed = 12345, hash_pkt = 2166136261u, hash_pcm = 2166136261u, total = 0;
    int sizes = 0, frames_ok = 1;
    for (int f = 0; f < 25; f++) {
        for (int i = 0; i < 960; i++) {
            int saw = ((f * 960 + i) * 37) % 2000 - 1000;    // a sawtooth and some noise
            seed = seed * 1103515245u + 12345u;
            pcm[2 * i] = (int16_t)(saw * 8 + (int)((seed >> 16) & 255) - 128);
            pcm[2 * i + 1] = (int16_t)(-saw * 6);
        }
        unsigned char pkt[1500];
        int n = p_opus_encode(enc, pcm, 960, pkt, sizeof pkt);
        if (n <= 0) { printf("encode failed %d\n", n); return 1; }
        sizes += n;
        hash_pkt = (hash_pkt ^ hl_fnv(pkt, n)) * 16777619u;
        if (p_opus_packet_get_nb_samples(pkt, n, 48000) != 960 || p_opus_packet_get_nb_channels(pkt) != 2 || p_opus_packet_get_nb_frames(pkt, n) < 1) frames_ok = 0;
        if (f == 0) printf("bandwidth %d\n", p_opus_packet_get_bandwidth(pkt));
        int d = p_opus_decode(dec, pkt, n, out, 960, 0);
        if (d != 960) { printf("decode %d\n", d); return 1; }
        total += d;
        hash_pcm = (hash_pcm ^ hl_fnv(out, sizeof out)) * 16777619u;
    }
    printf("frames %u packets ok %d cbr bytes %d\n", total, frames_ok, sizes);
    printf("# packets %08x pcm %08x\n", hash_pkt, hash_pcm);
    // packet loss concealment
    int plc = p_opus_decode(dec, NULL, 0, out, 960, 0);
    printf("plc %d\n", plc);
    opus_int32 lastdur = 0;
    if (dec_get_nv) dec_get_nv(dec, OPUS_GET_LAST_PACKET_DURATION_REQUEST, (intptr_t)&lastdur);
    else p_opus_decoder_ctl(dec, OPUS_GET_LAST_PACKET_DURATION(&lastdur));
    printf("last duration %d\n", lastdur);
    // float API
    for (int i = 0; i < 960 * 2; i++) fpcm[i] = (float)((i % 97) - 48) / 64.0f;
    unsigned char pkt[1500];
    int n = p_opus_encode_float(enc, fpcm, 960, pkt, sizeof pkt);
    int d = p_opus_decode_float(dec, pkt, n, fout, 960, 0);
    printf("float encode %d decode %d\n", n > 0, d);
    printf("# float pcm %08x\n", hl_fnv(fout, sizeof fout));
    printf("bad ctl %d\n", p_opus_encoder_ctl(enc, 99999));
    p_opus_encoder_destroy(enc); p_opus_decoder_destroy(dec);
    return 0;
}
