// Ogg Vorbis through dlopen. With libvorbisenc: encode a generated tone into an Ogg file
// (argv[1]) with comments, through libogg's stream API. Then decode that file from memory with
// vorbisfile's ov_open_callbacks (a struct of callbacks passed by value), seek, read PCM, and walk
// its pages with libogg's sync API.
#include <ogg/ogg.h>
#include <vorbis/codec.h>
#include <vorbis/vorbisenc.h>
#include <vorbis/vorbisfile.h>
#include "hl.h"

DECL(ogg_stream_init); DECL(ogg_stream_packetin); DECL(ogg_stream_pageout); DECL(ogg_stream_flush); DECL(ogg_stream_clear);
DECL(ogg_page_eos); DECL(ogg_sync_init); DECL(ogg_sync_buffer); DECL(ogg_sync_wrote); DECL(ogg_sync_pageout); DECL(ogg_sync_clear);
DECL(ogg_page_granulepos); DECL(ogg_page_serialno); DECL(ogg_page_bos);
DECL(vorbis_info_init); DECL(vorbis_info_clear); DECL(vorbis_comment_init); DECL(vorbis_comment_add_tag); DECL(vorbis_comment_clear);
DECL(vorbis_analysis_init); DECL(vorbis_block_init); DECL(vorbis_analysis_headerout); DECL(vorbis_analysis_buffer);
DECL(vorbis_analysis_wrote); DECL(vorbis_analysis_blockout); DECL(vorbis_analysis); DECL(vorbis_bitrate_addblock);
DECL(vorbis_bitrate_flushpacket); DECL(vorbis_block_clear); DECL(vorbis_dsp_clear); DECL(vorbis_version_string);
DECL(vorbis_encode_init_vbr);
DECL(ov_open_callbacks); DECL(ov_info); DECL(ov_comment); DECL(ov_pcm_total); DECL(ov_time_total); DECL(ov_read); DECL(ov_clear);
DECL(ov_pcm_seek); DECL(ov_pcm_tell); DECL(ov_seekable); DECL(ov_streams); DECL(ov_raw_total); DECL(ov_bitrate); DECL(ov_time_tell);

static int encode(const char *path) {
    vorbis_info vi; vorbis_comment vc; vorbis_dsp_state vd; vorbis_block vb;
    ogg_stream_state os; ogg_page og; ogg_packet op, hdr, hdr_comm, hdr_code;
    p_vorbis_info_init(&vi);
    int r = p_vorbis_encode_init_vbr(&vi, 2, 44100, 0.3f);
    printf("# encode init %d\n", r);
    p_vorbis_comment_init(&vc);
    p_vorbis_comment_add_tag(&vc, "TITLE", "a64run tone");
    p_vorbis_comment_add_tag(&vc, "ARTIST", "tests/hostlibs");
    p_vorbis_analysis_init(&vd, &vi); p_vorbis_block_init(&vd, &vb);
    p_ogg_stream_init(&os, 4242);
    p_vorbis_analysis_headerout(&vd, &vc, &hdr, &hdr_comm, &hdr_code);
    p_ogg_stream_packetin(&os, &hdr); p_ogg_stream_packetin(&os, &hdr_comm); p_ogg_stream_packetin(&os, &hdr_code);
    FILE *f = fopen(path, "wb");
    if (!f) { printf("cannot write %s\n", path); return 1; }
    while (p_ogg_stream_flush(&os, &og)) { fwrite(og.header, 1, og.header_len, f); fwrite(og.body, 1, og.body_len, f); }
    const int total = 44100, chunk = 1024;
    uint32_t seed = 99;
    for (int done = 0, eos = 0; !eos; ) {
        int n = total - done < chunk ? total - done : chunk;
        if (n > 0) {
            float **buf = p_vorbis_analysis_buffer(&vd, n);
            for (int i = 0; i < n; i++) {
                int t = done + i;
                int tri = (t * 2 * 441 / 100) % 400; tri = tri < 200 ? tri - 100 : 300 - tri;   // ~441 Hz triangle
                seed = seed * 1664525u + 1013904223u;
                buf[0][i] = tri / 200.0f;
                buf[1][i] = ((int)(seed >> 20) - 2048) / 8192.0f;
            }
            p_vorbis_analysis_wrote(&vd, n);
            done += n;
        } else p_vorbis_analysis_wrote(&vd, 0);
        while (p_vorbis_analysis_blockout(&vd, &vb) == 1) {
            p_vorbis_analysis(&vb, NULL); p_vorbis_bitrate_addblock(&vb);
            while (p_vorbis_bitrate_flushpacket(&vd, &op)) {
                p_ogg_stream_packetin(&os, &op);
                while (p_ogg_stream_pageout(&os, &og)) {
                    fwrite(og.header, 1, og.header_len, f); fwrite(og.body, 1, og.body_len, f);
                    if (p_ogg_page_eos(&og)) eos = 1;
                }
            }
        }
    }
    long size = ftell(f); fclose(f);
    printf("# encoded %ld bytes\n", size);
    p_ogg_stream_clear(&os); p_vorbis_block_clear(&vb); p_vorbis_dsp_clear(&vd); p_vorbis_comment_clear(&vc); p_vorbis_info_clear(&vi);
    return 0;
}

typedef struct { const unsigned char *p; size_t n, pos; int reads; } Mem;
static size_t m_read(void *ptr, size_t sz, size_t nm, void *ds) {
    Mem *m = ds; size_t want = sz * nm, left = m->n - m->pos; if (want > left) want = left;
    memcpy(ptr, m->p + m->pos, want); m->pos += want; m->reads++; return sz ? want / sz : 0;
}
static int m_seek(void *ds, ogg_int64_t off, int whence) {
    Mem *m = ds; ogg_int64_t p = whence == SEEK_SET ? off : whence == SEEK_CUR ? (ogg_int64_t)m->pos + off : (ogg_int64_t)m->n + off;
    if (p < 0 || p > (ogg_int64_t)m->n) return -1;
    m->pos = (size_t)p; return 0;
}
static int m_close(void *ds) { (void)ds; printf("close callback\n"); return 0; }
static long m_tell(void *ds) { return (long)((Mem *)ds)->pos; }

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "tone.ogg";
    void *ho = hl_open("libogg.dylib"), *hv = hl_open("libvorbis.dylib"), *hf = hl_open("libvorbisfile.dylib");
    char ep[2048]; const char *dir = getenv("HL_DIR");
    void *he = NULL;
    if (dir) { snprintf(ep, sizeof ep, "%s/libvorbisenc.dylib", dir); he = dlopen(ep, RTLD_NOW); }
    if (!he) he = dlopen("libvorbisenc.dylib", RTLD_NOW);
    FN(ho, ogg_stream_init); FN(ho, ogg_stream_packetin); FN(ho, ogg_stream_pageout); FN(ho, ogg_stream_flush); FN(ho, ogg_stream_clear);
    FN(ho, ogg_page_eos); FN(ho, ogg_sync_init); FN(ho, ogg_sync_buffer); FN(ho, ogg_sync_wrote); FN(ho, ogg_sync_pageout); FN(ho, ogg_sync_clear);
    FN(ho, ogg_page_granulepos); FN(ho, ogg_page_serialno); FN(ho, ogg_page_bos);
    FN(hv, vorbis_info_init); FN(hv, vorbis_info_clear); FN(hv, vorbis_comment_init); FN(hv, vorbis_comment_add_tag); FN(hv, vorbis_comment_clear);
    FN(hv, vorbis_analysis_init); FN(hv, vorbis_block_init); FN(hv, vorbis_analysis_headerout); FN(hv, vorbis_analysis_buffer);
    FN(hv, vorbis_analysis_wrote); FN(hv, vorbis_analysis_blockout); FN(hv, vorbis_analysis); FN(hv, vorbis_bitrate_addblock);
    FN(hv, vorbis_bitrate_flushpacket); FN(hv, vorbis_block_clear); FN(hv, vorbis_dsp_clear); FN(hv, vorbis_version_string);
    FN(hf, ov_open_callbacks); FN(hf, ov_info); FN(hf, ov_comment); FN(hf, ov_pcm_total); FN(hf, ov_time_total); FN(hf, ov_read); FN(hf, ov_clear);
    FN(hf, ov_pcm_seek); FN(hf, ov_pcm_tell); FN(hf, ov_seekable); FN(hf, ov_streams); FN(hf, ov_raw_total); FN(hf, ov_bitrate); FN(hf, ov_time_tell);
    printf("# %s\n", p_vorbis_version_string());
    if (he) { FN(he, vorbis_encode_init_vbr); if (encode(path)) return 1; }

    FILE *f = fopen(path, "rb");
    if (!f) { printf("SKIP: no %s\n", path); return 0; }
    static unsigned char file[1 << 20]; size_t n = fread(file, 1, sizeof file, f); fclose(f);

    // pages, with the sync API
    ogg_sync_state oy; ogg_page og; p_ogg_sync_init(&oy);
    int pages = 0, bos = 0; long serial = 0; ogg_int64_t lastgp = 0;
    for (size_t off = 0; off < n; ) {
        size_t k = n - off < 4096 ? n - off : 4096;
        char *b = p_ogg_sync_buffer(&oy, (long)k); memcpy(b, file + off, k); p_ogg_sync_wrote(&oy, (long)k); off += k;
        while (p_ogg_sync_pageout(&oy, &og) == 1) { pages++; bos += p_ogg_page_bos(&og); serial = p_ogg_page_serialno(&og); if (p_ogg_page_granulepos(&og) > 0) lastgp = p_ogg_page_granulepos(&og); }
    }
    p_ogg_sync_clear(&oy);
    printf("# pages %d\n", pages);
    printf("bos %d serial %ld last granule %lld\n", bos, serial, (long long)lastgp);

    Mem m = { file, n, 0, 0 };
    ov_callbacks cb = { m_read, m_seek, m_close, m_tell };
    OggVorbis_File vf;
    int r = p_ov_open_callbacks(&m, &vf, NULL, 0, cb);
    printf("open %d seekable %ld streams %ld\n", r, p_ov_seekable(&vf), p_ov_streams(&vf));
    if (r) return 1;
    vorbis_info *vi = p_ov_info(&vf, -1);
    printf("channels %d rate %ld\n", vi->channels, vi->rate);
    vorbis_comment *vc = p_ov_comment(&vf, -1);
    for (int i = 0; i < vc->comments; i++) printf("comment %.*s\n", vc->comment_lengths[i], vc->user_comments[i]);
    printf("# vendor %s\n", vc->vendor);
    printf("pcm total %lld time %.6f raw total ok %d\n", (long long)p_ov_pcm_total(&vf, -1), p_ov_time_total(&vf, -1), p_ov_raw_total(&vf, -1) == (ogg_int64_t)n);
    printf("# bitrate %ld\n", p_ov_bitrate(&vf, -1));
    static char pcm[4096]; int bs = 0; long total = 0; uint32_t hpcm = 2166136261u; int peak = 0;
    for (;;) {
        long got = p_ov_read(&vf, pcm, sizeof pcm, 0, 2, 1, &bs);
        if (got <= 0) { if (got < 0) printf("read error %ld\n", got); break; }
        total += got; hpcm = (hpcm ^ hl_fnv(pcm, got)) * 16777619u;
        for (long i = 0; i < got / 2; i += 2) { int v = ((int16_t *)pcm)[i]; if (v < 0) v = -v; if (v > peak) peak = v; }
    }
    printf("decoded %ld bytes left peak>20000 %d\n", total, peak > 20000);
    printf("# pcm %08x peak %d\n", hpcm, peak);
    r = p_ov_pcm_seek(&vf, 22050);
    printf("seek %d tell %lld time %.4f\n", r, (long long)p_ov_pcm_tell(&vf), p_ov_time_tell(&vf));
    long got = p_ov_read(&vf, pcm, 400, 0, 2, 1, &bs);
    printf("read after seek %d\n", got > 0);
    printf("reads>0 %d\n", m.reads > 0);
    p_ov_clear(&vf);
    return 0;
}
