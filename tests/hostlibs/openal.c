// OpenAL Soft through dlopen, without audio hardware: a loopback device (ALC_SOFT_loopback,
// entry points from alcGetProcAddress) renders a static buffer and a callback buffer
// (alBufferCallbackSOFT, from alGetProcAddress, whose guest callback the mixer calls) into
// memory. Also float/vector source properties, errors, strings and extension queries.
#define AL_ALEXT_PROTOTYPES
#include <AL/al.h>
#include <AL/alc.h>
#include <AL/alext.h>
#include "hl.h"

DECL(alcGetProcAddress); DECL(alcIsExtensionPresent); DECL(alcCreateContext); DECL(alcMakeContextCurrent); DECL(alcDestroyContext);
DECL(alcCloseDevice); DECL(alcGetIntegerv); DECL(alcGetString); DECL(alcGetError);
DECL(alGetString); DECL(alGetError); DECL(alGenBuffers); DECL(alBufferData); DECL(alGenSources); DECL(alSourcei); DECL(alSourcef);
DECL(alSource3f); DECL(alGetSourcef); DECL(alGetSource3f); DECL(alGetSourcei); DECL(alSourcePlay); DECL(alSourceStop); DECL(alDeleteSources);
DECL(alDeleteBuffers); DECL(alListenerf); DECL(alListenerfv); DECL(alGetListenerfv); DECL(alIsExtensionPresent); DECL(alGetProcAddress);
DECL(alGetEnumValue); DECL(alIsBuffer); DECL(alGetBufferi); DECL(alDistanceModel); DECL(alGetFloat); DECL(alSpeedOfSound);
typedef ALCdevice *(*loop_open_t)(const ALCchar *);
typedef ALCboolean (*fmt_ok_t)(ALCdevice *, ALCsizei, ALCenum, ALCenum);
typedef void (*render_t)(ALCdevice *, ALCvoid *, ALCsizei);
typedef void (*bufcb_t)(ALuint, ALenum, ALsizei, ALBUFFERCALLBACKTYPESOFT, ALvoid *);

static int cb_calls; static long cb_samples;
static ALsizei buffer_cb(ALvoid *user, ALvoid *data, ALsizei bytes) {
    int16_t *s = data; int *phase = user;
    for (ALsizei i = 0; i < bytes / 2; i++) { s[i] = (int16_t)(((*phase)++ % 100) * 300 - 15000); }
    cb_calls++; cb_samples += bytes / 2;
    return bytes;
}

int main(void) {
    void *h = hl_open("libopenal.dylib");
    FN(h, alcGetProcAddress); FN(h, alcIsExtensionPresent); FN(h, alcCreateContext); FN(h, alcMakeContextCurrent); FN(h, alcDestroyContext);
    FN(h, alcCloseDevice); FN(h, alcGetIntegerv); FN(h, alcGetString); FN(h, alcGetError);
    FN(h, alGetString); FN(h, alGetError); FN(h, alGenBuffers); FN(h, alBufferData); FN(h, alGenSources); FN(h, alSourcei); FN(h, alSourcef);
    FN(h, alSource3f); FN(h, alGetSourcef); FN(h, alGetSource3f); FN(h, alGetSourcei); FN(h, alSourcePlay); FN(h, alSourceStop); FN(h, alDeleteSources);
    FN(h, alDeleteBuffers); FN(h, alListenerf); FN(h, alListenerfv); FN(h, alGetListenerfv); FN(h, alIsExtensionPresent); FN(h, alGetProcAddress);
    FN(h, alGetEnumValue); FN(h, alIsBuffer); FN(h, alGetBufferi); FN(h, alDistanceModel); FN(h, alGetFloat); FN(h, alSpeedOfSound);

    printf("loopback ext %d\n", p_alcIsExtensionPresent(NULL, "ALC_SOFT_loopback"));
    loop_open_t loop_open = (loop_open_t)p_alcGetProcAddress(NULL, "alcLoopbackOpenDeviceSOFT");
    fmt_ok_t fmt_ok = (fmt_ok_t)p_alcGetProcAddress(NULL, "alcIsRenderFormatSupportedSOFT");
    render_t render = (render_t)p_alcGetProcAddress(NULL, "alcRenderSamplesSOFT");
    if (!loop_open || !fmt_ok || !render) { printf("SKIP: no loopback functions\n"); return 0; }
    ALCdevice *dev = loop_open(NULL);
    printf("device %d\n", dev != NULL);
    if (!dev) return 1;
    printf("format ok %d\n", fmt_ok(dev, 44100, ALC_STEREO_SOFT, ALC_SHORT_SOFT));
    ALCint attrs[] = { ALC_FORMAT_CHANNELS_SOFT, ALC_STEREO_SOFT, ALC_FORMAT_TYPE_SOFT, ALC_SHORT_SOFT, ALC_FREQUENCY, 44100, ALC_HRTF_SOFT, ALC_FALSE, 0 };
    ALCcontext *ctx = p_alcCreateContext(dev, attrs);
    printf("context %d current %d\n", ctx != NULL, p_alcMakeContextCurrent(ctx));
    ALCint freq = 0; p_alcGetIntegerv(dev, ALC_FREQUENCY, 1, &freq);
    printf("frequency %d alc error %d\n", freq, p_alcGetError(dev));
    printf("# AL %s / %s / %s\n", p_alGetString(AL_VERSION), p_alGetString(AL_RENDERER), p_alGetString(AL_VENDOR));
    printf("ext float32 %d enum %d\n", p_alIsExtensionPresent("AL_EXT_FLOAT32"), p_alGetEnumValue("AL_FORMAT_MONO_FLOAT32") != 0);

    ALuint buf, src[2];
    p_alGenBuffers(1, &buf);
    static int16_t tone[22050];
    for (int i = 0; i < 22050; i++) tone[i] = (int16_t)((i % 50) < 25 ? 8000 : -8000);   // 882 Hz square
    p_alBufferData(buf, AL_FORMAT_MONO16, tone, sizeof tone, 44100);
    ALint bsize = 0, bfreq = 0; p_alGetBufferi(buf, AL_SIZE, &bsize); p_alGetBufferi(buf, AL_FREQUENCY, &bfreq);
    printf("buffer %d size %d freq %d\n", p_alIsBuffer(buf), bsize, bfreq);
    p_alGenSources(2, src);
    p_alSourcei(src[0], AL_BUFFER, (ALint)buf);
    p_alSourcef(src[0], AL_GAIN, 0.5f);
    p_alSourcef(src[0], AL_PITCH, 1.25f);
    p_alSource3f(src[0], AL_POSITION, 1.0f, 0.0f, -1.0f);
    ALfloat g = 0, px = 0, py = 0, pz = 0; p_alGetSourcef(src[0], AL_GAIN, &g); p_alGetSource3f(src[0], AL_POSITION, &px, &py, &pz);
    printf("gain %.3f pos %.1f %.1f %.1f\n", g, px, py, pz);
    ALfloat ori[6] = { 0, 0, -1, 0, 1, 0 }, ori2[6] = { 0 };
    p_alListenerfv(AL_ORIENTATION, ori); p_alGetListenerfv(AL_ORIENTATION, ori2);
    p_alListenerf(AL_GAIN, 0.8f); p_alDistanceModel(AL_INVERSE_DISTANCE_CLAMPED); p_alSpeedOfSound(340.0f);
    printf("orientation %.0f %.0f %.0f %.0f %.0f %.0f speed %.1f\n", ori2[0], ori2[1], ori2[2], ori2[3], ori2[4], ori2[5], p_alGetFloat(AL_SPEED_OF_SOUND));

    bufcb_t bufcb = (bufcb_t)p_alGetProcAddress("alBufferCallbackSOFT");
    int phase = 0;
    ALuint cbuf = 0;
    if (bufcb) {
        p_alGenBuffers(1, &cbuf);
        bufcb(cbuf, AL_FORMAT_MONO16, 22050, buffer_cb, &phase);
        p_alSourcei(src[1], AL_BUFFER, (ALint)cbuf);
        p_alSourcef(src[1], AL_GAIN, 0.25f);
    }
    printf("callback buffer %d error %d\n", bufcb != NULL, p_alGetError());
    p_alSourcePlay(src[0]); if (bufcb) p_alSourcePlay(src[1]);
    static int16_t out[2 * 4096];
    uint32_t hsh = 2166136261u; long energy = 0;
    for (int k = 0; k < 8; k++) {
        render(dev, out, 4096);
        hsh = (hsh ^ hl_fnv(out, sizeof out)) * 16777619u;
        for (int i = 0; i < 2 * 4096; i++) energy += out[i] < 0 ? -out[i] : out[i];
    }
    ALint state = 0; p_alGetSourcei(src[0], AL_SOURCE_STATE, &state);
    printf("rendered state %s energy>0 %d callback called %d\n", state == AL_PLAYING ? "playing" : "other", energy > 0, cb_calls > 0);
    printf("# render %08x energy %ld callback samples %ld\n", hsh, energy, cb_samples);
    p_alSourceStop(src[0]); p_alSourceStop(src[1]);
    p_alDeleteSources(2, src); p_alDeleteBuffers(1, &buf); if (cbuf) p_alDeleteBuffers(1, &cbuf);
    printf("al error %d\n", p_alGetError());
    p_alcMakeContextCurrent(NULL); p_alcDestroyContext(ctx);
    printf("close %d\n", p_alcCloseDevice(dev));
    return 0;
}
