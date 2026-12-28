// OpenAL Soft: extension functions reached only through alGetProcAddress (doubles, int64s,
// callbacks), function pointers the library hands back (alGetPointerSOFT, alGetBufferPtrSOFT),
// an event callback, and a real (null-backend) device whose mixer thread calls a guest buffer
// callback. Run with ALSOFT_DRIVERS=null so nothing reaches the speakers.
#define AL_ALEXT_PROTOTYPES
#include <AL/al.h>
#include <AL/alc.h>
#include <AL/alext.h>
#include <unistd.h>
#include <pthread.h>
#include "hl.h"

DECL(alcOpenDevice); DECL(alcCreateContext); DECL(alcMakeContextCurrent); DECL(alcDestroyContext); DECL(alcCloseDevice); DECL(alcGetString);
DECL(alGetProcAddress); DECL(alcGetProcAddress); DECL(alGenSources); DECL(alGenBuffers); DECL(alSourcei); DECL(alSourcePlay); DECL(alGetSourcei);
DECL(alGetError); DECL(alSourceStop); DECL(alDeleteSources); DECL(alDeleteBuffers); DECL(alGetSourcef); DECL(alSourcef); DECL(alIsExtensionPresent);

typedef void (*sourced_t)(ALuint, ALenum, ALdouble);
typedef void (*getsourced_t)(ALuint, ALenum, ALdouble *);
typedef void (*source3d_t)(ALuint, ALenum, ALdouble, ALdouble, ALdouble);
typedef void (*getsource3d_t)(ALuint, ALenum, ALdouble *, ALdouble *, ALdouble *);
typedef void (*source3i64_t)(ALuint, ALenum, ALint64SOFT, ALint64SOFT, ALint64SOFT);
typedef void (*getsourcei64v_t)(ALuint, ALenum, ALint64SOFT *);
typedef void (*bufcb_t)(ALuint, ALenum, ALsizei, ALBUFFERCALLBACKTYPESOFT, ALvoid *);
typedef void (*getbufptr_t)(ALuint, ALenum, ALvoid **);
typedef void (*evcb_t)(ALEVENTPROCSOFT, void *);
typedef void (*evctl_t)(ALsizei, const ALenum *, ALboolean);
typedef void *(*getptr_t)(ALenum);
typedef const ALchar *(*getstri_t)(ALenum, ALsizei);

static volatile int cb_calls; static int cb_thread_differs; static pthread_t main_thread;
static ALsizei buffer_cb(ALvoid *user, ALvoid *data, ALsizei bytes) {
    if (!pthread_equal(pthread_self(), main_thread)) cb_thread_differs = 1;
    memset(data, 0, bytes);
    cb_calls++;
    (*(int *)user)++;
    return bytes;
}
static int ev_calls;
static void AL_APIENTRY event_cb(ALenum type, ALuint object, ALuint param, ALsizei length, const ALchar *msg, void *user) {
    (void)object; (void)param; (void)length; (void)msg; (void)type;
    ev_calls++; (void)user;
}

int main(void) {
    main_thread = pthread_self();
    void *h = hl_open("libopenal.dylib");
    FN(h, alcOpenDevice); FN(h, alcCreateContext); FN(h, alcMakeContextCurrent); FN(h, alcDestroyContext); FN(h, alcCloseDevice); FN(h, alcGetString);
    FN(h, alGetProcAddress); FN(h, alcGetProcAddress); FN(h, alGenSources); FN(h, alGenBuffers); FN(h, alSourcei); FN(h, alSourcePlay); FN(h, alGetSourcei);
    FN(h, alGetError); FN(h, alSourceStop); FN(h, alDeleteSources); FN(h, alDeleteBuffers); FN(h, alGetSourcef); FN(h, alSourcef); FN(h, alIsExtensionPresent);
    ALCdevice *dev = p_alcOpenDevice(NULL);
    if (!dev) { printf("SKIP: no device\n"); return 0; }
    printf("# device %s\n", p_alcGetString(dev, ALC_ALL_DEVICES_SPECIFIER));
    ALCcontext *ctx = p_alcCreateContext(dev, NULL); p_alcMakeContextCurrent(ctx);
    sourced_t sd = (sourced_t)p_alGetProcAddress("alSourcedSOFT");
    getsourced_t gsd = (getsourced_t)p_alGetProcAddress("alGetSourcedSOFT");
    source3d_t s3d = (source3d_t)p_alGetProcAddress("alSource3dSOFT");
    getsource3d_t gs3d = (getsource3d_t)p_alGetProcAddress("alGetSource3dSOFT");
    source3i64_t s3i = (source3i64_t)p_alGetProcAddress("alSource3i64SOFT");
    getsourcei64v_t gi64 = (getsourcei64v_t)p_alGetProcAddress("alGetSourcei64vSOFT");
    bufcb_t bcb = (bufcb_t)p_alGetProcAddress("alBufferCallbackSOFT");
    getbufptr_t gbp = (getbufptr_t)p_alGetProcAddress("alGetBufferPtrSOFT");
    evcb_t ecb = (evcb_t)p_alGetProcAddress("alEventCallbackSOFT");
    evctl_t ectl = (evctl_t)p_alGetProcAddress("alEventControlSOFT");
    getptr_t gp = (getptr_t)p_alGetProcAddress("alGetPointerSOFT");
    getstri_t gsi = (getstri_t)p_alGetProcAddress("alGetStringiSOFT");
    printf("procs %d%d%d%d%d%d%d%d%d%d%d%d\n", !!sd, !!gsd, !!s3d, !!gs3d, !!s3i, !!gi64, !!bcb, !!gbp, !!ecb, !!ectl, !!gp, !!gsi);
    if (!sd || !gsd || !s3d || !gs3d || !bcb || !gbp || !ecb || !gp) return 1;
    ALuint src; p_alGenSources(1, &src);
    sd(src, AL_PITCH, 1.0000000001);
    double dv = 0; gsd(src, AL_PITCH, &dv); printf("pitch double %.10f\n", dv);
    s3d(src, AL_POSITION, 1.5, -2.25, 1e10);
    double x = 0, y = 0, z = 0; gs3d(src, AL_POSITION, &x, &y, &z); printf("pos %g %g %g\n", x, y, z);
    if (s3i && gi64) { s3i(src, AL_POSITION, 3, -4, 5); ALint64SOFT v[3] = {0}; gi64(src, AL_POSITION, v); printf("pos i64 %lld %lld %lld\n", (long long)v[0], (long long)v[1], (long long)v[2]); }
    if (gsi) printf("# resampler0 %s\n", gsi(AL_RESAMPLER_NAME_SOFT, 0));
    // event callback, then read it back
    ecb(event_cb, (void *)0x1234);
    void *got = gp(AL_EVENT_CALLBACK_FUNCTION_SOFT), *gotud = gp(AL_EVENT_CALLBACK_USER_PARAM_SOFT);
    printf("event cb back: same %d userparam ok %d\n", got == (void *)event_cb, gotud == (void *)0x1234);
    if (got) {   // call what the library gave back, as a guest would
        int before = ev_calls; ((ALEVENTPROCSOFT)got)(AL_EVENT_TYPE_DISCONNECTED_SOFT, 0, 0, 1, "x", NULL);
        printf("calling returned event cb worked %d\n", ev_calls == before + 1);
    }
    if (ectl) { ALenum t = AL_EVENT_TYPE_SOURCE_STATE_CHANGED_SOFT; ectl(1, &t, AL_TRUE); }
    // buffer callback, mixer on the device thread
    ALuint buf; p_alGenBuffers(1, &buf);
    int ud = 0;
    bcb(buf, AL_FORMAT_MONO16, 44100, buffer_cb, &ud);
    void *bp = NULL; gbp(buf, AL_BUFFER_CALLBACK_FUNCTION_SOFT, &bp);
    printf("buffer cb back: same %d\n", bp == (void *)buffer_cb);
    printf("al error %d\n", p_alGetError());
    p_alSourcei(src, AL_BUFFER, (ALint)buf);
    p_alSourcePlay(src);
    for (int i = 0; i < 300 && cb_calls < 10; i++) usleep(10000);
    ALint st = 0; p_alGetSourcei(src, AL_SOURCE_STATE, &st);
    p_alSourceStop(src);
    printf("mixer callbacks>=10 %d on other thread %d ud>0 %d playing %d\n", cb_calls >= 10, cb_thread_differs, ud > 0, st == AL_PLAYING);
    for (int i = 0; i < 50 && ev_calls < 2; i++) usleep(10000);
    printf("state events %d\n", ev_calls >= 2);
    ecb(NULL, NULL);
    p_alDeleteSources(1, &src); p_alDeleteBuffers(1, &buf);
    p_alcMakeContextCurrent(NULL); p_alcDestroyContext(ctx); p_alcCloseDevice(dev);
    printf("done\n");
    return 0;
}
