// OpenGL calls with more than eight arguments, where Apple's arm64 ABI packs the 4-byte ones
// on the stack: glTexImage3D, glTexSubImage3D, glCompressedTexSubImage3D, glBlitFramebuffer.
// Uploads and copies through an offscreen CGL context, then reads the results back.
#define GL_SILENCE_DEPRECATION
#include <OpenGL/OpenGL.h>
#include <OpenGL/gl3.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)
int main(void) {
    CGLPixelFormatAttribute at[] = { kCGLPFAOpenGLProfile, (CGLPixelFormatAttribute)kCGLOGLPVersion_3_2_Core, kCGLPFAAllowOfflineRenderers, (CGLPixelFormatAttribute)0 };
    CGLPixelFormatObj pf; GLint npf; CGLContextObj ctx;
    if (CGLChoosePixelFormat(at, &pf, &npf) || !pf || CGLCreateContext(pf, NULL, &ctx)) { printf("skipped: no OpenGL context\n"); return 0; }
    CGLSetCurrentContext(ctx);
    // Through dlsym too, as apps that look GL functions up by name call them.
    void *gl = dlopen("/System/Library/Frameworks/OpenGL.framework/OpenGL", RTLD_LAZY);
    void (*subimg3d)(GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLenum, const void *) = dlsym(gl, "glTexSubImage3D");
    uint8_t px[4 * 4 * 3 * 4], back[sizeof px];
    for (unsigned i = 0; i < sizeof px; i++) px[i] = (uint8_t)(i * 7 + 3);
    GLuint tex; glGenTextures(1, &tex); glBindTexture(GL_TEXTURE_2D_ARRAY, tex);
    glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, 4, 4, 3, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(glGetError() == 0, "glTexImage3D error");
    memset(back, 0, sizeof back); glGetTexImage(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA, GL_UNSIGNED_BYTE, back);
    CHECK(!memcmp(back, px, sizeof px), "glTexImage3D contents");
    for (unsigned i = 0; i < sizeof px; i++) px[i] = (uint8_t)(i * 13 + 1);
    glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 0, 4, 4, 3, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(glGetError() == 0, "glTexSubImage3D error");
    glGetTexImage(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA, GL_UNSIGNED_BYTE, back);
    CHECK(!memcmp(back, px, sizeof px), "glTexSubImage3D contents");
    for (unsigned i = 0; i < sizeof px; i++) px[i] = (uint8_t)(i * 5 + 9);
    subimg3d(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 1, 4, 4, 2, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(glGetError() == 0, "glTexSubImage3D (dlsym) error");
    glGetTexImage(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA, GL_UNSIGNED_BYTE, back);
    CHECK(!memcmp(back + 64, px, 128), "glTexSubImage3D (dlsym) contents");
    // glCompressedTexSubImage3D: one 4x4 DXT1 block per layer
    GLuint ct; glGenTextures(1, &ct); glBindTexture(GL_TEXTURE_2D_ARRAY, ct);
    uint8_t blk[8 * 2] = {0xff,0xff,0,0, 0,0,0,0, 0x1f,0,0,0, 0,0,0,0};
    glCompressedTexImage3D(GL_TEXTURE_2D_ARRAY, 0, 0x83F0 /* RGB_S3TC_DXT1 */, 4, 4, 2, 0, 16, NULL);
    GLenum ce = glGetError();
    if (ce == 0) {
        glCompressedTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 0, 4, 4, 2, 0x83F0, 16, blk);
        CHECK(glGetError() == 0, "glCompressedTexSubImage3D error");
        uint8_t cb[16] = {0}; glGetCompressedTexImage(GL_TEXTURE_2D_ARRAY, 0, cb);
        CHECK(!memcmp(cb, blk, 16), "glCompressedTexSubImage3D contents");
    } else printf("note: no DXT1 here, glCompressedTexSubImage3D not checked\n");
    // glBlitFramebuffer between two renderbuffers, with a flip so the arguments matter
    GLuint fb[2], rb[2]; glGenFramebuffers(2, fb); glGenRenderbuffers(2, rb);
    for (int i = 0; i < 2; i++) { glBindRenderbuffer(GL_RENDERBUFFER, rb[i]); glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 4, 4);
        glBindFramebuffer(GL_FRAMEBUFFER, fb[i]); glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb[i]); }
    glBindFramebuffer(GL_FRAMEBUFFER, fb[0]); glClearColor(0, 0, 0, 1); glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_SCISSOR_TEST); glScissor(0, 0, 4, 1); glClearColor(1, 0, 0, 1); glClear(GL_COLOR_BUFFER_BIT); glDisable(GL_SCISSOR_TEST);   // bottom row red
    glBindFramebuffer(GL_FRAMEBUFFER, fb[1]); glClearColor(0, 0, 1, 1); glClear(GL_COLOR_BUFFER_BIT);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fb[0]); glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fb[1]);
    glBlitFramebuffer(0, 0, 4, 4, 0, 4, 4, 0, GL_COLOR_BUFFER_BIT, GL_NEAREST);   // flipped
    CHECK(glGetError() == 0, "glBlitFramebuffer error");
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fb[1]); uint8_t rd[4 * 4 * 4]; glReadPixels(0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, rd);
    CHECK(rd[12 * 4] == 255 && rd[12 * 4 + 1] == 0 && rd[12 * 4 + 2] == 0 && rd[0] == 0 && rd[2] == 0, "glBlitFramebuffer result (top-left %d,%d,%d bottom-left %d,%d,%d)", rd[48], rd[49], rd[50], rd[0], rd[1], rd[2]);
    CGLSetCurrentContext(NULL); CGLDestroyContext(ctx);
    printf("%s (%d failures)\n", fails ? "FAILED" : "all passed", fails);
    return fails != 0;
}
