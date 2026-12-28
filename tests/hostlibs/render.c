// SDL3 software rendering without a window: functions with many arguments (12-argument
// SDL_RenderGeometryRaw, stack-passed ints packed by size on arm64), float/double mixes
// (SDL_RenderTextureRotated's double angle, SDL_SetRenderDrawColorFloat, debug text with a
// format and two floats), small integer arguments (SDL_MapRGBA's Uint8s) and out-parameters.
// The pixels are hashed and must match the native build.
#include <SDL3/SDL.h>
#include "hl.h"

DECL(SDL_CreateSurface); DECL(SDL_CreateSoftwareRenderer); DECL(SDL_SetRenderDrawColor); DECL(SDL_SetRenderDrawColorFloat); DECL(SDL_RenderClear);
DECL(SDL_RenderGeometryRaw); DECL(SDL_RenderGeometry); DECL(SDL_RenderPresent); DECL(SDL_RenderLine); DECL(SDL_RenderFillRect); DECL(SDL_CreateTexture);
DECL(SDL_UpdateTexture); DECL(SDL_RenderTextureRotated); DECL(SDL_RenderDebugTextFormat); DECL(SDL_RenderDebugText); DECL(SDL_MapRGBA); DECL(SDL_GetRGBA);
DECL(SDL_GetPixelFormatDetails); DECL(SDL_FillSurfaceRect); DECL(SDL_RenderPoints); DECL(SDL_SetRenderScale); DECL(SDL_GetRenderScale);
DECL(SDL_DestroyRenderer); DECL(SDL_DestroySurface); DECL(SDL_GetError); DECL(SDL_SetTextureColorModFloat); DECL(SDL_GetTextureColorModFloat);
DECL(SDL_RenderTextureTiled); DECL(SDL_RenderTexture9Grid); DECL(SDL_SetRenderClipRect); DECL(SDL_RenderReadPixels); DECL(SDL_RenderRects);
DECL(SDL_ConvertPixelsAndColorspace); DECL(SDL_SetTextureBlendMode); DECL(SDL_ComposeCustomBlendMode); DECL(SDL_SetRenderDrawBlendMode);

static void hash_surface(const char *tag, SDL_Surface *s) {
    printf("%s %08x\n", tag, hl_fnv(s->pixels, (size_t)s->pitch * s->h));
}

int main(void) {
    void *h = hl_open("libSDL3.dylib");
    FN(h, SDL_CreateSurface); FN(h, SDL_CreateSoftwareRenderer); FN(h, SDL_SetRenderDrawColor); FN(h, SDL_SetRenderDrawColorFloat); FN(h, SDL_RenderClear);
    FN(h, SDL_RenderGeometryRaw); FN(h, SDL_RenderGeometry); FN(h, SDL_RenderPresent); FN(h, SDL_RenderLine); FN(h, SDL_RenderFillRect); FN(h, SDL_CreateTexture);
    FN(h, SDL_UpdateTexture); FN(h, SDL_RenderTextureRotated); FN(h, SDL_RenderDebugTextFormat); FN(h, SDL_RenderDebugText); FN(h, SDL_MapRGBA); FN(h, SDL_GetRGBA);
    FN(h, SDL_GetPixelFormatDetails); FN(h, SDL_FillSurfaceRect); FN(h, SDL_RenderPoints); FN(h, SDL_SetRenderScale); FN(h, SDL_GetRenderScale);
    FN(h, SDL_DestroyRenderer); FN(h, SDL_DestroySurface); FN(h, SDL_GetError); FN(h, SDL_SetTextureColorModFloat); FN(h, SDL_GetTextureColorModFloat);
    FN(h, SDL_RenderTextureTiled); FN(h, SDL_RenderTexture9Grid); FN(h, SDL_SetRenderClipRect); FN(h, SDL_RenderReadPixels); FN(h, SDL_RenderRects);
    FN(h, SDL_ConvertPixelsAndColorspace); FN(h, SDL_SetTextureBlendMode); FN(h, SDL_ComposeCustomBlendMode); FN(h, SDL_SetRenderDrawBlendMode);

    SDL_Surface *s = p_SDL_CreateSurface(160, 120, SDL_PIXELFORMAT_RGBA8888);
    const SDL_PixelFormatDetails *fd = p_SDL_GetPixelFormatDetails(s->format);
    Uint32 px = p_SDL_MapRGBA(fd, NULL, 10, 200, 30, 255);
    Uint8 r, g, b, a; p_SDL_GetRGBA(px, fd, NULL, &r, &g, &b, &a);
    printf("maprgba %08x back %u %u %u %u\n", px, r, g, b, a);
    SDL_Rect fr = { 5, 5, 20, 10 }; p_SDL_FillSurfaceRect(s, &fr, px);
    hash_surface("fill", s);
    SDL_Renderer *rd = p_SDL_CreateSoftwareRenderer(s);
    if (!rd) { printf("SKIP: no software renderer in this SDL build: %s\n", p_SDL_GetError()); return 0; }
    p_SDL_SetRenderDrawColorFloat(rd, 0.1f, 0.2f, 0.3f, 1.0f);
    p_SDL_RenderClear(rd);
    p_SDL_SetRenderDrawColor(rd, 250, 10, 20, 255);
    p_SDL_RenderLine(rd, 0.5f, 0.5f, 150.25f, 100.75f);
    SDL_FRect fr2 = { 20.5f, 30.25f, 40.0f, 25.5f }; p_SDL_RenderFillRect(rd, &fr2);
    SDL_FRect rr[3] = { { 1, 1, 10, 10 }, { 50, 50, 20, 5 }, { 100, 10, 5, 50 } }; p_SDL_RenderRects(rd, rr, 3);
    // 12 arguments: the last four on the stack on x86_64, last four on the stack on arm64 too
    float xy[] = { 10, 110, 80, 10, 150, 110, 30, 60 };
    SDL_FColor col[] = { { 1, 0, 0, 1 }, { 0, 1, 0, 1 }, { 0, 0, 1, 1 }, { 1, 1, 0, 0.5f } };
    float uv[] = { 0, 0, 1, 0, 1, 1, 0, 1 };
    Uint16 idx[] = { 0, 1, 2, 0, 2, 3 };
    printf("geometry raw %d\n", p_SDL_RenderGeometryRaw(rd, NULL, xy, 2 * sizeof(float), col, sizeof(SDL_FColor), uv, 2 * sizeof(float), 4, idx, 6, 2));
    SDL_Vertex vtx[3] = { { { 5, 5 }, { 0.5f, 0.5f, 0.5f, 1 }, { 0, 0 } }, { { 40, 5 }, { 1, 1, 1, 1 }, { 0, 0 } }, { { 5, 40 }, { 0, 0, 0, 1 }, { 0, 0 } } };
    printf("geometry %d\n", p_SDL_RenderGeometry(rd, NULL, vtx, 3, NULL, 0));
    // a texture, rotated by a double angle around a float center
    SDL_Texture *t = p_SDL_CreateTexture(rd, SDL_PIXELFORMAT_RGBA8888, SDL_TEXTUREACCESS_STATIC, 16, 16);
    Uint32 tp[256]; for (int i = 0; i < 256; i++) tp[i] = 0xff000000u | (Uint32)(i * 0x010203);
    p_SDL_UpdateTexture(t, NULL, tp, 64);
    p_SDL_SetTextureColorModFloat(t, 0.5f, 0.75f, 1.0f);
    float cr = 0, cg = 0, cb = 0; p_SDL_GetTextureColorModFloat(t, &cr, &cg, &cb); printf("colormod %.3f %.3f %.3f\n", cr, cg, cb);
    SDL_FRect dst = { 60, 40, 32, 32 }; SDL_FPoint ctr = { 16, 8 };
    printf("rotated %d\n", p_SDL_RenderTextureRotated(rd, t, NULL, &dst, 33.3333333333, &ctr, SDL_FLIP_HORIZONTAL));
    SDL_FRect tile = { 100, 70, 50, 40 };
    printf("tiled %d\n", p_SDL_RenderTextureTiled(rd, t, NULL, 1.5f, &tile));
    SDL_FRect g9 = { 5, 70, 60, 45 };
    printf("9grid %d\n", p_SDL_RenderTexture9Grid(rd, t, NULL, 3.0f, 4.0f, 5.0f, 6.0f, 2.0f, &g9));
    p_SDL_SetRenderScale(rd, 1.5f, 0.75f);
    float sx = 0, sy = 0; p_SDL_GetRenderScale(rd, &sx, &sy); printf("scale %.2f %.2f\n", sx, sy);
    p_SDL_SetRenderDrawColor(rd, 255, 255, 255, 255);
    printf("debugtext %d\n", p_SDL_RenderDebugTextFormat(rd, 2.5f, 3.5f, "%d %s %.2f %c", 42, "hi", 1.25, 'Z'));
    SDL_FPoint pts[4] = { { 1, 1 }, { 2, 2 }, { 3, 3 }, { 100, 100 } }; p_SDL_RenderPoints(rd, pts, 4);
    SDL_BlendMode bm = p_SDL_ComposeCustomBlendMode(SDL_BLENDFACTOR_SRC_ALPHA, SDL_BLENDFACTOR_ONE_MINUS_SRC_ALPHA, SDL_BLENDOPERATION_ADD,
                                                    SDL_BLENDFACTOR_ONE, SDL_BLENDFACTOR_ZERO, SDL_BLENDOPERATION_ADD);
    printf("blend %08x set %d\n", (unsigned)bm, p_SDL_SetRenderDrawBlendMode(rd, bm));
    p_SDL_RenderPresent(rd);
    hash_surface("render", s);
    // pixel conversion with colorspaces (9 arguments)
    Uint32 out[64];
    printf("convert %d\n", p_SDL_ConvertPixelsAndColorspace(8, 8, SDL_PIXELFORMAT_RGBA8888, SDL_COLORSPACE_SRGB, 0, tp, 32,
                                                            SDL_PIXELFORMAT_ABGR8888, SDL_COLORSPACE_SRGB, 0, out, 32));
    printf("converted %08x\n", hl_fnv(out, sizeof out));
    p_SDL_DestroyRenderer(rd); p_SDL_DestroySurface(s);
    return 0;
}
