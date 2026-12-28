// SDL_EnterAppMainCallbacks and SDL_RunApp: native SDL drives the guest program through its
// init/iterate/event/quit callbacks (pointer-to-pointer appstate, argv, SDL_Event pointers).
#include <SDL3/SDL.h>
#define SDL_MAIN_HANDLED
#include <SDL3/SDL_main.h>
#include "hl.h"

DECL(SDL_EnterAppMainCallbacks); DECL(SDL_RunApp); DECL(SDL_PushEvent); DECL(SDL_RegisterEvents); DECL(SDL_SetHint);

typedef struct { int iters, events, user_seen; Uint32 ut; } App;
static App app;
static SDL_AppResult a_init(void **st, int argc, char **argv) {
    *st = &app;
    printf("init argc %d argv1 %s\n", argc, argc > 1 ? argv[1] : "(none)");
    app.ut = p_SDL_RegisterEvents(1);
    return SDL_APP_CONTINUE;
}
static SDL_AppResult a_iter(void *st) {
    App *a = st;
    a->iters++;
    if (a->iters == 2) { SDL_Event e; memset(&e, 0, sizeof e); e.type = a->ut; e.user.code = 77; p_SDL_PushEvent(&e); }
    return a->iters >= 5 && a->user_seen ? SDL_APP_SUCCESS : a->iters > 2000 ? SDL_APP_FAILURE : SDL_APP_CONTINUE;
}
static SDL_AppResult a_event(void *st, SDL_Event *e) {
    App *a = st;
    a->events++;
    if (e->type == a->ut && e->user.code == 77) a->user_seen = 1;
    return SDL_APP_CONTINUE;
}
static void a_quit(void *st, SDL_AppResult r) { App *a = st; printf("quit result %d iters>=5 %d user event %d\n", (int)r, a->iters >= 5, a->user_seen); }
static int my_main(int argc, char **argv) { printf("runapp main argc %d argv0 set %d\n", argc, argv && argv[0] != NULL); return 23; }

int main(int argc, char **argv) {
    (void)argc;
    void *h = hl_open("libSDL3.dylib");
    FN(h, SDL_EnterAppMainCallbacks); FN(h, SDL_RunApp); FN(h, SDL_PushEvent); FN(h, SDL_RegisterEvents); FN(h, SDL_SetHint);
    char *av[] = { argv[0], "second", NULL };
    int r = p_SDL_RunApp(2, av, my_main, NULL);
    printf("runapp returned %d\n", r);
    r = p_SDL_EnterAppMainCallbacks(2, av, a_init, a_iter, a_event, a_quit);
    printf("callbacks returned %d\n", r);
    return 0;
}
