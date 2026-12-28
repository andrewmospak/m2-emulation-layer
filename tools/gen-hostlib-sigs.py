#!/usr/bin/env python3
"""Generate src/hostsigs.inc: C signatures of the native host libraries in
~/.a64run/hostlibs (SDL3, OpenAL Soft, Opus, Ogg, Vorbis, libsodium), which
a64run loads instead of an app's bundled arm64 copies (see src/hostlibs.c).

One entry per function that a host library exports and its public headers
declare: { name, signature, nfixed, fmt }, in the format of src/csigs.inc
(arm64 @encode strings, return type first). In addition:
  * a function-pointer parameter whose type is known is written ^?<sig>,
    e.g. SDL_AddTimer "I I^?<I^vII>^v": the bridge gives a guest function passed
    there a native stub that marshals by that signature;
  * fmt describes printf/scanf-like functions (clang's format attribute):
    (kind << 8) | (index of the format parameter + 1), kind 1 printf with
    "...", 2 printf with a va_list (the parameter after the format), 3 scanf
    with "...", 4 scanf with a va_list. The bridge formats the arguments the
    Apple arm64 way and calls the native function with "%s".
The bridge only uses an entry when the generic register mapping is not exact
(struct/union by value, more than 6 integer arguments, small integer return,
va_list, variadic, a callback that needs marshalling) or fmt is set; the rest
document the coverage.

How: `clang -arch arm64 -Xclang -ast-dump=json -fsyntax-only` over a TU that
includes the headers lists the declarations; the encodings come from
`@encode(...)` of each parameter type, taken with C++ templates from
decltype(&function) in an Objective-C++ file compiled with `clang -arch arm64
-S` (the strings are read back from the assembly), so no type text is parsed.
The exported names come from `nm -gU` on the host dylibs.

Usage: python3 tools/gen-hostlib-sigs.py [--hostlibs DIR] [-o src/hostsigs.inc]
"""
import argparse, json, os, re, subprocess, sys, tempfile, collections

HEADERS = r'''
#define SDL_MAIN_NOIMPL
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#define AL_ALEXT_PROTOTYPES
#include <AL/al.h>
#include <AL/alc.h>
#include <AL/alext.h>
#include <AL/efx.h>
#include <opus/opus.h>
#include <opus/opus_multistream.h>
#include <opus/opus_projection.h>
#include <ogg/ogg.h>
#include <vorbis/codec.h>
#include <vorbis/vorbisenc.h>
#include <vorbis/vorbisfile.h>
#include <sodium.h>
'''

# library label -> dylib file in <hostlibs>/lib
LIBS = [('SDL3', 'libSDL3.0.dylib'), ('OpenAL', 'libopenal.1.dylib'),
        ('Opus', 'libopus.0.dylib'), ('Ogg', 'libogg.0.dylib'),
        ('Vorbis', 'libvorbis.0.dylib'), ('VorbisEnc', 'libvorbisenc.2.dylib'),
        ('VorbisFile', 'libvorbisfile.3.dylib'), ('Sodium', 'libsodium.26.dylib')]

TEMPLATES = r'''
#include <tuple>
#include <type_traits>
template<class F> struct FT { static const int n = -1; };
template<class R, class... A> struct FT<R(*)(A...)> { typedef R ret; typedef std::tuple<A...> args; static const int n = sizeof...(A); };
template<class R, class... A> struct FT<R(*)(A..., ...)> { typedef R ret; typedef std::tuple<A...> args; static const int n = sizeof...(A); };
template<class R, class... A> struct FT<R(*)(A...) noexcept> : FT<R(*)(A...)> {};
template<class R, class... A> struct FT<R(*)(A..., ...) noexcept> : FT<R(*)(A..., ...)> {};
#pragma clang diagnostic ignored "-Weverything"
'''


def log(*a):
    print(*a, file=sys.stderr)


def run(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)


def exports(path):
    r = run(['nm', '-gU', path])
    if r.returncode:
        sys.exit('nm failed on %s' % path)
    out = {}
    for ln in r.stdout.splitlines():
        p = ln.split()
        if len(p) == 3 and p[2].startswith('_'):
            out[p[2][1:]] = p[1]
    return out


def compile_asm(lines, tmpdir, inc):
    """lines: [(key or None, text)]. Compiles, dropping lines that fail; returns (values, failed keys)."""
    failed = set()
    while True:
        src = os.path.join(tmpdir, 'enc.mm')
        body = [HEADERS, TEMPLATES]
        base = (HEADERS + TEMPLATES).count('\n') + 1
        lmap = {}
        for k, t in lines:
            if k in failed:
                continue
            lmap[base + len(body) - 2] = k
            body.append(t)
        with open(src, 'w') as fp:
            fp.write(''.join(body))
        r = run(['clang', '-x', 'objective-c++', '-std=c++17', '-arch', 'arm64', '-S', '-o', '-',
                 '-ferror-limit=0', '-Wno-everything', '-I', inc, src])
        if r.returncode == 0:
            break
        bad = set()
        for m in re.finditer(r'enc\.mm:(\d+):\d+: error', r.stderr):
            k = lmap.get(int(m.group(1)))
            if k is not None:
                bad.add(k)
        if not bad:
            log(r.stderr[:6000])
            sys.exit('encoding compile failed')
        failed |= bad
    vals = {}
    label = None
    for ln in r.stdout.splitlines():
        m = re.match(r'^_([en]_[0-9_r]+):', ln)
        if m:
            label = m.group(1)
            continue
        if label:
            s = ln.strip()
            if s.startswith('.asciz'):
                v = s[len('.asciz'):].strip()[1:-1]
                vals[label] = bytes(v, 'utf-8').decode('unicode_escape')
                label = None
            elif s.startswith('.long'):
                vals[label] = int(s.split()[1], 0)
                label = None
            elif s.startswith(('.space', '.zero')) or s == '.byte\t0':
                vals[label] = '' if label.startswith('e') else 0
                label = None
    return vals, failed


VA_RE = re.compile(r'^(?:const\s+)?(?:va_list|__darwin_va_list|__builtin_va_list|__gnuc_va_list)$')


def is_va_list(t):
    return VA_RE.match(t['qualType'].strip()) is not None


def is_fnptr(t):
    q = t.get('desugaredQualType', t['qualType'])
    return re.search(r'\(\*\)\s*\(', q) is not None and not q.rstrip().endswith(']')


def abbreviate(enc):
    """^{Name=fields} -> ^{Name=}: what a pointer points to does not matter for marshalling."""
    m = re.match(r'^(\^+)([{(])([^=})]*)=', enc)
    if m:
        close = '}' if m.group(2) == '{' else ')'
        return m.group(1) + m.group(2) + m.group(3) + '=' + close
    return enc


def norm(enc):
    while enc and enc[0] in 'rnNoORV':
        enc = enc[1:]
    enc = abbreviate(enc)
    return enc.replace('D', 'd') if enc == 'D' else enc


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument('--hostlibs', default=os.path.expanduser('~/.a64run/hostlibs'))
    ap.add_argument('-o', default=os.path.join(here, '..', 'src', 'hostsigs.inc'))
    a = ap.parse_args()
    inc = os.path.join(a.hostlibs, 'include')
    tmpdir = tempfile.mkdtemp(prefix='gen_hostsigs.')

    owner, data_syms = {}, collections.defaultdict(list)
    for label, f in LIBS:
        p = os.path.join(a.hostlibs, 'lib', f)
        if not os.path.exists(p):
            log('missing', p)
            continue
        for n, kind in exports(p).items():
            owner.setdefault(n, label)
            if kind in 'DSB':
                data_syms[label].append(n)

    umb = os.path.join(tmpdir, 'u.c')
    with open(umb, 'w') as fp:
        fp.write(HEADERS)
    r = subprocess.run(['clang', '-arch', 'arm64', '-fsyntax-only', '-Wno-everything', '-I', inc,
                        '-Xclang', '-ast-dump=json', umb], stdout=subprocess.PIPE)
    if r.returncode:
        sys.exit('clang -ast-dump=json failed')
    tu = json.loads(r.stdout)
    del r
    funcs = collections.OrderedDict()
    for d in tu.get('inner', []):
        if d.get('kind') != 'FunctionDecl':
            continue
        n = d.get('name')
        if not n or n not in owner or d.get('storageClass') == 'static' or d.get('inline'):
            continue
        params = [x for x in d.get('inner', []) if x.get('kind') == 'ParmVarDecl']
        attrs = [x.get('kind') for x in d.get('inner', [])]
        if n in funcs and not params and funcs[n]['params']:
            continue
        funcs[n] = {'params': params, 'variadic': bool(d.get('variadic')),
                    'format': 'FormatAttr' in attrs, 'type': d['type']['qualType']}
    del tu
    log('declared exported functions:', len(funcs))

    names = list(funcs)

    def emit1(i, n, fty):
        f = funcs[n]
        ls = [(i, 'extern "C" const char e_%d_r[] = @encode(%s::ret);\n' % (i, fty))]
        for k, p in enumerate(f['params']):
            ls.append((i, 'extern "C" const char e_%d_%d[] = @encode(std::tuple_element<%d, %s::args>::type);\n' % (i, k, k, fty)))
            if is_fnptr(p['type']):
                ls.append((i, 'extern "C" const int n_%d_%d = FT<std::tuple_element<%d, %s::args>::type>::n;\n' % (i, k, k, fty)))
        return ls

    # pass 1: return and parameter encodings, and the parameter count of every callback type.
    # FT<decltype(&f)>; where that fails (noreturn functions) the type clang printed, as an alias.
    lines = []
    for i, n in enumerate(names):
        lines += emit1(i, n, 'FT<decltype(&%s)>' % n)
    v1, failed = compile_asm(lines, tmpdir, inc)
    if failed:
        lines = []
        for i in sorted(failed):
            lines.append((i, 'using T_%d = %s;\n' % (i, funcs[names[i]]['type'])))
            lines += emit1(i, names[i], 'FT<T_%d *>' % i)
        v1b, failed = compile_asm(lines, tmpdir, inc)
        v1.update(v1b)
        for i in failed:
            log('cannot encode', names[i])
    # pass 2: callback signatures
    lines = []
    for i, n in enumerate(names):
        for k, p in enumerate(funcs[n]['params']):
            cn = v1.get('n_%d_%d' % (i, k), -1)
            if cn is None or cn < 0:
                continue
            cb = 'FT<std::tuple_element<%d, FT<decltype(&%s)>::args>::type>' % (k, n)
            lines.append(((i, k), 'extern "C" const char e_%d_%d_r[] = @encode(%s::ret);\n' % (i, k, cb)))
            for j in range(cn):
                lines.append(((i, k), 'extern "C" const char e_%d_%d_%d[] = @encode(std::tuple_element<%d, %s::args>::type);\n' % (i, k, j, j, cb)))
    v2, failed2 = compile_asm(lines, tmpdir, inc)

    stats = collections.Counter()
    per_lib = collections.defaultdict(list)
    for i, n in enumerate(names):
        f = funcs[n]
        ret = v1.get('e_%d_r' % i)
        if ret is None:
            log('no encoding for', n)
            stats['unencoded'] += 1
            continue
        enc = [norm(ret)]
        cbs = 0
        for k, p in enumerate(f['params']):
            e = v1.get('e_%d_%d' % (i, k))
            if e is None:
                log('no encoding for', n, 'param', k)
                enc = None
                break
            if is_va_list(p['type']):
                e = '^{va_list=}'
            cn = v1.get('n_%d_%d' % (i, k), -1)
            if cn is not None and cn >= 0 and e == '^?':
                cr = v2.get('e_%d_%d_r' % (i, k))
                ca = [v2.get('e_%d_%d_%d' % (i, k, j)) for j in range(cn)]
                if cr is not None and None not in ca:
                    e = '^?<' + ''.join([norm(cr)] + [norm(x) for x in ca]) + '>'
                    cbs += 1
            enc.append(norm(e))
        if enc is None:
            stats['unencoded'] += 1
            continue
        nfixed = len(f['params']) if f['variadic'] else -1
        fmt = 0
        if f['format']:
            # the format string is the parameter named fmt (SDL), else the last const char *
            idx = None
            for k, p in enumerate(f['params']):
                if p.get('name') == 'fmt':
                    idx = k
            if idx is None:
                for k, p in enumerate(f['params']):
                    if 'char *' in p['type']['qualType']:
                        idx = k
            scan = 'scanf' in n
            if idx is not None:
                if f['variadic']:
                    fmt = ((3 if scan else 1) << 8) | (idx + 1)
                elif idx + 1 < len(f['params']) and is_va_list(f['params'][idx + 1]['type']):
                    fmt = ((4 if scan else 2) << 8) | (idx + 1)
            if 'wchar_t' in f['type']:
                # wide formats: only the "..." printf form (kind 5); a va_list one is passed as it is
                fmt = ((5 << 8) | (idx + 1)) if (f['variadic'] and not scan and idx is not None) else 0
            if fmt:
                stats['format'] += 1
        stats['functions'] += 1
        if f['variadic']:
            stats['variadic'] += 1
        if cbs:
            stats['with callbacks'] += 1
            stats['callback params'] += cbs
        if any(x[:1] in '{(' for x in enc):
            stats['struct by value'] += 1
        if any(x == '^{va_list=}' for x in enc):
            stats['va_list'] += 1
        per_lib[owner[n]].append((n, ''.join(enc), nfixed, fmt))

    declared = set(funcs)
    lines = ['/* Generated by tools/gen-hostlib-sigs.py -- do not edit.',
             ' * Regenerate:  python3 tools/gen-hostlib-sigs.py -o src/hostsigs.inc',
             ' *',
             ' * C signatures of the host libraries a64run loads natively in place of an',
             ' * app\'s arm64 copies (src/hostlibs.c). Same format as csigs.inc, plus:',
             ' * ^?<sig> is a function pointer with a known signature, and the fourth',
             ' * field describes printf/scanf-like functions: (kind << 8) | (format',
             ' * parameter + 1), kind 1 printf "...", 2 printf va_list, 3 scanf "...",',
             ' * 4 scanf va_list.',
             ' *']
    for label, f in LIBS:
        ex = [n for n, o in owner.items() if o == label]
        fn = per_lib.get(label, [])
        undecl = sorted(n for n in ex if n not in declared and n not in data_syms[label])
        lines.append(' * %-10s %4d exported, %4d functions with signatures, %3d data symbols, %3d exported but not in the headers'
                     % (label, len(ex), len(fn), len(data_syms[label]), len(undecl)))
    lines.append(' * totals: ' + ', '.join('%s %d' % (k, v) for k, v in sorted(stats.items())))
    lines.append(' */')
    for label, _ in LIBS:
        if per_lib.get(label):
            lines.append('/* %s */' % label)
            for n, e, nf, fm in per_lib[label]:
                lines.append('{"%s", "%s", %d, 0x%x},' % (n, e, nf, fm))
    with open(a.o, 'w') as fp:
        fp.write('\n'.join(lines) + '\n')
    log('wrote', a.o, dict(stats))


if __name__ == '__main__':
    main()
