#!/usr/bin/env python3
"""Generate src/csigs.inc: C functions whose arm64 <-> x86_64 call marshalling
cannot use the bridge's generic register mapping.

An entry is emitted for every exported, non-inline C function in the SDK
headers below whose prototype has any of:
  * a struct or union parameter or return value, passed by value (any size)
  * a variadic parameter list
  * a long double, also behind a pointer (such entries get a trailing
    comment repeating the signature with long double written as 'D')
  * a vector type (simd_float4, ...) or _Complex value
  * a va_list parameter (char * on arm64, __va_list_tag[1] on x86_64)

How it works (python3 + Xcode command line tools only):
  1. `clang -arch arm64 -fsyntax-only -Xclang -ast-dump` over an umbrella .m
     file; the text dump is streamed and top-level FunctionDecls collected.
     static / inline / defined-in-header / implicit-only decls are dropped.
  2. Every parameter type (already decayed, as the AST gives it) and every
     return type is put into `const char e_N[] = @encode(TYPE);` in a second
     .m file, compiled with `clang -arch arm64 -S`; the strings are read back
     from the assembly. This gives clang's exact arm64 encodings without
     running arm64 code.
  3. Encodings are normalised: long double 'D' -> 'd' (it is a double on
     arm64), leading qualifiers (r n N o O R V) of each top-level entry are
     dropped, and vector types, which @encode leaves empty, are written as
     ![N<elem>] (e.g. simd_float4 = ![4f], simd_double3 = ![3d]; a 3-element
     vector occupies 4 elements of storage). simd matrix and quaternion
     structs are written out with those vectors, e.g.
     simd_float4x4 = {?=[4![4f]]}. va_list is written ^{va_list=}, and a
     top-level pointer to a struct is abbreviated to ^{Name=}.
  4. Symbols are checked with dlsym() in a small native x86_64 helper and
     anything the host libraries do not export is dropped.

Usage:  python3 tools/gen_csigs.py [-o src/csigs.inc] [--keep-temp] [-v]
"""
import argparse, os, re, subprocess, sys, tempfile, collections

HEADERS = r'''
#import <Cocoa/Cocoa.h>
#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <QuartzCore/QuartzCore.h>
#import <ImageIO/ImageIO.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreImage/CoreImage.h>
#import <Accelerate/Accelerate.h>
#include <simd/simd.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <strings.h>
#include <wchar.h>
#include <wctype.h>
#include <ctype.h>
#include <math.h>
#include <complex.h>
#include <fenv.h>
#include <time.h>
#include <locale.h>
#include <xlocale.h>
#include <err.h>
#include <syslog.h>
#include <unistd.h>
#include <fcntl.h>
#include <signal.h>
#include <setjmp.h>
#include <spawn.h>
#include <dlfcn.h>
#include <iconv.h>
#include <search.h>
#include <termios.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/resource.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/sysctl.h>
#include <sys/event.h>
#include <netdb.h>
#include <arpa/inet.h>
#include <net/if.h>
#include <netinet/in.h>
#include <malloc/malloc.h>
#include <libkern/OSAtomic.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <os/log.h>
#include <os/lock.h>
#include <os/signpost.h>
#include <asl.h>
#include <notify.h>
#include <objc/runtime.h>
#include <objc/message.h>
#include <Block.h>
#include <inttypes.h>
#include <monetary.h>
#include <semaphore.h>
#include <sys/ipc.h>
#include <sys/sem.h>
#include <sys/msg.h>
#include <sys/shm.h>
#include <ulimit.h>
#include <printf.h>
#include <wordexp.h>
#include <regex.h>
#include <glob.h>
#include <fnmatch.h>
#include <ftw.h>
#include <getopt.h>
#include <libgen.h>
#include <langinfo.h>
#include <nl_types.h>
#include <execinfo.h>
#include <pwd.h>
#include <grp.h>
#include <poll.h>
#include <utime.h>
#include <ifaddrs.h>
#include <copyfile.h>
#include <membership.h>
#include <libproc.h>
#include <sys/wait.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <sys/select.h>
#include <sys/mount.h>
#include <sys/attr.h>
#include <sys/xattr.h>
#include <sys/utsname.h>
#include <sys/ptrace.h>
#include <sys/acl.h>
#include <net/if_dl.h>
#include <netinet/tcp.h>
#include <uuid/uuid.h>
#include <os/activity.h>
#include <os/workgroup.h>
#include <objc/objc-exception.h>
#import <IOKit/IOKitLib.h>
#import <IOKit/hid/IOHIDManager.h>
#import <IOKit/ps/IOPowerSources.h>
#import <Security/Security.h>
#include <CommonCrypto/CommonCrypto.h>
#include <libkern/OSByteOrder.h>
#include <sys/kdebug_signpost.h>
'''

# Frameworks the host helper dlopens before calling dlsym (libSystem is
# always loaded).
DLOPEN = ['Cocoa', 'Foundation', 'AppKit', 'CoreFoundation', 'CoreGraphics',
          'CoreText', 'QuartzCore', 'ImageIO', 'CoreVideo', 'CoreImage',
          'Accelerate', 'ApplicationServices', 'CoreServices', 'CoreData',
          'Security', 'IOKit', 'IOSurface', 'CFNetwork', 'ColorSync',
          'Carbon', 'Metal', 'OpenGL', 'CoreML', 'UniformTypeIdentifiers',
          'SystemConfiguration', 'DiskArbitration', 'CloudKit',
          'CoreServices', 'Symbols']

PATH_RE = re.compile(r'(/[^\s:<>,\']+):\d+:\d+')
VEC_EXT_RE = re.compile(r'^(.*?)\s*__attribute__\(\(ext_vector_type\((\d+)\)\)\)\s*(.*)$')
VEC_SZ_RE = re.compile(r'__attribute__\(\(__vector_size__\(((?:[^()]|\([^()]*\))*)\)\)\)')
SIMD_MAT_RE = re.compile(r'\b(?:simd|matrix)_(float|double|half)(\d)x(\d)\b')
SIMD_QUAT_RE = re.compile(r'\bsimd_quat([fd])\b')
ELEM = {'float': 'f', 'double': 'd', 'int': 'i', 'unsigned int': 'I',
        'short': 's', 'unsigned short': 'S', 'char': 'c', 'signed char': 'c',
        'unsigned char': 'C', 'long': 'q', 'unsigned long': 'Q',
        'long long': 'q', 'unsigned long long': 'Q', '_Float16': 'h',
        '__fp16': 'h', 'half': 'h', 'bool': 'B', '_Bool': 'B'}
ELEM_SIZE = {'f': 4, 'd': 8, 'i': 4, 'I': 4, 's': 2, 'S': 2, 'c': 1, 'C': 1,
             'q': 8, 'Q': 8, 'h': 2, 'B': 1}
QUALS = 'rnNoORV'


def log(*a):
    print(*a, file=sys.stderr)


def run(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, **kw)


def framework_of(path):
    if not path:
        return '?'
    fws = re.findall(r'/([^/]+)\.framework/', path)
    if fws:
        if fws[0] == 'Accelerate' or fws[-1] in ('vecLib', 'vImage'):
            return 'Accelerate'
        if fws[0] in ('ApplicationServices', 'CoreServices') and len(fws) > 1:
            return fws[0] + '/' + fws[-1]
        return fws[-1]
    if '/usr/include/' in path:
        return 'libSystem'
    return '?'


def quoted(s, i):
    """Parse 'type'(:'canon')? starting at s[i] == "'"; return (t, canon, end)."""
    j = s.index("'", i + 1)
    t = s[i + 1:j]
    canon = None
    if s.startswith(":'", j + 1):
        k = s.index("'", j + 3)
        canon = s[j + 3:k]
        j = k
    return t, canon, j + 1


def skip_angle(s, i):
    """s[i] == '<'; return index after the balanced '>'."""
    depth = 0
    while i < len(s):
        if s[i] == '<':
            depth += 1
        elif s[i] == '>':
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return i


class Func:
    def __init__(self, name):
        self.name = name
        self.ftype = None
        self.params = []          # [(spelling, canonical)]
        self.asm = None
        self.static = False
        self.inline = False
        self.body = False
        self.real_decl = False    # seen a non-implicit declaration
        self.file = None


TYPEDEFS = {}


def resolve_typedef(t):
    seen = set()
    while t in TYPEDEFS and t not in seen:
        seen.add(t)
        t = TYPEDEFS[t]
    return t


def parse_ast(stream, verbose=False):
    funcs = collections.OrderedDict()
    cur_file = None
    cur = None   # Func receiving children of the current top-level decl
    cur_params = None
    for line in stream:
        for m in PATH_RE.finditer(line.split("'", 1)[0]):
            cur_file = m.group(1)
        # top-level node: "|-Kind" or "`-Kind"
        if len(line) > 2 and line[0] in '|`' and line[1] == '-':
            cur = None
            body = line[2:]
            if body.startswith('TypedefDecl '):
                i = skip_angle(body, body.index('<'))
                q = body.find("'", i)
                if q > 0:
                    head = body[i:q].split()
                    t, canon, _ = quoted(body, q)
                    if head:
                        TYPEDEFS.setdefault(head[-1], canon or t)
                continue
            if not body.startswith('FunctionDecl '):
                continue
            # FunctionDecl 0xADDR [parent 0x..] [prev 0x..] <range> loc flags name 'type' trailing
            s = body
            i = s.index('<')
            i = skip_angle(s, i)
            q = s.find("'", i)
            if q < 0:
                continue
            head = s[i:q].split()
            if not head:
                continue
            name = head[-1]
            flags = set(head[:-1])
            ftype, fcanon, end = quoted(s, q)
            trailing = s[end:].split()
            # the name's location is the last path printed before the type
            names_file = cur_file
            f = funcs.get(name)
            if f is None:
                f = funcs[name] = Func(name)
            implicit = 'implicit' in flags
            if 'static' in trailing:
                f.static = True
            if 'inline' in trailing:
                f.inline = True
            if not implicit:
                f.real_decl = True
                f.ftype = ftype
                f.file = names_file
                cur = f
                cur_params = []
                f.params = cur_params
            else:
                if f.ftype is None:
                    f.ftype = ftype
            continue
        if cur is None:
            continue
        # direct children: "| |-Kind", "| `-Kind", "  |-Kind", "  `-Kind"
        if len(line) > 4 and line[2] in '|`' and line[3] == '-':
            body = line[4:]
            if body.startswith('ParmVarDecl '):
                s = body
                i = skip_angle(s, s.index('<'))
                q = s.find("'", i)
                t, canon, _ = quoted(s, q)
                cur_params.append((t, canon))
            elif body.startswith('CompoundStmt '):
                cur.body = True
            elif body.startswith('AsmLabelAttr '):
                m = re.search(r'"([^"]*)"', body)
                if m:
                    lab = m.group(1)
                    if lab.startswith('_'):
                        lab = lab[1:]
                    cur.asm = lab
            elif body.startswith('AlwaysInlineAttr '):
                cur.inline = True
    return funcs


def split_ftype(ftype):
    """Return (return_spelling or None if complex, param_text, variadic)."""
    depth = 0
    for i, ch in enumerate(ftype):
        if ch == '(':
            if depth == 0:
                # find matching paren
                d = 0
                for j in range(i, len(ftype)):
                    if ftype[j] == '(':
                        d += 1
                    elif ftype[j] == ')':
                        d -= 1
                        if d == 0:
                            break
                inner = ftype[i + 1:j]
                ret = ftype[:i].strip()
                if inner.lstrip().startswith(('*', '^')):
                    # returns a function/block pointer: "R (*(params))(args)"
                    blk = inner.lstrip().startswith('^')
                    # params are the group inside: "*(params)"
                    k = inner.index('(')
                    d = 0
                    for e in range(k, len(inner)):
                        if inner[e] == '(':
                            d += 1
                        elif inner[e] == ')':
                            d -= 1
                            if d == 0:
                                break
                    plist = inner[k + 1:e]
                    return ('@?' if blk else '^?'), plist, plist.rstrip().endswith('...')
                return ret, inner, inner.rstrip().endswith('...')
            depth += 1
        elif ch == ')':
            depth -= 1
    return None, '', False


# ---------------------------------------------------------------- encodings

def vector_encoding(spelling, canon):
    """Encoding for a vector / simd struct type, or None."""
    for s in (spelling, canon or ''):
        m = SIMD_MAT_RE.search(s)
        if m and '*' not in s:
            e = {'float': 'f', 'double': 'd', 'half': 'h'}[m.group(1)]
            cols, rows = m.group(2), m.group(3)
            return '{?=[%s![%s%s]]}' % (cols, rows, e)
        m = SIMD_QUAT_RE.search(s)
        if m and '*' not in s:
            return '{?=![4%s]}' % m.group(1)
    c = canon or spelling
    c2 = re.sub(r'__attribute__\(\((?:ext_vector_type|__vector_size__)\('
                r'[^()]*(?:\([^()]*\))?[^()]*\)\)\)', '', c)
    if '*' in c2 or '(' in c2 or '[' in c2:
        return None
    m = VEC_EXT_RE.match(c)
    if m:
        elem = (m.group(1) + ' ' + m.group(3)).strip()
        elem = re.sub(r'\b(const|volatile)\b', '', elem).strip()
        e = ELEM.get(elem)
        if e:
            return '![%s%s]' % (m.group(2), e)
    m = VEC_SZ_RE.search(c)
    if m:
        elem = VEC_SZ_RE.sub('', c)
        elem = re.sub(r'\b(const|volatile)\b', '', elem).strip()
        e = ELEM.get(elem)
        if e:
            expr = m.group(1)
            mm = re.match(r'^\s*(\d+)\s*\*\s*sizeof\((.*)\)\s*$', expr)
            if mm:
                n = int(mm.group(1))
            else:
                try:
                    n = int(expr) // ELEM_SIZE[e]
                except ValueError:
                    return None
            return '![%d%s]' % (n, e)
    return None


def fix_long_double(enc):
    """Replace type code 'D' with 'd' outside struct/union names."""
    out = []
    i = 0
    while i < len(enc):
        ch = enc[i]
        out.append(ch)
        if ch in '{(':
            j = i + 1
            while j < len(enc) and enc[j] not in '=})':
                j += 1
            out.append(enc[i + 1:j])
            i = j
            continue
        if ch == '"':
            j = enc.index('"', i + 1)
            out.append(enc[i + 1:j + 1])
            i = j + 1
            continue
        if ch == 'D':
            out[-1] = 'd'
        i += 1
    return ''.join(out)


VA_LIST_ENC = '^{va_list=}'
VA_LIST_RE = re.compile(r'^(?:const\s+)?(?:va_list|__darwin_va_list|__builtin_va_list|'
                        r'__gnuc_va_list)(?:\s+_Nonnull|\s+_Nullable)?$')


def is_va_list(spelling):
    return VA_LIST_RE.match(spelling.strip()) is not None


def abbreviate_pointer(enc):
    """^{Name=fields} -> ^{Name=} for a top-level pointer to a struct/union."""
    m = re.match(r'^\^([{(])([^=})]*)=', enc)
    if m:
        close = '}' if m.group(1) == '{' else ')'
        return '^' + m.group(1) + m.group(2) + '=' + close
    return enc


def strip_quals(enc):
    while enc and enc[0] in QUALS:
        enc = enc[1:]
    return enc


def has_hole(enc):
    return enc == '' or re.search(r'\[\d+\]', enc) is not None or \
        re.search(r'[{(][^=]*=[})]', enc) is not None


def interesting(enc):
    return enc[:1] in ('{', '(', 'D', 'j', '!') or enc.startswith('d') and False


def compile_encodings(items, tmpdir, verbose=False):
    """items: list of (key, [spelling alternatives]). Returns {key: enc}."""
    alt = {k: 0 for k, _ in items}
    result = {}
    pending = list(items)
    for rnd in range(4):
        if not pending:
            break
        src = os.path.join(tmpdir, 'enc.m')
        lines = [HEADERS, '#pragma clang diagnostic ignored "-Weverything"\n']
        base = HEADERS.count('\n') + 2
        linemap = {}
        for idx, (k, spells) in enumerate(pending):
            linemap[base + idx] = k
            lines.append('const char e_%d[] = @encode(%s);\n' % (idx, spells[alt[k]]))
        with open(src, 'w') as fp:
            fp.write(''.join(lines))
        r = run(['clang', '-arch', 'arm64', '-S', '-o', '-', '-ferror-limit=0',
                 '-Wno-everything', src])
        bad = set()
        for m in re.finditer(r'enc\.m:(\d+):\d+: error', r.stderr):
            ln = int(m.group(1))
            if ln in linemap:
                bad.add(linemap[ln])
        if r.returncode != 0 and not bad:
            log(r.stderr[:4000])
            sys.exit('encoding compile failed')
        if bad:
            nxt = []
            for k, spells in pending:
                if k in bad:
                    alt[k] += 1
                    if alt[k] < len(spells):
                        nxt.append((k, spells))
                    else:
                        result[k] = None
                        if verbose:
                            log('cannot encode', k, spells)
                else:
                    nxt.append((k, spells))
            pending = nxt
            continue
        # parse assembly
        strs = {}
        label = None
        for ln in r.stdout.splitlines():
            m = re.match(r'^_e_(\d+):', ln)
            if m:
                label = int(m.group(1))
                continue
            if label is not None:
                s = ln.strip()
                if s.startswith('.asciz'):
                    v = s[len('.asciz'):].strip()[1:-1]
                    strs[label] = bytes(v, 'utf-8').decode('unicode_escape')
                    label = None
                elif s.startswith('.space') or s.startswith('.zero'):
                    strs[label] = ''
                    label = None
                elif s.startswith('.byte\t0') and s.strip() == '.byte\t0':
                    strs[label] = ''
                    label = None
        for idx, (k, _) in enumerate(pending):
            result[k] = strs.get(idx)
        pending = []
    return result


def check_exports(names, tmpdir):
    src = os.path.join(tmpdir, 'chk.c')
    with open(src, 'w') as fp:
        fp.write('#include <dlfcn.h>\n#include <stdio.h>\n#include <string.h>\n'
                 'int main(void){\n')
        for fw in sorted(set(DLOPEN)):
            fp.write(' dlopen("/System/Library/Frameworks/%s.framework/%s", RTLD_LAZY|RTLD_GLOBAL);\n' % (fw, fw))
        fp.write(' char b[512]; while (fgets(b, sizeof b, stdin)) {\n'
                 '  b[strcspn(b, "\\n")] = 0; printf("%d %s\\n", dlsym(RTLD_DEFAULT, b) != 0, b);\n'
                 ' }\n return 0;\n}\n')
    exe = os.path.join(tmpdir, 'chk')
    r = run(['clang', '-arch', 'x86_64', '-o', exe, src])
    if r.returncode:
        sys.exit(r.stderr)
    r = subprocess.run([exe], input='\n'.join(names) + '\n', stdout=subprocess.PIPE,
                       text=True)
    ok = set()
    for ln in r.stdout.splitlines():
        f, n = ln.split(' ', 1)
        if f == '1':
            ok.add(n)
    return ok


SIMPLE_FWS = ('libSystem', 'CoreFoundation', 'CoreGraphics', 'CoreText', 'IOKit', 'Security',
              'ImageIO', 'CoreVideo', 'IOSurface', 'ColorSync')
# The bridge's call plans (abi.c abi_host_plan) take up to this many stack words; a function
# with more arguments than the registers hold still gets an entry (the bridge falls back to its
# generic call when the plan is refused).
SIMPLE_MAX_ARGS = 20
SCALAR = 'cCsSiIlLqQBfd'


def simple_ptr(e):
    """The csimple code for a pointer parameter or result with @encode string e.
    "^x" (x a scalar letter) or "^{Name=}": a pointer to plain data, which the bridge passes
    without looking at it (data is never guest code or a block). char * ('*') is "^c".
    Everything else (void *, pointers to pointers, function pointers, objects, blocks, Class, SEL,
    unions) is "*": any pointer, checked for guest code and blocks on each call."""
    if e == '*':
        return '^c'
    if len(e) == 2 and e[0] == '^' and e[1] in SCALAR:
        return '^' + {'l': 'i', 'L': 'I'}.get(e[1], e[1])
    m = re.match(r'^\^\{([A-Za-z_][A-Za-z0-9_]*)=?.*\}$', e)
    if m and m.group(1) != '?' and '^?' not in e and '@' not in e:
        return '^{%s=}' % m.group(1)
    return '*'


def write_simple(path, simple, exported):
    """src/csimple.inc: functions of SIMPLE_FWS whose parameters and result are all scalars
    (integers, pointers, float, double) and that are not variadic. The bridge calls these through
    a call plan (bridge.c set_plan): exactly their argument registers and arm64 stack words, with
    only their "*" pointer arguments looked at.
    Encoding: result, then the parameters: an integer type's letter (c C s S i I q Q B), f, d, v
    (void result), "^x" / "^{Name=}" for a pointer to plain data and "*" for any other pointer
    (see simple_ptr)."""
    out = []
    seen = set()
    for f, encs in simple:
        if framework_of(f.file) not in SIMPLE_FWS:
            continue
        sym = f.asm or f.name
        if sym not in exported and f.name not in exported:
            continue
        code = []
        good = True
        for k, e in enumerate(encs):
            if isinstance(e, tuple) or not e:
                good = False
                break
            c = e[0]
            if c in '^*@#:?':
                code.append(simple_ptr(e))
            elif c in SCALAR and len(e) == 1:
                code.append({'l': 'i', 'L': 'I'}.get(c, c))
            elif c == 'v' and k == 0 and e == 'v':
                code.append('v')
            else:
                good = False
                break
        if not good:
            continue
        if len(code) - 1 > SIMPLE_MAX_ARGS:
            continue
        if sym in seen:
            continue
        seen.add(sym)
        out.append((sym, ''.join(code)))
    out.sort(key=lambda x: x[0].encode())
    with open(path, 'w') as fp:
        fp.write('/* Generated by tools/gen_csigs.py -- do not edit (see write_simple there).\n'
                 ' * Plain C functions of %s: { symbol, result and\n'
                 ' * parameter types; "*" is any pointer, "^x" a pointer to plain data }. %d entries. */\n'
                 % (', '.join(SIMPLE_FWS), len(out)))
        for sym, code in out:
            fp.write('{"%s", "%s"},\n' % (sym, code))
    log('wrote', len(out), 'simple entries to', path)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('-o', default=os.path.join(here, '..', 'src', 'csigs.inc'))
    ap.add_argument('--simple', default=os.path.join(here, '..', 'src', 'csimple.inc'),
                    help='also write the plain scalar functions of libSystem and '
                         'CoreFoundation here (empty string: skip)')
    ap.add_argument('--keep-temp', action='store_true')
    ap.add_argument('-v', action='store_true')
    a = ap.parse_args()

    tmpdir = tempfile.mkdtemp(prefix='gen_csigs.')
    umb = os.path.join(tmpdir, 'umbrella.m')
    with open(umb, 'w') as fp:
        fp.write(HEADERS)
    p = subprocess.Popen(['clang', '-arch', 'arm64', '-fsyntax-only',
                          '-Wno-everything', '-Xclang', '-ast-dump', umb],
                         stdout=subprocess.PIPE, text=True, errors='replace')
    funcs = parse_ast(p.stdout, a.v)
    if p.wait() != 0:
        sys.exit('clang ast-dump failed')
    log('function declarations:', len(funcs))

    cands = []
    for f in funcs.values():
        if not f.real_decl or f.static or f.inline or f.body or f.ftype is None:
            continue
        if f.name.startswith('__builtin') :
            continue
        ret, plist, variadic = split_ftype(f.ftype)
        if ret is None:
            continue
        f.ret = ret
        f.variadic = variadic
        cands.append(f)
    log('extern non-inline candidates:', len(cands))

    items = []
    for f in cands:
        if f.ret not in ('^?', '@?'):
            items.append(((f.name, -1), [f.ret]))
        for i, (t, c) in enumerate(f.params):
            alts = [t] + ([c] if c and c != t and '(unnamed' not in c and '(anonymous' not in c else [])
            items.append(((f.name, i), alts))
    enc = compile_encodings(items, tmpdir, a.v)

    def encode(f, i, keep_ld=False):
        if i == -1:
            if f.ret in ('^?', '@?'):
                return f.ret
            spelling = f.ret
            base = re.sub(r'\b(const|volatile|_Nullable|_Nonnull|_Null_unspecified)\b', '', spelling).strip()
            canon = resolve_typedef(base)
        else:
            spelling, canon = f.params[i]
        e = enc.get((f.name, i))
        if e is None:
            return None
        e = strip_quals(e)
        if is_va_list(spelling):
            return VA_LIST_ENC
        v = vector_encoding(spelling, canon)
        if v is not None:
            e = v
        elif has_hole(e) and e[:1] in '{(' or e == '':
            if e == '' and spelling == 'void':
                return 'v'
            return ('HOLE', e, spelling, canon)
        e = e.replace(' ', 'h')   # clang encodes _Float16 / __fp16 as ' '
        if e.rstrip('^') == '':
            # pointer to a vector: @encode leaves the pointee empty
            depth = len(e)
            base = spelling
            for _ in range(depth):
                base = re.sub(r'\s*\*\s*(?:const|_Nonnull|_Nullable|restrict|\s)*$', '', base)
            b = re.sub(r'\b(const|volatile)\b', '', base).strip()
            v = vector_encoding(b, resolve_typedef(b))
            e = '^' * depth + (v if v else 'v')
        if e.startswith('?'):
            e = '^' + e     # function type parameter decays to a pointer
        elif e.startswith('['):
            e = '^' + re.sub(r'^\[\d+', '', e)[:-1]
        return abbreviate_pointer(e if keep_ld else fix_long_double(e))

    selected = []
    simple = []
    holes = []
    noenc = []
    for f in cands:
        encs = [encode(f, -1)] + [encode(f, i) for i in range(len(f.params))]
        if any(e is None for e in encs):
            noenc.append(f.name)
            continue
        h = [e for e in encs if isinstance(e, tuple)]
        if h:
            holes.append((f.name, h))
            continue
        # interesting if any type is aggregate/vector/long double/complex,
        # or the function is variadic
        rets_params = [enc.get((f.name, -1))] + [enc.get((f.name, i)) for i in range(len(f.params))]
        # a long double anywhere, also behind a pointer (x86_64 stores it
        # as 16 bytes of 80-bit x87, arm64 as an 8-byte double)
        ld = any(r is not None and fix_long_double(r) != r for r in rets_params)
        agg = any(e[:1] in '{(!j' for e in encs)
        va = VA_LIST_ENC in encs
        if not (agg or ld or va or f.variadic):
            simple.append((f, encs))
            continue
        f.encoding = ''.join(encs)
        f.ld_encoding = None
        if ld:
            f.ld_encoding = ''.join([encode(f, -1, True)] +
                                    [encode(f, i, True) for i in range(len(f.params))])
        selected.append(f)
    for n, h in holes:
        log('skipped (unencodable vector/aggregate):', n, h)
    if noenc:
        log('skipped (type not encodable):', len(noenc), ' '.join(noenc[:30]))

    symnames = [f.asm or f.name for f in selected]
    allnames = sorted(set(symnames) | set(f.name for f in selected))
    if a.simple:
        allnames = sorted(set(allnames) | set(f.asm or f.name for f, _ in simple) | set(f.name for f, _ in simple))
    ok = check_exports(allnames, tmpdir)
    final = []
    missing = []
    for f in selected:
        sym = f.asm or f.name
        if sym in ok or f.name in ok:
            f.sym = sym
            final.append(f)
        else:
            missing.append(sym)
    log('selected:', len(selected), 'exported on host:', len(final),
        'not exported (dropped):', len(missing))
    if a.v:
        log('dropped:', ' '.join(missing))

    final.sort(key=lambda f: f.sym.encode())
    seen = set()
    per_fw = collections.Counter()
    out = []
    for f in final:
        if f.sym in seen:
            continue
        seen.add(f.sym)
        fw = framework_of(f.file)
        per_fw[fw] += 1
        nfixed = len(f.params) if f.variadic else -1
        cmt = ' /* long double: %s */' % f.ld_encoding if f.ld_encoding else ''
        out.append('{"%s", "%s", %d},%s\n' % (f.sym, f.encoding, nfixed, cmt))

    with open(a.o, 'w') as fp:
        fp.write('/* Generated by tools/gen_csigs.py -- do not edit.\n'
                 ' * Regenerate:  python3 tools/gen_csigs.py -o src/csigs.inc\n'
                 ' *\n'
                 ' * Exported, non-inline C functions whose prototype has a struct/union\n'
                 ' * by value, a variadic parameter list, a long double, a vector or a\n'
                 ' * _Complex type: the bridge cannot use its generic register mapping.\n'
                 ' * Fields: { symbol (no leading underscore; the arm64 asm label when the\n'
                 ' *           header has one), @encode-style signature (return type first,\n'
                 ' *           then each parameter, arm64 view), number of fixed parameters if\n'
                 ' *           variadic else -1 }\n'
                 ' * Encoding notes: long double is "d" (64-bit on arm64); BOOL is "B";\n'
                 ' * leading qualifiers (r n N o O R V) are dropped from each top-level type;\n'
                 ' * vectors are ![N<elem>] (simd_float4 = ![4f], a 3-element vector is\n'
                 ' * stored as 4); _Float16 is "h"; _Complex double is "jd". A va_list parameter (a char *\n'
                 ' * on arm64, a pointer to a __va_list_tag on x86_64) is "^{va_list=}",\n'
                 ' * and functions taking one are included. Pointers to structs are\n'
                 ' * abbreviated to ^{Name=}; anonymous structs are {?=...} as @encode gives.\n'
                 ' * Entries with a long double anywhere (also behind a pointer) carry a\n'
                 ' * trailing comment repeating the signature with each long double as\n'
                 ' * "D", e.g. nexttowardf "ffd" is float(float, long double): "ffD".\n'
                 ' * Entries are sorted by strcmp() of the symbol, so bsearch() works.\n'
                 ' *\n'
                 ' * %d entries:\n' % len(out))
        for fw, n in sorted(per_fw.items(), key=lambda x: (-x[1], x[0])):
            fp.write(' *   %-36s %5d\n' % (fw, n))
        fp.write(' */\n')
        fp.writelines(out)
    log('wrote', len(out), 'entries to', a.o)
    for fw, n in sorted(per_fw.items(), key=lambda x: (-x[1], x[0])):
        log('  %-36s %5d' % (fw, n))
    if a.simple:
        write_simple(a.simple, simple, ok)
    if not a.keep_temp:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)
    else:
        log('temp dir:', tmpdir)


if __name__ == '__main__':
    main()
