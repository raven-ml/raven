# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Checks raven's library C against its contract, docs/dev/c.md.

The libraries are those of each package's lib/. C elsewhere in the tree
is a test's, a bench's or an example's, or is in NOT_LIBRARY_C with its
reason; the check stops on any other.

Each object of each library's stubs is compiled as dune compiles it, with
-ffreestanding -nostdinc against the compiler's own headers, OCaml's and
ocaml-solo5's nolibc and OpenLibm headers, the OS names undefined and an
undeclared function an error. Each header of nolibc's and OpenLibm's that
the library's own C includes must be one docs/dev/c.md lists. Each
object's undefined symbols must be in the contract's list (read from
docs/dev/c.md and OpenLibm's openlibm_math.h), defined by OCaml's runtime
or by the C of the library and of the raven libraries it depends on, or a
symbol the contract tolerates. An object that does not compile is read in
dune's build of it instead, for OCaml's and raven's symbols and the
functions nolibc stubs to abort or fail. No object may have a constructor
section, and no conditional of a library's sources may test what the
contract forbids. Each library's bytecode archive must
find every primitive it declares in that C or in OCaml's runtime, as a
bytecode link would.

Run it from the root of the tree, with OCaml's tools on PATH, after
fetching ocaml-solo5 at the revision SOLO5_REV of the c-contract job in
.github/workflows/ci.yml:

  curl -sSfL https://github.com/mirage/ocaml-solo5/archive/<rev>.tar.gz \\
    | tar -xz -C /tmp
  uv run .github/c_contract.py --cc gcc-14 /tmp/ocaml-solo5-<rev>

It builds the libraries' stub and bytecode archives with dune first, and
writes its objects under _c_contract. --lists prints the lists below as
the run found them. On a host other than Linux, give a Clang, its nm and
objdump, for Linux on the host's architecture, whose flags dune's probes
chose. Such a run notes without failing the names that Clang's wording or
the host's own build explain:

  uv run .github/c_contract.py --cc clang --nm llvm-nm \\
    --objdump llvm-objdump --target aarch64-unknown-linux-gnu \\
    /tmp/ocaml-solo5-<rev>
"""

import argparse
import concurrent.futures
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

# What each library's C breaks of the contract today. Each name is one of:
# a symbol the C refers to outside the contract, an undeclared identifier,
# a missing header in <>, a forbidden test (_MSC_VER, __has_include...),
# "constructor", or a source file whose compile errors name nothing. A diff
# that fixes a break deletes its name, and the entry with its last; the
# check fails on a name it finds that is not listed and on a listed name it
# no longer finds. The lists are what GCC 14 on Linux, the CI job's, finds.
COMPILE_FAILS = {
    "munin": "<fcntl.h> <sys/file.h> caml_uerror getpid strcpy",
    "munin.sys": (
        "<time.h> CLOCK_MONOTONIC _SC_NPROCESSORS_ONLN clock_gettime "
        "getloadavg"
    ),
    "nx.array": "qsort",
    "nx.cpu": (
        "PTHREAD_ONCE_INIT Y _Complex _MSC_VER constructor "
        "pthread_cond_broadcast pthread_cond_wait pthread_key_create "
        "pthread_key_t pthread_once pthread_once_t pthread_setspecific"
    ),
    "nx.io": (
        "<fcntl.h> ENOTSUP ENOTTY O_CLOEXEC caml_unix_check_path "
        "caml_unix_error close fsync open rename"
    ),
    "quill.runner": "qsort",
    "rig": (
        "<dlfcn.h> <sched.h> <time.h> PTHREAD_ONCE_INIT _MSC_VER "
        "pthread_atfork pthread_cond_broadcast pthread_mutex_trylock "
        "pthread_once pthread_once_t sched_yield strdup strerror"
    ),
    "rig.amd.amdgpu": "caml_unix_error",
    "rig.cuda": "<dlfcn.h> <fcntl.h> fcntl",
    "rig.disk": (
        "<fcntl.h> <sys/mman.h> <sys/stat.h> <time.h> EIO MS_SYNC O_CLOEXEC "
        "O_NONBLOCK POSIX_FADV_WILLNEED PTHREAD_ONCE_INIT caml_unix_error "
        "close fstat fsync ftruncate msync nanosleep open posix_fadvise pread "
        "pthread_atfork pthread_once pthread_once_t pwrite unlink"
    ),
    "rig.edge": "<time.h>",
    "rig.metal": "<sched.h> <time.h> pthread_cond_broadcast pthread_cond_wait",
    "rig.mlx5": "<sys/mman.h> caml_unix_error mmap munmap",
    "rig.nv.nvidia": "caml_unix_error",
    "rig.pci": (
        "<fcntl.h> <sys/file.h> caml_uerror caml_unix_error close fcntl open"
    ),
    "rig.pool": (
        "<sched.h> <signal.h> PTHREAD_ONCE_INIT SIGABRT SIGBUS SIGILL SIGSEGV "
        "SIGSYS SIGTRAP _SC_NPROCESSORS_ONLN fclose fgets fopen "
        "pthread_atfork pthread_attr_destroy pthread_attr_init "
        "pthread_attr_setstacksize pthread_cond_signal pthread_cond_wait "
        "pthread_create pthread_mutex_trylock pthread_once pthread_once_t "
        "pthread_sigmask sigdelset sigfillset sscanf strrchr vfscanf"
    ),
    "rig.remote": (
        "<sys/socket.h> fcntl getpid pthread_cond_broadcast pthread_sigmask "
        "sigwait"
    ),
    "rig.remote.proxy": (
        "<sys/socket.h> caml_uerror close fcntl getpid pthread_attr_init "
        "pthread_cond_broadcast pthread_cond_signal pthread_cond_wait "
        "pthread_create"
    ),
    "tolk": (
        "<fcntl.h> <signal.h> <spawn.h> <sys/socket.h> PTHREAD_ONCE_INIT "
        "SIGABRT SIGBUS SIGILL SIGSEGV SIGSYS SIGTRAP caml_uerror "
        "caml_unix_check_path caml_unix_cstringvect "
        "caml_unix_cstringvect_free caml_unix_error close fcntl open "
        "pthread_once pthread_once_t pthread_sigmask rename sigaddset "
        "sigdelset sigemptyset sigfillset sigismember strerror"
    ),
}

# Primitives each library's bytecode declares and its C does not define.
PRIMITIVE_FAILS = {
    "rig.amd.amdgpu": "caml_rig_amd_amdgpu_alloc_byte",
}

# Primitives that the program linking a library defines, by design.
PROGRAM_PRIMITIVES = {
    # A runner links the C file Quill_runner.interfaces_c writes for it,
    # which defines this primitive with the runner's own data.
    "quill.runner.boot": "quill_runner_boot_data",
}

# C outside a package's lib/ that the contract does not cover, and why.
# The C of tests, benches and examples runs on the host that runs them.
NOT_LIBRARY_C = {
    "packages/rig/bin": "the rig program's C, which runs on the host that "
                        "runs the program",
}

# The symbols the contract tolerates beside the C library's: those the
# linker and the dynamic loader give position-independent code (the global
# offset table, _Thread_local's lookup) and arm64's outline atomics.
TOLERATED = re.compile(
    r"__tls_get_addr|_GLOBAL_OFFSET_TABLE_"
    r"|__aarch64_(cas|swp|ldadd|ldclr|ldeor|ldset)\d+_(relax|acq|rel|acq_rel)"
)

# Tests that no conditional of library C makes.
FORBIDDEN_TESTS = re.compile(
    r"\b(_MSC_VER|__has_include|__has_builtin|__unix__|__unix"
    r"|HAS_[A-Z0-9_]+)\b"
)
CONDITIONAL = re.compile(r"\s*#\s*(if|elif|ifdef|ifndef|elifdef|elifndef)\b")

# The sections that hold constructors: ELF's and Mach-O's.
CONSTRUCTORS = re.compile(r"\s(\.init_array|\.ctors|__mod_init_func)\b")

# Flags of dune's compile commands that the check drops: warnings stay
# warnings, the output goes to the check's directory.
DROPPED = {"-Werror", "-fdiagnostics-color=always"}

# The names a compile error carries: quoted (‘x’ for GCC, 'x' for Clang),
# or a header's path before a colon, as GCC writes a missing header. An
# error's name is the first it carries: a hint ("did you mean ‘y’") comes
# after it.
QUOTED = re.compile(r"[‘'\"]([^’'\"]+)[’'\"]")
IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
HEADER = re.compile(r"[\w./+-]+\.h")
BARE_HEADER = re.compile(r"\s([\w./+-]+\.h):")
# Lines of a source preprocessed with -dI: a line marker, which names the
# file the lines after it come from, and an #include directive.
MARKER = re.compile(r'# \d+ "([^"]*)"')
INCLUDE = re.compile(r'\s*#\s*include(?:_next)?\s*[<"]([^>"]+)[>"]')

# C's keywords, which an error quotes without naming what is missing.
# _Complex is not among them: an error that quotes it is about nolibc's
# macros I and complex, which expand to it.
KEYWORDS = set("""
    auto break case char const continue default do double else enum extern
    float for goto if inline int long register restrict return short signed
    sizeof static struct switch typedef union unsigned void volatile while
    _Alignas _Alignof _Atomic _Bool _Generic _Noreturn _Static_assert
    _Thread_local""".split())


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def die(msg):
    sys.exit(f"c_contract: {msg}")


# Sexp, as dune rules prints it

def parse_sexp(text):
    """Parses dune's sexp output into nested lists of strings."""
    tokens = re.findall(r'\(|\)|"(?:[^"\\]|\\.)*"|[^\s()";]+', text)
    stack = [[]]
    for t in tokens:
        if t == "(":
            stack.append([])
        elif t == ")":
            done = stack.pop()
            stack[-1].append(done)
        elif t.startswith('"'):
            stack[-1].append(bytes(t[1:-1], "utf-8").decode("unicode_escape"))
        else:
            stack[-1].append(t)
    return stack[0]


def field(rule, name):
    for item in rule:
        if isinstance(item, list) and item and item[0] == name:
            return item[1:]
    return None


def atoms(sexp):
    """Yields every atom below sexp."""
    if isinstance(sexp, str):
        yield sexp
        return
    for x in sexp:
        yield from atoms(x)


def find_run(action):
    """Returns (dir, argv) of an action (chdir dir (run argv...))."""
    if not isinstance(action, list) or not action:
        return None
    if action[0] == "chdir":
        inner = find_run(action[2])
        return (action[1], inner[1]) if inner else None
    if action[0] == "run":
        return (".", action[1:])
    return None


def dune_rules(targets):
    r = run(["dune", "rules", *targets])
    if r.returncode != 0:
        die(f"dune rules failed:\n{r.stderr}")
    return parse_sexp(r.stdout)


# Libraries

HOST_ONLY = re.compile(r"(packages|contrib)/[^/]+/(test|bench|examples)(/|$)")
LIBRARY_DIR = re.compile(r"(packages|contrib)/[^/]+/lib(/|$)")
FORMS = re.compile(r"\((foreign_stubs|foreign_archives|extra_objects)\b")


def stanzas(root):
    """Yields (dir, kind, name, public_name, forms) for every stanza of the
    tree's dune files that names itself, forms being the fields that give
    it C (foreign_stubs, foreign_archives, extra_objects)."""
    r = run(["git", "ls-files", ":(glob)**/dune"], cwd=root)
    if r.returncode != 0:
        die(f"git ls-files failed:\n{r.stderr}")
    for dune in r.stdout.split():
        text = (root / dune).read_text()
        for stanza in re.split(r"^\(", text, flags=re.M)[1:]:
            kind = re.match(r"[\w-]+", stanza)
            name = re.search(r"\(names?\s+\(?([\w.]+)", stanza)
            if not kind or not name:
                continue
            public = re.search(r"\(public_names?\s+\(?([\w.]+)", stanza)
            yield (str(Path(dune).parent), kind[0], name[1],
                   public[1] if public else None,
                   {m[1] for m in FORMS.finditer(stanza)})


def libraries(root):
    """Returns {name: (dir, dune_name, has_c)} for the libraries of each
    package's lib/, by public name or, for a private one, by name. Dies on
    C elsewhere that the check does not know."""
    libs, seen = {}, set()
    for d, kind, name, public, forms in stanzas(root):
        if LIBRARY_DIR.match(d) and kind == "library":
            if forms - {"foreign_stubs"}:
                die(f"the library {name} of {d}/dune gives C through "
                    f"{' and '.join(sorted(forms))}: the check reads "
                    "foreign_stubs alone")
            libs[public or name] = (Path(d), name, bool(forms))
            continue
        if not forms or HOST_ONLY.match(d):
            continue
        if LIBRARY_DIR.match(d):
            die(f"the {kind} {name} of {d}/dune has C: library C lives in "
                "libraries")
        if d not in NOT_LIBRARY_C:
            die(f"the {kind} {name} of {d}/dune has C the check does not "
                "know: library C lives in a package's lib/; other C goes in "
                "NOT_LIBRARY_C with the reason the contract does not cover it")
        seen.add(d)
    for d in NOT_LIBRARY_C.keys() - seen:
        die(f"{d} is in NOT_LIBRARY_C but has no C: delete its entry")
    return libs


def package_of(libs, lib):
    return libs[lib][0].parts[1]


def requirements(libs):
    """Returns {lib: the raven libraries lib depends on, at any depth}, as
    dune describes the workspace."""
    r = run(["dune", "describe", "workspace", "--lang", "0.1"])
    if r.returncode != 0:
        die(f"dune describe failed:\n{r.stderr}")
    build = Path("_build/default")
    name, requires, uid_of = {}, {}, {}
    for item in parse_sexp(r.stdout)[0]:
        if not (isinstance(item, list) and item[:1] == ["library"]):
            continue
        entry = {f[0]: f[1:] for f in item[1] if isinstance(f, list) and f}
        uid = entry["uid"][0]
        name[uid] = entry["name"][0]
        requires[uid] = entry["requires"][0] if entry["requires"] else []
        source = Path(entry["source_dir"][0])
        if source.is_relative_to(build):
            uid_of[source.relative_to(build), name[uid]] = uid
    closure = {}
    for lib, (d, _, _) in libs.items():
        if (d, lib) not in uid_of:
            die(f"dune describes no library {lib} in {d}")
        todo, deps = [uid_of[d, lib]], set()
        while todo:
            for u in requires[todo.pop()]:
                if name[u] not in deps:
                    deps.add(name[u])
                    todo.append(u)
        closure[lib] = deps & libs.keys()
    return closure


# C sources

COMMENT_OR_LITERAL = re.compile(
    r"/\*.*?\*/|//[^\n]*|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'", re.S)


def logical_lines(text):
    """Yields (number, line) for each line of C as the preprocessor reads
    it: comments blanked, a line ending in a backslash joined to the next,
    numbered by its first line."""
    def blank(m):
        if m[0][0] in "\"'":
            return m[0]
        return " " + "\n" * m[0].count("\n")
    lines = COMMENT_OR_LITERAL.sub(blank, text).split("\n")
    i = 0
    while i < len(lines):
        start, line = i + 1, lines[i]
        while line.endswith("\\") and i + 1 < len(lines):
            i += 1
            line = line[:-1] + " " + lines[i]
        yield start, line
        i += 1


def forbidden(path):
    """Yields (name, where) for each forbidden test of a source's
    conditionals."""
    for i, line in logical_lines(path.read_text(errors="replace")):
        if CONDITIONAL.match(line):
            for m in FORBIDDEN_TESTS.finditer(line):
                yield m[1], f"{path.name}:{i}: {' '.join(line.split())}"


# Contract

def contract_names(root, solo5):
    """The C library names the contract allows: the list in docs/dev/c.md,
    the functions OpenLibm's openlibm_math.h declares, and those its macros
    call, such as isnan for a double."""
    doc = (root / "docs/dev/c.md").read_text()
    section = doc.split("### The C library", 1)
    if len(section) < 2:
        die("docs/dev/c.md has no section 'The C library'")
    block = re.search(r"```\n(.*?)```", section[1], flags=re.S)
    if not block:
        die("docs/dev/c.md's section 'The C library' has no list")
    names = set(re.sub(r"<[^>]*>", " ", block[1]).split())

    # A declaration starts its line: a type, then the name and its
    # parameters. A function-like macro's body names the functions it
    # calls.
    decl = re.compile(
        r"\s*(?:OLM_DLLEXPORT\s+)?(?:(?:const|unsigned|signed|long|short"
        r"|int|float|double|char|void|_Bool)\s+)+\**\s*([a-z_]\w*)\s*\(")
    macro = re.compile(r"\s*#\s*define\s+\w+\(([^)]*)\)(.*)")
    call = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
    math = (solo5 / "openlibm/include/openlibm_math.h").read_text()
    for _, line in logical_lines(math):
        m = macro.match(line)
        if m:
            params = set(re.findall(r"\w+", m[1]))
            names |= set(call.findall(m[2])) - params - {"sizeof"}
            continue
        m = decl.match(line)
        if m:
            names.add(m[1])
    return names


def contract_headers(root):
    """The headers the contract allows: those of the list in the section
    'Headers' of docs/dev/c.md, those of the list in 'The C library', and
    <math.h>, whose functions the latter names by OpenLibm's header."""
    doc = (root / "docs/dev/c.md").read_text()
    section = doc.split("### Headers\n", 1)
    if len(section) < 2:
        die("docs/dev/c.md has no section 'Headers'")
    bullets = section[1].strip().split("\n\n", 1)[0]
    block = doc.split("### The C library", 1)[1]
    block = re.search(r"```\n(.*?)```", block, flags=re.S)[1]
    header = re.compile(r"<([\w./]+\.h)>")
    return {*header.findall(bullets), *header.findall(block), "math.h"}


def libc_headers(pre, cwd, dirs, raven):
    """Yields (header, includer) for each #include in raven's C, read from
    its preprocessed text pre, of a header that the compile finds in one
    of dirs, nolibc's and OpenLibm's, before the compiler's own."""
    current = None
    for line in pre.read_text(errors="replace").splitlines():
        m = MARKER.match(line)
        if m:
            current = Path(os.path.normpath(cwd / m[1]))
            continue
        m = INCLUDE.match(line)
        if not (m and current and raven(current)):
            continue
        if (current.parent / m[1]).is_file():
            continue
        found = next((d for d in dirs if (d / m[1]).is_file()), None)
        if found and found != dirs[0]:
            yield m[1], current


def nolibc_stubs(solo5):
    """The functions nolibc declares and defines to abort or fail, from its
    stubs.c: STUB_ABORT(f), STUB_WARN_ONCE(type, f, ret) and
    STUB_IGNORE(type, f, ret)."""
    text = (solo5 / "nolibc/stubs.c").read_text()
    stub = re.compile(r"^STUB_(?:ABORT\((\w+)\)|\w+\([^,]+,\s*(\w+)\s*,)",
                      re.M)
    names = {a or b for a, b in stub.findall(text)}
    if not names:
        die("nolibc's stubs.c defines no stub the check can read")
    return names


# Compiling

def compiler_include(cc):
    """The compiler's own header directory (stddef.h, immintrin.h...)."""
    r = run([cc, "-print-resource-dir"])
    if r.returncode == 0 and (Path(r.stdout.strip()) / "include").is_dir():
        return str(Path(r.stdout.strip()) / "include")
    r = run([cc, "-print-file-name=include"])
    if r.returncode == 0 and Path(r.stdout.strip()).is_dir():
        return r.stdout.strip()
    die(f"cannot find {cc}'s own headers")


def is_clang(cc):
    return "clang" in run([cc, "--version"]).stdout


def compiler_flags(cc, args, solo5):
    """The flags that make a compile freestanding against nolibc."""
    target = [f"--target={args.target}"] if args.target else []
    # Clang stops at 20 errors unless told otherwise; GCC never does.
    limit = ["-ferror-limit=0"] if is_clang(cc) else []
    nolibc = solo5 / "nolibc/include"
    return [
        *target, *limit,
        "-ffreestanding", "-nostdinc", "-fno-stack-protector",
        "-isystem", compiler_include(cc),
        "-isystem", str(nolibc),
        "-isystem", str(solo5 / "openlibm/include"),
        "-isystem", str(solo5 / "openlibm/src"),
        "-include", str(nolibc / "_solo5/overrides.h"),
        "-U__unix__", "-U__unix", "-Uunix",
        "-Werror=implicit-function-declaration",
        # An undeclared function returns int, and the conversion of that
        # int would repeat each error.
        "-Wno-int-conversion",
    ]


def freestanding_argv(argv, cc, flags, out):
    rest = []
    skip = False
    for a in argv[1:]:
        if skip:
            skip = False
            continue
        if a == "-o":
            skip = True
            continue
        if a in DROPPED:
            continue
        rest.append(a)
    return [cc, *rest, *flags, "-o", str(out)]


def compile_one(job):
    cwd, argv, out = job
    r = run(argv, cwd=cwd)
    out.with_suffix(".log").write_text(r.stderr)
    errors = [l for l in r.stderr.splitlines() if "error:" in l]
    # The source preprocessed with its #include directives kept, each after
    # a line marker naming the file that holds it: a header already
    # included is skipped, but its directive is still written.
    # A missing header stops it, but what it read before is written out.
    pre = out.with_suffix(".i")
    pre.write_text(run([*argv[:-2], "-E", "-dI"], cwd=cwd).stdout)
    return out, r.returncode == 0, errors, cwd, pre


def error_name(line):
    """The name a compile error carries, a header written <path>, or
    None."""
    message = line.split("error:", 1)[1]
    for quoted in QUOTED.findall(message):
        if IDENTIFIER.fullmatch(quoted) and quoted not in KEYWORDS:
            return quoted
        if HEADER.fullmatch(quoted):
            return f"<{quoted}>"
    bare = BARE_HEADER.search(message)
    return f"<{bare[1]}>" if bare else None


def error_names(source, errors):
    """The names an object's compile errors carry, each with its lines. An
    object whose errors carry none is named by its source file."""
    names = {}
    for line in errors:
        name = error_name(line)
        if name:
            names.setdefault(name, []).append(line)
    return names or {Path(source).name: errors or ["does not compile"]}


def symbols(nm, obj):
    """Returns (defined, undefined) global symbols of an object."""
    r = run([nm, "-P", "-g", str(obj)])
    if r.returncode != 0:
        die(f"{nm} failed on {obj}:\n{r.stderr}")
    defined, undefined = set(), set()
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        name, kind = parts[0], parts[1]
        (undefined if kind in "Uw" else defined).add(name)
    return defined, undefined


def host_symbols(nm, obj):
    """Returns (defined, undefined) global symbols of an object of the host,
    by their C names: Mach-O prefixes each with an underscore."""
    defined, undefined = symbols(nm, obj)
    if sys.platform != "darwin":
        return defined, undefined
    return ({d[1:] for d in defined if d.startswith("_")},
            {u[1:] for u in undefined if u.startswith("_")})


def host_name(name, stubs):
    """The function a host's symbol stands for, among stubs: glibc's
    fortified __strcpy_chk for strcpy, its ISO __isoc23_sscanf and
    __isoc99_sscanf for sscanf, its 64-bit fcntl64 for fcntl. These
    aliases cover the differences between glibc's versions."""
    m = re.fullmatch(r"__(\w+)_chk|__isoc(?:99|23)_(\w+)", name)
    if m:
        return m[1] or m[2]
    if name.endswith("64") and name not in stubs and name[:-2] in stubs:
        return name[:-2]
    return name


def has_constructor(objdump, obj):
    r = run([objdump, "-h", str(obj)])
    if r.returncode != 0:
        die(f"{objdump} failed on {obj}:\n{r.stderr}")
    return CONSTRUCTORS.search(r.stdout) is not None


# Primitives

def primitives(cma):
    """The C primitives a bytecode archive's modules declare."""
    r = run(["ocamlobjinfo", str(cma)])
    if r.returncode != 0:
        die(f"ocamlobjinfo failed on {cma}:\n{r.stderr}")
    prims, inside = set(), False
    for line in r.stdout.splitlines():
        if line.startswith("Primitives declared in this module:"):
            inside = True
        elif inside and line.startswith("\t"):
            if not line.strip().startswith("%"):
                prims.add(line.strip())
        else:
            inside = False
    return prims


def ocaml_where():
    return Path(run(["ocamlc", "-where"]).stdout.strip())


def runtime_symbols(nm):
    """The symbols OCaml's native and bytecode runtimes define."""
    defined = set()
    for lib in ("libasmrun.a", "libcamlrun.a"):
        defined |= host_symbols(nm, ocaml_where() / lib)[0]
    return defined


def runtime_primitives():
    """The primitives of OCaml's bytecode runtime."""
    r = run(["ocamlrun", "-p"])
    if r.returncode != 0:
        die(f"ocamlrun -p failed:\n{r.stderr}")
    return set(r.stdout.split())


# Report

def compare(lib, check, table, found, verbose, soft=None):
    """Prints one check of lib against its entry in table; returns whether
    they disagree. found maps each name to the lines that show it. The
    lists are those of GCC on Linux. Another run gives soft, the names it
    may find beyond them: Clang words follow-on errors differently, and
    another host's build of an object that fails takes that host's
    branches. Such a run notes those names, and the listed names it does
    not find, without failing."""
    listed = set(globals()[table].get(lib, "").split())
    new = sorted(set(found) - listed)
    gone = sorted(listed - set(found))
    where = f'the entry "{lib}" of {table} in .github/c_contract.py'
    if not found and not listed:
        print(f"  {lib}: {check}: ok")
        return False
    extra = [n for n in new if soft is not None and n in soft]
    if extra:
        print(f"  {lib}: {check}: finds {' '.join(extra)}, beyond GCC on "
              "Linux")
        new = [n for n in new if n not in extra]
    if new:
        print(f"  {lib}: {check}: FAILS on {' '.join(new)}")
    if gone and not found:
        print(f"  {lib}: {check}: passes: delete {where}")
    elif gone and soft is not None:
        print(f"  {lib}: {check}: does not find {' '.join(gone)}, which "
              "GCC on Linux finds")
        gone = []
    elif gone:
        print(f"  {lib}: {check}: no longer fails on {' '.join(gone)}: "
              f"delete them from {where}")
    if not new and not gone:
        print(f"  {lib}: {check}: fails, as listed")
    for name in sorted(found):
        if verbose or name in new:
            for line in found[name]:
                print(f"    {name}: {line}")
    return bool(new or gone)


def print_lists(libs, problems, missing):
    """Prints the lists of failures as this run found them, as the script
    writes them."""
    for table, found in (("COMPILE_FAILS", problems),
                         ("PRIMITIVE_FAILS", missing)):
        print(f"\n{table} = {{")
        for lib in sorted(libs):
            names = " ".join(sorted(found.get(lib, ())))
            if not names:
                continue
            line = f'    "{lib}": "{names}",'
            if len(line) <= 79:
                print(line)
                continue
            print(f'    "{lib}": (')
            parts = textwrap.wrap(names, 68)
            for i, part in enumerate(parts):
                end = "" if i == len(parts) - 1 else " "
                print(f'        "{part}{end}"')
            print("    ),")
        print("}")


# Main

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("solo5", type=Path, help="ocaml-solo5's source tree")
    p.add_argument("--cc", help="C compiler (default: dune's)")
    p.add_argument("--nm", default="nm", help="nm for the check's objects")
    p.add_argument("--objdump", default="objdump",
                   help="objdump for the check's objects")
    p.add_argument("--host-nm", default="nm", help="nm for the host's objects")
    p.add_argument("--host-objdump", default="objdump",
                   help="objdump for the host's objects")
    p.add_argument("--target", help="target triple passed to the compiler")
    p.add_argument("--out", type=Path, default=Path("_c_contract"),
                   help="directory for the objects (default: _c_contract)")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="print every finding, listed ones included")
    p.add_argument("--lists", action="store_true",
                   help="print the lists of failures as this run found them")
    args = p.parse_args()

    root = Path.cwd().resolve()
    build = Path(os.environ.get("DUNE_BUILD_DIR", "_build")) / "default"
    solo5 = args.solo5.resolve()
    if not (solo5 / "nolibc/include/_solo5/overrides.h").is_file():
        die(f"{solo5} is not ocaml-solo5's source tree")
    allowed = contract_names(root, solo5)
    headers = contract_headers(root)
    libs = libraries(root)
    for table in (COMPILE_FAILS, PRIMITIVE_FAILS, PROGRAM_PRIMITIVES):
        for listed in table:
            if listed not in libs:
                die(f"{listed} is listed but is no library")

    def archive(lib):
        d, name, _ = libs[lib]
        return str(build / d / f"lib{name}_stubs.a")

    def cma(lib):
        d, name, _ = libs[lib]
        return str(build / d / f"{name}.cma")

    stubbed = [l for l, (_, _, c) in libs.items() if c]
    targets = [archive(l) for l in stubbed] + [cma(l) for l in libs]
    print(f"building {len(targets)} archives", flush=True)
    if subprocess.run(["dune", "build", *targets]).returncode != 0:
        die("dune build failed")
    deps = requirements(libs)

    # The objects of each archive, then each object's compile command and
    # the raven sources it reads.
    objects = {}
    for rule in dune_rules([archive(l) for l in stubbed]):
        out = list(atoms(field(rule, "targets")))
        for lib in stubbed:
            if archive(lib) in out:
                objects[lib] = [f for f in atoms(field(rule, "deps"))
                                if f.endswith(".o")]
    for lib in stubbed:
        if not objects.get(lib):
            die(f"no objects found for {lib}'s stubs")
    commands, sources = {}, set()
    own = [str(build / top) for top in ("packages", "contrib")]
    for rule in dune_rules([o for objs in objects.values() for o in objs]):
        out = [t for t in atoms(field(rule, "targets")) if t.endswith(".o")]
        found = find_run(field(rule, "action")[0])
        if len(out) == 1 and found:
            commands[out[0]] = found
            sources |= {f for f in atoms(field(rule, "deps"))
                        if f.startswith(tuple(own))
                        and f.endswith((".c", ".h"))}

    jobs, owner = [], {}
    out_dir = args.out.resolve()
    cc = args.cc or commands[objects[stubbed[0]][0]][1][0]
    flags = compiler_flags(cc, args, solo5)
    for lib, objs in objects.items():
        for o in objs:
            if o not in commands:
                die(f"no compile command for {o}")
            cwd, argv = commands[o]
            dest = out_dir / o
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.unlink(missing_ok=True)
            argv = freestanding_argv(argv, cc, flags, dest)
            jobs.append((root / cwd, argv, dest))
            owner[dest] = (lib, o)

    print(f"compiling {len(jobs)} objects with {cc}", flush=True)
    workers = min(8, os.cpu_count() or 1)
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(compile_one, jobs))

    # Each library's findings: name -> lines that show it. An object that
    # does not compile counts with dune's own build of it: its constructors,
    # the symbols it defines, and the symbols it refers to that its compile
    # errors cannot show: OCaml's, raven's, and those nolibc declares but
    # stubs to abort or fail. firm holds the names any run finds alike,
    # whatever its compiler and host.
    problems = {lib: {} for lib in libs}
    firm = {lib: set() for lib in libs}

    def note(lib, name, line, certain=True):
        problems[lib].setdefault(name, []).append(line)
        if certain:
            firm[lib].add(name)

    # A source's forbidden tests count for the library whose directory
    # holds it, once, however many libraries read it.
    def home(source):
        d = Path(source).relative_to(build).parent
        homes = [l for l, (ld, _, _) in libs.items()
                 if d == ld or ld in d.parents]
        return max(homes, key=lambda l: len(libs[l][0].parts), default=None)

    for src in sorted(sources):
        lib = home(src)
        if lib:
            for name, where in forbidden(root / Path(src).relative_to(build)):
                note(lib, name, where)

    defined = {lib: set() for lib in libs}
    undefined, host_undefined = {}, {}
    # Raven's own C, which includes headers itself: the build context's
    # copy of the tree, where dune compiles it. OCaml's headers, and those
    # of packages dune builds, lie outside it.
    context = (root / build).resolve()

    def raven(path):
        return path.is_relative_to(context)

    # Where the compile finds a C library's header: the compiler's own
    # headers come first.
    dirs = [Path(compiler_include(cc)), solo5 / "nolibc/include",
            solo5 / "openlibm/include", solo5 / "openlibm/src"]
    for out, ok, errors, cwd, pre in results:
        lib, o = owner[out]
        rel = str(out.relative_to(out_dir))
        source = (root / o).with_suffix(".c")
        # GCC stops at a missing header, Clang reads on.
        missing = any((error_name(l) or "").startswith("<") for l in errors)
        for name, includer in libc_headers(pre, cwd, dirs, raven):
            if name not in headers:
                note(lib, f"<{name}>",
                     f"{includer.relative_to(root)} includes <{name}>",
                     not missing)
        obj, objdump = (out, args.objdump) if ok else (root / o,
                                                       args.host_objdump)
        if has_constructor(objdump, obj):
            whose = "" if ok else "dune's build of "
            note(lib, "constructor", f"{whose}{rel}: has a constructor "
                 "section", certain=ok)
        if ok:
            d, undefined[out] = symbols(args.nm, out)
            defined[lib] |= d
            continue
        d, host_undefined[out] = host_symbols(args.host_nm, root / o)
        defined[lib] |= d
        for name, lines in error_names(source.name, errors).items():
            for line in lines:
                note(lib, name, f"{rel}: {line}")

    # A library's C may refer to the contract's names, OCaml's runtime, and
    # its own and its raven dependencies' C. unix's C is none of these.
    runtime = runtime_symbols(args.host_nm)
    raven = set().union(*defined.values())
    stubs = nolibc_stubs(solo5)
    reach = {lib: set().union(defined[lib], *(defined[d] for d in deps[lib]))
             for lib in libs}
    for out, names in [*undefined.items(), *host_undefined.items()]:
        lib, o = owner[out]
        hosted = out in host_undefined
        judged = names if not hosted else {
            n for n in (host_name(n, stubs) for n in names)
            if n.startswith("caml_") or n in raven or n in stubs}
        rel = out.relative_to(out_dir)
        for n in judged:
            if not (n in allowed or n in runtime or n in reach[lib]
                    or TOLERATED.fullmatch(n)):
                where = "dune's build of " if hosted else ""
                note(lib, n, f"{where}{rel}: refers to {n}", not hosted)
    for lib in problems:
        for lines in problems[lib].values():
            lines[:] = sorted(set(lines))

    shipped = runtime_primitives()
    missing = {}
    for lib in libs:
        by_design = set(PROGRAM_PRIMITIVES.get(lib, "").split())
        lacking = primitives(cma(lib)) - shipped - reach[lib] - by_design
        missing[lib] = {p: [f"{cma(lib)} declares {p}"] for p in lacking}

    if args.lists:
        print_lists(libs, problems, missing)
        return

    failed = False
    reference = not is_clang(cc) and sys.platform == "linux"
    by_package = {}
    for lib in sorted(libs):
        by_package.setdefault(package_of(libs, lib), []).append(lib)
    for package, members in sorted(by_package.items()):
        print(f"\n{package}")
        for lib in members:
            if libs[lib][2]:
                soft = None if reference else {
                    n for n in problems[lib]
                    if n.endswith(".c") or n not in firm[lib]}
                failed |= compare(lib, "C", "COMPILE_FAILS", problems[lib],
                                  args.verbose, soft)
            failed |= compare(lib, "primitives", "PRIMITIVE_FAILS",
                              missing[lib], args.verbose)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
