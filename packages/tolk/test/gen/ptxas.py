# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Fill the corpus of NVIDIA's instruction words with ptxas's.

    uv run packages/tolk/test/gen/ptxas.py [--check] [--ptxas PATH]

A line of the corpus is the 16 bytes of an instruction, a tab and its text. No
assembler reads these instructions, so this script compiles the kernels below,
in PTX, and writes the words that ptxas (default: ptxas on PATH) gives them for
sm_80 and sm_89. Their texts are the suite's: run with -u, it writes them and
drops the words that are of no row. With --check this script writes nothing and
fails if ptxas no longer gives a word of the corpus.

The words that pad the end of a kernel are left out.
"""

import argparse
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

TEST = Path(__file__).resolve().parent.parent
CORPUS = TEST / "renderer/nvidia/encodings.txt"
# Processors whose words are alike.
ARCHS = ("sm_80", "sm_89")

HEAD = """
.version 8.4
.target {arch}
.address_size 64
.visible .entry k(.param .u64 a, .param .u32 i, .param .u32 j, .param .f32 f,
                  .param .f32 g, .param .f64 d, .param .f64 e, .param .u64 l) {{
  .reg .b64 %rd<99>; .reg .b32 %r<99>; .reg .b16 %h<99>; .reg .f32 %f<99>;
  .reg .f64 %d<99>; .reg .pred %p<99>;
  .shared .align 16 .b8 group[4096]; .local .align 16 .b8 own[256];
  ld.param.u64 %rd0, [a]; ld.param.u64 %rd9, [l];
  ld.param.u32 %r8, [i]; ld.param.u32 %r9, [j];
  ld.param.f32 %f8, [f]; ld.param.f32 %f9, [g];
  ld.param.f64 %d8, [d]; ld.param.f64 %d9, [e];
  mov.u32 %r0, %tid.x; mov.u32 %r7, group; add.u32 %r7, %r7, %r0;
  mov.u32 %r6, own; and.b32 %r5, %r0, 15; add.u32 %r6, %r6, %r5;
"""

# Sources in registers: 1 to 4 of each type, read from memory.
TYPES = {"u32": ("r", 4), "u64": ("rd", 8), "f32": ("f", 4), "f64": ("d", 8),
         "u16": ("h", 2)}


def sources(type, count=3):
    reg, size = TYPES[type]
    return "".join(f"ld.global.{type} %{reg}{n}, [%rd0+{n * size}];\n"
                   for n in range(1, count + 1))


def computes(type, op, count=3, into=None):
    """A kernel that stores what [op] makes of the sources in register 5."""
    into = into or type
    return (sources(type, count) + op +
            f"st.global.{into} [%rd0], %{TYPES[into][0]}5;\n"
            f"st.global.{type} [%rd0+200], %{TYPES[type][0]}1;\n")


def chosen(type, op):
    """A kernel that chooses by the predicate that [op] makes."""
    return (sources(type) + op + "ld.global.u32 %r21, [%rd0+64];\n"
            "ld.global.u32 %r22, [%rd0+68];\n"
            "selp.b32 %r5, %r21, %r22, %p1; st.global.u32 [%rd0], %r5;\n")


def joined(type, op):
    """A kernel that chooses by the predicate that [op] makes of %p2. Another is
    held in p0, whose number is all zeros."""
    return ("ld.global.f64 %d1, [%rd0+80]; ld.global.f64 %d2, [%rd0+88];\n"
            "setp.geu.f64 %p3, %d1, %d2; setp.geu.f64 %p2, %d2, %d8;\n" +
            chosen(type, op) +
            "selp.b32 %r5, %r5, %r21, %p3; selp.b32 %r5, %r5, %r22, %p2;\n"
            "st.global.u32 [%rd0+4], %r5;\n")


def forms(type, op, constants):
    """[op] of registers, then with each constant in place of %b and %c."""
    reg = TYPES[type][0]
    yield op.format(b=f"%{reg}2", c=f"%{reg}3")
    for k in constants:
        yield op.format(b=k, c=f"%{reg}3")
        if "{c}" in op:
            yield op.format(b=f"%{reg}2", c=k)


def kernels():
    ints, longs = ("77", "%r8"), ("0x123456789", "%rd9")
    floats, doubles = ("0f40600000", "%f8"), ("0d400C000000000000", "%d8")
    for op in ("add.s32 %r5, %r1, {b};", "sub.s32 %r5, %r1, {b};",
               "mul.lo.u32 %r5, %r1, {b};", "mad.lo.u32 %r5, %r1, {b}, {c};",
               "and.b32 %r5, %r1, {b};", "xor.b32 %r5, %r1, {b};",
               "shl.b32 %r5, %r1, {b};", "shr.u32 %r5, %r1, {b};",
               "shr.s32 %r5, %r1, {b};", "sub.s32 %r5, {b}, %r1;"):
        for form in forms("u32", op, ints):
            yield computes("u32", form)
    for op in ("min.u32", "min.s32", "max.u32", "max.s32"):
        for form in forms("u32", op + " %r5, %r1, {b};", ints):
            yield computes("u32", form)
    yield computes("u32", "or.b32 %r5, %r1, %r2; and.b32 %r5, %r5, %r3;")
    yield computes("u32", "shl.b32 %r4, %r2, 3; shl.b32 %r5, %r1, 2;"
                   "xor.b32 %r5, %r5, %r4; sub.s32 %r5, %r5, %r3;")
    yield computes("u32", "neg.s32 %r5, %r1; sub.s32 %r5, %r5, %r2;")
    yield computes("u32", "shl.b32 %r5, %r1, 24; shr.s32 %r5, %r5, 24;")
    yield computes("u32", "bfe.s32 %r5, %r1, 0, 12;")
    yield computes("u32", "bfi.b32 %r5, %r1, %r2, 16, 16;")
    for sign in "us":
        for form in forms("u32", f"mul.wide.{sign}32 %rd5, %r1, {{b}};", ints):
            yield computes("u32", form, into="u64")
        yield computes("u32", "ld.global.u64 %rd2, [%rd0+32];" +
                       f"mad.wide.{sign}32 %rd5, %r1, %r2, %rd2;", into="u64")
        yield computes("u32", "ld.global.u64 %rd2, [%rd0+32];" +
                       f"mad.wide.{sign}32 %rd5, %r1, 24, %rd2;", into="u64")
        yield computes("u32", f"mul.wide.{sign}32 %rd2, %r1, 24;"
                       "add.s64 %rd5, %rd2, %rd9;", into="u64")
    for op in ("add.s64 %rd5, %rd1, {b};", "sub.s64 %rd5, %rd1, {b};",
               "shl.b64 %rd5, %rd1, {b};", "shr.u64 %rd5, %rd1, {b};",
               "shr.s64 %rd5, %rd1, {b};"):
        constants = ("5", "%r8") if "sh" in op else longs
        for form in forms("u64", op, constants):
            if "sh" in op:
                form = "cvt.u32.u64 %r2, %rd2;" + form.replace("%rd2;", "%r2;")
            yield computes("u64", form)
    for cmp in ("lt", "le", "gt", "ge", "eq", "ne"):
        for sign in "us":
            for form in forms("u32", f"setp.{cmp}.{sign}32 %p1, %r1, {{b}};",
                              ints):
                yield chosen("u32", form)
            for form in forms("u64", f"setp.{cmp}.{sign}64 %p1, %rd1, {{b}};",
                              longs):
                yield chosen("u64", form)
        for form in forms("f32", f"setp.{cmp}.f32 %p1, %f1, {{b}};", floats):
            yield chosen("f32", form)
        for form in forms("f64", f"setp.{cmp}.f64 %p1, %d1, {{b}};", doubles):
            yield chosen("f64", form)
        yield chosen("u16", f"setp.{cmp}.f16 %p1, %h1, %h2;")
    for form in forms("u32", "and.b32 %r4, %r1, {b}; setp.ne.u32 %p1, %r4, 0;",
                      ints):
        yield chosen("u32", form)
    for cmp in ("neu", "ltu", "geu"):
        yield chosen("f32", f"setp.{cmp}.f32 %p1, %f1, %f2;")
        yield chosen("f64", f"setp.{cmp}.f64 %p1, %d1, %d2;")
    for join in ("and", "or"):
        for type, constants in (("f32", floats), ("u32", ints), ("s32", ints)):
            of = "f32" if type == "f32" else "u32"
            reg = TYPES[of][0]
            for form in forms(of, f"setp.lt.{join}.{type} %p1, %{reg}1, {{b}},"
                              " %p2;", constants):
                yield joined(of, form)
    three = ("setp.lt.f32 %p2, %f1, %f2; setp.neu.f32 %p3, %f2, %f3;"
             "setp.gt.f32 %p4, %f1, %f3;")
    for source in ("%r2", "9", "%r8"):
        yield (sources("f32") + sources("u32") + three +
               "xor.pred %p1, %p2, %p3; or.pred %p5, %p3, %p4;"
               "and.pred %p1, %p1, %p5; or.pred %p5, %p2, %p4;"
               f"selp.b32 %r5, %r1, {source}, %p2;"
               f"selp.b32 %r5, %r5, {source}, %p3;"
               f"selp.b32 %r5, %r5, {source}, %p4;"
               f"selp.b32 %r5, %r5, {source}, %p5;"
               f"selp.b32 %r5, %r5, {source}, %p1; st.global.u32 [%rd0], %r5;")
    for op in ("add.f32 %f5, %f1, {b};", "sub.f32 %f5, %f1, {b};",
               "mul.f32 %f5, %f1, {b};", "fma.rn.f32 %f5, %f1, {b}, {c};",
               "neg.f32 %f7, %f3; fma.rn.f32 %f5, %f1, {b}, %f7;",
               "neg.f32 %f7, %f1; fma.rn.f32 %f5, %f7, {b}, {c};"):
        for form in forms("f32", op, floats):
            yield computes("f32", form)
    # What a thread does where a predicate holds, over one of its sources.
    for guard in ("@%p1", "@!%p1"):
        for op in ("add.f32 %f1, %f1, {b};", "sub.f32 %f1, %f1, {b};",
                   "mul.f32 %f1, %f1, {b};",
                   "fma.rn.f32 %f1, %f1, {b}, {c};"):
            for form in forms("f32", f"{guard} {op}", floats):
                yield computes("f32", "setp.lt.f32 %p1, %f1, %f3;"
                               f"{form} mov.f32 %f5, %f1;")
    for op in ("add.f64 %d5, %d1, {b};", "sub.f64 %d5, %d1, {b};",
               "mul.f64 %d5, %d1, {b};", "fma.rn.f64 %d5, %d1, {b}, {c};",
               "neg.f64 %d7, %d3; fma.rn.f64 %d5, %d1, {b}, %d7;",
               "neg.f64 %d7, %d1; fma.rn.f64 %d5, %d7, {b}, {c};"):
        for form in forms("f64", op, doubles):
            yield computes("f64", form)
    half = "mov.b16 %h8, 0x4248;"
    for op in ("add.f16 %h5, %h1, {b};", "sub.f16 %h5, %h1, {b};",
               "mul.f16 %h5, %h1, {b};", "fma.rn.f16 %h5, %h1, {b}, {c};",
               "neg.f16 %h7, %h3; fma.rn.f16 %h5, %h1, {b}, %h7;",
               "neg.f16 %h7, %h1; fma.rn.f16 %h5, %h7, {b}, {c};",
               "fma.rn.bf16 %h5, %h1, {b}, {c};"):
        for form in forms("u16", op, ("%h8",)):
            yield computes("u16", half + form)
    # Two lanes of 16 bits, a source of one scalar in both among them.
    both = "ld.global.u16 %h1, [%rd0+16]; mov.b32 %r4, {%h1, %h1};"
    for op in ("add.f16x2 %r5, %r1, {b};", "mul.f16x2 %r5, %r1, {b};",
               "fma.rn.f16x2 %r5, %r1, {b}, %r3;",
               "fma.rn.bf16x2 %r5, %r1, {b}, %r3;",
               "fma.rn.bf16x2 %r5, %r1, %r2, {b};"):
        for b in ("%r2", "%r4"):
            yield computes("u32", both + op.replace("{b}", b))
    yield computes("f32", "cvt.rn.bf16x2.f32 %r5, %f1, %f2;", into="u32")
    yield computes("f32", "cvt.rn.f16x2.f32 %r5, %f1, %f2;", into="u32")
    for op in ("ex2.approx.ftz.f32", "rcp.approx.ftz.f32",
               "rsqrt.approx.ftz.f32"):
        yield computes("f32", f"{op} %f5, %f1;")
    for op in ("rcp.approx.ftz.f64", "rsqrt.approx.ftz.f64"):
        yield computes("f64", f"{op} %d5, %d1;")
    for into in ("f32", "f64"):
        for source in ("u32", "s32", "u64", "s64"):
            size = source.replace("s", "u")
            reg = TYPES[size][0]
            yield computes(size, f"cvt.rn.{into}.{source} "
                           f"%{TYPES[into][0]}5, %{reg}1;", into=into)
            yield computes(into, f"cvt.rzi.{source}.{into} %{reg}5, "
                           f"%{TYPES[into][0]}1;", into=size)
        reg = TYPES[into][0]
        yield computes(into, f"cvt.rzi.{into}.{into} %{reg}5, %{reg}1;")
    yield computes("f64", "cvt.rn.f32.f64 %f5, %d1;", into="f32")
    yield computes("f32", "cvt.f64.f32 %d5, %f1;", into="f64")
    yield computes("f64", "cvt.rn.f16.f64 %h5, %d1;", into="u16")
    yield computes("u16", "cvt.f32.f16 %f5, %h1;", into="f32")
    yield computes("f32", "cvt.rn.f16.f32 %h5, %f1;", into="u16")
    yield computes("f32", "cvt.rn.bf16.f32 %h5, %f1;", into="u16")
    yield "".join(f"mov.u32 %r{n + 1}, %{name}.{axis};\n"
                  f"st.global.u32 [%rd0+{4 * n}], %r{n + 1};\n"
                  for n, (name, axis) in enumerate(
                      (name, axis) for name in ("tid", "ctaid")
                      for axis in "xyz"))
    yield from accesses()
    yield from places()
    yield from copies()
    yield from products((16, "f32", "f16"), (16, "f32", "bf16"),
                        (16, "f16", "f16"), (8, "f32", "f16"),
                        (8, "f16", "f16"), (8, "f32", "tf32"))
    yield ("mov.u32 %r1, 0; setp.lt.u32 %p1, %r0, %r8; @!%p1 bra END;\n"
           "LOOP: ld.global.u32 %r2, [%rd0]; add.u32 %r2, %r2, %r1;"
           "st.global.u32 [%rd0], %r2; add.u32 %r1, %r1, 3;"
           "setp.lt.u32 %p2, %r1, %r0; @%p2 bra LOOP; END:\n"
           "bar.sync 0; st.global.u32 [%rd0+8], %r0;")
    arm = ("{0}: ld.global.u32 %r2, [%rd0+{1}]; add.u32 %r2, %r2, %r1;"
           "st.global.u32 [%rd0+{1}], %r2; add.u32 %r1, %r1, %r2;"
           "setp.lt.u32 %p2, %r1, %r8; @%p2 bra {0};\n")
    yield ("mov.u32 %r1, 0; setp.lt.u32 %p1, %r0, %r8; @%p1 bra SECOND;\n" +
           arm.format("FIRST", 16) + "bra DONE;\n" +
           arm.format("SECOND", 32) + "DONE: st.global.u32 [%rd0], %r1;")


def accesses():
    """Loads and stores of every width and memory, with guards and without."""
    lanes = "{%f1, %f2, %f3, %f4}"
    values = {type: f"%{TYPES[wide][0]}1"
              for wide, types in (("u32", ("u8", "s8", "u16", "s16", "u32")),
                                  ("u64", ("u64",)))
              for type in types} | {"v4.f32": lanes}
    for memory, address in (("global", "%rd0"), ("shared", "%r7"),
                            ("local", "%r6")):
        for type, value in values.items():
            whole = type if type[0] == "v" or type == "u64" else "u32"
            for guard in ("", "@%p1 ", "@!%p1 "):
                start = ("setp.lt.u32 %p1, %r0, %r8; and.b32 %r7, %r7, 0xff0;"
                         "and.b32 %r6, %r6, 0xf0;"
                         f"ld.global.{whole} {value}, [%rd0+256];\n")
                yield (f"{start}{guard}ld.{memory}.{type} {value}, "
                       f"[{address}+48]; st.global.{whole} [%rd0], {value};")
                if type[0] != "s":
                    yield (f"{start}{guard}st.{memory}.{type} [{address}+16], "
                           f"{value}; ld.{memory}.u32 %r3, [{address}+32];"
                           "st.global.u32 [%rd0], %r3;")


def places():
    """Loads of the parameters from a place that the thread computes."""
    place = ("mov.b64 %rd1, a; and.b32 %r1, %r0, 1; shl.b32 %r1, %r1, 3;"
             "cvt.u64.u32 %rd2, %r1; add.u64 %rd1, %rd1, %rd2;")
    for type, value in (("u32", "%r5"), ("u64", "%rd5")):
        yield (f"{place} ld.param.{type} {value}, [%rd1+24];"
               f"st.global.{type} [%rd0], {value};")


def copies():
    for op in ("cp.async.cg.shared.global [%r7+32], [%rd0+48], 16",
               "cp.async.ca.shared.global [%r7+64], [%rd0+-24], 8"):
        copy = (f"{op}; {op}, %p1; @%p1 {op}; "
                "cp.async.wait_all; bar.sync 0;")
        yield (f"setp.lt.u32 %p1, %r0, %r8; {copy} {copy}"
               "ld.shared.u32 %r1, [%r7]; st.global.u32 [%rd0], %r1;")


def of_bytes():
    """The kernels on floats of 8 bits, which sm_80 has none of."""
    for factor in ("e4m3", "e5m2"):
        yield (f"ld.global.u16 %h1, [%rd0]; cvt.rn.f16x2.{factor}x2 %r1, %h1;"
               "mov.b32 {%h2, %h3}, %r1; cvt.f32.f16 %f1, %h2;"
               "st.global.f32 [%rd0], %f1;")


def products(*cores):
    for elements, out, factor in cores:
        registers = elements * (4 if factor == "tf32" else 2) // 8
        sizes = (registers, registers // 2, 4 if out == "f32" else 2)
        starts = (10, 20, 30)
        a, b, c = ("{" + ",".join(f"%r{at + n}" for n in range(size)) + "}"
                   for at, size in zip(starts, sizes))
        loads = "".join(f"ld.global.u32 %r{at + n}, [%rd0+{4 * (at + n)}];"
                        for at, size in zip(starts, sizes)
                        for n in range(size))
        stores = "".join(f"st.global.u32 [%rd0+{4 * n}], %r{30 + n};"
                         for n in range(sizes[2]))
        yield (f"{loads} mma.sync.aligned.m16n8k{elements}.row.col."
               f"{out}.{factor}.{factor}.{out} {c}, {a}, {b}, {c}; {stores}")


def words(cubin):
    """The words of the one kernel of an object."""
    shoff, = struct.unpack_from("<Q", cubin, 40)
    size, count, names = struct.unpack_from("<HHH", cubin, 58)
    sections = [struct.unpack_from("<IIQQQQ", cubin, shoff + i * size)
                for i in range(count)]
    strings = sections[names][4]
    text, = (s for s in sections if cubin.startswith(b".text.", strings + s[0]))
    return [cubin[at:at + 16]
            for at in range(text[4], text[4] + text[5], 16)]


def is_kept(word):
    return int.from_bytes(word, "little") >> 105 & 15 > 0


def compile(ptxas, arch, body):
    with tempfile.TemporaryDirectory() as tmp:
        source, out = Path(tmp) / "k.ptx", Path(tmp) / "k.cubin"
        source.write_text(f"{HEAD.format(arch=arch)}{body}  ret;\n}}\n")
        done = subprocess.run([ptxas, f"-arch={arch}", source, "-o", out],
                              capture_output=True, text=True)
        if done.returncode:
            sys.exit(f"{done.stdout}{done.stderr}{body}")
        return words(out.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--ptxas", default="ptxas")
    args = parser.parse_args()
    bodies = [(body, arch) for body in kernels() for arch in ARCHS]
    bodies += [(body, "sm_89") for body in of_bytes()]
    given = dict.fromkeys(w.hex() for body, arch in bodies
                          for w in compile(args.ptxas, arch, body)
                          if is_kept(w))
    old = CORPUS.read_text().splitlines() if CORPUS.exists() else []
    texts = dict(line.split("\t") for line in old)
    if args.check:
        stale = [word for word in texts if word not in given]
        if stale:
            sys.exit("ptxas gives no such words:\n" + "\n".join(stale))
        return
    CORPUS.write_text("".join(f"{w}\t{texts.get(w, '')}\n" for w in given))


if __name__ == "__main__":
    main()
