# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Fill the corpora of instruction encodings with LLVM's bytes.

    uv run packages/tolk/test/gen/assemble.py [--check] [--clang PATH]

A line of a corpus is an instruction's bytes, a tab and its text. The suite
that reads the corpus writes the texts: run with -u, it keeps the bytes of a
text the corpus holds and leaves a new one's empty. This script assembles every
text with Clang (default: clang on PATH), whose assembler is llvm-mc's, and
writes the bytes of each. With --check it writes nothing and fails if a line's
bytes are not Clang's.

A corpus is assembled whole, so that its jumps have distances: the label .L0
stands before its first line and .L1 after its last.
"""

import argparse
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

TEST = Path(__file__).resolve().parent.parent

SYMTAB = 2


def code_and_starts(elf):
    """The code of an object and the places of its symbols, in order."""
    shoff, = struct.unpack_from("<Q", elf, 40)
    size, count = struct.unpack_from("<HH", elf, 58)
    # Of each section: name, type, flags, address, offset and size.
    sections = [struct.unpack_from("<IIQQQQ", elf, shoff + i * size)
                for i in range(count)]
    table = next(s for s in sections if s[1] == SYMTAB)
    symbols = [struct.unpack_from("<IBBHQQ", elf, at)
               for at in range(table[4], table[4] + table[5], 24)]
    text = next(i for _, _, _, i, _, _ in symbols if 0 < i < count)
    offset, length = sections[text][4:6]
    starts = sorted({value for _, _, _, i, value, _ in symbols if i == text})
    return elf[offset:offset + length], starts


def assemble(clang, flags, lines):
    """The bytes of each line. A symbol marks where each starts."""
    source = ".L0:\n" + "".join(f"at{i}: {l}\n" for i, l in enumerate(lines))
    with tempfile.TemporaryDirectory() as tmp:
        obj = Path(tmp) / "corpus.o"
        subprocess.run([clang, *flags, "-c", "-x", "assembler", "-", "-o", obj],
                       input=source + ".L1:\n", text=True, check=True)
        code, starts = code_and_starts(obj.read_bytes())
    assert len(starts) == len(lines), "a line without bytes"
    return [code[a:b] for a, b in zip(starts, starts[1:] + [len(code)])]


def is_vex(line):
    return line.startswith("v")


def extends_rm(code):
    """Whether a VEX prefix of three bytes extends ModRM's rm."""
    return code[0] == 0xC4 and not code[1] & 0x20


def x86_encodings(clang, flags, lines):
    """The bytes of each line, its registers where its row has them.

    Where that register extends a VEX prefix to three bytes, Clang may shorten
    the prefix by moving it elsewhere. It encodes `vaddps ymm0, ymm1, ymm8` as
    `vaddps ymm0, ymm8, ymm1`, whose NaN may differ, and `vmovups ymm0, ymm8`
    by the opcode of a store. {vex3} forbids both.
    """
    written = assemble(clang, flags,
                       ["{vex3} " * is_vex(l) + l for l in lines])
    return assemble(clang, flags,
                    ["{vex3} " * (is_vex(l) and extends_rm(b)) + l
                     for l, b in zip(lines, written)])


# Each corpus, with what assembles its lines and the arguments that name its
# instructions to Clang.
CORPORA = {
    "renderer/x86/encodings.txt": (x86_encodings,
                                   ["--target=x86_64-linux-gnu",
                                    "-march=x86-64-v3", "-masm=intel"]),
    "renderer/arm64/encodings.txt": (assemble,
                                     ["--target=aarch64-linux-gnu",
                                      "-march=armv8-a+fp16"]),
    "renderer/riscv64/encodings.txt": (assemble,
                                       ["--target=riscv64-linux-gnu",
                                        "-mno-relax",
                                        "-march=rv64imafdv_zba_zbb_zfh_zvfh"]),
    "renderer/amd/encodings.txt": (assemble,
                                   ["--target=amdgcn-amd-amdhsa",
                                    "-mcpu=gfx1201"]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--clang", default="clang")
    args = parser.parse_args()
    stale = False
    for name, (encodings, flags) in CORPORA.items():
        path = TEST / name
        old = path.read_text()
        lines = [l.split("\t")[1] for l in old.splitlines()]
        codes = encodings(args.clang, flags, lines)
        new = "".join(f"{c.hex()}\t{l}\n" for c, l in zip(codes, lines))
        if new == old:
            continue
        stale = True
        for a, b in zip(old.splitlines(), new.splitlines()):
            if a != b and a[0] != "\t":
                print(f"{name}: {a!r} is {b!r}")
        if not args.check:
            path.write_text(new)
    if args.check and stale:
        sys.exit("the corpora are not Clang's encodings")


if __name__ == "__main__":
    main()
