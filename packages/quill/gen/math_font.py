# Writes quill's math font, the WOFF2 subset of STIX Two Math that draws
# every formula quill's pages show.
#
# Usage, from the repository's root: math_font.py STIX_TTF
#
# STIX_TTF is STIXTwoMath-Regular.ttf of release v2.13b171. The characters
# are those math_chars.exe printed into
# _build/default/packages/quill/gen/math_chars.printed, one hexadecimal code
# point a line, which `dune build @packages/quill/gen/runtest` makes. The
# script writes packages/quill/lib/html/fonts/math-400.woff2, and
# math_chars.txt beside it: the line `stamp HEX`, HEX the hex BLAKE2b-128 of
# the list and the font, then the list. hb-subset keeps the MATH table and
# the glyph variants and assemblies it names, which fontTools' subsetter
# drops.
#
# Script-style alternates (ssty) would double the size, and Chromium and
# WebKit never apply them; ss04 holds STIX's primes, which pages select.
#
# STIX Two reserves the font name "TM Math", and the Open Font License
# forbids a modified version, such as a subset, to present it as its name:
# the subset is named Quill Math. The copyright, trademark and license
# records stay as they are.

import hashlib
import io
import subprocess
import sys

import brotli
import fontTools
from fontTools.ttLib import TTFont

# The subset's bytes depend on these versions.
VERSIONS = {"fonttools": ("4.68.0", fontTools.version),
            "brotli": ("1.2.1", brotli.__version__)}
HB_SUBSET = "hb-subset (HarfBuzz) 14.2.0"
SOURCE_SHA256 = \
    "49b22767985171bce579307b21d98f4d35012fa39e316acc4ffcab8644dfb69b"

FEATURES = ["--layout-features-=ssty", "--layout-features+=dtls,flac,ss04"]
KEPT_NAMES = {0, 7, 13, 14}


def check_versions():
    for name, (wanted, found) in VERSIONS.items():
        if found != wanted:
            sys.exit(f"math_font.py: needs {name} {wanted}, found {found}")
    out = subprocess.run(["hb-subset", "--version"], capture_output=True,
                         text=True, check=True).stdout
    if not out.startswith(HB_SUBSET):
        sys.exit(f"math_font.py: needs {HB_SUBSET}, found {out.strip()}")


def rename(font):
    for record in font["name"].names:
        if record.nameID in KEPT_NAMES:
            continue
        name = record.toUnicode()
        name = name.replace("STIX Two Math", "Quill Math")
        name = name.replace("STIXTwoMath", "QuillMath")
        record.string = name


def check_source(source):
    with open(source, "rb") as fh:
        found = hashlib.sha256(fh.read()).hexdigest()
    if found != SOURCE_SHA256:
        sys.exit(f"math_font.py: {source} has SHA-256 {found}, "
                 f"not STIX Two Math 2.13 b171's {SOURCE_SHA256}")


PRINTED = "_build/default/packages/quill/gen/math_chars.printed"
LIST = "packages/quill/gen/math_chars.txt"
OUT = "packages/quill/lib/html/fonts/math-400.woff2"


def main(source):
    check_versions()
    check_source(source)
    try:
        with open(PRINTED) as fh:
            chars = fh.read()
    except FileNotFoundError:
        sys.exit(f"math_font.py: no {PRINTED}: run "
                 "`dune build @packages/quill/gen/runtest` first")
    codes = [int(line, 16) for line in chars.split()]
    unicodes = ",".join(f"{c:X}" for c in codes)
    args = ["hb-subset", source, "-o", "/dev/stdout",
            f"--unicodes={unicodes}", *FEATURES, "--name-IDs=*",
            "--name-languages=*", "--no-hinting", "--desubroutinize"]
    sub = subprocess.run(args, capture_output=True, check=True).stdout
    font = TTFont(io.BytesIO(sub), recalcTimestamp=False)
    if "MATH" not in font:
        sys.exit("math_font.py: the subset lost its MATH table")
    cmap = font.getBestCmap()
    missing = [c for c in codes if c not in cmap]
    if missing:
        sys.exit("math_font.py: the source lacks "
                 + " ".join(f"U+{c:04X}" for c in missing))
    rename(font)
    font.flavor = "woff2"
    font.save(OUT, reorderTables=False)
    with open(OUT, "rb") as fh:
        made = fh.read()
    stamp = hashlib.blake2b(chars.encode() + made, digest_size=16).hexdigest()
    with open(LIST, "w") as fh:
        fh.write(f"stamp {stamp}\n{chars}")
    print(f"{OUT}: {len(codes)} characters, {font['maxp'].numGlyphs} glyphs")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: math_font.py STIX_TTF")
    main(sys.argv[1])
