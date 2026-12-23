# /// script
# dependencies = ["fonttools==4.69.1"]
# ///
"""Cuts the bundled faces from Inter 4.1 and Noto Sans Math 3.000.

The Inter faces keep Latin, Greek, combining marks, punctuation, currency,
letterlike and mathematical symbols, arrows and shapes; Noto Sans Math keeps
every character it maps. Each face keeps its kerning, and loses its hinting
and its GSUB and MATH tables. It keeps the name records that name the face (1
to 6) and those the SIL Open Font License asks every copy to carry: the
copyright (0), the trademark (7), the licence notice (13) and its URL (14).

Glyphs are ordered by code point, so the characters of one text have near ids
and a figure's subset of the face compresses well. Combining marks advance by
0: a browser moves a mark that has an advance back by it.

Usage, from the repository root, with Inter 4.1's release unpacked
(https://github.com/rsms/inter/releases/tag/v4.1) and the unhinted OpenType
file of Noto Sans Math 3.000's
(https://github.com/notofonts/math/releases/tag/NotoSansMath-v3.000):

    uv run packages/hugin/lib/font/fonts/cut.py \\
        <inter>/extras/ttf <noto>/NotoSansMath/unhinted/otf

It writes the faces beside the script, and refuses release files or a
fontTools other than those the faces were cut from.
"""

import hashlib
import io
import os
import sys

import fontTools
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.ttLib.reorderGlyphs import reorderGlyphs

# The faces' bytes depend on fontTools and on the release files.
FONTTOOLS = "4.69.1"
INTER = {
    "Inter-Regular.ttf":
        "40d692fce188e4471e2b3cba937be967878f631ad3ebbbdcd587687c7ebe0c82",
    "Inter-Bold.ttf":
        "288316099b1e0a47a4716d159098005eef7c0066921f34e3200393dbdb01947f",
    "Inter-Italic.ttf":
        "bbc051dd204b5019a1aa0bc0ae2aa8a05ab13e7a3f979fa357631dc7feb6833a",
    "Inter-BoldItalic.ttf":
        "948405a16cdc62701da5f4005ed068ca5f4d27061d98f7974ccfc37831d9581d",
}
NOTO_SANS_MATH = {
    "NotoSansMath-Regular.otf":
        "a3a3904ede36039d4ba8177ec0aa9cf90653e7c7927d74d766bf31ea26e2a7c1",
}

INTER_UNICODES = (
    "U+0000-017F,U+0237,U+0300-036F,U+0370-03FF,U+2000-209F,U+20A0-20FF,"
    "U+2100-214F,U+2190-22FF,U+25A0-26FF"
)
# Unicode's blocks of combining marks.
MARKS = [
    range(0x0300, 0x0370),
    range(0x1AB0, 0x1B00),
    range(0x1DC0, 0x1E00),
    range(0x20D0, 0x2100),
    range(0xFE20, 0xFE30),
]
NAME_IDS = [0, 1, 2, 3, 4, 5, 6, 7, 13, 14]


def cut(data, unicodes):
    """The cut of the face `data` to `unicodes`, or to all it maps if None."""
    options = subset.Options()
    options.hinting = False
    options.layout_features = ["kern"]
    options.drop_tables += ["GSUB", "MATH"]
    options.name_IDs = NAME_IDS
    options.notdef_outline = True
    font = subset.load_font(io.BytesIO(data), options)
    if unicodes is None:
        unicodes = list(font.getBestCmap())
    subsetter = subset.Subsetter(options)
    subsetter.populate(unicodes=unicodes)
    subsetter.subset(font)

    for code, glyph in font.getBestCmap().items():
        if any(code in block for block in MARKS):
            _, bearing = font["hmtx"][glyph]
            font["hmtx"][glyph] = (0, bearing)

    # Saving drops the glyphs' names, so the order is that of the saved face.
    saved = io.BytesIO()
    subset.save_font(font, saved, options)
    saved.seek(0)
    font = TTFont(saved, recalcBBoxes=False, recalcTimestamp=False)
    cmap = font.getBestCmap()
    glyphs = font.getGlyphOrder()
    by_code = [cmap[code] for code in sorted(cmap)]
    reorderGlyphs(font, list(dict.fromkeys(glyphs[:1] + by_code + glyphs)))
    out = io.BytesIO()
    font.save(out)
    return out.getvalue()


def cut_release(release, files, unicodes):
    here = os.path.dirname(os.path.abspath(__file__))
    for name, sha256 in files.items():
        path = os.path.join(release, name)
        with open(path, "rb") as f:
            data = f.read()
        if hashlib.sha256(data).hexdigest() != sha256:
            sys.exit(f"{path} is not the release's file")
        face = cut(data, unicodes)
        with open(os.path.join(here, name), "wb") as f:
            f.write(face)
        print(name, len(face), "bytes")


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: cut.py <inter's ttf directory> <noto's otf directory>")
    if fontTools.version != FONTTOOLS:
        sys.exit(f"needs fontTools {FONTTOOLS}, not {fontTools.version}")
    _, inter, noto = sys.argv
    cut_release(inter, INTER, subset.parse_unicodes(INTER_UNICODES))
    cut_release(noto, NOTO_SANS_MATH, None)


if __name__ == "__main__":
    main()
