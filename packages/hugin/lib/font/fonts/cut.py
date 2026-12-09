# /// script
# dependencies = ["fonttools==4.69.1"]
# ///
"""Cuts the bundled faces from Inter 4.1.

Each face is a subset of the release's face of the same name: Latin, Greek,
punctuation, currency, letterlike and mathematical symbols, arrows and
shapes, without hinting or a GSUB table, with its kerning. It keeps the name
records that name the face (1 to 6) and those the SIL Open Font License asks
every copy to carry: the copyright (0), the trademark (7), the licence notice
(13) and its URL (14).

Without GSUB a renderer cannot ask for the `tnum` feature, so the script
copies the glyphs that `tnum` substitutes for the digits from the release
into each face and points the digits' cmap entries at them, so every digit
has one advance and numbers align in columns.

Usage, from the repository root, with Inter 4.1's release unpacked
(https://github.com/rsms/inter/releases/tag/v4.1):

    uv run packages/hugin/lib/font/fonts/cut.py <release>/extras/ttf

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
from fontTools.ttLib.tables import ttProgram

# The faces' bytes depend on fontTools and on the release files.
FONTTOOLS = "4.69.1"
RELEASE = {
    "Inter-Regular.ttf":
        "40d692fce188e4471e2b3cba937be967878f631ad3ebbbdcd587687c7ebe0c82",
    "Inter-Bold.ttf":
        "288316099b1e0a47a4716d159098005eef7c0066921f34e3200393dbdb01947f",
}

UNICODES = (
    "U+0000-017F,U+0370-03FF,U+2000-209F,U+20A0-20CF,U+2100-214F,"
    "U+2190-22FF,U+25A0-26FF"
)
NAME_IDS = [0, 1, 2, 3, 4, 5, 6, 7, 13, 14]
DIGITS = range(0x30, 0x3A)


def single_substitutions(font, tag):
    """The glyph substitutions of the single-substitution lookups of `tag`."""
    gsub = font["GSUB"].table
    lookups = set()
    for record in gsub.FeatureList.FeatureRecord:
        if record.FeatureTag == tag:
            lookups.update(record.Feature.LookupListIndex)
    mapping = {}
    for i in sorted(lookups):
        for sub in gsub.LookupList.Lookup[i].SubTable:
            if sub.LookupType == 7:
                sub = sub.ExtSubTable
            if sub.LookupType != 1:
                sys.exit(f"{tag} lookup {i} is not a single substitution")
            mapping.update(sub.mapping)
    return mapping


def copy_glyph(release, face, name):
    """Copies the glyph `name` and its metrics from `release` into `face`."""
    glyph = release["glyf"][name]
    glyph.expand(release["glyf"])
    if glyph.isComposite():
        for component in glyph.components:
            if component.glyphName not in face["glyf"]:
                sys.exit(f"{name} uses {component.glyphName}, not in the face")
    if hasattr(glyph, "program"):
        # The faces carry no hinting.
        glyph.program = ttProgram.Program()
        glyph.program.fromBytecode(b"")
    order = face.getGlyphOrder()
    if name not in order:
        face.setGlyphOrder(order + [name])
    face["glyf"][name] = glyph
    face["hmtx"][name] = release["hmtx"][name]


def tabular(release, face):
    """Points the digits of `face` at the `tnum` glyphs of `release`."""
    tnum = single_substitutions(release, "tnum")
    best = release.getBestCmap()
    digits = {c: tnum[best[c]] for c in DIGITS}
    for name in digits.values():
        copy_glyph(release, face, name)
    classes = face["GDEF"].table.GlyphClassDef
    for c, name in digits.items():
        if classes is not None:
            classes.classDefs[name] = classes.classDefs.get(best[c], 1)
        for table in face["cmap"].tables:
            if table.isUnicode() and c in table.cmap:
                table.cmap[c] = name


def cut(path):
    """The bytes of the face cut from the release file `path`."""
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != RELEASE[os.path.basename(path)]:
        sys.exit(f"{path} is not Inter 4.1's file")
    options = subset.Options()
    options.hinting = False
    options.layout_features = ["kern"]
    options.drop_tables += ["GSUB"]
    options.name_IDs = NAME_IDS
    font = subset.load_font(path, options)
    subsetter = subset.Subsetter(options)
    subsetter.populate(unicodes=subset.parse_unicodes(UNICODES))
    subsetter.subset(font)
    subsetted = io.BytesIO()
    subset.save_font(font, subsetted, options)
    subsetted.seek(0)
    # The face keeps the full font's head box and maxima.
    face = TTFont(subsetted, recalcBBoxes=False, recalcTimestamp=False)
    tabular(TTFont(path), face)
    out = io.BytesIO()
    face.save(out)
    return out.getvalue()


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    if fontTools.version != FONTTOOLS:
        sys.exit(f"needs fontTools {FONTTOOLS}, found {fontTools.version}")
    here = os.path.dirname(os.path.abspath(__file__))
    for name in RELEASE:
        face = cut(os.path.join(sys.argv[1], name))
        with open(os.path.join(here, name), "wb") as f:
            f.write(face)


if __name__ == "__main__":
    main()
