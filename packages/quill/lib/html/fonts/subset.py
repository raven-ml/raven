# Writes the WOFF2 subsets of IBM Plex that quill's pages load.
#
# Usage: subset.py PLEX_DIR OUT_DIR, PLEX_DIR holding the unpacked
# release archives ibm-plex-serif, ibm-plex-sans and ibm-plex-mono.
#
# Plex reserves the font name "Plex", and the Open Font License forbids a
# modified version, such as a subset, to present it as its name: the
# subsets are named Quill Serif, Quill Sans and Quill Mono. The copyright,
# trademark and license records stay as they are.

import os
import sys

import brotli
import fontTools
from fontTools import subset
from fontTools.ttLib import TTFont

# The subsets' bytes depend on these versions.
VERSIONS = {"fonttools": ("4.68.0", fontTools.version),
            "brotli": ("1.2.1", brotli.__version__)}

LATIN = (
    "U+0000-017F,U+0192,U+02BB-02BC,U+02C6-02C7,U+02D8-02DD,U+0300-0328,"
    "U+1E9E,U+2000-206F,U+20AC,U+20B9,U+2122,U+FEFF,U+FFFD"
)
GREEK = "U+0370-03FF"
# Arrows, mathematical operators and the check mark; a face keeps those its
# source holds.
MATH = "U+2190-22FF,U+2713"
BOX_DRAWING = "U+2500-259F"

TEXT = ",".join([LATIN, GREEK, MATH])
CODE = ",".join([LATIN, MATH, BOX_DRAWING])

FACES = [
    ("serif", "IBMPlexSerif-SemiBold", "serif-600", TEXT),
    ("sans", "IBMPlexSans-Regular", "sans-400", TEXT),
    ("sans", "IBMPlexSans-Italic", "sans-400-italic", TEXT),
    ("sans", "IBMPlexSans-SemiBold", "sans-600", TEXT),
    ("mono", "IBMPlexMono-Regular", "mono-400", CODE),
]

KEPT_NAMES = {0, 7, 13, 14}


def rename(font):
    for record in font["name"].names:
        if record.nameID in KEPT_NAMES:
            continue
        name = record.toUnicode()
        name = name.replace("IBM Plex", "Quill").replace("IBMPlex", "Quill")
        record.string = name


def main(plex_dir, out_dir):
    for name, (wanted, found) in VERSIONS.items():
        if found != wanted:
            sys.exit(f"subset.py: needs {name} {wanted}, found {found}")
    options = subset.Options()
    options.flavor = "woff2"
    options.hinting = False
    options.desubroutinize = True
    options.name_IDs = ["*"]
    options.name_languages = ["*"]
    options.drop_tables += ["meta"]
    for family, source, out, unicodes in FACES:
        path = os.path.join(
            plex_dir, f"ibm-plex-{family}", f"ibm-plex-{family}",
            "fonts", "complete", "ttf", source + ".ttf")
        font = TTFont(path, recalcTimestamp=False)
        subsetter = subset.Subsetter(options)
        subsetter.populate(unicodes=subset.parse_unicodes(unicodes))
        subsetter.subset(font)
        rename(font)
        font.flavor = "woff2"
        font.save(os.path.join(out_dir, out + ".woff2"), reorderTables=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
