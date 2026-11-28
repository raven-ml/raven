# Fonts

## Text

Subsets of IBM Plex, under the SIL Open Font License 1.1 (`OFL.txt`), for
quill's pages: Serif SemiBold for headings, Sans Regular, Italic and
SemiBold for text, and Mono Regular for code and outputs. Each holds Latin,
punctuation, and the arrows, mathematical operators and check mark its source
holds; Serif and Sans also hold Greek, and Mono box drawing and block
elements.

Plex reserves the font name "Plex", which the license forbids a modified
version to use, so the subsets are named Quill Serif, Quill Sans and Quill
Mono.

The files are generated; never edit them. They come from these releases of
<https://github.com/IBM/plex/releases>:

| Archive | Release | SHA-256 |
|---|---|---|
| `ibm-plex-serif.zip` | `@ibm/plex-serif@2.0.0` | `c006b095c47b919c6c8d78319e9e628745033f5db94507c1c9dfe4b35dd51f1e` |
| `ibm-plex-sans.zip` | `@ibm/plex-sans@1.3.6` | `a52bd405930040a6bfdb5c8aff67f1b7205538999986e2186d8f8895ca6a5de1` |
| `ibm-plex-mono.zip` | `@ibm/plex-mono@2.5.0` | `6d23f01257663d8cc49a0d64c22ced630b79e0e2a0ac08a0da86e9a38bbc481c` |

Unzip each archive into its own directory under `PLEX`, then run, from
this directory:

```
uv run --no-project --with fonttools==4.68.0 --with brotli==1.2.1 python -I subset.py PLEX .
```

## Math

`math-400.woff2` is a subset of STIX Two Math, under the SIL Open Font
License 1.1 (`OFL-math.txt`), holding the characters quill's formulas show,
their size variants and the MATH table that lays them out. It keeps the
`dtls`, `flac` and `ss04` features and drops the script-style alternates
(`ssty`), which would double its size; pages ask `ss04` for primes. STIX
Two reserves the font name "TM Math", so the subset is named Quill Math.

The file is generated; never edit it. It comes from `STIXTwoMath-Regular.ttf`
of release `v2.13b171` of <https://github.com/stipub/stixfonts>, SHA-256
`49b22767985171bce579307b21d98f4d35012fa39e316acc4ffcab8644dfb69b`, which
the script checks. The script makes the font from the characters the
converter shows, which `dune build @packages/quill/gen/runtest` prints,
and writes them, stamped with a digest of the font, to
`packages/quill/gen/math_chars.txt`. The tests fail, naming the command,
when the converter shows other characters or the font was not made from
that list.
Make it again with HarfBuzz 14.2.0's `hb-subset` on the `PATH`, from the
repository's root:

```
uv run --no-project --with fonttools==4.68.0 --with brotli==1.2.1 \
  python -I packages/quill/gen/math_font.py STIXTwoMath-Regular.ttf
```
