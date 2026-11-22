A declaration is checked before any build: each library must be
installed, and none may be a preprocessor. These libraries are installed
by their META files alone.

  $ export XDG_CACHE_HOME=$PWD/cache
  $ mkdir -p lib/known lib/rewriter
  $ cat > lib/known/META <<'META'
  > version = "1.0"
  > requires = ""
  > META
  $ cat > lib/rewriter/META <<'META'
  > version = "1.0"
  > ppx(-ppx_driver,-custom_ppx) = "./ppx.exe --as-ppx"
  > library_kind = "ppx_rewriter"
  > META
  $ export OCAMLPATH=$PWD/lib

  $ cat > nb.md <<'MD'
  > ```ocaml {.run}
  > #require "knwon"
  > #require "nosuchlibrary"
  > #require "rewriter"
  > #require "known"
  > ```
  > MD
  $ quill2 run nb.md
  nb.md: the declaration cannot be built:
    knwon is not installed; installed nearby: known
    nosuchlibrary is not installed
    rewriter is a preprocessor (ppx), and cells are not preprocessed
  [1]
  $ ls -A cache/quill/runners
