A first build that is interrupted leaves nothing, as one that fails: quill
stops dune and removes the project and its lock. This dune lists one
library and, asked to build, writes its pid and waits.

  $ export XDG_CACHE_HOME=$PWD/cache
  $ mkdir bin
  $ cat > bin/dune <<'SH'
  > #!/bin/sh
  > case "$1" in
  > installed-libraries) echo "known (version: 1.0)" ;;
  > build) echo $$ > "$BUILDING"; exec sleep 600 ;;
  > esac
  > SH
  $ chmod +x bin/dune
  $ cat > nb.md <<'MD'
  > ```ocaml {.run}
  > #require "known"
  > ```
  > MD

  $ stop () {
  >   rm -f building
  >   BUILDING=$PWD/building PATH=$PWD/bin:$PATH quill2 run nb.md 2>/dev/null & quill=$!
  >   for i in $(seq 100); do [ -s building ] && break; sleep 0.1; done
  >   kill -$1 $quill
  >   wait $quill
  >   echo "quill exited with $?"
  >   dune=$(cat building)
  >   if kill -0 $dune 2>/dev/null; then echo "dune still runs"; kill -KILL $dune; fi
  >   ls -A cache/quill/runners
  > }

  $ stop INT
  quill exited with 130
  $ stop TERM
  quill exited with 130
