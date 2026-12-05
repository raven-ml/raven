quill stops its runner when it is told to stop: interrupted, terminated
or hung up, it kills the runner and writes nothing. The cell below marks
that it started with its runner's pid, then never ends.

  $ cat > loop.md <<'MD'
  > ```ocaml {.run}
  > let () = ignore (Sys.command "echo $PPID > started"); while true do () done
  > ```
  > MD
  $ cp loop.md loop.orig

  $ stop () {
  >   rm -f started
  >   quill run loop.md & quill=$!
  >   for i in $(seq 100); do [ -s started ] && break; sleep 0.1; done
  >   runner=$(cat started)
  >   kill -$1 $quill
  >   wait $quill
  >   echo "quill exited with $?"
  >   if kill -0 $runner 2>/dev/null; then echo "the runner still runs"; kill -KILL $runner; fi
  > }

  $ stop INT
  quill exited with 130
  $ stop TERM
  quill exited with 130
  $ stop HUP
  quill exited with 130
  $ cmp loop.md loop.orig
