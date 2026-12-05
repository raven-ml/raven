quill stops its runner when it is told to stop: interrupted, terminated
or hung up, it kills the runner and writes nothing. The cell below writes
the pid of the runner that runs it, then never ends: the shell
Sys.command starts is the runner's child, so its $PPID is the runner.

  $ cat > loop.md <<'MD'
  > ```ocaml {.run}
  > let () = ignore (Sys.command "echo $PPID > runner.tmp && mv runner.tmp runner"); while true do () done
  > ```
  > MD
  $ cp loop.md loop.orig

  $ stop () {
  >   rm -f runner
  >   quill run loop.md & quill=$!
  >   for i in $(seq 100); do [ -e runner ] && break; sleep 0.1; done
  >   runner=$(cat runner)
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
