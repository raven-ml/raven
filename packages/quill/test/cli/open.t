quill open serves a notebook's live page until it is told to stop. A
notebook that does not read is refused before anything is served.
NO_COLOR makes the command line's messages plain wherever the test runs,
with names in quotes: they are styled when TERM names a terminal.

  $ export NO_COLOR=1
  $ quill open missing.md
  Usage: quill open [--help] [--runner=EXE] [OPTION]… FILE
  quill: FILE argument: no 'missing.md' file or directory
  [2]

  $ printf '```ocaml {.run .bogus}\n1\n```\n' > bad.md
  $ quill open bad.md
  File "bad.md", line 1, characters 3-22:
  Error: unknown attribute .bogus: a cell takes .run, .hide, .fails, .states, #id and caption="…"
  [2]

  $ cat > nb.md <<'MD'
  > # Notebook
  > 
  > ```ocaml {.run}
  > let () = close_out (open_out "started"); while true do () done
  > ```
  > MD
  $ quill open nb.md bad.md
  Usage: quill open [--help] [--runner=EXE] [OPTION]… FILE
  quill: too many arguments, don't know what to do with 'bad.md'
  [2]

The page's address is on 127.0.0.1 and carries a token. Interrupted,
terminated or hung up, quill kills the runner and exits.

  $ serve () {
  >   rm -f started url
  >   quill open nb.md > url & quill=$!
  >   for i in $(seq 100); do [ -s url ] && break; sleep 0.1; done
  >   sed -E 's/:[0-9]+\/\?t=[0-9a-f]{32}$/:PORT\/?t=TOKEN/' url
  >   page=$(sed 's/^quill: //' url)
  >   port=$(echo "$page" | sed -E 's|^http://127.0.0.1:([0-9]+)/.*|\1|')
  >   token=$(echo "$page" | sed -E 's|.*t=||')
  >   curl -s -o /dev/null -X POST -H "Origin: http://127.0.0.1:$port" \
  >     -H "X-Quill-Token: $token" --data 0 "http://127.0.0.1:$port/run"
  >   for i in $(seq 100); do [ -e started ] && break; sleep 0.1; done
  >   runner=$(pgrep -P $quill)
  >   kill -$1 $quill
  >   wait $quill
  >   echo "quill exited with $?"
  >   if kill -0 $runner 2>/dev/null; then echo "the runner still runs"; kill -KILL $runner; fi
  > }

  $ serve INT
  quill: http://127.0.0.1:PORT/?t=TOKEN
  quill exited with 130
  $ serve TERM
  quill: http://127.0.0.1:PORT/?t=TOKEN
  quill exited with 130
  $ serve HUP
  quill: http://127.0.0.1:PORT/?t=TOKEN
  quill exited with 130
