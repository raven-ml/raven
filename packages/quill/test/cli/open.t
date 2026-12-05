quill open refuses a notebook that does not read before anything is
served.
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

  $ printf '```ocaml {.run}\n1\n```\n' > nb.md
  $ quill open nb.md bad.md
  Usage: quill open [--help] [--runner=EXE] [OPTION]… FILE
  quill: too many arguments, don't know what to do with 'bad.md'
  [2]
