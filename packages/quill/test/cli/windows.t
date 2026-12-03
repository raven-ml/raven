On Windows, which serves no live page, quill open says so and exits 1.

  $ printf '```ocaml {.run}\nlet x = 1\n```\n' > nb.md
  $ quill open nb.md
  quill open: live pages are not supported on Windows; use quill run
  [1]
