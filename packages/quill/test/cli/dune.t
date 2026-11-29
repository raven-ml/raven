quill dune prints, for a package's pages, a runner for each distinct
declaration and a rule that checks each page. foo requires bar, which
has a top, so foo's runner links bar.top; a page that declares nothing
runs in quill itself.

  $ mkdir metas
  $ cat > metas/META.foo <<'META'
  > requires = "bar"
  > archive(byte) = "foo.cma"
  > META
  $ cat > metas/META.bar <<'META'
  > archive(byte) = "bar.cma"
  > package "top" (
  >   archive(byte) = "bar_top.cma"
  > )
  > META
  $ printf '```ocaml {.run}\n#require "foo"\n```\n' > a.md
  $ cp a.md b.md
  $ printf '```ocaml {.run}\n#require "bar.top"\n#require "foo"\n```\n' > c.md
  $ printf '```ocaml {.run}\nlet x = 1\n```\n' > d.md
  $ quill dune --package pkg --metas metas a.md b.md ./c.md d.md
  ; The runner runner_1 for the declaration: foo.
  
  (rule
   (write-file runner_1_env.ml ""))
  
  (rule
   (write-file runner_1_full.ml ""))
  
  (rule
   (write-file runner_1.ml "let () = Quill_runner.serve ()\n"))
  
  (executable
   (name runner_1_env)
   (modules runner_1_env)
   (modes byte)
   (link_flags (:standard -linkall))
   (libraries quill foo))
  
  (executable
   (name runner_1_full)
   (modules runner_1_full)
   (modes byte)
   (link_flags (:standard -linkall))
   (libraries quill.runner quill foo bar.top))
  
  (rule
   (with-stdout-to
    runner_1_data.c
    (run
     %{bin:quill-interfaces}
     --c
     %{dep:runner_1_env.bc}
     %{cmo:runner_1_full}
     %{workspace_root}
     %{dep:runner_1_full.bc}
     foo)))
  
  (executable
   (name runner_1)
   (modules runner_1)
   (modes byte_complete)
   (link_flags (:standard -linkall))
   (foreign_stubs
    (language c)
    (names runner_1_data))
   (libraries quill.runner.boot quill.runner quill foo bar.top))
  
  ; The runner runner_2 for the declaration: bar.top, foo.
  
  (rule
   (write-file runner_2_env.ml ""))
  
  (rule
   (write-file runner_2_full.ml ""))
  
  (rule
   (write-file runner_2.ml "let () = Quill_runner.serve ()\n"))
  
  (executable
   (name runner_2_env)
   (modules runner_2_env)
   (modes byte)
   (link_flags (:standard -linkall))
   (libraries quill foo))
  
  (executable
   (name runner_2_full)
   (modules runner_2_full)
   (modes byte)
   (link_flags (:standard -linkall))
   (libraries quill.runner quill bar.top foo))
  
  (rule
   (with-stdout-to
    runner_2_data.c
    (run
     %{bin:quill-interfaces}
     --c
     %{dep:runner_2_env.bc}
     %{cmo:runner_2_full}
     %{workspace_root}
     %{dep:runner_2_full.bc}
     bar.top foo)))
  
  (executable
   (name runner_2)
   (modules runner_2)
   (modes byte_complete)
   (link_flags (:standard -linkall))
   (foreign_stubs
    (language c)
    (names runner_2_data))
   (libraries quill.runner.boot quill.runner quill bar.top foo))
  
  (rule
   (alias runtest)
   (package pkg)
   (deps
    (source_tree ..))
   (action
    (run %{bin:quill} check --runner %{dep:runner_1.bc.exe} %{dep:../a.md})))
  
  (rule
   (alias runtest)
   (package pkg)
   (deps
    (source_tree ..))
   (action
    (run %{bin:quill} check --runner %{dep:runner_1.bc.exe} %{dep:../b.md})))
  
  (rule
   (alias runtest)
   (package pkg)
   (deps
    (source_tree ..))
   (action
    (run %{bin:quill} check --runner %{dep:runner_2.bc.exe} %{dep:../c.md})))
  
  (rule
   (alias runtest)
   (package pkg)
   (deps
    (source_tree ..))
   (action
    (run %{bin:quill} check %{dep:../d.md})))
