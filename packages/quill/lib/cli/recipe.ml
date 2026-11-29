(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The libraries *)

(* A [.top] library links against the toplevel without requiring it, so it links
   only beside the runner library. *)
let is_top l = String.ends_with ~suffix:".top" l

(* [closure ?metas libraries] are [libraries] and the libraries they require,
   directly or not, as their META files say, each once, in the order first
   met. *)
let closure ?metas libraries =
  let rec visit seen = function
    | [] -> List.rev seen
    | l :: rest when List.mem l seen -> visit seen rest
    | l :: rest ->
        let requires =
          Option.fold ~none:[] ~some:Meta.requires (Meta.find ?metas l)
        in
        visit (l :: seen) (requires @ rest)
  in
  visit [] libraries

(* A top belongs to its library, and applies wherever the library is linked. *)
let tops ?metas libraries =
  List.filter_map
    (fun l ->
      let top = l ^ ".top" in
      if
        is_top l || List.mem top libraries
        || Option.is_none (Meta.find ?metas top)
      then None
      else Some top)
    (closure ?metas libraries)

(* The stanzas *)

(* [substitute vars template] is [template] with each [${v}] replaced by [v]'s
   value in [vars]. *)
let substitute vars template =
  let b = Buffer.create (2 * String.length template) in
  Buffer.add_substitute b (fun v -> List.assoc v vars) template;
  Buffer.contents b

(* A [.top] links only beside the runner library, so env, which links what cells
   see, links the declared libraries but the tops. quill.runner.boot, listed
   first in the runner's libraries, initializes the runner before any [.top]
   does, so that the runner's directives exist when a [.top] calls them: dune
   links the libraries of a field in its order, each after those it requires. *)
let template =
  {|; The runner ${name} for the declaration: ${declaration}.

(rule
 (write-file ${name}_env.ml ""))

(rule
 (write-file ${name}_full.ml ""))

(rule
 (write-file ${name}.ml "let () = Quill_runner.serve ()\n"))

(executable
 (name ${name}_env)
 (modules ${name}_env)
 (modes byte)
 (link_flags (:standard -linkall))
 (libraries quill${plain}))

(executable
 (name ${name}_full)
 (modules ${name}_full)
 (modes byte)
 (link_flags (:standard -linkall))
 (libraries quill.runner quill ${linked}))

(rule
 (with-stdout-to
  ${name}_data.c
  (run
   %{bin:quill-interfaces}
   --c
   %{dep:${name}_env.bc}
   %{cmo:${name}_full}
   %{workspace_root}
   %{dep:${name}_full.bc}
   ${offered})))

(executable
 (name ${name})
 (modules ${name})
 (modes byte_complete)
 (link_flags (:standard -linkall))
 (foreign_stubs
  (language c)
  (names ${name}_data))
 (libraries quill.runner.boot quill.runner quill ${linked}))
|}

let runner ~name ~libraries ~tops =
  let plain = List.filter (fun l -> not (is_top l)) libraries in
  substitute
    [
      ("name", name);
      ("declaration", String.concat ", " libraries);
      ("plain", String.concat "" (List.map (( ^ ) " ") plain));
      ("linked", String.concat " " (libraries @ tops));
      ("offered", String.concat " " libraries);
    ]
    template

(* [up page] is [page] from the stanzas' directory, below its own, as a dune
   path, separated by [/] on every system. *)
let up page =
  let dot = "./" in
  if String.starts_with ~prefix:dot page then
    let n = String.length dot in
    "../" ^ String.sub page n (String.length page - n)
  else "../" ^ page

let check ~package ~runner page =
  let package =
    Option.fold ~none:"" ~some:(Printf.sprintf "\n (package %s)") package
  in
  let runner =
    Option.fold ~none:""
      ~some:(Printf.sprintf " --runner %%{dep:%s.bc.exe}")
      runner
  in
  Printf.sprintf
    {|(rule
 (alias runtest)%s
 (deps
  (source_tree ..))
 (action
  (run %%{bin:quill} check%s %%{dep:%s})))
|}
    package runner (up page)
