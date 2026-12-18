(* The package dependency puts this build's Talon on OCAMLPATH. *)
let () =
  let sep = if Sys.win32 then ';' else ':' in
  let dirs = String.split_on_char sep (Sys.getenv "OCAMLPATH") in
  let talon d = Filename.concat d "talon" in
  let installed d = Sys.file_exists (Filename.concat (talon d) "talon.cmi") in
  Printf.printf "-I\n%s\n" (talon (List.find installed dirs))
