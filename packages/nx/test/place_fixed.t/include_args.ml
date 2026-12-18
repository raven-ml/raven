(* Keep each native path on one line for ocamlc -args. *)
let () =
  let sep = if Sys.win32 then ';' else ':' in
  let dirs = String.split_on_char sep (Sys.getenv "OCAMLPATH") in
  let installed d = Sys.file_exists (Filename.concat d "nx/nx.cmi") in
  let root = List.find installed dirs in
  List.iter
    (fun lib -> Printf.printf "-I\n%s\n" (Filename.concat root lib))
    [ "nx"; "nx/array"; "nx/kernel" ]
