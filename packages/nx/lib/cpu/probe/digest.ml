(* digest.ml FILE: prints an OCaml module whose [digest] is FILE's. *)

let () =
  Printf.printf "let digest = %S\n" (Digest.to_hex (Digest.file Sys.argv.(1)))
