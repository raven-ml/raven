(* Prints the OCaml module expected.ml: for each file named on the command
   line, its length and the checksum Main computes. Run on the host at build
   time. *)

let modulus = (1 lsl 61) - 1

(* The sum of (i + 1) * byte i, mod 2^61 - 1: it changes when a byte
   changes or two bytes swap. *)
let checksum s =
  let acc = ref 0 in
  String.iteri
    (fun i c -> acc := (!acc + ((i + 1) * Char.code c)) mod modulus)
    s;
  !acc

let () =
  print_endline "let files = [";
  for i = 1 to Array.length Sys.argv - 1 do
    let s = In_channel.with_open_bin Sys.argv.(i) In_channel.input_all in
    Printf.printf "  (%S, %d, %d);\n" (Filename.basename Sys.argv.(i))
      (String.length s) (checksum s)
  done;
  print_endline "]"
