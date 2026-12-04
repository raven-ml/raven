(* The minilm unikernel: one job, then the status to QEMU. It takes the
   query from the kernel command line, reads the embedded files in place,
   and checks that their bytes are the files dune embedded, through OCaml,
   rig and nx.

   The model does not run yet: its checkpoint needs a safetensors loader
   that takes bytes, and its tokenizer brot's dependencies built for
   Unikraft. *)

type file = Model | Config | Tokenizer | Corpus

external embedded :
  file -> (int, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t
  = "minilm_embedded"

external port_exit : int -> unit = "minilm_debug_exit"

(* QEMU stops at the port write, before [at_exit] would flush: output still
   buffered then never reaches the console. *)
let debug_exit code =
  flush_all ();
  port_exit code

let files =
  [
    (Model, "model.safetensors");
    (Config, "config.json");
    (Tokenizer, "tokenizer.json");
    (Corpus, "texts.txt");
  ]

let default_query = "A man is eating pasta."
let modulus = (1 lsl 61) - 1

(* gen/expected.ml's checksum, over the bytes in place. *)
let checksum b =
  let acc = ref 0 in
  for i = 0 to Bigarray.Array1.dim b - 1 do
    acc := (!acc + ((i + 1) * Bigarray.Array1.unsafe_get b i)) mod modulus
  done;
  !acc

(* The bytes' sum by nx, in chunks of [chunk] bytes wrapped without a copy
   and widened to int32, which holds a chunk's sum. *)
let chunk = 1 lsl 20

let nx_sum b =
  let n = Bigarray.Array1.dim b in
  let total = ref 0 in
  let first = ref 0 in
  while !first < n do
    let len = Int.min chunk (n - !first) in
    let x = Nx.Host.wrap [| len |] (Bigarray.Array1.sub b !first len) in
    total := !total + Int32.to_int (Nx.item [] (Nx.sum (Nx.cast Nx.int32 x)));
    first := !first + len
  done;
  !total

let ocaml_sum b =
  let acc = ref 0 in
  for i = 0 to Bigarray.Array1.dim b - 1 do
    acc := !acc + Bigarray.Array1.unsafe_get b i
  done;
  !acc

(* Checks one file: its length and checksum against the host's, its byte
   sum by nx against OCaml's, and rig's buffer over it. Expected.files lists
   the files in the order of [files], as dune passes them. *)
let check (file, name) (_, want_length, want_sum) =
  let b = embedded file in
  let length, sum = (Bigarray.Array1.dim b, checksum b) in
  let by_nx = nx_sum b and by_ocaml = ocaml_sum b in
  let buffer = Rig.Buffer.of_bigarray b in
  let ok =
    length = want_length && sum = want_sum && by_nx = by_ocaml
    && Rig.Buffer.length buffer = length
  in
  Printf.printf "%-18s %8d bytes, checksum %s, nx sum %d %s\n%!" name length
    (if sum = want_sum then "ok" else "FAIL")
    by_nx
    (if by_nx = by_ocaml then "ok" else Printf.sprintf "FAIL (%d)" by_ocaml);
  ok

let lines b =
  let n = ref 0 in
  for i = 0 to Bigarray.Array1.dim b - 1 do
    if Bigarray.Array1.unsafe_get b i = Char.code '\n' then incr n
  done;
  !n

let run () =
  let query =
    if Array.length Sys.argv > 1 then Sys.argv.(1) else default_query
  in
  Printf.printf "query: %S\n%!" query;
  let ok = List.for_all Fun.id (List.map2 check files Expected.files) in
  Printf.printf "corpus: %d lines\n" (lines (embedded Corpus));
  print_endline (if ok then "embedded files ok" else "FAIL embedded files");
  ok

(* QEMU stops with status (code lsl 1) lor 1, and with 1 on its own
   errors, so no code here is 0: success is status 33, a failed check 3, an
   escaped exception 5. *)
let passed = 0x10
let failed = 1
let raised = 2

let () =
  match run () with
  | true -> debug_exit passed
  | false ->
      debug_exit failed;
      exit 1
  | exception e ->
      Printf.printf "FAIL exception %s\n%!" (Printexc.to_string e);
      debug_exit raised;
      exit 2
