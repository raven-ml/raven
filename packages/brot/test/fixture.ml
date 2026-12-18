(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

(* Dune runs the tests beside their fixtures. Windtrap's [dune exec] replay
   starts in the caller's directory. Pick one tree for the whole run. *)
let resolve =
  match Sys.getenv_opt "DUNE_SOURCEROOT" with
  | Some root when not (Sys.file_exists "support/parity") ->
      Filename.concat (Filename.concat root "packages/brot/test")
  | _ -> Fun.id

let read path = In_channel.with_open_bin (resolve path) In_channel.input_all

(* A corpus is split on lines of [====]. Keep any final newline in the last
   document unless the caller has removed it for a golden. *)
let documents text =
  let join current = String.concat "\n" (List.rev current) in
  let rec split docs current = function
    | [] -> List.rev (join current :: docs)
    | "====" :: rest -> split (join current :: docs) [] rest
    | line :: rest -> split docs (line :: current) rest
  in
  split [] [] (String.split_on_char '\n' text)

(* Prefer the downloaded tokenizer to the file trimmed to the parity corpora by
   gen/trim_parity_tokenizers.py. Only the two tokenizers without a checked-in
   copy may skip when the download is missing. *)
let find_tokenizer name =
  let file = name ^ ".json" in
  let path = Filename.concat "../bench/data" file in
  if Sys.file_exists (resolve path) then Ok path
  else
    let missing licence =
      let run =
        Printf.sprintf
          "packages/brot/bench/download_data.sh (not committed: %s)" licence
      in
      if Sys.getenv_opt "BROT_REQUIRE_FIXTURES" = None then
        Error (Printf.sprintf "%s is missing; run %s" path run)
      else
        failwith
          (Printf.sprintf
             "%s is missing and BROT_REQUIRE_FIXTURES is set; run %s" path run)
    in
    match name with
    | "llama" -> missing "its model card states no licence"
    | "llama3" ->
        missing "the Llama 3.2 Community License binds whoever redistributes it"
    | _ -> Ok (Filename.concat "support/tokenizers" file)

let tokenizer_file name =
  match find_tokenizer name with
  | Ok path -> path
  | Error reason -> skip ~reason ()

let load path =
  match Brot.of_string (read path) with
  | Ok t -> t
  | Error msg -> failwith (Printf.sprintf "%s: %s" path msg)

let tokenizer name = load (tokenizer_file name)

(* Executors *)

(* An executor over [d] domains started for the call, the caller's among them,
   each taking the next task until none is left. The tests handle no signal, so
   it blocks none while it starts them. *)
let spawn d n task =
  let next = Atomic.make 0 in
  let rec pull () =
    let i = Atomic.fetch_and_add next 1 in
    if i < n then begin
      task i;
      pull ()
    end
  in
  let others = List.init (min d n - 1) (fun _ -> Domain.spawn pull) in
  pull ();
  List.iter Domain.join others
