(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Writing *)

(* A piece ends after a line break between two printable characters other than
   space: after the LF, or between the CR and the LF of a CRLF. GPT-2's
   pre-tokenizer makes an LF there a token of its own, and a CR before an LF
   too, whether or not the text goes on, so the pieces encode as the whole text
   does. After a run of two breaks it would not: before a word, the run is two
   tokens, and at the end of a text, one. *)
let printable c = c > ' ' && c < '\127'

(* [cut buf ~from] is the end of the first such break of [buf] whose LF or CR is
   at or after [from], if the bytes that decide it are in [buf]. *)
let cut buf ~from =
  let len = Buffer.length buf in
  let at i = Buffer.nth buf i in
  let rec go i =
    if i > len - 2 then None
    else if at i = '\n' && printable (at (i - 1)) && printable (at (i + 1)) then
      Some (i + 1)
    else if
      at i = '\r'
      && i + 2 < len
      && printable (at (i - 1))
      && at (i + 1) = '\n'
      && printable (at (i + 2))
    then Some (i + 1)
    else go (i + 1)
  in
  go (max 1 from)

(* [pieces ic piece] is the text of [ic] in pieces, each the shortest prefix of
   the text left that holds [piece] bytes and ends at a cut, or else that text
   whole. [from] is where the search for a cut resumes, so each byte is looked
   at a bounded number of times, and only the bytes after a cut are copied
   again. A CR at the end of [buf] waits for the bytes after it. *)
let pieces ic piece =
  let chunk = Bytes.create piece and buf = Buffer.create (2 * piece) in
  let rec next from () =
    let len = Buffer.length buf in
    match cut buf ~from:(max from (piece - 1)) with
    | Some i ->
        let s = Buffer.sub buf 0 i and rest = Buffer.sub buf i (len - i) in
        Buffer.clear buf;
        Buffer.add_string buf rest;
        Seq.Cons (s, next 0)
    | None ->
        let k = In_channel.input ic chunk 0 piece in
        if k > 0 then begin
          Buffer.add_subbytes buf chunk 0 k;
          next (max from (len - 2)) ()
        end
        else if len = 0 then Seq.Nil
        else Seq.Cons (Buffer.contents buf, Seq.empty)
  in
  next 0

let encode tok text =
  let ids, _ = Brot.encode_batch_ids tok ~add_special_tokens:false [ text ] in
  Nx.of_bigarray (Bigarray.genarray_of_array1 ids)

(* An npy header states the count of ids before them, so a first pass over the
   text counts them and a second writes them. A text that changes between the
   passes gives blocks that do not fill the count, which [encode_concat]
   refuses, and the save leaves [path] as it was. *)
let write ?(piece = 1 lsl 20) tok text path =
  if piece < 1 then invalid_arg "Corpus.write: piece < 1";
  let ids f =
    In_channel.with_open_bin text @@ fun ic ->
    f (Seq.map (encode tok) (pieces ic piece))
  in
  let n = ids (Seq.fold_left (fun n x -> n + Nx.numel x) 0) in
  ids @@ fun blocks ->
  Nx_io_unix.save path (Nx_io.Npy.encode_concat Nx.int32 [| n |] blocks)
  |> Result.error_to_failure

(* Reading *)

let windows path ~seq =
  if seq < 1 then invalid_arg "Corpus.windows: seq < 1";
  let ids =
    Nx.unpack Nx.int32
      (Nx_io_unix.load path Nx_io.Npy.decode |> Result.error_to_failure)
  in
  if Nx.ndim ids <> 1 then failwith (path ^ ": not a token file");
  (Nx.dim 0 ids - 1) / seq

(* Position [p] is in epoch [p / n] and names that epoch's window [permute (p
   mod n)], as [Nx.Rng.permute]'s doc composes it. *)
let batch key path ~n ~seq ~size p =
  if n < 1 then invalid_arg "Corpus.batch: n < 1";
  if p < 0 || size < 0 then invalid_arg "Corpus.batch: negative position";
  let pos = Nx.arange Nx.int64 p (p + size) 1 in
  let n' = Int64.of_int n in
  let epoch = Nx.Rng.fold_in_tensor key (Nx.div_s pos n') in
  let w = Nx.Rng.permute ~key:epoch ~n (Nx.mod_s pos n') in
  let row = Array.map (fun w -> Int64.to_int w * seq) (Nx.to_array w) in
  let ids =
    Nx_io_unix.load path
      (Nx_io.Npy.decode_rows ~row ~rows:(Array.make size (seq + 1)))
    |> Result.error_to_failure
  in
  Nx.reshape [| size; seq + 1 |] (Nx.unpack Nx.int32 ids)
