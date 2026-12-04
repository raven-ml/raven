(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The token file holds the text's ids, and the windows a run reads are the ones
   its positions name. *)

open Windtrap

(* Writing *)

(* GPT-2's byte-level alphabet: the printable bytes stand for themselves, the
   others for the code points from 256 up, in order. *)
let byte_char b =
  let printable b = (b >= 33 && b <= 126) || (b >= 161 && b <> 173) in
  let rec below i k =
    if i = b then k else below (i + 1) (if printable i then k else k + 1)
  in
  let u = if printable b then b else 256 + below 0 0 in
  let buf = Buffer.create 2 in
  Buffer.add_utf_8_uchar buf (Uchar.of_int u);
  Buffer.contents buf

(* Byte-level BPEs over GPT-2's pattern that merge two LFs, and a CR and an LF:
   cut where the pattern does not end a token, a text encodes otherwise than
   whole. One adds a space to a text that does not start with one. *)
let byte_level ~prefix =
  let nl = byte_char 10 and cr = byte_char 13 in
  Brot.bpe
    ~pre:(Brot.Pre_tokenizer.byte_level ~add_prefix_space:prefix ())
    ~vocab:
      ((nl ^ nl, 256)
      :: (cr ^ nl, 257)
      :: List.init 256 (fun b -> (byte_char b, b)))
    ~merges:[ (nl, nl); (cr, nl) ]
    ()

(* Word [i] is ["w<i>"], id [i]. *)
let words = 400

let word_level =
  Brot.word_level ~unk_token:"w0"
    ~vocab:(List.init words (fun i -> (Printf.sprintf "w%d" i, i)))
    ()

let encode tok text =
  Array.map Int32.of_int (Brot.encode_ids ~add_special_tokens:false tok text)

let ids path =
  Nx.to_array
    (Nx.unpack Nx.int32
       (Nx_io_unix.load path Nx_io.Npy.decode |> Result.error_to_failure))

let write ~piece tok text =
  let src = temp_file ~suffix:".txt" () and dst = temp_file ~suffix:".npy" () in
  Out_channel.with_open_bin src (fun oc -> output_string oc text);
  Corpus.write ~piece tok src dst;
  ids dst

(* The pieces [write] states: each the shortest run of the text left that holds
   [piece] bytes and ends at a cut, or else the text left whole. *)
let pieces text piece =
  let len = String.length text in
  let printable c = c >= '!' && c <= '~' in
  let cut i =
    let between j k =
      j >= 0 && k < len && printable text.[j] && printable text.[k]
    in
    (text.[i] = '\n' && between (i - 1) (i + 1))
    || text.[i] = '\r'
       && i + 1 < len
       && text.[i + 1] = '\n'
       && between (i - 1) (i + 2)
  in
  let cuts = List.filter cut (List.init len Fun.id) in
  let rec go start = function
    | [] -> if start = len then [] else [ String.sub text start (len - start) ]
    | i :: cuts ->
        if i + 1 - start >= piece then
          String.sub text start (i + 1 - start) :: go (i + 1) cuts
        else go start cuts
  in
  go 0 cuts

(* Texts of words, spaces, tabs and a non-ASCII character, and in four in five
   of them line breaks: LF, CRLF, two in a row, after a space and before one. *)
let text =
  let open Gen in
  let str = Format.pp_print_string in
  let word = map (Printf.sprintf "w%d") (int_range 0 (words - 1)) in
  let fragment breaks =
    let seps = [ " "; "\t"; "é" ] in
    let seps =
      if breaks then seps @ [ "\n"; "\r\n"; "\n\n"; " \n"; "\n " ] else seps
    in
    frequency [ (3, word); (2, of_list ~pp:str seps) ]
  in
  with_pp
    (fun ppf s -> Format.fprintf ppf "%S" s)
    (let* breaks = frequency [ (1, constant false); (4, constant true) ] in
     map (String.concat "") (list ~size:(int_range 0 120) (fragment breaks)))

let has sub s =
  let n = String.length sub in
  let rec at i =
    i + n <= String.length s && (String.sub s i n = sub || at (i + 1))
  in
  at 0

let test_write =
  prop "the token file holds each piece's ids, the whole text's for GPT-2"
    Gen.(pair text (frequency [ (4, int_range 1 32); (1, int_range 33 1024) ]))
    (fun (text, piece) ->
      let pieces = pieces text piece in
      cover "a CRLF line end" (has "\r\n" text);
      cover "a CRLF before white space" (has "\r\n " text || has "\r\n\t" text);
      cover "a space before a break" (has " \n" text);
      cover "two breaks before a word" (has "\n\nw" text);
      cover "a tab and a non-ASCII character" (has "\t" text && has "é" text);
      cover "a break at the end" (String.ends_with ~suffix:"\n" text);
      cover "no line break" (not (String.contains text '\n'));
      cover "several pieces" (List.length pieces > 1);
      cover "a piece that ends in a CR"
        (List.exists (String.ends_with ~suffix:"\r") pieces);
      cover "a piece over several reads"
        (List.exists (fun p -> String.length p > 2 * piece) pieces);
      let tokenizers =
        [
          ("byte-level", byte_level ~prefix:false, true);
          ("word-level", word_level, true);
          ("byte-level with a prefix space", byte_level ~prefix:true, false);
        ]
      in
      List.iter
        (fun (name, tok, whole) ->
          let got = write ~piece tok text in
          equal ~msg:(name ^ ", pieces") (array int32)
            (Array.concat (List.map (encode tok) pieces))
            got;
          if whole then
            equal ~msg:(name ^ ", whole text") (array int32) (encode tok text)
              got)
        tokenizers)

(* A text without cuts is one piece, read in many: with reads of 512 bytes, 8
   MiB is 16,384 of them, which a search from the start at each read would make
   quadratic. A line that starts with a space starts after no cut. *)
let test_uncut =
  cases
    ~id:(fun (name, _) -> name)
    "a long text without cuts is written in linear time"
    [
      ("CRLF lines that start with a space", "w1 w2\r\n ");
      ("one line", "w1 w2 ");
    ]
    (fun (_, unit) ->
      let text =
        String.concat ""
          (List.init ((8 lsl 20) / String.length unit) (fun _ -> unit))
      in
      equal (array int32) (encode word_level text)
        (write ~piece:512 word_level text))

(* Reading *)

(* A token file of the ids [0] to [k - 1]: token [i] is [i], so a window names
   its start. *)
let token_file k =
  let path = temp_file ~suffix:".npy" () in
  Nx_io_unix.save path (Nx_io.Npy.encode (Nx.arange Nx.int32 0 k 1))
  |> Result.error_to_failure;
  path

let rows t =
  let a = Nx.to_array t and c = Nx.dim 1 t in
  List.init (Nx.dim 0 t) (fun i -> Array.sub a (i * c) c)

(* Window [w] holds tokens [w seq] to [w seq + seq]. *)
let window ~seq w = Array.init (seq + 1) (fun j -> Int32.of_int ((w * seq) + j))

(* A token file's geometry: a window length [seq], a file of [k > seq] tokens,
   and a key's seed. *)
let geometry =
  let open Gen in
  let* seq = int_range 1 40 in
  let+ k = int_range (seq + 1) 400 and+ seed = int in
  (seq, k, seed)

let test_epoch =
  prop "an epoch reads every window once"
    Gen.(pair geometry (int_range 0 4))
    (fun ((seq, k, seed), e) ->
      let path = token_file k in
      let n = Corpus.windows path ~seq in
      cover "one window" (n = 1);
      cover "an epoch after the first" (e > 0);
      equal ~msg:"windows" int ((k - 1) / seq) n;
      let read =
        rows (Corpus.batch (Nx.Rng.key seed) path ~n ~seq ~size:n (e * n))
      in
      equal
        (list (array int32))
        (List.init n (window ~seq))
        (List.sort compare read))

let test_positions =
  prop "a batch is the windows of its positions, one a row"
    Gen.(
      let* ((seq, k, _) as g) = geometry in
      let n = (k - 1) / seq in
      let+ p = int_range 0 (4 * n) and+ size = int_range 0 12 in
      (g, p, size))
    (fun ((seq, k, seed), p, size) ->
      let key = Nx.Rng.key seed and path = token_file k in
      let n = Corpus.windows path ~seq in
      cover "an empty batch" (size = 0);
      cover "a position after the first epoch" (p >= n);
      cover "a batch across an epoch's end"
        (size > 0 && p / n <> (p + size - 1) / n);
      equal
        (list (array int32))
        (List.concat_map
           (fun i -> rows (Corpus.batch key path ~n ~seq ~size:1 (p + i)))
           (List.init size Fun.id))
        (rows (Corpus.batch key path ~n ~seq ~size p)))

let () =
  exit
    (run "corpus"
       [
         group "writing" [ test_write; test_uncut ];
         group "reading" [ test_epoch; test_positions ];
       ])
