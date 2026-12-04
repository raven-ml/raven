(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The model against sentence-transformers.

   tiny/ holds a transformers BertModel of all-MiniLM-L6-v2's architecture at
   small dimensions (32 floats, 2 layers of 4 heads, 24 positions), every
   parameter drawn at random, a WordPiece tokenizer over 79 tokens, fixed texts,
   and sentence-transformers' embeddings of them under a token limit of 16, at
   float32 and float64 (gen/tiny.py).

   The embeddings are compared as accurate as sentence-transformers: their
   distance to its float64 embeddings is at most [c] times its own float32
   distance to them, the largest over every element. [c = 16] leaves four bits
   to how roundings fall at float32, and lies far below what a different
   function moves (GELU's tanh form, another layer norm eps, a dropped token),
   and below a narrowing to float16's 11 bits, 2^13 times float32's rounding. *)

open Windtrap
module M = Minilm.Model

let max_tokens = 16
let c = 16.

(* The laws' tolerance: two float32 computations of one embedding, whose
   elements lie below 1, differ by a few roundings of at most 6e-8 each. *)
let tol = 1e-6
let read f = In_channel.with_open_bin f In_channel.input_all

let config =
  match Jsont_bytesrw.decode_string Jsont.json (read "tiny/config.json") with
  | Ok j -> j
  | Error e -> failwith e

let tokenizer = Result.get_ok (Brot_unix.from_file "tiny/tokenizer.json")

let archive =
  Nx_io_unix.load "tiny/model.safetensors" Nx_io.Safetensors.decode
  |> Result.error_to_failure

let entries =
  List.map
    (fun n -> (n, Option.get (Nx_io.Archive.find n archive)))
    (Nx_io.Archive.names archive)

let model = M.v ~config ~tokenizer ~max_tokens entries

let texts =
  let lines = String.split_on_char '\n' (read "tiny/texts.txt") in
  List.filteri (fun i _ -> i < List.length lines - 1) lines

let host x = Nx.to_array (Nx.cast Nx.float64 x)

let npy f =
  let (Nx.P x) =
    Nx_io_unix.load f Nx_io.Npy.decode |> Result.error_to_failure
  in
  host x

let distance a b =
  Array.fold_left max 0. (Array.map2 (fun a b -> abs_float (a -. b)) a b)

let reference =
  test "embeddings are as accurate as sentence-transformers'" (fun () ->
      let want32 = npy "tiny/embeddings32.npy" in
      let want64 = npy "tiny/embeddings64.npy" in
      let got = M.embed model texts in
      equal (array int) [| List.length texts; 32 |] (Nx.shape got);
      let bound = c *. distance want32 want64 in
      equal (array (float bound)) want64 (host got))

let dim = test "dim is hidden_size" (fun () -> equal int 32 (M.dim model))

let empty =
  test "no text has no row" (fun () ->
      equal (array int) [| 0; 32 |] (Nx.shape (M.embed model [])))

(* Texts of the tokenizer's words, its unknown characters, an accent, a special
   token's text, and none: up to 25 words, so that some pass the token limit. *)
let words =
  [
    "the";
    "Cat";
    "dog";
    "sat";
    "on";
    "mat";
    "running";
    "played";
    "fast";
    "slow";
    "Café";
    "zz";
    "\u{2603}";
    "!";
    ",";
    "[MASK]";
    "";
  ]

let text =
  Gen.map (String.concat " ")
    (Gen.list ~size:(Gen.int_range 0 25) (Gen.of_list words))

let tokens t = Array.length (Brot.encode_ids tokenizer t)
let row i x = host (Nx.slice [ I i ] x)

let unit_norm =
  prop "every embedding has norm 1"
    (Gen.list ~size:(Gen.int_range 1 4) text)
    (fun ts ->
      cover "a text past the limit"
        (List.exists (fun t -> tokens t > max_tokens) ts);
      cover "a text within it"
        (List.exists (fun t -> tokens t <= max_tokens) ts);
      let e = M.embed model ts in
      List.iteri
        (fun i _ ->
          let norm =
            sqrt (Array.fold_left (fun s x -> s +. (x *. x)) 0. (row i e))
          in
          equal (float tol) 1. norm)
        ts)

(* A text's embedding is the same alone and beside a longer or shorter text,
   which pads it or is padded. *)
let padding =
  prop "an embedding does not depend on the texts beside it"
    (Gen.pair text text) (fun (a, b) ->
      cover "padded" (tokens a < tokens b);
      cover "pads the other" (tokens a > tokens b);
      let alone = row 0 (M.embed model [ a ]) in
      let beside = row 0 (M.embed model [ a; b ]) in
      equal (array (float tol)) alone beside)

(* Words after the token limit change nothing. *)
let limit =
  prop "tokens past the limit are cut" (Gen.pair text text) (fun (a, b) ->
      assume (tokens a > max_tokens);
      let e t = row 0 (M.embed model [ t ]) in
      equal (array (float tol)) (e a) (e (a ^ " " ^ b ^ " the cat")))

(* A float64 entry is cast to float32, which gives back the float32 entry: the
   same model. *)
let cast =
  test "float64 entries give float32's embeddings" (fun () ->
      let wide =
        List.map
          (fun (n, Nx.P x) ->
            match Nx.Dtype.equal_witness (Nx.dtype x) Nx.float32 with
            | Some Type.Equal -> (n, Nx.P (Nx.cast Nx.float64 x))
            | None -> (n, Nx.P x))
          entries
      in
      let m = M.v ~config ~tokenizer ~max_tokens wide in
      equal (array float_exact)
        (host (M.embed model texts))
        (host (M.embed m texts)))

(* A tokenizer that adds no special tokens gives the empty text no token.
   sentence-transformers divides the zero sum by the count floored at 1e-9 and
   normalises the zero mean to zeros. *)
let no_tokens =
  test "a text of no tokens embeds as zeros" (fun () ->
      let bare = Brot.wordpiece ~vocab:(Brot.vocab tokenizer) () in
      let m = M.v ~config ~tokenizer:bare ~max_tokens entries in
      equal (array int) [||] (Brot.encode_ids bare "");
      let e = M.embed m [ ""; "the" ] in
      equal (array float_exact) (Array.make 32 0.) (row 0 e);
      let norm =
        sqrt (Array.fold_left (fun s x -> s +. (x *. x)) 0. (row 1 e))
      in
      equal (float tol) 1. norm)

let with_member name value =
  match config with
  | Jsont.Object (mems, meta) ->
      let mems = List.filter (fun ((n, _), _) -> n <> name) mems in
      let mems =
        match value with
        | None -> mems
        | Some v -> ((name, Jsont.Meta.none), v) :: mems
      in
      Jsont.Object (mems, meta)
  | _ -> assert false

let refuses =
  test "refuses what it does not compute" (fun () ->
      let v ?(config = config) ?(max_tokens = max_tokens) entries () =
        ignore (M.v ~config ~tokenizer ~max_tokens entries)
      in
      let failure sub = Exn.failure ~sub in
      raises_match
        (Exn.invalid_arg ~sub:"max_tokens 1")
        (v ~max_tokens:1 entries);
      raises_match
        (Exn.invalid_arg ~sub:"max_tokens 25")
        (v ~max_tokens:25 entries);
      let relu = Some (Jsont.Json.string "relu") in
      raises_match
        (failure "hidden_act \"relu\"")
        (v ~config:(with_member "hidden_act" relu) entries);
      let rel = Some (Jsont.Json.string "relative_key") in
      raises_match
        (failure "position_embedding_type \"relative_key\"")
        (v ~config:(with_member "position_embedding_type" rel) entries);
      raises_match
        (failure "num_hidden_layers")
        (v ~config:(with_member "num_hidden_layers" None) entries);
      let missing = "encoder.layer.1.output.LayerNorm.bias" in
      raises_match (failure missing)
        (v (List.filter (fun (n, _) -> n <> missing) entries));
      let small = "embeddings.word_embeddings.weight" in
      let shrunk =
        List.map
          (fun (n, p) ->
            if n = small then (n, Nx.P (Nx.zeros Nx.float32 [| 3; 32 |]))
            else (n, p))
          entries
      in
      raises_match (failure small) (v shrunk))

let () =
  exit
    (run "minilm.model"
       [
         group "sentence-transformers" [ reference; dim; empty ];
         group "laws" [ unit_norm; padding; limit; cast; no_tokens ];
         group "checkpoint" [ refuses ];
       ])
