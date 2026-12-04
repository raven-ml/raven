(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Benchmark suite for Brot tokenizers using realistic fixtures. *)

open Brot

module Fixtures = struct
  (* Resolve fixtures next to the executable, not the working directory: the
     bench rule runs with the bench dir as cwd, dune exec with the project root
     — the exe path is the one stable anchor in both.

     The tokenizers are not committed. download_data.sh fetches them, each
     checked against its SHA-256, into data/, which dune copies beside the
     executable with the script, as CI does before building. A tokenizer that
     is not there is read from raven's cache, $RAVEN_CACHE_ROOT/brot (else
     $XDG_CACHE_HOME/raven/brot, else ~/.cache/raven/brot), into which the
     script fetches them first if it lacks it. *)
  let exe_dir = Filename.dirname Sys.executable_name

  let cache =
    let nonempty v =
      match Sys.getenv_opt v with Some "" | None -> None | d -> d
    in
    let root =
      match (nonempty "RAVEN_CACHE_ROOT", nonempty "XDG_CACHE_HOME") with
      | Some r, _ -> r
      | None, Some x -> Filename.concat x "raven"
      | None, None -> Filename.concat (Sys.getenv "HOME") ".cache/raven"
    in
    Filename.concat root "brot"

  let fetch =
    lazy
      (let script = Filename.concat exe_dir "download_data.sh" in
       (* Its progress goes to stderr, out of a report or a list. *)
       if
         Sys.command (Filename.quote_command "bash" [ script; cache ] ^ " 1>&2")
         <> 0
       then failwith (script ^ " failed"))

  let locate name =
    let beside = Filename.concat (Filename.concat exe_dir "data") name in
    let cached = Filename.concat cache name in
    if Sys.file_exists beside then beside
    else begin
      if not (Sys.file_exists cached) then Lazy.force fetch;
      cached
    end

  let read_file name =
    let path = locate name in
    let ic = open_in_bin path in
    let len = in_channel_length ic in
    let content = really_input_string ic len in
    close_in ic;
    content

  let load_tokenizer name =
    let path = locate name in
    match Brot_unix.from_file path with
    | Ok tok -> tok
    | Error msg ->
        failwith (Printf.sprintf "Failed to load tokenizer %s: %s" path msg)

  let short_text = read_file "news_1k.txt"
  let long_text = read_file "wiki_64k.txt"

  let batch_32 =
    let rec loop acc remaining =
      if remaining = 0 then List.rev acc
      else loop (short_text :: acc) (remaining - 1)
    in
    loop [] 32
end

let encode_single tok text = encode tok text
let encode_batch tok texts = encode_batch tok texts
let encode_batch_ids tok texts = encode_batch_ids tok texts
let decode_ids tok ids = decode tok ids

(* An executor over [d] domains started for the call, the caller's among them,
   as brot.mli shows. The bench handles no signal, so it blocks none. *)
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

(* [tokenizer], a BPE one read from [name], rebuilt with no pretoken cache. Its
   merges are read from the file, which the tokenizer does not expose. *)
let uncached name tokenizer =
  let json =
    match Jsont_bytesrw.decode_string Jsont.json (Fixtures.read_file name) with
    | Ok json -> json
    | Error e -> failwith e
  in
  let mem key = function
    | Jsont.Object (members, _) -> (
        match List.find_opt (fun ((k, _), _) -> k = key) members with
        | Some (_, v) -> v
        | None -> failwith ("no member " ^ key))
    | _ -> failwith ("no object around " ^ key)
  in
  let model = mem "model" json in
  let merges =
    match mem "merges" model with
    | Jsont.Array (merges, _) ->
        List.map
          (function
            | Jsont.String (m, _) -> (
                match String.index_opt m ' ' with
                | Some i ->
                    ( String.sub m 0 i,
                      String.sub m (i + 1) (String.length m - i - 1) )
                | None -> failwith m)
            | _ -> failwith "a merge that is not a string")
          merges
    | _ -> failwith "no merges"
  in
  let ignore_merges =
    match mem "ignore_merges" model with Jsont.Bool (b, _) -> b | _ -> false
  in
  bpe ?normalizer:(normalizer tokenizer) ?pre:(pre_tokenizer tokenizer)
    ?post:(post_processor tokenizer) ~added_tokens:(added_tokens tokenizer)
    ~vocab:(vocab tokenizer) ~merges ~ignore_merges ~cache_capacity:0 ()

let make_suite ?(extra = []) ~label ~tokenizer () =
  let open Fixtures in
  let decode_input =
    let encoding = encode tokenizer long_text in
    Array.copy (Encoding.ids encoding)
  in
  let benches =
    [
      Thumper.bench "Encode/single_short" (fun () ->
          encode_single tokenizer short_text);
      Thumper.bench "Encode/single_long" (fun () ->
          encode_single tokenizer long_text);
      Thumper.bench "Encode/ids_long" (fun () -> encode_ids tokenizer long_text);
      Thumper.bench "Encode/batch_32" (fun () ->
          encode_batch tokenizer batch_32);
      Thumper.bench "Encode/batch_ids_32" (fun () ->
          encode_batch_ids tokenizer batch_32);
      Thumper.bench "Decode/long" (fun () -> decode_ids tokenizer decode_input);
    ]
    @ extra
  in
  Thumper.group label benches

(* Llama 3's pre-tokenizer: a split on the cl100k regular expression, then the
   byte-level encoding of its pieces. *)
let split_cl100k =
  Pre_tokenizer.sequence
    [
      Pre_tokenizer.split_regex
        ~pattern:
          {re|(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+|re}
        ~behavior:`Isolated ();
      Pre_tokenizer.byte_level ~add_prefix_space:false ~use_regex:false ();
    ]

let o200k_pattern =
  String.concat "|"
    [
      {re|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|re};
      {re|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|re};
      {re|\p{N}{1,3}|re};
      {re| ?[^\s\p{L}\p{N}]+[\r\n/]*|re};
      {re|\s*[\r\n]+|re};
      {re|\s+(?!\S)|re};
      {re|\s+|re};
    ]

(* Kimi K2's pattern, which no walker runs: its words leave the Han script out
   by class intersection. *)
let kimi_pattern =
  String.concat "|"
    [
      {re|[\p{Han}]+|re};
      {re|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|re};
      {re|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|re};
      {re|\p{N}{1,3}|re};
      {re| ?[^\s\p{L}\p{N}]+[\r\n]*|re};
      {re|\s*[\r\n]+|re};
      {re|\s+(?!\S)|re};
      {re|\s+|re};
    ]

let isolated pattern =
  Pre_tokenizer.split_regex ~pattern ~behavior:`Isolated ()

(* o200k's pattern in a group, which no walker recognises, so that it runs on
   the regular expression. *)
let o200k_automaton = "(?:" ^ o200k_pattern ^ ")"

(* gpt-oss's pre-tokenizer: the o200k split, then the byte-level encoding. *)
let split_o200k =
  Pre_tokenizer.sequence
    [
      isolated o200k_pattern;
      Pre_tokenizer.byte_level ~add_prefix_space:false ~use_regex:false ();
    ]

(* Mistral NeMo's: the Tekken split, then the byte-level encoding. *)
let split_tekken =
  Pre_tokenizer.sequence
    [
      Pre_tokenizer.split_regex
        ~pattern:
          (String.concat "|"
             [
               {re|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|re};
               {re|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|re};
               {re|\p{N}|re};
               {re| ?[^\s\p{L}\p{N}]+[\r\n/]*|re};
               {re|\s*[\r\n]+|re};
               {re|\s+(?!\S)|re};
               {re|\s+|re};
             ])
        ~behavior:`Isolated ();
      Pre_tokenizer.byte_level ~add_prefix_space:false ~use_regex:false ();
    ]

(* Pre-tokenization on its own: the span walkers, plus the pieces and offsets
   [pre_tokenize] builds from them. *)
let pre_tokenizer_suite =
  let open Fixtures in
  let case label pre =
    Thumper.bench label (fun () -> Pre_tokenizer.pre_tokenize pre long_text)
  in
  Thumper.group "Pre-tokenize"
    [
      case "byte_level" (Pre_tokenizer.byte_level ());
      case "bert" Pre_tokenizer.bert;
      case "whitespace" Pre_tokenizer.whitespace;
      case "metaspace" (Pre_tokenizer.metaspace ());
      case "split_cl100k" split_cl100k;
      case "split_o200k" split_o200k;
      case "split_tekken" split_tekken;
      (* The regular expression path: the automaton warm, the pattern compiled,
         and its first match, which builds the automaton's states. *)
      case "regex/kimi" (isolated kimi_pattern);
      case "regex/o200k" (isolated o200k_automaton);
      Thumper.bench "regex/o200k/compile" (fun () -> isolated o200k_automaton);
      Thumper.bench "regex/o200k/cold" (fun () ->
          Pre_tokenizer.pre_tokenize (isolated o200k_automaton) short_text);
      Thumper.bench "byte_level/short" (fun () ->
          Pre_tokenizer.pre_tokenize (Pre_tokenizer.byte_level ()) short_text);
    ]

let all_benchmarks =
  let open Fixtures in
  (* Sixteen documents that stay in the cache: the added-token scan of every
     document is the most of what a pass spends outside the walk and the probe,
     so a slower search shows here. *)
  let gpt2 =
    let tokenizer = load_tokenizer "gpt2.json" in
    let many = List.init 16 (fun _ -> long_text) in
    make_suite ~label:"GPT-2" ~tokenizer
      ~extra:
        [
          Thumper.bench "Encode/batch_ids_many" (fun () ->
              encode_batch_ids tokenizer many);
        ]
      ()
  in
  (* Four texts of 64 KB over four domains: each fills a chunk, the least a
     batch is spread by, so three domains are spawned for the call, and they
     take the encoder states the calls before left in the model. The row times
     the batch alone: Gc.counters reads the calling domain's words only, and
     which chunks the caller claims is a race, so its words vary from call to
     call. *)
  let bert =
    let tokenizer = load_tokenizer "bert_base.json" in
    let batch = [ long_text; long_text; long_text; long_text ] in
    make_suite ~label:"BERT-base" ~tokenizer
      ~extra:
        [
          Thumper.bench "Encode/batch_ids_long_domains"
            ~metrics:[ Thumper.Metric.wall_time ] (fun () ->
              Brot.encode_batch_ids tokenizer ~exec:(spawn 4) batch);
        ]
      ()
  in
  let llama =
    make_suite ~label:"LLaMA" ~tokenizer:(load_tokenizer "llama.json") ()
  in
  (* Llama 3 without a pretoken cache: every pretoken of every call takes the
     path each new pretoken of a first encode takes, the whole-word lookup of
     ignore_merges then the merge, which the cached rows reach only once. *)
  let llama3 =
    let tokenizer = load_tokenizer "llama3.json" in
    let cold = uncached "llama3.json" tokenizer in
    make_suite ~label:"Llama-3" ~tokenizer
      ~extra:
        [
          Thumper.bench "Encode/ids_long_cold" (fun () ->
              encode_ids cold long_text);
        ]
      ()
  in
  (* Unigram behind SentencePiece's Precompiled normalizer. *)
  let t5 =
    make_suite ~label:"T5-base" ~tokenizer:(load_tokenizer "t5_base.json") ()
  in
  (* SentencePiece BPE behind a Metaspace pre-tokenizer, its added tokens
     matched against raw text. *)
  let mistral =
    make_suite ~label:"Mistral" ~tokenizer:(load_tokenizer "mistral.json") ()
  in
  [ pre_tokenizer_suite; gpt2; bert; llama; llama3; t5; mistral ]

let () = Thumper.run "brot" all_benchmarks |> exit
