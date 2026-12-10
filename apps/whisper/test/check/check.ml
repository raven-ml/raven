(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The port against the oracle, on the full rank files and the released
   checkpoints: each command prints one line per difference and a count, and
   exits 1 if there is one. *)

open Whisper_support
module T = Whisper.Tokenizer

let diffs = ref 0

let diff fmt =
  incr diffs;
  Printf.printf ("DIFF " ^^ fmt ^^ "\n%!")

let ids a = String.concat " " (Array.to_list (Array.map string_of_int a))

let check_ids what want got =
  if want <> got then diff "%s: want [%s] got [%s]" what (ids want) (ids got)

let check_int what want got =
  if want <> got then diff "%s: want %d got %d" what want got

let check_string what want got =
  if want <> got then diff "%s: want %S got %S" what want got

(* Tokenizer *)

let configs =
  [
    ("gpt2", "gpt2.tiktoken", 99);
    ("multilingual99", "multilingual.tiktoken", 99);
    ("multilingual100", "multilingual.tiktoken", 100);
  ]

let read path = In_channel.with_open_bin path In_channel.input_all

let tokenizer assets (_, file, languages) =
  match T.of_ranks ~languages (read (Filename.concat assets file)) with
  | Ok t -> t
  | Error e -> failwith e

let tables name t oracle =
  let o = Json.read (Filename.concat oracle (name ^ ".json")) in
  let field k = Json.int (Json.mem k o) in
  let at what = name ^ " " ^ what in
  check_int (at "n_vocab") (field "n_vocab") (T.vocab_size t);
  List.iter
    (fun (k, s) -> check_int (at k) (field k) (T.special t s))
    [
      ("eot", T.End_of_text);
      ("sot", Start_of_transcript);
      ("sot_prev", Start_of_prev);
      ("sot_lm", Start_of_lm);
      ("no_speech", No_speech);
      ("no_timestamps", No_timestamps);
      ("timestamp_begin", Timestamp 0);
      ("timestamp_last", Timestamp 1500);
      ("transcribe", Task Transcribe);
      ("translate", Task Translate);
    ];
  (* Every special: its id decodes to its text. *)
  let specials = Json.list (Json.mem "special_tokens" o) in
  check_int (at "special count") (List.length specials)
    (T.vocab_size t - T.special t End_of_text);
  List.iter
    (fun p ->
      match Json.list p with
      | [ s; id ] ->
          let s = Json.string s and id = Json.int id in
          check_string
            (at "special " ^ s)
            s
            (T.decode_with_timestamps t [| id |])
      | _ -> failwith "special_tokens")
    specials;
  check_ids (at "language tokens")
    (Json.ints (Json.mem "all_language_tokens_sorted" o))
    (Array.map (fun c -> T.special t (Language c)) (T.languages t));
  List.iter
    (fun (key, v) ->
      let prompt =
        match String.split_on_char '/' key with
        | [ "default" ] -> None
        | [ code; "transcribe" ] -> Some (code, T.Transcribe)
        | [ code; "translate" ] -> Some (code, T.Translate)
        | _ -> failwith key
      in
      let seq = T.sot_sequence t prompt in
      check_ids (at "sot " ^ key) (Json.ints (Json.mem "sot_sequence" v)) seq;
      check_ids
        (at "sot+notimestamps " ^ key)
        (Json.ints (Json.mem "including_notimestamps" v))
        (Array.append seq [| T.special t No_timestamps |]))
    (Json.mems (Json.mem "sot_sequences" o));
  check_ids (at "non_speech")
    (Json.ints (Json.mem "non_speech_tokens" o))
    (T.non_speech t);
  List.iter
    (fun (s, v) -> check_ids (at "encode " ^ s) (Json.ints v) (T.encode t s))
    (Json.mems (Json.mem "probe_encodings" o))

(* Where upstream's encode refuses special-token text, ours encodes it as text:
   tiktoken's encode_ordinary, from ordinary.json. *)
let corpus tokenizers oracle ordinary =
  let n = ref 0 in
  In_channel.with_open_bin (Filename.concat oracle "corpus.jsonl") (fun ic ->
      In_channel.input_lines ic
      |> List.iter (fun line ->
          let r = Json.of_string line in
          let text = Json.string (Json.mem "text" r) in
          List.iter
            (fun (name, t) ->
              incr n;
              let u = Json.mem name r in
              let e = Json.mem "encode" u in
              let want, decoded =
                match Json.mems e with
                | ("ids", ids) :: _ ->
                    (Json.ints ids, Json.string (Json.mem "decode" u))
                | _ ->
                    let o = Json.list (Json.mem name ordinary) in
                    let row =
                      List.find
                        (fun p -> Json.string (List.hd (Json.list p)) = text)
                        o
                    in
                    (Json.ints (List.nth (Json.list row) 1), text)
              in
              let got = T.encode t text in
              check_ids (Printf.sprintf "%s encode %S" name text) want got;
              check_string
                (Printf.sprintf "%s decode %S" name text)
                decoded (T.decode t got))
            tokenizers));
  !n

let decodes tokenizers oracle =
  let n = ref 0 in
  In_channel.with_open_bin (Filename.concat oracle "decode.jsonl") (fun ic ->
      In_channel.input_lines ic
      |> List.iter (fun line ->
          incr n;
          let r = Json.of_string line in
          let t =
            List.assoc (Json.string (Json.mem "tokenizer" r)) tokenizers
          in
          let ids = Json.ints (Json.mem "ids" r) in
          let what =
            Json.string (Json.mem "tokenizer" r)
            ^ " "
            ^ Json.string (Json.mem "case" r)
          in
          check_string (what ^ " decode")
            (Json.string (Json.mem "decode" r))
            (T.decode t ids);
          check_string
            (what ^ " decode_with_timestamps")
            (Json.string (Json.mem "decode_with_timestamps" r))
            (T.decode_with_timestamps t ids)));
  !n

let check_tokenizer assets oracle ordinary =
  let tokenizers =
    List.map (fun ((name, _, _) as c) -> (name, tokenizer assets c)) configs
  in
  List.iter (fun (name, t) -> tables name t oracle) tokenizers;
  let n = corpus tokenizers oracle (Json.read ordinary) in
  let m = decodes tokenizers oracle in
  Printf.printf
    "tokenizer: 3 tables, %d encodings, %d decodings: %d differences\n" n m
    !diffs

(* Model *)

let f64 x = Nx.cast Nx.float64 x
let max_abs x = Nx.item [] (Nx.max (Nx.abs (f64 x)))
let max_diff a b = Nx.item [] (Nx.max (Nx.abs (Nx.sub (f64 a) (f64 b))))

let entry name a =
  match Nx_io.Archive.find name a with
  | Some p -> p
  | None -> failwith ("no entry " ^ name)

let float32 name a = Nx.unpack Nx.float32 (entry name a)
let float64 name a = Nx.unpack Nx.float64 (entry name a)

(* The two comparisons of {!Tolerance}, each a difference when it fails and
   [(distance, allowed)]: [same] is the port at float64 against upstream's
   float64 output; [accurate] the port at float32 against it, at most
   {!Tolerance.c} times upstream's own float32 distance. *)
let same what depths up64 got64 =
  let tol = Tolerance.same depths ~n:(Nx.numel up64) (max_abs up64) in
  let e = max_diff up64 got64 in
  if e > tol then diff "%s: %.3g from upstream, allowed %.3g" what e tol;
  (e, tol)

let accurate what ~up32 ~up64 got =
  let bound = Tolerance.c *. max_diff up32 up64 in
  let e = max_diff up64 got in
  if e > bound then diff "%s: %.3g from float64, allowed %.3g" what e bound;
  (e, bound)

(* The first greedy token after upstream's filters at the first step
   (whisper/decoding.py): SuppressBlank bans [encode " "] and the end of text,
   SuppressTokens the non-speech ids and the specials no transcript holds. With
   timestamps, ApplyTimestampRules leaves only the timestamps of the first
   second ([max_initial_timestamp] 1.0 s, 50 steps of 0.02 s). *)
let first_token t ~timestamps logits =
  let banned =
    Array.concat
      [
        T.encode t " ";
        [| T.special t End_of_text |];
        T.non_speech t;
        Array.map (T.special t)
          [|
            Task Transcribe;
            Task Translate;
            Start_of_transcript;
            Start_of_prev;
            Start_of_lm;
            No_speech;
          |];
      ]
  in
  let l = Array.copy logits in
  Array.iter (fun id -> l.(id) <- Float.neg_infinity) banned;
  let ts = T.special t (Timestamp 0) in
  if timestamps then
    Array.iteri
      (fun id _ -> if id < ts || id > ts + 50 then l.(id) <- Float.neg_infinity)
      l;
  let best = ref 0 in
  Array.iteri (fun i x -> if x > l.(!best) then best := i) l;
  !best

let argmax a =
  let best = ref 0 in
  Array.iteri (fun i x -> if x > a.(!best) then best := i) a;
  !best

let greedy_first dir name protocol id =
  let file = Filename.concat dir (Printf.sprintf "%s-%s.jsonl" name protocol) in
  In_channel.with_open_bin file (fun ic ->
      let rec find () =
        match In_channel.input_line ic with
        | None -> failwith (file ^ ": no " ^ id)
        | Some line ->
            let r = Json.of_string line in
            if Json.string (Json.mem "id" r) = id then
              Json.int
                (Json.mem "token" (List.hd (Json.list (Json.mem "steps" r))))
            else find ()
      in
      find ())

let row logits i =
  Array.init (Nx.dim 2 logits) (fun j -> Nx.item [ 0; i; j ] logits)

let check_model weights assets oracle features greedy name ids =
  let path = Filename.concat weights (name ^ ".pt") in
  let m = Whisper.Model.load Nx.float32 path in
  let m64 = Whisper.Model.load Nx.float64 path in
  let d = m.dims in
  let multilingual = Whisper.Model.multilingual d in
  let t =
    let file =
      if multilingual then "multilingual.tiktoken" else "gpt2.tiktoken"
    in
    match
      T.of_ranks
        ~languages:(Whisper.Model.languages d)
        (read (Filename.concat assets file))
    with
    | Ok t -> t
    | Error e -> failwith e
  in
  let sot =
    T.sot_sequence t (if multilingual then Some ("en", Transcribe) else None)
  in
  let tokens = Array.append sot [| T.special t No_timestamps |] in
  let n = Array.length tokens in
  List.iter
    (fun id ->
      let o =
        Nx_io_unix.load
          (Filename.concat oracle (Printf.sprintf "%s.%s.npz" name id))
          Nx_io.Npz.decode
        |> Result.error_to_failure
      in
      let mel =
        Nx.unpack Nx.float32
          (Nx_io_unix.load
             (Filename.concat features
                (Printf.sprintf "%s.mel%d.short.npy" id d.n_mels))
             Nx_io.Npy.decode
          |> Result.error_to_failure)
      in
      let mel = Nx.unsqueeze ~axes:[ 0 ] (Nx.transpose mel) in
      let at what = Printf.sprintf "%s %s %s" name id what in
      (* Encoder *)
      let up = float32 "encoder" o and up64 = float64 "encoder.f64" o in
      let enc = Whisper.Model.encode m mel in
      let enc64 = Whisper.Model.encode m64 (f64 mel) in
      let flat x = Nx.reshape [| d.n_audio_ctx; d.n_audio_state |] x in
      let e64, tol64 =
        same (at "encoder f64") (Tolerance.encoder d) up64 (flat enc64)
      in
      let e, bound = accurate (at "encoder") ~up32:up ~up64 (flat enc) in
      (* Upstream's manual path scales q and k by d^-1/4 each; its default,
         SDPA, the scores by d^-1/2. *)
      let manual = float32 "encoder.manual" o in
      Printf.printf
        "%s: encoder |max| %.3g; at float64 %.3g from upstream (allowed %.3g); \
         at float32 %.3g from upstream's float64 (allowed %.3g, upstream's own \
         %.3g), %.3g from upstream's float32, %.3g from its manual path\n\
         %!"
        (name ^ " " ^ id)
        (max_abs up) e64 tol64 e bound (max_diff up up64)
        (max_diff up (flat enc))
        (max_diff manual (flat enc));
      (* Decoder: the notimestamps protocol's initial tokens fed at once. *)
      check_ids (at "initial tokens")
        (Array.map Int64.to_int
           (Nx.to_array (Nx.unpack Nx.int64 (entry "tokens" o))))
        tokens;
      let ids = Nx.create Nx.int64 [| 1; n |] (Array.map Int64.of_int tokens) in
      let logits m enc =
        let room =
          Kaun.Cache_index.room Nx.Host.on
            (Lanes { batch = 1; length = d.n_text_ctx })
        in
        let index =
          Kaun.Cache_index.lanes room
            (Nx.init Nx.int64 [| 1; n |] (fun i -> Int64.of_int i.(1)))
        in
        let caches = Whisper.Model.state m room in
        Whisper.Model.logits m
          (fst
             (Whisper.Model.decode m
                (Whisper.Model.audio m enc)
                caches index ids))
      in
      let got = logits m enc and got64 = logits m64 enc64 in
      let up = Nx.unsqueeze ~axes:[ 0 ] (float32 "logits" o) in
      let up64 = Nx.unsqueeze ~axes:[ 0 ] (float32 "logits.f64" o) in
      (* Both convert float64 logits to float32 (upstream's [.float()]), so at
         float64 the two are one float32 step apart at most. *)
      let tol64 = 2. *. Float.ldexp 1. (-24) *. max_abs up64 in
      let e64 = max_diff up64 got64 in
      if e64 > tol64 then
        diff "%s: %.3g from upstream, allowed %.3g" (at "logits f64") e64 tol64;
      let e, bound = accurate (at "logits") ~up32:up ~up64 got in
      Printf.printf
        "%s: logits |max| %.3g; at float64 %.3g from upstream (allowed %.3g); \
         at float32 %.3g from upstream's float64 (allowed %.3g, upstream's own \
         %.3g), %.3g from upstream's float32\n\
         %!"
        (name ^ " " ^ id)
        (max_abs up) e64 tol64 e bound (max_diff up up64) (max_diff up got);
      (* First tokens: raw argmax, and greedy after the first step's filters. *)
      List.iter
        (fun (protocol, i, timestamps) ->
          let ours = row got i and theirs = row up i in
          check_int (at (protocol ^ " argmax")) (argmax theirs) (argmax ours);
          let want = greedy_first greedy name protocol id in
          let tok = first_token t ~timestamps ours in
          check_int (at (protocol ^ " first token")) want tok;
          Printf.printf
            "%s: %s first token %d (upstream %d), argmax %d (upstream %d)\n%!"
            (name ^ " " ^ id)
            protocol tok want (argmax ours) (argmax theirs))
        [ ("notimestamps", n - 1, false); ("timestamps", n - 2, true) ])
    ids

(* Greedy decoding *)

(* A TSV file's rows, each as its (column, value) pairs. *)
let tsv path =
  match In_channel.with_open_bin path In_channel.input_lines with
  | [] -> []
  | header :: rows ->
      let cols = String.split_on_char '\t' header in
      List.filter_map
        (fun row ->
          if row = "" then None
          else Some (List.combine cols (String.split_on_char '\t' row)))
        rows

(* A JSON lines file's records by their "id". *)
let by_id path =
  let t = Hashtbl.create 256 in
  In_channel.with_open_bin path In_channel.input_lines
  |> List.iter (fun l ->
      if l <> "" then
        let r = Json.of_string l in
        Hashtbl.replace t (Json.string (Json.mem "id" r)) r);
  t

(* Our raw logits at step [i] of a decoding along [tokens]: the initial tokens
   at once, then one token a call, as {!Whisper.Decoding.decode} feeds them. *)
let step_row m (start : Whisper.Decoding.start) features tokens i =
  let context = m.Whisper.Model.dims.n_text_ctx in
  let audio = Whisper.Model.audio m features in
  let room =
    Kaun.Cache_index.room Nx.Host.on (Lanes { batch = 1; length = context })
  in
  let caches = Whisper.Model.state m room in
  let n = Array.length start.tokens in
  let span a b =
    Kaun.Cache_index.lanes room
      (Nx.init Nx.int64 [| 1; b - a |] (fun i -> Int64.of_int (a + i.(1))))
  in
  let ids a =
    Nx.create Nx.int64 [| 1; Array.length a |] (Array.map Int64.of_int a)
  in
  let h, caches =
    Whisper.Model.decode m audio caches (span 0 n) (ids start.tokens)
  in
  let rec go k caches h =
    if k = i then
      Whisper.Model.logits m (Nx.slice [ I 0; I (Nx.dim 1 h - 1) ] h)
    else
      let h, caches =
        Whisper.Model.decode m audio caches
          (span (n + k) (n + k + 1))
          (ids [| tokens.(k) |])
      in
      go (k + 1) caches h
  in
  go 0 caches h

(* A released model, its tokenizer and its language for English. *)
let release weights assets name =
  let m =
    Whisper.Model.load Nx.float32 (Filename.concat weights (name ^ ".pt"))
  in
  let d = m.dims in
  let multilingual = Whisper.Model.multilingual d in
  let t =
    let file =
      if multilingual then "multilingual.tiktoken" else "gpt2.tiktoken"
    in
    match
      T.of_ranks
        ~languages:(Whisper.Model.languages d)
        (read (Filename.concat assets file))
    with
    | Ok t -> t
    | Error e -> failwith e
  in
  (m, t, if multilingual then Some ("en", T.Transcribe) else None)

type outcome = {
  set : string;
  same : bool; (* The tokens are upstream's. *)
  got : Whisper.Decoding.result;
  sum : float; (* Our float32 sum of the chosen candidate. *)
  sum_logprob : float * float; (* Upstream's, and its float64 reference. *)
  avg_logprob : float * float;
  no_speech_prob : float * float;
  margin : float;
      (* The least margin upstream's steps came within: the gap of its two
         greatest filtered logits and the timestamp rule's [|t - x|], or a
         beam's selection, finish and proposal gaps. *)
}

let float_or_inf j = if Json.is_null j then Float.infinity else Json.float j

(* The step at which [got] first differs from [want], reported with upstream's
   gap there between its two greatest filtered logits and its timestamp rule's
   [t - x]. Our raw logits at that step go to [out]/[file]-STEP.npy, for
   {!excuse}. *)
let mismatch ~at ~out ~file m t start features r got =
  let want = Json.ints (Json.mem "tokens" r) in
  let rec first i =
    if i < Array.length got && i < Array.length want && got.(i) = want.(i) then
      first (i + 1)
    else i
  in
  let i = first 0 in
  let token a = if i < Array.length a then a.(i) else T.special t End_of_text in
  let s = List.nth (Json.list (Json.mem "steps" r)) i in
  let margin =
    match List.assoc_opt "ts_rule_margin" (Json.mems s) with
    | Some j when not (Json.is_null j) -> Printf.sprintf "%.6g" (Json.float j)
    | _ -> "none"
  in
  diff
    "%s: step %d samples %d, upstream %d (upstream's top two %d %d, gap %.6g, \
     t - x %s)"
    (at "tokens") i (token got) (token want)
    (Json.int (Json.mem "top1" s))
    (Json.int (Json.mem "top2" s))
    (float_or_inf (Json.mem "gap" s))
    margin;
  Printf.printf "STEP %s %d\n%!" file i;
  Nx_io_unix.save
    (Filename.concat out (Printf.sprintf "%s-%d.npy" file i))
    (Nx_io.Npy.encode (step_row m start features want i))
  |> Result.error_to_failure

let protocols = [ ("notimestamps", false); ("timestamps", true) ]
let sets = [ "test-clean"; "test-other" ]

(* The corpus WER of [outcomes]' texts after English.normalize. *)
let corpus ~refs texts =
  Whisper.Wer.corpus
    (List.map
       (fun (id, text) ->
         ( Whisper.English.normalize (List.assoc id refs),
           Whisper.English.normalize text ))
       texts)

let summary ~at ~refs outcomes =
  let same = List.filter (fun (_, o) -> o.same) outcomes in
  (* [max |ours - up64|] and [max |up32 - up64|] over the utterances with
     upstream's tokens. *)
  let accurate what field value =
    let ours, up =
      List.fold_left
        (fun (ours, up) (_, o) ->
          let up32, up64 = field o in
          ( Float.max ours (Float.abs (value o -. up64)),
            Float.max up (Float.abs (up32 -. up64)) ))
        (0., 0.) same
    in
    let allowed = Tolerance.c *. up in
    if ours > allowed then
      diff "%s: %.3g from float64, allowed %.3g" (at what) ours allowed;
    Printf.sprintf "%s %.3g from float64 (upstream's own %.3g, allowed %.3g)"
      what ours up allowed
  in
  let sum = accurate "sum_logprob" (fun o -> o.sum_logprob) (fun o -> o.sum) in
  let avg =
    accurate "avg_logprob" (fun o -> o.avg_logprob) (fun o -> o.got.avg_logprob)
  in
  let ns =
    accurate "no_speech_prob"
      (fun o -> o.no_speech_prob)
      (fun o -> o.got.no_speech_prob)
  in
  let margin =
    List.fold_left
      (fun m (_, o) -> Float.min m o.margin)
      Float.infinity outcomes
  in
  let c = corpus ~refs (List.map (fun (id, o) -> (id, o.got.text)) outcomes) in
  ( c,
    Printf.sprintf
      "%d utterances, %d with upstream's tokens; upstream's least margin %.3g; \
       %s; %s; %s"
      (List.length outcomes) (List.length same) margin sum avg ns )

let wer_line (c : Whisper.Wer.counts) =
  Printf.sprintf "WER %.2f%%, S %d D %d I %d"
    (100. *. Whisper.Wer.rate c)
    c.substitutions c.deletions c.insertions

(* Upstream's log-mel of an utterance, [[| 3000; n |]]. *)
let upstream_mel features n id =
  Nx.transpose
    (Nx.unpack Nx.float32
       (Nx_io_unix.load
          (Filename.concat features (Printf.sprintf "%s.mel%d.short.npy" id n))
          Nx_io.Npy.decode
       |> Result.error_to_failure))

let encode_mel m mel = Whisper.Model.encode m (Nx.unsqueeze ~axes:[ 0 ] mel)

(* Each utterance's audio features under [m], from upstream's log-mel. *)
let encode m features id =
  encode_mel m (upstream_mel features m.Whisper.Model.dims.n_mels id)

let decode1 m t o search start features =
  let module D = Whisper.Decoding in
  let out = D.decode m t o search (D.starts [| start |]) features in
  (out, (D.results t o out).(0))

(* The least of a greedy record's steps' gaps and timestamp margins. *)
let greedy_margin r =
  List.fold_left
    (fun m s ->
      let ts =
        match List.assoc_opt "ts_rule_margin" (Json.mems s) with
        | Some j -> Float.abs (float_or_inf j)
        | None -> Float.infinity
      in
      Float.min m (Float.min ts (float_or_inf (Json.mem "gap" s))))
    Float.infinity
    (Json.list (Json.mem "steps" r))

(* Greedy decoding of each utterance, its audio features [encode m id], both
   protocols, against upstream's records. *)
let greedy_run ~what ~encode weights assets greedy greedy64 subset wer out name
    =
  let m, t, language = release weights assets name in
  let d = m.dims in
  let refs =
    List.map
      (fun r -> (List.assoc "id" r, List.assoc "transcript" r))
      (tsv subset)
  in
  let records protocol dir =
    by_id (Filename.concat dir (Printf.sprintf "%s-%s.jsonl" name protocol))
  in
  let records =
    List.map
      (fun (p, _) -> (p, (records p greedy, records p greedy64)))
      protocols
  in
  let outcomes = Hashtbl.create 512 in
  List.iteri
    (fun k (id, _) ->
      let features = encode m id in
      List.iter
        (fun (protocol, timestamps) ->
          let oracle, oracle64 = List.assoc protocol records in
          let r = Hashtbl.find oracle id and r64 = Hashtbl.find oracle64 id in
          let at what = Printf.sprintf "%s %s %s %s" name protocol id what in
          let o = { (Whisper.Decoding.options t) with timestamps } in
          let start = Whisper.Decoding.start t d o language in
          check_ids (at "initial tokens")
            (Json.ints (Json.mem "initial_tokens" r))
            start.tokens;
          let decoded, got = decode1 m t o Greedy start features in
          let same = got.tokens = Json.ints (Json.mem "tokens" r) in
          if same then
            check_string (at "text") (Json.string (Json.mem "text" r)) got.text
          else
            mismatch ~at ~out
              ~file:(Printf.sprintf "%s-%s-%s" name protocol id)
              m t start features r got.tokens;
          let both k =
            (Json.float (Json.mem k r), Json.float (Json.mem k r64))
          in
          let up32, up64 = both "avg_logprob" in
          let length =
            float (Array.length (Json.ints (Json.mem "tokens" r)) + 1)
          in
          Hashtbl.replace outcomes (protocol, id)
            {
              set = Json.string (Json.mem "set" r);
              same;
              got;
              sum = Nx.item [ 0; 0 ] decoded.sums;
              sum_logprob =
                (Json.float (Json.mem "sum_logprob" r), up64 *. length);
              avg_logprob = (up32, up64);
              no_speech_prob = both "no_speech_prob";
              margin = greedy_margin r;
            })
        protocols;
      if (k + 1) mod 20 = 0 then
        Printf.printf "%s: %d utterances\n%!" name (k + 1))
    refs;
  let wer = tsv wer in
  List.iter
    (fun (protocol, _) ->
      List.iter
        (fun set ->
          let at what = Printf.sprintf "%s %s %s %s" name protocol set what in
          let outcomes =
            List.filter_map
              (fun (id, _) ->
                match Hashtbl.find_opt outcomes (protocol, id) with
                | Some o when o.set = set -> Some (id, o)
                | _ -> None)
              refs
          in
          let c, line = summary ~at ~refs outcomes in
          let row =
            List.find
              (fun r ->
                List.assoc "model" r = name
                && List.assoc "protocol" r = protocol
                && List.assoc "set" r = set)
              wer
          in
          let field k = List.assoc k row in
          check_string (at "wer_pct") (field "wer_pct")
            (Printf.sprintf "%.2f" (100. *. Whisper.Wer.rate c));
          List.iter
            (fun (k, v) -> check_int (at k) (int_of_string (field k)) v)
            [
              ("ref_words", c.hits + c.substitutions + c.deletions);
              ("subs", c.substitutions);
              ("dels", c.deletions);
              ("ins", c.insertions);
            ];
          Printf.printf "%s %s %s: %s (upstream %s%%); %s\n%!" name protocol set
            (wer_line c) (field "wer_pct") line)
        sets)
    protocols;
  Printf.printf "%s %s: %d differences\n" name what !diffs

let check_greedy weights assets features =
  greedy_run ~what:"greedy"
    ~encode:(fun m id -> encode m features id)
    weights assets

(* End to end *)

(* [x]'s frames, its last repeated up to 3000: the oracle keeps a reference's
   frames up to the first of the floor frames past the audio, which all equal
   it. *)
let frames x =
  let k = Nx.dim 0 x in
  Nx.concatenate ~axis:0
    [
      x;
      Nx.broadcast_to [| 3000 - k; Nx.dim 1 x |] (Nx.slice [ R (k - 1, k) ] x);
    ]

(* The features' gates: within 1e-4 of the float64 reference, and so within 2e-4
   of upstream's float32 features, which lie up to about 6e-5 from it. *)
let gate64 = 1e-4
let gate32 = 2e-4

(* The samples nx.io decodes from each utterance's FLAC file against those
   upstream's load_audio gets from ffmpeg. *)
let check_samples dir paths =
  let same =
    List.fold_left
      (fun same (id, path) ->
        let ffmpeg =
          Nx.unpack Nx.int16
            (Nx_io_unix.load
               (dir (Printf.sprintf "samples/%s.npy" id))
               Nx_io.Npy.decode
            |> Result.error_to_failure)
        in
        let ours =
          Nx.unpack Nx.int16
            (Result.bind
               (Nx_io_unix.load path Nx_io.Audio.decode)
               Nx_io.Audio.samples
            |> Result.error_to_failure)
        in
        let n = Nx.dim 0 ffmpeg in
        if
          Nx.shape ours = [| n; 1 |]
          && Nx.to_array (Nx.reshape [| n |] ours) = Nx.to_array ffmpeg
        then same + 1
        else begin
          diff "%s: nx.io's samples are not ffmpeg's" id;
          same
        end)
      0 paths
  in
  Printf.printf
    "nx.io's int16 samples equal ffmpeg's on %d of %d utterances\n%!" same
    (List.length paths)

(* Our features of each utterance from its file at [n] bands against the float64
   reference and upstream's float32 features. *)
let check_features dir paths n =
  let worst () = ref (0., "") in
  let ours64 = worst () and ours32 = worst () and up = worst () in
  let note r id e = if e > fst !r then r := (e, id) in
  List.iter
    (fun (id, path) ->
      let ours = Whisper.Audio.(log_mel ~n_mels:n (pad_or_trim (load path))) in
      let ref64 =
        frames
          (Nx.unpack Nx.float64
             (Nx_io_unix.load
                (dir (Printf.sprintf "ref64/%s.mel%d.npy" id n))
                Nx_io.Npy.decode
             |> Result.error_to_failure))
      in
      let up32 = upstream_mel (dir "features") n id in
      note ours64 id (max_diff ours ref64);
      note ours32 id (max_diff ours up32);
      note up id (max_diff up32 ref64))
    paths;
  let e64, at64 = !ours64 and e32, at32 = !ours32 and eup, atup = !up in
  if e64 > gate64 then
    diff "%d bands: %.3g from float64 at %s, allowed %g" n e64 at64 gate64;
  if e32 > gate32 then
    diff "%d bands: %.3g from upstream's float32 at %s, allowed %g" n e32 at32
      gate32;
  Printf.printf
    "features, %d bands: ours %.3g from float64 (%s; allowed %g), %.3g from \
     upstream's float32 (%s; allowed %g); upstream's float32 %.3g from float64 \
     (%s)\n\
     %!"
    n e64 at64 gate64 e32 at32 gate32 eup atup

(* Each utterance from its FLAC file through {!Whisper.Audio} as one window
   (pad_or_trim, then log_mel), the encoder and greedy decoding, against
   upstream's records, which decode upstream's log-mel of the samples load_audio
   gets from ffmpeg. [oracle] holds greedy/ (MODEL-PROTOCOL.jsonl and wer.tsv),
   greedy64/, features/, samples/ (ffmpeg's samples) and ref64/ (the float64
   features); our logits at a differing step go to steps/. *)
let check_e2e weights assets data subset oracle name =
  let dir = Filename.concat oracle in
  let paths =
    List.map
      (fun r -> (List.assoc "id" r, Filename.concat data (List.assoc "path" r)))
      (tsv subset)
  in
  check_samples dir paths;
  List.iter (check_features dir paths) [ 80; 128 ];
  let encode m id =
    encode_mel m
      (Whisper.Audio.log_mel ~n_mels:m.Whisper.Model.dims.n_mels
         (Whisper.Audio.pad_or_trim (Whisper.Audio.load (List.assoc id paths))))
  in
  greedy_run ~what:"e2e" ~encode weights assets (dir "greedy") (dir "greedy64")
    subset (dir "greedy/wer.tsv") (dir "steps") name

(* Beam search *)

(* A row of a host array of shape [[| _; _; len |]] at [i; j], up to its first
   [-1]. *)
let host_row x i j =
  let len = Nx.dim 2 x in
  let a = Nx.to_array (Nx.slice [ I i; I j ] x) in
  let rec stop k = if k = len || a.(k) < 0L then k else stop (k + 1) in
  Array.init (stop 0) (fun k -> Int64.to_int a.(k))

(* The least of a beam record's steps' selection, finish and proposal gaps, and
   the step where it lies. *)
let beam_margin r =
  List.fold_left
    (fun (m, at) (i, s) ->
      let v =
        List.fold_left
          (fun v k -> Float.min v (float_or_inf (Json.mem k s)))
          Float.infinity
          [ "selection"; "finish"; "proposal" ]
      in
      if v < m then (v, i) else (m, at))
    (Float.infinity, -1)
    (List.mapi (fun i s -> (i, s)) (Json.list (Json.mem "steps" r)))

(* Beam search of each utterance, without timestamps, at the oracle's beam size,
   patience 1 and no length penalty: upstream's finished candidates in order,
   its live beams, its result and its sums. *)
let check_beam weights assets features beam subset name =
  let m, t, language = release weights assets name in
  let d = m.dims in
  let refs =
    List.map
      (fun r -> (List.assoc "id" r, List.assoc "transcript" r))
      (tsv subset)
  in
  let oracle = by_id beam in
  let o = { (Whisper.Decoding.options t) with timestamps = false } in
  let start = Whisper.Decoding.start t d o language in
  let scores = ref 0. in
  let outcomes =
    List.mapi
      (fun k (id, _) ->
        let r = Hashtbl.find oracle id in
        let at what = Printf.sprintf "%s beam %s %s" name id what in
        check_ids (at "initial tokens")
          (Json.ints (Json.mem "initial_tokens" r))
          start.tokens;
        let size = Json.int (Json.mem "beam_size" r) in
        let out, got =
          decode1 m t o
            (Beam { size; patience = 1. })
            start (encode m features id)
        in
        let fin = Json.list (Json.mem "finished" r) in
        let count = Int64.to_int (Nx.item [ 0 ] out.count) in
        let same_store =
          count = List.length fin
          && List.for_all2
               (fun j f ->
                 scores :=
                   Float.max !scores
                     (Float.abs
                        (Json.float (Json.mem "score" f)
                        -. Nx.item [ 0; j ] out.scores));
                 host_row out.finished 0 j = Json.ints (Json.mem "tokens" f))
               (List.init count Fun.id) fin
        in
        let same_live =
          List.for_all2
            (fun j l -> host_row out.tokens 0 j = Json.ints l)
            (List.init size Fun.id)
            (Json.list (Json.mem "live" r))
        in
        let same = got.tokens = Json.ints (Json.mem "tokens" r) in
        let margin, step = beam_margin r in
        if not (same && same_store && same_live) then
          diff
            "%s: tokens %s, finished %s, live %s (upstream's least margin %.3g \
             at step %d of %d)"
            (at "search") (string_of_bool same)
            (string_of_bool same_store)
            (string_of_bool same_live) margin step
            (Json.int (Json.mem "n_steps" r))
        else check_string (at "text") (Json.string (Json.mem "text" r)) got.text;
        (* The chosen sum: a finished candidate's, or a live beam's, as
           upstream's finalize takes it. *)
        let sum =
          let toks = Json.ints (Json.mem "tokens" r) in
          let rec find j =
            if j = count then
              let rec lane j =
                if j = size then nan
                else if host_row out.tokens 0 j = toks then
                  Nx.item [ 0; j ] out.sums
                else lane (j + 1)
              in
              lane 0
            else if
              host_row out.finished 0 j
              = Array.append toks [| T.special t End_of_text |]
            then Nx.item [ 0; j ] out.scores
            else find (j + 1)
          in
          find 0
        in
        let both k =
          (Json.float (Json.mem k r), Json.float (Json.mem (k ^ ".f64") r))
        in
        let length =
          float (Array.length (Json.ints (Json.mem "tokens" r)) + 1)
        in
        if (k + 1) mod 20 = 0 then
          Printf.printf "%s: %d utterances\n%!" name (k + 1);
        ( id,
          ( Json.string (Json.mem "text" r),
            {
              set = Json.string (Json.mem "set" r);
              same;
              got;
              sum;
              sum_logprob = both "sum_logprob";
              avg_logprob =
                ( Json.float (Json.mem "avg_logprob" r),
                  Json.float (Json.mem "sum_logprob.f64" r) /. length );
              no_speech_prob = both "no_speech_prob";
              margin;
            } ) ))
      refs
  in
  List.iter
    (fun set ->
      let at what = Printf.sprintf "%s beam %s %s" name set what in
      let these = List.filter (fun (_, (_, o)) -> o.set = set) outcomes in
      let c, line =
        summary ~at ~refs (List.map (fun (id, (_, o)) -> (id, o)) these)
      in
      let up =
        corpus ~refs (List.map (fun (id, (text, _)) -> (id, text)) these)
      in
      if List.for_all (fun (_, (_, o)) -> o.same) these && c <> up then
        diff "%s: %s, upstream's %s" (at "wer") (wer_line c) (wer_line up);
      Printf.printf "%s beam %s: %s (upstream %s); %s\n%!" name set (wer_line c)
        (wer_line up) line)
    sets;
  Printf.printf "%s beam: finished scores at most %.3g from upstream's\n" name
    !scores;
  Printf.printf "%s beam: %d differences\n" name !diffs

(* The excuse rule: a token that differs from upstream's at a step is excused
   only where rounding could have moved upstream's decision there. With [δ] the
   greatest distance between our raw logits and upstream's at the step, moving
   each logit by at most [δ] moves the gap between the two greatest filtered
   logits by at most [2 δ], and the timestamp rule's [t - x] (whose normaliser
   cancels) by at most [2 δ]; the rule's two reductions add [ρ]: twice the bound
   nx.cpu states for a Logsumexp of the [n] timestamps, [(L + D + 5 + 6 ln n) u
   + u |t|], plus [u (|t| + |x|)], [u] float32's unit roundoff. A step is
   excused iff upstream's gap is below [2 δ] or its [|t - x|] below [2 δ + ρ].
   [t] and [x] are computed at float64 from upstream's logits under our filter's
   bans before the rule. [dir] holds ours (NAME-PROTOCOL-ID-STEP.npy) and
   upstream's (NAME-PROTOCOL-ID-STEP.upstream.npy). *)
let excuse weights assets greedy dir =
  let suffix = ".upstream.npy" in
  let releases = Hashtbl.create 4 in
  let u = Float.ldexp 1. (-24) in
  Sys.readdir dir |> Array.to_list
  |> List.filter (String.ends_with ~suffix)
  |> List.sort compare
  |> List.iter (fun f ->
      let key = String.sub f 0 (String.length f - String.length suffix) in
      let row path =
        Nx.unpack Nx.float32
          (Nx_io_unix.load (Filename.concat dir path) Nx_io.Npy.decode
          |> Result.error_to_failure)
      in
      let ours = row (key ^ ".npy") and up = row f in
      let dist = max_diff ours up in
      (* NAME-PROTOCOL-ID-STEP, where an id holds dashes. *)
      let parts = String.split_on_char '-' key in
      let n = List.length parts in
      let step = int_of_string (List.nth parts (n - 1)) in
      let name = List.hd parts and protocol = List.nth parts 1 in
      let id =
        String.concat "-" (List.filteri (fun i _ -> i > 1 && i < n - 1) parts)
      in
      let r =
        Hashtbl.find
          (by_id
             (Filename.concat greedy
                (Printf.sprintf "%s-%s.jsonl" name protocol)))
          id
      in
      let s = List.nth (Json.list (Json.mem "steps" r)) step in
      let gap = float_or_inf (Json.mem "gap" s) in
      let timestamps = protocol = "timestamps" in
      let rho, tx =
        if not timestamps then (0., Float.infinity)
        else begin
          let _, t, _ =
            match Hashtbl.find_opt releases name with
            | Some x -> x
            | None ->
                let x = release weights assets name in
                Hashtbl.replace releases name x;
                x
          in
          let module D = Whisper.Decoding in
          let o = { (D.options t) with timestamps } in
          let ts0 = T.special t (Timestamp 0) and v = T.vocab_size t in
          let sampled =
            Nx.create Nx.int64 [| 1; step |]
              (Array.map Int64.of_int
                 (Array.sub (Json.ints (Json.mem "tokens" r)) 0 step))
          in
          (* The bans before the rule: the rule never fires without a finite
             timestamp, and leaves the timestamps as they are. *)
          let up = Nx.reshape [| 1; v |] up in
          let ids = Nx.reshape [| 1; v |] (Nx.arange Nx.int64 0 v 1) in
          let is_ts = Nx.greater_equal_s ids (Int64.of_int ts0) in
          let no_ts =
            Nx.where is_ts (Nx.scalar Nx.float32 Float.neg_infinity) up
          in
          let pre =
            Nx.where is_ts (D.filter t o ~sampled up)
              (D.filter t o ~sampled no_ts)
          in
          let lp = Nx.log_softmax ~axes:[ 1 ] (Nx.cast Nx.float64 pre) in
          let tt =
            Nx.item [] (Nx.logsumexp (Nx.slice [ I 0; R (ts0, v) ] lp))
          in
          let x = Nx.item [] (Nx.max (Nx.slice [ I 0; R (0, ts0) ] lp)) in
          let terms = v - ts0 in
          let l = ((min terms 1024 + 15) / 16) + min 3 (terms - 1) in
          let dd =
            let blocks = (terms + 1023) / 1024 in
            let rec log2 k p =
              if p >= blocks then k else log2 (k + 1) (2 * p)
            in
            log2 0 1
          in
          let bound =
            ((float (l + dd + 5) +. (6. *. Float.log (float terms))) *. u)
            +. (u *. Float.abs tt)
          in
          ((2. *. bound) +. (u *. (Float.abs tt +. Float.abs x)), tt -. x)
        end
      in
      let margin =
        match List.assoc_opt "ts_rule_margin" (Json.mems s) with
        | Some j -> Float.abs (float_or_inf j)
        | None -> Float.infinity
      in
      let excused = gap < 2. *. dist || margin < (2. *. dist) +. rho in
      if not excused then diff "%s: not excused" key;
      Printf.printf
        "%s %s %s step %d: upstream's gap %.6g, |t - x| %.6g (ours at float64 \
         over upstream's logits %.6g), max |ours - upstream| %.3g over the \
         step's logits, rho %.3g: %s\n\
         %!"
        name protocol id step gap margin tx dist rho
        (if excused then "excused" else "NOT excused"))

(* Transcription

   The oracle's records: for each recording of the long-form corpus, upstream's
   transcribe's model.decode calls in order (each window's seek, size, prompt,
   initial tokens, temperature, tokens, text, average log probability, no-speech
   probability, compression ratio and zlib's length, and for a greedy call its
   steps and float64 references), its segments in frames, its text and its
   language. Three parts: - [L], the loop replayed: Transcript.loop with each
   request answered by upstream's call at its place, which must be the same
   request; then the windows, segments and text must be upstream's. A fallback
   decided otherwise by our compressor alone is listed, and that recording's
   replay ends there. - [M], the model at upstream's states: each greedy call
   decoded from our whole-file log-mel sliced at upstream's seek and size, after
   upstream's prompt. Tokens are exact or excused at their first differing step
   ({!excuse}); average log probabilities and no-speech probabilities are as
   accurate as upstream's; each fallback and silence decision is upstream's
   unless a term lies within that accuracy of its threshold, or our compressor
   alone decides otherwise (listed). - [E], free running: Transcript.transcribe
   from the FLAC file, eager, each attempt against upstream's call in order,
   until the first sampled one. At the first differing attempt the tokens must
   be excused as in [M], or the decision as in [M]; the recording ends there. A
   recording compared to its end must have upstream's segments and text. Corpus
   WERs are reported. *)

module Tr = Whisper.Transcript

let ladders =
  [
    ("default", Tr.default.ladder);
    ("greedy", [ Tr.Greedy ]);
    ( "cli",
      Tr.Beam { size = 5; patience = 1. }
      :: List.map
           (fun temperature -> Tr.Sample { best_of = 5; temperature })
           [ 0.2; 0.4; 0.6000000000000001; 0.8; 1. ] );
    ("beam", [ Tr.Beam { size = 5; patience = 1. } ]);
    ("notimestamps", Tr.default.ladder);
  ]

let rung_temperature : Tr.rung -> float = function
  | Greedy | Beam _ -> 0.
  | Sample { temperature; _ } -> temperature

let call_result c : Whisper.Decoding.result =
  {
    tokens = Json.ints (Json.mem "tokens" c);
    text = Json.string (Json.mem "text" c);
    avg_logprob = Json.float (Json.mem "avg_logprob" c);
    no_speech_prob = Json.float (Json.mem "no_speech_prob" c);
  }

let is_greedy c =
  Json.float (Json.mem "temperature" c) = 0.
  && Json.is_null (Json.mem "beam_size" c)

(* Upstream's decisions on an attempt, from its compression ratio, average log
   probability and no-speech probability: whether it falls back, and whether it
   is silent (transcribe.py). *)
let fails (o : Tr.options) ~ratio ~lp ~ns =
  let failed =
    (match o.compression_ratio_threshold with
      | Some th -> ratio > th
      | None -> false)
    || match o.logprob_threshold with Some th -> lp < th | None -> false
  in
  let silence =
    match (o.no_speech_threshold, o.logprob_threshold) with
    | Some n, Some l -> ns > n && lp < l
    | _ -> false
  in
  failed && not silence

let silent (o : Tr.options) ~lp ~ns =
  match o.no_speech_threshold with
  | None -> false
  | Some n -> (
      ns > n
      && match o.logprob_threshold with Some l -> not (lp > l) | None -> true)

let decision o ~ratio ~lp ~ns = (fails o ~ratio ~lp ~ns, silent o ~lp ~ns)

let decision_string (f, s) =
  (if f then "falls back" else "passes") ^ if s then ", silent" else ""

(* A recording's records, in order. *)
let recordings path =
  In_channel.with_open_bin path In_channel.input_lines
  |> List.filter (( <> ) "")
  |> List.map Json.of_string

let transcribe_setup weights assets oracle name ladder =
  let m, t, _ = release weights assets name in
  let o =
    match List.assoc_opt ladder ladders with
    | Some l -> { Tr.default with ladder = l }
    | None -> failwith ("no ladder " ^ ladder)
  in
  let records =
    recordings
      (Filename.concat oracle (Printf.sprintf "%s-%s.jsonl" name ladder))
  in
  let d =
    { (Whisper.Decoding.options t) with timestamps = ladder <> "notimestamps" }
  in
  (m, t, d, o, records)

let sot_of (m : _ Whisper.Model.t) language =
  if Whisper.Model.multilingual m.dims then Some (language, T.Transcribe)
  else None

(* Our segments against upstream's. *)
let check_segments ~at t r (windows : Tr.window list) =
  let want = Json.list (Json.mem "segments" r) in
  let got =
    List.concat_map
      (fun (w : Tr.window) -> List.map (fun s -> (w.seek, s)) w.segments)
      windows
  in
  if List.length want <> List.length got then
    diff "%s: %d segments, upstream %d" (at "segments") (List.length got)
      (List.length want)
  else
    List.iteri
      (fun i (j, (seek, (s : Tr.segment))) ->
        let at what = at (Printf.sprintf "segment %d %s" i what) in
        check_int (at "seek") (Json.int (Json.mem "seek" j)) seek;
        check_int (at "start") (Json.int (Json.mem "start" j)) s.start;
        check_int (at "stop") (Json.int (Json.mem "end" j)) s.stop;
        check_ids (at "tokens") (Json.ints (Json.mem "tokens" j)) s.tokens;
        check_string (at "text") (Json.string (Json.mem "text" j)) s.text)
      (List.combine want got);
  let tokens =
    List.concat_map
      (fun (w : Tr.window) ->
        List.map (fun (s : Tr.segment) -> s.tokens) w.segments)
      windows
  in
  check_string (at "text")
    (Json.string (Json.mem "text" r))
    (T.decode t (Array.concat tokens))

exception Stop of string

(* L *)

let transcribe_l (m : _ Whisper.Model.t) t d o records =
  let flips = ref 0 and replayed = ref 0 and calls_n = ref 0 in
  List.iter
    (fun r ->
      let name = Json.string (Json.mem "name" r) in
      let at what = Printf.sprintf "%s %s" name what in
      let calls = Array.of_list (Json.list (Json.mem "calls" r)) in
      let k = ref 0 in
      let last_rung = List.length o.Tr.ladder - 1 in
      let decode (q : Tr.request) =
        if !k >= Array.length calls then
          raise (Stop (Printf.sprintf "request %d past upstream's calls" !k));
        let c = calls.(!k) in
        let at what = at (Printf.sprintf "call %d %s" !k what) in
        incr k;
        check_int (at "seek") (Json.int (Json.mem "seek" c)) q.seek;
        check_int (at "size") (Json.int (Json.mem "size" c)) q.size;
        let temperature = Json.float (Json.mem "temperature" c) in
        (* The decoder reads the temperature at float32. *)
        let f32 x = Int32.bits_of_float x in
        if f32 temperature <> f32 (rung_temperature (List.nth o.ladder q.rung))
        then
          diff "%s: rung %d, upstream's temperature %g" (at "rung") q.rung
            temperature;
        check_ids (at "initial tokens")
          (Json.ints (Json.mem "initial_tokens" c))
          q.start.tokens;
        let res = call_result c in
        let lp = res.avg_logprob and ns = res.no_speech_prob in
        let up =
          fails o ~ratio:(Json.float (Json.mem "compression_ratio" c)) ~lp ~ns
        in
        let ours =
          fails o ~ratio:(Whisper.Decoding.compression_ratio res.text) ~lp ~ns
        in
        if q.rung < last_rung && up <> ours then begin
          incr flips;
          let n = String.length res.text in
          Printf.printf
            "FLIP %s: our compressor %s where upstream %s (n %d, zlib %d, lz \
             %d: %.4f against %.4f)\n\
             %!"
            (at "fallback")
            (if ours then "falls back" else "passes")
            (if up then "falls back" else "passes")
            n
            (Json.int (Json.mem "zlib" c))
            (String.length (Lz.Zlib.encode_string ~level:6 res.text))
            (Whisper.Decoding.compression_ratio res.text)
            (Json.float (Json.mem "compression_ratio" c));
          raise (Stop "a compressor's flip")
        end;
        res
      in
      match
        Tr.loop t d m.dims o
          ~language:(Json.string (Json.mem "language" r))
          ~frames:(Json.int (Json.mem "frames" r))
          decode
      with
      | windows ->
          incr replayed;
          calls_n := !calls_n + Array.length calls;
          check_int (at "requests") (Array.length calls) !k;
          check_segments ~at t r windows
      | exception Stop why -> Printf.printf "%s: replay ends: %s\n%!" name why)
    records;
  Printf.printf "L: %d of %d recordings replayed whole (%d calls), %d flips\n%!"
    !replayed (List.length records) !calls_n !flips

(* M and E share the comparison of one greedy attempt. *)

type attempt = {
  where : string;
  same : bool;
  ours : float * float; (* avg_logprob, no_speech_prob *)
  up32 : float * float;
  up64 : float * float;
  call : Jsont.json;
  text : string;
}

(* The whole-file log-mel of a recording, its content frames checked. *)
let whole_mel oracle (m : _ Whisper.Model.t) r =
  let x =
    Whisper.Audio.load
      (Filename.concat oracle (Json.string (Json.mem "file" r)))
  in
  let mel =
    Whisper.Audio.log_mel ~padding:Whisper.Audio.length ~n_mels:m.dims.n_mels x
  in
  check_int
    (Printf.sprintf "%s frames" (Json.string (Json.mem "name" r)))
    (Json.int (Json.mem "mel_frames" r))
    (Nx.dim 0 mel);
  (x, mel)

let window_of mel seek size =
  Nx.unsqueeze ~axes:[ 0 ]
    (Nx.pad
       [| (0, 3000 - size); (0, 0) |]
       0.
       (Nx.slice [ R (seek, seek + size) ] mel))

(* Our log-mel against upstream's float32 one and the float64 reference, where
   the oracle kept them. *)
let check_mel oracle (m : _ Whisper.Model.t) r mel worst =
  let name = Json.string (Json.mem "name" r) in
  let path what =
    Filename.concat oracle
      (Printf.sprintf "mel/%s.mel%d%s.npy" name m.dims.n_mels what)
  in
  if Sys.file_exists (path "") then begin
    let up32 =
      Nx.unpack Nx.float32
        (Nx_io_unix.load (path "") Nx_io.Npy.decode |> Result.error_to_failure)
    in
    let r64 =
      Nx.unpack Nx.float64
        (Nx_io_unix.load (path ".ref64") Nx_io.Npy.decode
        |> Result.error_to_failure)
    in
    let e64 = max_diff mel r64 and e32 = max_diff mel up32 in
    let eup = max_diff up32 r64 in
    if e64 > gate64 then
      diff "%s mel: %.3g from float64, allowed %g" name e64 gate64;
    if e32 > gate32 then
      diff "%s mel: %.3g from upstream's float32, allowed %g" name e32 gate32;
    let a, b, c = !worst in
    worst := (Float.max a e64, Float.max b e32, Float.max c eup)
  end

let width = 256

(* Decode a greedy call from upstream's prompt with our features [f]; a
   differing token is reported at its first step, our logits there saved to
   [steps]/MODEL-PROTOCOL-NAME@K-STEP.npy and the call to
   [steps]/MODEL-PROTOCOL.jsonl under the id NAME@K, which {!excuse} reads;
   PROTOCOL is timestamps or notimestamps. *)
let greedy_attempt ~steps ~model_name m t d sot f name k c =
  let module D = Whisper.Decoding in
  let where = Printf.sprintf "%s %s call %d" model_name name k in
  let start =
    D.start
      ~prompt:(Json.ints (Json.mem "prompt" c))
      t m.Whisper.Model.dims d sot
  in
  check_ids
    (where ^ " initial tokens")
    (Json.ints (Json.mem "initial_tokens" c))
    start.tokens;
  let out = D.decode m t d Greedy (D.starts ~width [| start |]) f in
  let got = (D.results t d out).(0) in
  let want = Json.ints (Json.mem "tokens" c) in
  let same = got.tokens = want in
  if same then
    check_string (where ^ " text") (Json.string (Json.mem "text" c)) got.text
  else begin
    let id = Printf.sprintf "%s@%d" name k in
    let protocol = if d.timestamps then "timestamps" else "notimestamps" in
    let file = Printf.sprintf "%s-%s-%s" model_name protocol id in
    mismatch
      ~at:(fun what -> where ^ " " ^ what)
      ~out:steps ~file m t start f c got.tokens;
    let rec_ =
      Jsont.Json.object'
        (List.map
           (fun (n, v) -> Jsont.Json.mem (Jsont.Json.name n) v)
           (("id", Jsont.Json.string id) :: Json.mems c))
    in
    Out_channel.with_open_gen
      [ Open_append; Open_creat ]
      0o644
      (Filename.concat steps (Printf.sprintf "%s-%s.jsonl" model_name protocol))
      (fun oc ->
        match Jsont_bytesrw.encode_string Jsont.json rec_ with
        | Ok s -> output_string oc (s ^ "\n")
        | Error e -> failwith e)
  end;
  let num k = Json.float (Json.mem k c) in
  ( got,
    {
      where;
      same;
      ours = (got.avg_logprob, got.no_speech_prob);
      up32 = (num "avg_logprob", num "no_speech_prob");
      up64 = (num "avg_logprob64", num "no_speech_prob64");
      call = c;
      text = got.text;
    } )

(* The accuracy of the attempts with upstream's tokens, and each one's
   decisions: upstream's, ours with upstream's compressed length (which must be
   upstream's unless the term that differs lies within the accuracy allowed of
   its threshold), and ours with lz's (listed where it differs). *)
let judge (o : Tr.options) attempts =
  let same = List.filter (fun a -> a.same) attempts in
  let allowed field =
    let ours, up =
      List.fold_left
        (fun (ours, up) a ->
          let v = field a.ours and v32 = field a.up32 and v64 = field a.up64 in
          ( Float.max ours (Float.abs (v -. v64)),
            Float.max up (Float.abs (v32 -. v64)) ))
        (0., 0.) same
    in
    (ours, Tolerance.c *. up)
  in
  let lp_e, lp_a = allowed fst and ns_e, ns_a = allowed snd in
  if lp_e > lp_a then
    diff "avg_logprob: %.3g from float64, allowed %.3g" lp_e lp_a;
  if ns_e > ns_a then
    diff "no_speech_prob: %.3g from float64, allowed %.3g" ns_e ns_a;
  let excused = ref 0 and flips = ref 0 in
  List.iter
    (fun a ->
      let c = a.call in
      let n = String.length a.text in
      let z_up = Json.int (Json.mem "zlib" c) in
      let up_ratio = Json.float (Json.mem "compression_ratio" c) in
      let lp32, ns32 = a.up32 and lp, ns = a.ours in
      let d_up = decision o ~ratio:up_ratio ~lp:lp32 ~ns:ns32 in
      let d_mix = decision o ~ratio:(float n /. float z_up) ~lp ~ns in
      let d_port =
        decision o ~ratio:(Whisper.Decoding.compression_ratio a.text) ~lp ~ns
      in
      if d_mix <> d_up then begin
        let near th v allowed =
          match th with
          | Some th -> Float.abs (v -. th) <= allowed
          | None -> false
        in
        if
          near o.logprob_threshold lp32 lp_a
          || near o.no_speech_threshold ns32 ns_a
        then begin
          incr excused;
          Printf.printf
            "EXCUSED %s: %s where upstream %s, a term within its accuracy of \
             its threshold (avg_logprob %.6g, upstream %.6g; no_speech_prob \
             %.6g, upstream %.6g)\n\
             %!"
            a.where (decision_string d_mix) (decision_string d_up) lp lp32 ns
            ns32
        end
        else
          diff
            "%s: %s where upstream %s (avg_logprob %.6g, upstream %.6g; \
             no_speech_prob %.6g, upstream %.6g)"
            a.where (decision_string d_mix) (decision_string d_up) lp lp32 ns
            ns32
      end;
      if d_port <> d_mix then begin
        incr flips;
        Printf.printf
          "FLIP %s: our compressor %s where zlib's length %s (n %d, zlib %d, \
           lz %d)\n\
           %!"
          a.where (decision_string d_port) (decision_string d_mix) n z_up
          (String.length (Lz.Zlib.encode_string ~level:6 a.text))
      end)
    same;
  Printf.printf
    "%d greedy attempts, %d with upstream's tokens; avg_logprob %.3g from \
     float64 (allowed %.3g), no_speech_prob %.3g (allowed %.3g); %d decisions \
     excused by accuracy, %d flipped by the compressor\n\
     %!"
    (List.length attempts) (List.length same) lp_e lp_a ns_e ns_a !excused
    !flips

(* The language: ours from the first 3000 frames of our whole-file mel against
   upstream's; equal unless upstream's two likeliest lie within its distance to
   ours. *)
let check_language m t mel r worst =
  if Whisper.Model.multilingual m.Whisper.Model.dims then begin
    let name = Json.string (Json.mem "name" r) in
    let f =
      Whisper.Model.encode m
        (Nx.unsqueeze ~axes:[ 0 ] (Nx.slice [ R (0, 3000) ] mel))
    in
    let p = Nx.reshape [| -1 |] (Whisper.Decoding.languages m t f) in
    let up =
      Array.of_list
        (List.map Json.float (Json.list (Json.mem "language_probs" r)))
    in
    let ours = Nx.to_array (Nx.cast Nx.float64 p) in
    let e =
      Array.fold_left Float.max 0.
        (Array.mapi (fun i u -> Float.abs (u -. ours.(i))) up)
    in
    worst := Float.max !worst e;
    let codes = T.languages t in
    let best a =
      let b = ref 0 in
      Array.iteri (fun i x -> if x > a.(!b) then b := i) a;
      !b
    in
    let got = codes.(best ours) in
    let want = Json.string (Json.mem "language" r) in
    if got <> want then begin
      let sorted = Array.copy up in
      Array.sort (fun a b -> Float.compare b a) sorted;
      let gap = Float.log sorted.(0) -. Float.log sorted.(1) in
      if gap < 2. *. e then
        Printf.printf "EXCUSED %s language %s, upstream %s (log gap %.3g)\n%!"
          name got want gap
      else diff "%s language: %s, upstream %s (log gap %.3g)" name got want gap
    end
  end

(* M *)

let transcribe_m ~steps ~name:model_name oracle m t d o records =
  let attempts = ref [] and mel_worst = ref (0., 0., 0.) and lang = ref 0. in
  let beams = ref 0 and beams_same = ref 0 in
  List.iter
    (fun r ->
      let name = Json.string (Json.mem "name" r) in
      let _, mel = whole_mel oracle m r in
      check_mel oracle m r mel mel_worst;
      check_language m t mel r lang;
      let sot = sot_of m (Json.string (Json.mem "language" r)) in
      let features = ref None in
      List.iteri
        (fun k c ->
          if is_greedy c then begin
            let seek = Json.int (Json.mem "seek" c)
            and size = Json.int (Json.mem "size" c) in
            let f =
              match !features with
              | Some (s, f) when s = seek -> f
              | _ ->
                  let f = Whisper.Model.encode m (window_of mel seek size) in
                  features := Some (seek, f);
                  f
            in
            let _, a = greedy_attempt ~steps ~model_name m t d sot f name k c in
            attempts := a :: !attempts
          end
          else if not (Json.is_null (Json.mem "beam_size" c)) then begin
            (* A beam search from upstream's prompt: its chosen tokens. *)
            let module D = Whisper.Decoding in
            let seek = Json.int (Json.mem "seek" c)
            and size = Json.int (Json.mem "size" c) in
            let f = Whisper.Model.encode m (window_of mel seek size) in
            let start =
              D.start ~prompt:(Json.ints (Json.mem "prompt" c)) t m.dims d sot
            in
            let size = Json.int (Json.mem "beam_size" c) in
            let out =
              D.decode m t d
                (Beam { size; patience = 1. })
                (D.starts ~width [| start |])
                f
            in
            let got = (D.results t d out).(0) in
            incr beams;
            if got.tokens = Json.ints (Json.mem "tokens" c) then incr beams_same
            else
              diff "%s %s call %d: the beam's tokens [%s], upstream [%s]"
                model_name name k (ids got.tokens)
                (ids (Json.ints (Json.mem "tokens" c)))
          end)
        (Json.list (Json.mem "calls" r));
      Printf.printf "%s: done\n%!" name)
    records;
  let e64, e32, eup = !mel_worst in
  Printf.printf
    "M: log-mel %.3g from float64 (allowed %g), %.3g from upstream's float32 \
     (allowed %g), upstream's %.3g from float64; languages %.3g from upstream's\n\
     %!"
    e64 gate64 e32 gate32 eup !lang;
  if !beams > 0 then
    Printf.printf "%d beam searches, %d with upstream's tokens\n%!" !beams
      !beams_same;
  judge o (List.rev !attempts)

(* E *)

let transcribe_e ~steps ~name:model_name oracle m t d o records =
  let eager = Tr.steps t d in
  let attempts = ref [] and texts = ref [] in
  let whole = ref 0 and sampled = ref 0 and ended = ref 0 and windows = ref 0 in
  let lang = ref 0. in
  List.iter
    (fun r ->
      let name = Json.string (Json.mem "name" r) in
      let at what = Printf.sprintf "%s %s" name what in
      let x, mel = whole_mel oracle m r in
      check_language m t mel r lang;
      let ours = Tr.transcribe ~key:(Nx.Rng.key 0) eager m o x in
      let language = Json.string (Json.mem "language" r) in
      check_string (at "language") language ours.language;
      texts :=
        ( Json.string (Json.mem "reference" r),
          Json.string (Json.mem "text" r),
          ours.text )
        :: !texts;
      let sot = sot_of m language in
      let mine =
        List.concat_map
          (fun (w : Tr.window) ->
            List.map (fun a -> (w, a)) (w.rejected @ [ w.choice ]))
          ours.windows
      in
      let features = ref None in
      let encode seek size =
        match !features with
        | Some (s, f) when s = seek -> f
        | _ ->
            let f = Whisper.Model.encode m (window_of mel seek size) in
            features := Some (seek, f);
            f
      in
      let seen = Hashtbl.create 64 in
      let rec walk k mine calls =
        match (mine, calls) with
        | [], [] -> `Whole
        | ((w : Tr.window), (a : Tr.attempt)) :: mine', c :: calls' ->
            Hashtbl.replace seen w.seek ();
            let seek = Json.int (Json.mem "seek" c) in
            let size = Json.int (Json.mem "size" c) in
            if
              Json.float (Json.mem "temperature" c) > 0.
              || rung_temperature a.rung > 0.
            then `Sampled
            else if w.seek <> seek || w.size <> size then begin
              diff "%s: our attempt at (%d, %d), upstream's at (%d, %d)"
                (at (Printf.sprintf "call %d" k))
                w.seek w.size seek size;
              `Ended
            end
            else if not (is_greedy c) then
              begin if a.result.tokens <> Json.ints (Json.mem "tokens" c) then begin
                diff "%s: a beam's tokens differ"
                  (at (Printf.sprintf "call %d" k));
                `Ended
              end
              else walk (k + 1) mine' calls'
              end
            else if a.result.tokens <> Json.ints (Json.mem "tokens" c) then begin
              ignore
                (greedy_attempt ~steps ~model_name m t d sot (encode seek size)
                   name k c);
              `Ended
            end
            else begin
              let num f = Json.float (Json.mem f c) in
              let att =
                {
                  where = Printf.sprintf "%s %s call %d" model_name name k;
                  same = true;
                  ours = (a.result.avg_logprob, a.result.no_speech_prob);
                  up32 = (num "avg_logprob", num "no_speech_prob");
                  up64 = (num "avg_logprob64", num "no_speech_prob64");
                  call = c;
                  text = a.result.text;
                }
              in
              attempts := att :: !attempts;
              let lp, ns = att.ours and lp32, ns32 = att.up32 in
              let d_ours = decision o ~ratio:a.compression_ratio ~lp ~ns in
              let d_up =
                decision o ~ratio:(num "compression_ratio") ~lp:lp32 ~ns:ns32
              in
              (* A decision taken otherwise is judged with the attempts. *)
              if d_ours <> d_up then `Ended else walk (k + 1) mine' calls'
            end
        | _ ->
            diff "%s: %d attempts, upstream %d" (at "attempts")
              (List.length mine + k)
              (List.length calls + k);
            `Ended
      in
      (match walk 0 mine (Json.list (Json.mem "calls" r)) with
      | `Whole ->
          incr whole;
          check_segments ~at t r ours.windows
      | `Sampled -> incr sampled
      | `Ended -> incr ended);
      windows := !windows + Hashtbl.length seen;
      Printf.printf "%s: done\n%!" name)
    records;
  let corpus pick =
    Whisper.Wer.corpus
      (List.map
         (fun x ->
           let r, _, _ = x in
           (Whisper.English.normalize r, Whisper.English.normalize (pick x)))
         !texts)
  in
  let up = corpus (fun (_, u, _) -> u) and ours = corpus (fun (_, _, o) -> o) in
  Printf.printf
    "E: %d recordings, %d compared whole, %d to their first sampled attempt, \
     %d ended at a difference; %d windows compared; languages %.3g from \
     upstream's; %s (upstream %s)\n\
     %!"
    (List.length records) !whole !sampled !ended !windows !lang (wer_line ours)
    (wer_line up);
  judge o (List.rev !attempts)

let check_transcribe part weights assets oracle name ladder =
  let m, t, d, o, records =
    transcribe_setup weights assets oracle name ladder
  in
  let steps = Filename.concat oracle "steps" in
  if not (Sys.file_exists steps) then Sys.mkdir steps 0o755;
  (match part with
  | "L" -> transcribe_l m t d o records
  | "M" -> transcribe_m ~steps ~name oracle m t d o records
  | "E" -> transcribe_e ~steps ~name oracle m t d o records
  | p -> failwith ("no part " ^ p));
  Printf.printf "%s %s %s: %d differences\n" name ladder part !diffs

let usage () =
  prerr_endline
    "usage: check.exe tokenizer ASSETS ORACLE_TOKENIZER ORDINARY_JSON\n\
    \  ASSETS holds gpt2.tiktoken and multilingual.tiktoken; ORACLE_TOKENIZER\n\
    \  the oracle's tokenizer directory; ORDINARY_JSON its ordinary.json.\n\
     usage: check.exe model WEIGHTS ASSETS ORACLE_P1 FEATURES GREEDY MODEL ID...\n\
    \  WEIGHTS holds MODEL.pt; ASSETS the rank files; ORACLE_P1 the oracle's\n\
    \  MODEL.ID.npz; FEATURES its ID.melN.short.npy; GREEDY\n\
    \  test/gen/greedy.py's MODEL-PROTOCOL.jsonl.\n\
     usage: check.exe greedy WEIGHTS ASSETS FEATURES GREEDY GREEDY64 SUBSET \
     WER_TSV OUT MODEL\n\
    \  GREEDY64 the oracle's float64 MODEL-PROTOCOL.jsonl; SUBSET\n\
    \  test/gen/subset.py's subset.tsv; WER_TSV the oracle's greedy/wer.tsv;\n\
    \  OUT where our logits at a step whose token differs from upstream's are\n\
    \  written.\n\
     usage: check.exe e2e WEIGHTS ASSETS DATA SUBSET ORACLE MODEL\n\
    \  DATA the LibriSpeech directory SUBSET's paths start from; ORACLE holds\n\
    \  greedy/ (the greedy records and wer.tsv), greedy64/, features/, and\n\
    \  samples/ and ref64/; steps/ there receives our logits at a step whose\n\
    \  token differs from upstream's.\n\
     usage: check.exe beam WEIGHTS ASSETS FEATURES BEAM SUBSET MODEL\n\
    \  BEAM the oracle's beam records of MODEL.\n\
     usage: check.exe transcribe PART WEIGHTS ASSETS ORACLE MODEL LADDER\n\
    \  PART L (the loop replayed), M (the model at upstream's states) or E\n\
    \  (free running); ORACLE holds the oracle's MODEL-LADDER.jsonl, audio/\n\
    \  and mel/; steps/ there receives our logits at a step whose token\n\
    \  differs, and the calls as GREEDY records for excuse; LADDER default,\n\
    \  greedy, cli, beam or notimestamps.\n\
     usage: check.exe excuse WEIGHTS ASSETS GREEDY DIR\n\
    \  DIR holds greedy's logits at differing steps and upstream's.\n\
     The README says what each input of the oracle holds.";
  exit 2

let () =
  (match Array.to_list Sys.argv |> List.tl with
  | [ "tokenizer"; assets; oracle; ordinary ] ->
      check_tokenizer assets oracle ordinary
  | "model" :: weights :: assets :: oracle :: features :: greedy :: name :: ids
    ->
      check_model weights assets oracle features greedy name ids
  | [
   "greedy"; weights; assets; features; greedy; greedy64; subset; wer; out; name;
  ] ->
      check_greedy weights assets features greedy greedy64 subset wer out name
  | [ "e2e"; weights; assets; data; subset; oracle; name ] ->
      check_e2e weights assets data subset oracle name
  | [ "beam"; weights; assets; features; beam; subset; name ] ->
      check_beam weights assets features beam subset name
  | [ "transcribe"; part; weights; assets; oracle; name; ladder ] ->
      check_transcribe part weights assets oracle name ladder
  | [ "excuse"; weights; assets; greedy; dir ] ->
      excuse weights assets greedy dir
  | _ -> usage ());
  exit (if !diffs = 0 then 0 else 1)
