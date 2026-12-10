(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A gpt-oss server over standard input and output, many conversations decoded
   together ([Serving]). Each line in is a JSON object, a request:

   {"id": "a", "prompt": "What is the capital of France?", "max_tokens": 256,
   "temperature": 0.7, "seed": 1, "stop": "\n\n", "tenant": "acme"}

   of which only "id" and "prompt" are needed; without a seed a request draws
   one. Or a cancel: {"id": "a", "cancel": true}. Each line out is a piece of a
   request's answer, {"id": "a", "text": "Paris"}, or its end, {"id": "a",
   "end": "stop"}: "stop" at the stop string, which is held back and not sent;
   "done" at the end of the assistant's turn; "length" at "max_tokens" or the
   context; "busy" when every row is taken; "cancelled"; "bad_logits" when no
   largest logit is finite; "failed" when calls keep raising. A line that is not
   a request, or a request whose id is live, gives {"error": "..."}. Requests of
   one tenant share the entries of their common prefixes, such as the system
   message. The answer is the final channel's text; the analysis is not sent.
   The server ends once standard input is closed and every request has ended. *)

let shapes ~rows ~chunk ~cells =
  let rec decode b acc =
    let acc = { Kaun_engine.batch = b; seq = 1; cells } :: acc in
    if b >= rows then List.rev acc else decode (2 * b) acc
  in
  { Kaun_engine.batch = 4; seq = chunk; cells } :: decode 1 []

(* Lines out *)

let emit members =
  let json =
    Jsont.Json.object'
      (List.map
         (fun (k, v) ->
           Jsont.Json.mem (Jsont.Json.name k) (Jsont.Json.string v))
         members)
  in
  match Jsont_bytesrw.encode_string Jsont.json json with
  | Ok s ->
      print_string s;
      print_newline ()
  | Error e -> failwith e

(* Lines in *)

type request = {
  id : string;
  prompt : string option;
  cancel : bool;
  max_tokens : int;
  temperature : float;
  seed : int option;
  stop : string;
  tenant : string;
}

let request =
  Jsont.Object.map
    (fun id prompt cancel max_tokens temperature seed stop tenant ->
      { id; prompt; cancel; max_tokens; temperature; seed; stop; tenant })
  |> Jsont.Object.mem "id" Jsont.string
  |> Jsont.Object.opt_mem "prompt" Jsont.string
  |> Jsont.Object.mem "cancel" Jsont.bool ~dec_absent:false
  |> Jsont.Object.mem "max_tokens" Jsont.int ~dec_absent:256
  |> Jsont.Object.mem "temperature" Jsont.number ~dec_absent:0.
  |> Jsont.Object.opt_mem "seed" Jsont.int
  |> Jsont.Object.mem "stop" Jsont.string ~dec_absent:""
  |> Jsont.Object.mem "tenant" Jsont.string ~dec_absent:""
  |> Jsont.Object.finish

(* The complete lines standard input holds: waiting for one with [~block], and
   [None] once it is closed and nothing is left. *)
let reader () =
  let pending = Buffer.create 4096 and chunk = Bytes.create 65536 in
  let closed = ref false in
  let rec lines ~block =
    let text = Buffer.contents pending in
    match String.rindex_opt text '\n' with
    | Some i ->
        Buffer.clear pending;
        Buffer.add_substring pending text (i + 1) (String.length text - i - 1);
        Some (String.split_on_char '\n' (String.sub text 0 i))
    | None when !closed ->
        if text = "" then None
        else (
          Buffer.clear pending;
          Some [ text ])
    | None ->
        let ready, _, _ =
          Unix.select [ Unix.stdin ] [] [] (if block then -1. else 0.)
        in
        if ready = [] then Some []
        else begin
          let n = Unix.read Unix.stdin chunk 0 (Bytes.length chunk) in
          if n = 0 then closed := true
          else Buffer.add_subbytes pending chunk 0 n;
          lines ~block
        end
  in
  lines

(* [find sub s] is the first position of [sub] in [s]; [None] for an empty
   [sub]. *)
let rec find ?(i = 0) sub s =
  if sub = "" || i + String.length sub > String.length s then None
  else if String.sub s i (String.length sub) = sub then Some i
  else find ~i:(i + 1) sub s

let ending_name : Serving.ending -> string = function
  | Ended -> "done"
  | Length -> "length"
  | Busy -> "busy"
  | Refused -> "refused"
  | Cancelled -> "cancelled"
  | Bad_logits -> "bad_logits"
  | Failed -> "failed"

(* [cut s n] is the greatest position at most [n] that begins a UTF-8 character
   of [s], or [String.length s]: text sent stops there, so each piece is valid
   UTF-8. *)
let rec cut s n =
  if n <= 0 || n >= String.length s then max 0 n
  else if Char.code s.[n] land 0xC0 = 0x80 then cut s (n - 1)
  else n

(* A request's job: it streams the final channel's text and ends at the stop
   string, the end of the turn or its budget. [forget] runs at its end. *)
let job harmony (r : request) ~seed ~forget cancel =
  let parser = ref (Harmony.parser harmony) and held = ref "" in
  let left = ref r.max_tokens and why = ref "done" in
  let send text = if text <> "" then emit [ ("id", r.id); ("text", text) ] in
  let chosen (c : Serving.choice) =
    let p, text = Harmony.feed !parser c.token in
    parser := p;
    decr left;
    (match text with Some (Harmony.Final, t) -> held := !held ^ t | _ -> ());
    match find r.stop !held with
    | Some i ->
        held := String.sub !held 0 i;
        why := "stop";
        false
    | None ->
        (* What may begin the stop string is held back. *)
        let n = String.length !held in
        let sent = cut !held (n - min n (max 0 (String.length r.stop - 1))) in
        send (String.sub !held 0 sent);
        held := String.sub !held sent (n - sent);
        if Harmony.stopped p then false
        else if !left <= 0 then (
          why := "length";
          false)
        else true
  in
  let close (e : Serving.ending) =
    (match e with
    | Ended | Length -> send !held
    | Busy | Refused | Cancelled | Bad_logits | Failed -> ());
    let name = match e with Ended -> !why | e -> ending_name e in
    forget ();
    emit [ ("id", r.id); ("end", name) ]
  in
  {
    Serving.scope = r.tenant;
    seed;
    temperature = r.temperature;
    cancel;
    chosen;
    close;
  }

(* The requests that arrived. A request without a seed draws one; a cancel names
   a request whose end has not been sent. *)
let take harmony =
  let lines = reader () and cancels = Hashtbl.create 64 in
  let seeds = Random.State.make_self_init () in
  let rec take ~block =
    match lines ~block with
    | None -> []
    | Some lines ->
        let parse line =
          if String.trim line = "" then None
          else
            match Jsont_bytesrw.decode_string request line with
            | Error e ->
                emit [ ("error", e) ];
                None
            | Ok r when r.cancel ->
                Option.iter
                  (fun c -> Atomic.set c true)
                  (Hashtbl.find_opt cancels r.id);
                None
            | Ok { prompt = None; _ } ->
                emit [ ("error", "a request needs a prompt") ];
                None
            | Ok r when Hashtbl.mem cancels r.id ->
                emit [ ("id", r.id); ("error", "a request of this id is live") ];
                None
            | Ok r when r.max_tokens < 1 || not (r.temperature >= 0.) ->
                emit
                  [
                    ("id", r.id);
                    ("error", "max_tokens below 1, or a negative temperature");
                  ];
                None
            | Ok ({ prompt = Some prompt; _ } as r) ->
                let cancel = Atomic.make false in
                Hashtbl.replace cancels r.id cancel;
                let seed =
                  match r.seed with
                  | Some s -> s
                  | None -> Random.State.bits64 seeds |> Int64.to_int
                in
                let forget () = Hashtbl.remove cancels r.id in
                Some
                  ( Harmony.render harmony prompt,
                    job harmony r ~seed ~forget cancel )
        in
        let got = List.filter_map parse lines in
        if got = [] && block then take ~block else got
  in
  take

let () =
  let repo = ref "tiny-random/gpt-oss-mxfp4" and devices = ref "cpu" in
  let revision = ref "main" in
  let rows = ref 64 and width = ref 4096 and memory = ref 1. in
  let chunk = ref 512 and cells = ref 256 in
  Arg.parse
    [
      ( "--repo",
        Arg.Set_string repo,
        "A gpt-oss repository (default tiny-random/gpt-oss-mxfp4)" );
      ( "--revision",
        Arg.Set_string revision,
        "Its branch, tag or commit (default main), a name resolved to its \
         commit on first use" );
      ( "--devices",
        Arg.Set_string devices,
        "Compile over these devices, expert-parallel over several, as \
         Rig_gpus.open_all names them (default cpu)" );
      ("--rows", Arg.Set_int rows, "Requests decoded together (default 64)");
      ( "--width",
        Arg.Set_int width,
        "Most tokens of a conversation, prompt included (default 4096)" );
      ( "--memory",
        Arg.Set_float memory,
        "GiB for the keys and values of every request (default 1)" );
      ( "--chunk",
        Arg.Set_int chunk,
        "Tokens of a prompt fed a call, four prompts at a time (default 512)" );
      ( "--cells",
        Arg.Set_int cells,
        "Table cells a call sets in each store (default 256)" );
    ]
    (fun a -> raise (Arg.Bad ("unexpected argument " ^ a)))
    "serve.exe [--repo REPO] [--revision REV] [--devices LIST] [--rows N] \
     [--width N] [--memory GIB] [--chunk N] [--cells N]";
  let cfg =
    Gpt_oss.config_of_json (Kaun_hf.load_config ~revision:!revision !repo)
  in
  let weights = Kaun_hf.load_safetensors ~revision:!revision !repo in
  let harmony =
    Harmony.of_file
      (Kaun_hf.download_file ~revision:!revision ~file:"tokenizer.json" !repo)
  in
  let (Gpt_oss.Dtype dt) = Gpt_oss.stored_dtype weights in
  let (module D) =
    Nx.devices (Result.error_to_failure (Rig_gpus.open_all !devices))
  in
  let placement = Gpt_oss.expert_parallel D.v in
  let p = Gpt_oss.of_hf ~placement cfg dt weights in
  let server =
    Serving.make ~cut:placement ~at:D.on
      ~memory:(int_of_float (!memory *. 1073741824.))
      ~rows:!rows ~width:!width
      ~shapes:(shapes ~rows:!rows ~chunk:!chunk ~cells:!cells)
      (Gpt_oss.place_config D.on cfg)
      p dt
  in
  prerr_endline "serve: ready";
  Serving.serve server ~take:(take harmony)
