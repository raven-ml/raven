(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The model compiled a layer at a time (Layer_loop), its calls planned by
   Kaun_engine, on the small checkpoints. Greedy decoding after a prompt gives
   transformers' logits and tokens, within the tolerance the fixture states
   (Fixture.tau) and the distance of transformers' generation from the exact
   recurrence. Against the eager model (Qwen4.cached) over the same tokens in
   one call, within the tolerance: a prompt in pieces of any size, the last
   padded on the left, gives the logits after each piece; lanes of one call
   give each lane's logits alone; a sequence that joins the prefix a finished
   one left gives the logits of its tokens in one call. After a reset, a fresh
   state feeds a live sequence again, bit for bit as a new runner does. A call
   writes the model's state into the memory of the one it is given, which a
   second call refuses before running anything. *)

open Windtrap
open Fixture

(* More positions than a sequence of the tests holds. *)
let width = 192
let cells = 8
let shape ?(batch = 1) seq = { Kaun_engine.batch; seq; cells }

type 'b loop = {
  cfg : Config.t;
  model : ((float, 'b, Nx.host) Nx.t, Nx.host) Qwen4.t;
  r : ('b, Nx.host) Layer_loop.t;
  mutable st : ('b, Nx.host) Layer_loop.state;
  scopes : int ref; (* Scopes handed out, so that no two tests share one. *)
}

(* A runner on the host of [name]'s model at float32, for two sequences in
   calls of up to two lanes. *)
let loop name =
  lazy
    (let cfg, model = model Nx.float32 name in
     let r =
       Layer_loop.make ~at:Nx.Host.on ~rows:2 ~width ~batch:2 cfg model
         Nx.float32
     in
     { cfg; model; r; st = Layer_loop.state r; scopes = ref 0 })

let engine l = Layer_loop.engine l.r

let scope l =
  incr l.scopes;
  string_of_int !(l.scopes)

let admit ?scope:s l ids =
  let scope = match s with Some s -> s | None -> scope l in
  match Kaun_engine.admit (engine l) ~scope ids with
  | Ok s -> s
  | Error _ -> fail "the engine refused a sequence"

(* One call of [shape] over [ss], the state kept: the call and its logits. *)
let feed l shape ss =
  match Kaun_engine.call (engine l) shape ss with
  | Error _ -> fail "the engine refused a call"
  | Ok c ->
      let logits, st = Layer_loop.run l.r l.st c in
      l.st <- st;
      (c, logits)

let argmax t = Int64.to_int (Nx.item [ 0 ] (Nx.argmax ~axis:1 t))

(* Lane [b]'s logits, [[| 1; vocab |]]. *)
let lane b logits = Nx.slice [ R (b, b + 1) ] logits

(* The eager model's logits over [ids] in one call, [[| seq; vocab |]]. *)
let eager l ids =
  let cfg = l.cfg and m = l.model and n = Array.length ids in
  let room = room ~lanes:1 n in
  let index = piece room 0 n and tokens = ids_tensor [| ids |] in
  let ngram, _ = Ngram.ids m.ngram (Ngram.state cfg room) index tokens in
  let x, _ =
    Qwen4.cached cfg ~rope:(rope cfg)
      ~select:(Sparse_attention.selects cfg index)
      m
      (Qwen4.state cfg ~context:n Nx.float32 room)
      index
      ~rows:(Ngram.rows m.ngram Nx.float32 ngram)
      tokens
  in
  Nx.reshape [| n; cfg.vocab |] (Qwen4.logits cfg m x)

(* Lane [b] of the call [c]: its sequence's last position. *)
let last (c : Kaun_engine.call) b =
  let l = List.nth c.lanes b in
  l.first + l.count - 1

let greedy fx l p =
  test ("greedy decoding after " ^ p) (fun () ->
      Compiled.here ();
      let l = Lazy.force l in
      let at k = Printf.sprintf "prompts.%s.generate.%s" p k in
      let ids = ints fx ("prompts." ^ p ^ ".ids")
      and want = ints fx (at "ids") in
      let recorded = tensor fx (at "logits") in
      let margins = flat (tensor fx (at "margins")) in
      let tol = tau fx +. number fx (at "exact_max_abs_diff") in
      let s = admit l ids in
      (* Each step's token is the recorded one, chosen where the two best
         logits are further apart than twice the tolerance. *)
      let chosen =
        List.filter
          (fun j -> margins.(j) > 2. *. tol)
          (List.init (Array.length want) Fun.id)
      in
      greater ~msg:"tokens whose choice is compared" int ~than:0
        (List.length chosen);
      Array.iteri
        (fun j token ->
          let seq = if j = 0 then Array.length ids else 1 in
          let _, logits = feed l (shape seq) [ s ] in
          within ~tol
            (Printf.sprintf "logits before token %d" j)
            (Nx.slice [ I j ] recorded)
            logits;
          if List.mem j chosen then
            equal ~msg:(Printf.sprintf "token %d" j) int token (argmax logits);
          Kaun_engine.push (engine l) s [| token |])
        want;
      Kaun_engine.finish (engine l) s)

(* The prompts' ids, and the logits of the eager model over each, computed
   once. *)
let prompts_of fx l =
  lazy
    (let l = Lazy.force l in
     List.map (fun (p, ids) -> (p, (ids, eager l ids))) (prompt_ids fx))

let pieces ~tol l prompts =
  (* The medium prompt (21 tokens) in pieces of one token, and of 6, which end
     inside groups of 4; the long one (141) in pieces of 63 and 65, which end
     just before and just past the delta rule's blocks of 64, and whole in one
     piece of 192. Each size gives the runner one more shape to compile, and the
     long prompt in pieces of one token would take 141 calls. *)
  cases "a prompt in pieces is the prompt in one call"
    ~id:(fun (p, k) -> Printf.sprintf "%s in pieces of %d" p k)
    [ ("medium", 1); ("medium", 6); ("long", 63); ("long", 65); ("long", 192) ]
    (fun (p, k) ->
      Compiled.here ();
      let l = Lazy.force l and ids, want = List.assoc p (Lazy.force prompts) in
      let n = Array.length ids in
      let s = admit l ids in
      let rec go () =
        if (Kaun_engine.numbers (engine l) s).fed < n then begin
          let c, logits = feed l (shape k) [ s ] in
          let t = last c 0 in
          within ~tol
            (Printf.sprintf "logits after token %d" t)
            (Nx.slice [ I t ] want) logits;
          go ()
        end
      in
      go ();
      Kaun_engine.finish (engine l) s)

let lanes ~tol l prompts =
  test "lanes of one call are the lanes alone" (fun () ->
      Compiled.here ();
      let l = Lazy.force l and prompts = Lazy.force prompts in
      let long, want_long = List.assoc "long" prompts in
      let medium, want_medium = List.assoc "medium" prompts in
      let a = admit l long and b = admit l medium in
      let c, logits = feed l (shape ~batch:2 (Array.length long)) [ a; b ] in
      within ~tol "the long lane's logits"
        (Nx.slice [ I (last c 0) ] want_long)
        (lane 0 logits);
      within ~tol "the medium lane's logits, padded"
        (Nx.slice [ I (last c 1) ] want_medium)
        (lane 1 logits);
      Kaun_engine.finish (engine l) a;
      Kaun_engine.finish (engine l) b;
      (* One sequence beside a lane of padding. *)
      let s = admit l medium in
      let _, logits = feed l (shape ~batch:2 (Array.length medium)) [ s ] in
      within ~tol "beside a lane of padding"
        (Nx.slice [ I (Array.length medium - 1) ] want_medium)
        (lane 0 logits);
      Kaun_engine.finish (engine l) s)

let joins ~tol l prompts =
  test "a sequence joins a finished one's prefix" (fun () ->
      Compiled.here ();
      let l = Lazy.force l in
      let medium, _ = List.assoc "medium" (Lazy.force prompts) in
      let n = Array.length medium and scope = scope l in
      let first = admit ~scope l medium in
      let _ = feed l (shape n) [ first ] in
      let extra = [| 3; 5; 7 |] in
      Array.iter
        (fun t ->
          Kaun_engine.push (engine l) first [| t |];
          ignore (feed l (shape 1) [ first ]))
        extra;
      Kaun_engine.finish (engine l) first;
      let ids = Array.concat [ medium; extra; [| 11 |] ] in
      let s = admit ~scope l ids in
      let c, logits = feed l (shape (Array.length ids)) [ s ] in
      equal ~msg:"tokens fed" int 1 (List.hd c.lanes).count;
      equal ~msg:"tokens spared" int
        (n + Array.length extra)
        (Kaun_engine.counts (engine l)).joined;
      within ~tol "logits"
        (Nx.slice [ I (Array.length ids - 1) ] (eager l ids))
        logits;
      Kaun_engine.finish (engine l) s)

let restart ~tol l prompts =
  test "after a reset, a fresh state feeds a live sequence again" (fun () ->
      Compiled.here ();
      let l = Lazy.force l in
      let medium, want = List.assoc "medium" (Lazy.force prompts) in
      let n = Array.length medium in
      let fresh =
        Layer_loop.make ~at:Nx.Host.on ~rows:2 ~width ~batch:2 l.cfg l.model
          Nx.float32
      in
      let once = { l with r = fresh; st = Layer_loop.state fresh } in
      let s = admit l medium in
      ignore (feed l (shape 6) [ s ]);
      (* The state is lost, as after a call that raised once a program ran. *)
      Kaun_engine.reset (engine l);
      l.st <- Layer_loop.state l.r;
      equal ~msg:"tokens fed after the reset" int 0
        (Kaun_engine.numbers (engine l) s).fed;
      let _, logits = feed l (shape n) [ s ] in
      Kaun_engine.finish (engine l) s;
      within ~tol "logits" (Nx.slice [ I (n - 1) ] want) logits;
      let first = admit once medium in
      let _, logits' = feed once (shape n) [ first ] in
      Kaun_engine.finish (engine once) first;
      same "logits of a new runner" logits' logits)

let call_of l shape ss =
  match Kaun_engine.call (engine l) shape ss with
  | Ok c -> c
  | Error _ -> fail "the engine refused a call"

let donated ~tol l prompts =
  test "a call consumes its state, and refuses it again before running"
    (fun () ->
      Compiled.here ();
      let l = Lazy.force l in
      let medium, _ = List.assoc "medium" (Lazy.force prompts) in
      let s = admit l medium in
      let given = l.st in
      let _, st = Layer_loop.run l.r given (call_of l (shape 7) [ s ]) in
      l.st <- st;
      let c = call_of l (shape 7) [ s ] in
      raises_match (Exn.invalid_arg ~sub:"Nx.Ptree.donate") (fun () ->
          Layer_loop.run l.r given c);
      (* The refused call ran nothing: the state after the first call takes
         it. *)
      let logits, st = Layer_loop.run l.r l.st c in
      l.st <- st;
      Kaun_engine.finish (engine l) s;
      within ~tol "logits after the refusal"
        (Nx.slice [ I (last c 0) ] (eager l medium))
        logits)

(* Buffers compare as the byte of memory they start at. *)
let at =
  Testable.make
    ~pp:(fun ppf b ->
      Format.fprintf ppf "%s at %d"
        (Rig.name (Rig.Buffer.device b))
        (Rig.Buffer.offset b))
    ~equal:(fun b b' ->
      Rig.Buffer.overlaps b b' && Rig.Buffer.offset b = Rig.Buffer.offset b')

(* The memory of each array of [st]'s model state, read without sharing it: a
   value over its memory would keep the next call from taking it. *)
let storage st =
  Nx.Ptree.fold
    (Nx.Ptree.instantiate (module Qwen4.State))
    (fun _ t acc -> Nx.Repr.read ~by:"test" t Nx_array.buffer :: acc)
    (Layer_loop.model st) []

let in_place l prompts =
  test "a call writes the state into the memory it is given" (fun () ->
      Compiled.here ();
      let l = Lazy.force l in
      let medium, _ = List.assoc "medium" (Lazy.force prompts) in
      let s = admit l medium in
      ignore (feed l (shape (Array.length medium)) [ s ]);
      (* The first step compiles; the second runs what it compiled. *)
      List.iteri
        (fun i token ->
          Kaun_engine.push (engine l) s [| token |];
          let before = storage l.st in
          ignore (feed l (shape 1) [ s ]);
          equal
            ~msg:(Printf.sprintf "step %d" i)
            (list at) before (storage l.st))
        [ 3; 5 ];
      Kaun_engine.finish (engine l) s)

let checkpoint name =
  let fx = load name and l = loop name in
  let generated =
    List.filter
      (fun p -> has fx ("prompts." ^ p ^ ".generate.ids"))
      (prompts fx)
  in
  let laws =
    if name <> "qwen4-sparse" then []
    else
      let tol = tau fx and prompts = prompts_of fx l in
      [
        pieces ~tol l prompts;
        lanes ~tol l prompts;
        joins ~tol l prompts;
        restart ~tol l prompts;
        donated ~tol l prompts;
        in_place l prompts;
      ]
  in
  group name (List.map (greedy fx l) generated @ laws)

let () =
  run "The model compiled a layer at a time"
    (List.map checkpoint [ "qwen4-dense"; "qwen4-sparse"; "qwen4-decay" ])
  |> exit
