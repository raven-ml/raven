(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* What the suites share: the small checkpoints and the fixtures
   gen/reference.py recorded from them, SafeTensors files whose entries are
   named by their path in the fixture, the tolerances they state, and agreement
   within one. *)

open Windtrap

let json_of_file path =
  let text = In_channel.with_open_bin path In_channel.input_all in
  match Jsont_bytesrw.decode_string Jsont.json text with
  | Ok j -> j
  | Error e -> failwith (path ^ ": " ^ e)

type t = { entries : Nx.host Nx_io.Archive.t; meta : (string * string) list }

let load name =
  let file = Filename.concat "fixtures" (name ^ ".safetensors") in
  let read decode = Result.error_to_failure (Nx_io_unix.load file decode) in
  {
    entries = read Nx_io.Safetensors.decode;
    meta = read Nx_io.Safetensors.decode_metadata;
  }

let has fx name = Option.is_some (Nx_io.Archive.find name fx.entries)
let tensor fx name = Nx_io.Archive.float Nx.float32 name fx.entries
let number fx name = Nx.item [] (Nx_io.Archive.float Nx.float64 name fx.entries)
let int_tensor fx name = Nx_io.Archive.tensor Nx.int64 name fx.entries
let ints fx name = Array.map Int64.to_int (Nx.to_array (int_tensor fx name))

let meta fx key =
  match List.assoc_opt key fx.meta with
  | Some v -> v
  | None -> failwith ("fixture: no metadata " ^ key)

(* The members under [prefix], in name order: [members fx "prompts"] is the
   recorded prompts. *)
let members fx prefix =
  let prefix = prefix ^ "." in
  let member name =
    if not (String.starts_with ~prefix name) then None
    else
      let n = String.length prefix in
      let rest = String.sub name n (String.length name - n) in
      Some (List.hd (String.split_on_char '.' rest))
  in
  List.sort_uniq compare
    (List.filter_map member (Nx_io.Archive.names fx.entries))

let checkpoint_dir name = Filename.concat "checkpoints" name

(* The configuration and weights of [checkpoints/name/]. *)
let checkpoint name =
  let file f = Filename.concat (checkpoint_dir name) f in
  ( Config.of_json (json_of_file (file "config.json")),
    Nx_io_unix.load (file "model.safetensors") Nx_io.Safetensors.decode
    |> Result.error_to_failure )

(* The model of [name] at [dt] on the host. *)
let model dt name =
  let cfg, weights = checkpoint name in
  (cfg, Load.of_safetensors ~placement:Nx.Host.on cfg dt weights)

(* The rotary schedule of [cfg] over more positions than any test reads. *)
let rope (cfg : Config.t) =
  Kaun.Rope.make ~theta:cfg.theta ~head_dim:cfg.rotary ~context:4096 ()

let prompts fx = members fx "prompts"

(* The tolerance the generator states for a port of the exact recurrence: four
   times the greatest distance, over the fixture's prompts, of one token a
   call's logits from exact's. *)
let tau fx =
  let all_steps p =
    number fx
      (Printf.sprintf "prompts.%s.decode.all_steps.exact_max_abs_diff" p)
  in
  4. *. List.fold_left (fun m p -> Float.max m (all_steps p)) 0. (prompts fx)

let ids_tensor rows =
  let lanes = Array.length rows and seq = Array.length rows.(0) in
  Nx.create Nx.int64 [| lanes; seq |]
    (Array.map Int64.of_int (Array.concat (Array.to_list rows)))

let flat t = Nx.to_array (Nx.reshape [| -1 |] (Nx.cast Nx.float32 t))

(* The rows [at] of [x]'s first lane, [[| 1; seq; … |]]. *)
let rows at x =
  let at =
    Nx.create Nx.int64 [| Array.length at |] (Array.map Int64.of_int at)
  in
  Nx.take ~axis:0 at (Nx.reshape (Array.sub (Nx.shape x) 1 (Nx.ndim x - 1)) x)

(* The greatest absolute difference between [want] and [got], infinite where one
   is NaN, and where. *)
let worst want got =
  let w = ref 0. and at = ref 0 in
  Array.iteri
    (fun i e ->
      let d = Float.abs (e -. got.(i)) in
      let d = if Float.is_nan d then infinity else d in
      if d > !w then begin
        w := d;
        at := i
      end)
    want;
  (!w, !at)

(* [within ~tol msg want got]: every value of [got] within [tol] of [want]'s. *)
let within ~tol msg want got =
  let want = flat want and got = flat got in
  equal ~msg:(msg ^ ": values") int (Array.length want) (Array.length got);
  let w, at = worst want got in
  less float_exact
    ~msg:(Printf.sprintf "%s: greatest difference, at element %d" msg at)
    ~than:tol w

(* Bit for bit. *)
let same msg want got = equal ~msg (array float_exact) (flat want) (flat got)

(* [next_logits ~tol ~want ~argmax positions got]: [got]'s rows at [positions],
   [[| 1; seq; vocab |]], within [tol] of [want]'s, and at each token whose two
   best logits are further apart than twice [tol], [argmax]'s next token. *)
let next_logits ~tol ~want ~argmax positions got =
  within ~tol "logits" want (rows positions got);
  let vocab = Nx.dim 2 got and values = flat got in
  let best t =
    let row = Array.sub values (t * vocab) vocab in
    let order = Array.init vocab Fun.id in
    Array.stable_sort (fun a b -> Float.compare row.(b) row.(a)) order;
    (order.(0), row.(order.(0)) -. row.(order.(1)))
  in
  let clear =
    List.filter
      (fun t -> snd (best t) > 2. *. tol)
      (List.init (Nx.dim 1 got) Fun.id)
  in
  greater ~msg:"tokens whose next token is compared" int ~than:0
    (List.length clear);
  List.iter
    (fun t ->
      equal
        ~msg:(Printf.sprintf "next token after token %d" t)
        int argmax.(t)
        (fst (best t)))
    clear

(* Gated DeltaNet's value heads, axis [axis] of [t], from the order transformers
   records them in to the model's. transformers' value head [i] reads key head
   [i / per], [per = v_heads / k_heads]; the model's value head [j] reads key
   head [j mod k_heads], and is the [(j / k_heads)]-th of the heads that read
   it, in transformers' order. *)
let by_model_head (cfg : Config.t) ~axis t =
  let per = cfg.v_heads / cfg.k_heads in
  let width = Nx.dim axis t / cfg.v_heads in
  let recorded j = (j mod cfg.k_heads * per) + (j / cfg.k_heads) in
  let at c = (recorded (c / width) * width) + (c mod width) in
  let index = Array.init (cfg.v_heads * width) (fun c -> Int64.of_int (at c)) in
  Nx.take ~axis (Nx.create Nx.int64 [| Array.length index |] index) t

(* A room on the host of [lanes] sequences of up to [length] positions. *)
let room ~lanes length =
  Kaun.Cache_index.room Nx.Host.on (Lanes { batch = lanes; length })

(* The index in [room] of lanes of [lens] tokens from position [0], padded on
   the left to [width]. *)
let padded room ~width lens =
  let pos b j =
    let pad = width - lens.(b) in
    Int64.of_int (if j < pad then -1 else j - pad)
  in
  let batch = Array.length lens in
  Kaun.Cache_index.lanes room
    (Nx.init Nx.int64 [| batch; width |] (fun i -> pos i.(0) i.(1)))

(* The index in [room] of one lane's tokens at positions [start] to [start + n -
   1]. *)
let piece room start n =
  Kaun.Cache_index.lanes room
    (Nx.create Nx.int64 [| 1; n |]
       (Array.init n (fun i -> Int64.of_int (start + i))))

(* The calls that feed a prompt of [n] tokens: [sizes] in order, the last cut to
   what is left, then what is left in one call. *)
let calls n sizes =
  let rec go left = function
    | _ when left = 0 -> []
    | [] -> [ left ]
    | k :: rest -> min k left :: go (left - min k left) rest
  in
  Array.of_list (go n sizes)

(* Where each of [calls] starts. *)
let starts calls =
  let at = ref 0 in
  Array.map
    (fun k ->
      let start = !at in
      at := start + k;
      start)
    calls

let pp_case ppf (prompt, _, calls) =
  Format.fprintf ppf "%s in calls of %s" prompt
    (String.concat ", " (Array.to_list (Array.map string_of_int calls)))

(* The fixture's prompts, each [(name, ids)]. *)
let prompt_ids fx =
  List.map (fun p -> (p, ints fx ("prompts." ^ p ^ ".ids"))) (prompts fx)

(* The fixture's prompts in the calls of its decode splits, as [(name, ids,
   calls)]. *)
let decode_calls fx =
  List.concat_map
    (fun (p, ids) ->
      let decode = "prompts." ^ p ^ ".decode" in
      List.map
        (fun s -> (p, ids, ints fx (decode ^ "." ^ s ^ ".calls")))
        (members fx decode))
    (prompt_ids fx)

(* The fixture's prompts in drawn calls, one token often, as [(name, ids,
   calls)]. *)
let drawn_calls fx =
  let size = Gen.frequency [ (1, Gen.constant 1); (3, Gen.int_range 1 80) ] in
  Gen.with_pp pp_case
    (Gen.bind
       (Gen.of_list (prompt_ids fx))
       (fun (p, ids) ->
         Gen.map
           (fun sizes -> (p, ids, calls (Array.length ids) sizes))
           (Gen.list ~size:(Gen.int_range 0 12) size)))

(* [f st index tokens] over [ids] in [calls] through one lane from [st], in
   [room]: the outputs joined along axis 1, and the last state. *)
let fed room f st ids calls =
  let step (start, ys, st) k =
    let y, st =
      f st (piece room start k) (ids_tensor [| Array.sub ids start k |])
    in
    (start + k, y :: ys, st)
  in
  let _, ys, st = Array.fold_left step (0, [], st) calls in
  (Nx.concatenate ~axis:1 (List.rev ys), st)

(* The state of a call: the n-gram ids' on the host and the model's. *)
type 'b state = {
  ids : (Nx.host Nx.int64_t, [ `Sequence ]) Kaun.Cache_index.pool;
  model : ((float, 'b, Nx.host) Nx.t, Nx.host) Qwen4.State.t;
}

(* An empty state at [dt] made through [room], the attention layers' stores
   holding positions below [context]. *)
let empty (cfg : Config.t) dt room ~context =
  { ids = Ngram.state cfg room; model = Qwen4.state cfg ~context dt room }

type 'b pass = {
  inputs : (float, 'b, Nx.host) Nx.t array;
      (* The streams entering each layer, the n-gram layer's output added. *)
  outputs : (float, 'b, Nx.host) Nx.t array;
  ple : (float, 'b, Nx.host) Nx.t; (* The n-gram layer's output. *)
  after : 'b state;
}

(* The model over the [tokens] [index] places, from [st]. An attention layer
   chooses in a call where a token sees more closed groups than its indexer
   keeps. *)
let cached (cfg : Config.t) ~rope (m : _ Qwen4.t) st index tokens =
  let dt = Nx.dtype m.embed.table in
  let ids, after_ids = Ngram.ids m.ngram st.ids index tokens in
  let rows = Ngram.rows m.ngram dt ids in
  let select = Sparse_attention.selects cfg index in
  let step (x, ins, outs, ple, sts) (i, l, s) =
    let x, ple =
      if i <> cfg.ple_layer then (x, ple)
      else
        let y, after = Ple.apply cfg m.ple st.model.ple index ~rows x in
        (Nx.add x y, Some (y, after))
    in
    let y, s = Qwen4.layer cfg ~rope ~select l s index x in
    (y, x :: ins, y :: outs, ple, s :: sts)
  in
  let layers = List.combine m.layers st.model.layers in
  let _, ins, outs, ple, sts =
    List.fold_left step
      (Qwen4.streams cfg m tokens, [], [], None, [])
      (List.mapi (fun i (l, s) -> (i, l, s)) layers)
  in
  let order l = Array.of_list (List.rev l) in
  let y, ple_after = Option.get ple in
  {
    inputs = order ins;
    outputs = order outs;
    ple = y;
    after =
      { ids = after_ids; model = { ple = ple_after; layers = List.rev sts } };
  }
