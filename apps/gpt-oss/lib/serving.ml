(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Kaun
module Engine = Kaun_engine

type choice = { token : int; best : float; second : float }

type ending =
  | Ended
  | Length
  | Busy
  | Refused
  | Cancelled
  | Bad_logits
  | Failed

type job = {
  scope : string;
  seed : int;
  temperature : float;
  cancel : bool Atomic.t;
  chosen : choice -> bool;
  close : ending -> unit;
}

type t = {
  e : Engine.t;
  shapes : Engine.shape list;
  send : Engine.call -> (Engine.sequence -> int * float) -> choice array;
      (* Runs a call, its lanes' seeds and temperatures given by sequence, and
         gives each lane's choice. *)
  renew : unit -> unit; (* Fresh pools and books, after [Engine.reset]. *)
}

let counts t = Engine.counts t.e
let context t = Engine.context t.e

(* A call's inputs on the device: its run number, its cells, and where its
   tokens sit. *)
type 'd input = {
  number : 'd Nx.int64_t;
  cells : 'd Nx.int64_t list;
  ids : 'd Nx.int64_t;
  pos : 'd Nx.int64_t;
  row : 'd Nx.int64_t;
  writes : 'd Nx.int64_t list;
}

let walk_input c x =
  let open Nx.Ptree.Walk in
  let number = field c "number" tensor x.number in
  let cells = field c "cells" (list tensor) x.cells in
  let ids = field c "ids" tensor x.ids in
  let pos = field c "pos" tensor x.pos in
  let row = field c "row" tensor x.row in
  let writes = field c "writes" (list tensor) x.writes in
  { number; cells; ids; pos; row; writes }

(* A token per lane, [[| batch; 1 |]], from its last column's logits, [[| batch;
   1; vocab |]]: the argmax at temperature 0, else a draw keyed by the lane's
   seed and the token's position; [-1] where no largest logit is finite. With
   it, the two largest logits. *)
let choose seed temp pos logits =
  let logits = Nx.cast Nx.float32 logits in
  let ok = Nx.isfinite (Nx.max ~axes:[ 2 ] logits) in
  let logits =
    Nx.where (Nx.unsqueeze ~axes:[ 2 ] ok) logits (Nx.zeros_like logits)
  in
  let greedy = Nx.equal_s temp 0. in
  let temp =
    Nx.reshape [| -1; 1; 1 |] (Nx.where greedy (Nx.ones_like temp) temp)
  in
  (* A key per lane and column, [[| batch; 1; 1 |]]: a key batch aligns with the
     logits' last axes, so its own last axis of 1 meets the vocabulary. *)
  let key =
    Nx.Rng.fold_in_tensor (Nx.Rng.of_tensor (Nx.unsqueeze ~axes:[ 1 ] seed)) pos
  in
  let key = Nx.Rng.reshape [| Nx.dim 0 pos; 1; 1 |] key in
  (* Each row shifted by its largest logit before the division: the largest is
     then [0] and the others at most [0], whatever the temperature, so no
     division makes a largest logit infinite. A logit at [-inf] is never
     drawn. *)
  let shifted = Nx.sub logits (Nx.max ~axes:[ 2 ] ~keepdims:true logits) in
  let drawn = Nx.Rng.categorical ~key (Nx.div shifted temp) in
  let argmax = Nx.argmax ~axis:2 logits in
  let token =
    Nx.where ok
      (Nx.where (Nx.reshape [| -1; 1 |] greedy) argmax drawn)
      (Nx.full_like drawn (-1L))
  in
  let vocab = Nx.dim 2 logits in
  let first =
    Nx.equal
      (Nx.arange_at (Nx.beside logits) Nx.int64 0 vocab 1)
      (Nx.unsqueeze ~axes:[ 2 ] argmax)
  in
  let second =
    Nx.max ~axes:[ 2 ]
      (Nx.where first (Nx.full_like logits Float.neg_infinity) logits)
  in
  (token, (Nx.max ~axes:[ 2 ] logits, second))

let make (type b d) ~(cut : Gpt_oss.role -> axis:int -> d Nx.Placement.t)
    ~(at : d Nx.Placement.t) ~memory ~rows ~width ~shapes
    (cfg : d Gpt_oss.config) (p : ((float, b, d) Nx.t, d) Gpt_oss.params)
    (dt : (float, b) Nx.dtype) =
  let room = Cache_index.room ~cut at in
  let caches_s = Nx.Ptree.instantiate (module Gpt_oss.State) in
  (* The stores and the bytes of a slot, from a state of no slots. *)
  let leaves =
    Cache_index.leaves caches_s
      (Gpt_oss.state cfg dt (room (Counts (fun _ -> 0))))
  in
  let stores =
    List.sort_uniq compare
      (List.map (fun (l : Cache_index.leaf) -> l.store) leaves)
  in
  let declared s =
    let bytes =
      List.fold_left
        (fun n (l : Cache_index.leaf) -> if l.store = s then n + l.bytes else n)
        0 leaves
    in
    match s with
    | Cache_index.Any (Positions { reach; every; context }) ->
        Engine.Positions { reach; every; context; bytes }
    | Any Sequence -> Engine.Sequence { bytes }
  in
  let slots = Engine.sizes ~memory ~rows ~shapes (List.map declared stores) in
  let e = Engine.make ~rows ~width slots in
  let count s =
    snd (List.nth slots (Option.get (List.find_index (( = ) s) stores)))
  in
  let fresh () =
    (Gpt_oss.state cfg dt (room (Counts count)), Engine.books e at)
  in
  (* The programs. The tables and the run number, the books, go through [fix]
     and [embed], which set a call's cells and check its number; [embed] also
     makes the index, which crosses the block programs as a structure. *)
  let books_s = Nx.Ptree.(pair (list tensor) tensor) in
  let index_s = Nx.Ptree.v Cache_index.walk in
  let cache_s = Nx.Ptree.instantiate (module Attention.Cache) in
  let block_s = Nx.Ptree.instantiate (module Gpt_oss.Block) in
  let fix =
    Rune.jit
      Nx.Ptree.(books_s @-> tensor @-> list tensor @-> returns books_s)
      Engine.apply
  in
  let embed =
    Rune.jit
      Nx.Ptree.(
        books_s @-> v walk_input
        @-> returns (pair (pair tensor index_s) books_s))
      (fun books x ->
        let tables, last = Engine.apply books x.number x.cells in
        let per =
          List.map2
            (fun s (t, w) -> (s, t, w))
            stores
            (List.combine tables x.writes)
        in
        let index, tables = Cache_index.make ~row:x.row ~pos:x.pos per in
        ((Embedding.apply p.tok x.ids, index), (tables, last)))
  in
  let block =
    Rune.jit
      Nx.Ptree.(
        block_s @-> cache_s @-> index_s @-> tensor
        @-> returns (pair tensor cache_s))
      (Gpt_oss.block cfg)
  in
  let head =
    Rune.jit
      Nx.Ptree.(
        tensor @-> tensor @-> tensor @-> tensor
        @-> returns (pair tensor (pair tensor tensor)))
      (fun h pos seed temp ->
        let seq = Nx.dim 1 h in
        let last y = Nx.slice [ A; R (seq - 1, seq) ] y in
        choose seed temp (last pos) (Gpt_oss.logits cfg p (last h)))
  in
  let state = ref (Some (fresh ())) in
  (* Host work first: a raise before the first program runs leaves the state
     whole. Every call runs [embed] before a block, so a state that ran part of
     a call holds books past the engine's number, and one given to a program
     that raised fails its next donation: either fails the next call. Reading
     the tokens waits on the checks. *)
  let send (c : Engine.call) setting =
    let dev x = Nx.place at x in
    let num n = Nx.scalar_at at Nx.int64 (Int64.of_int n) in
    let lanes = Array.of_list c.lanes and batch = c.shape.batch in
    let get b =
      if b < Array.length lanes then setting lanes.(b).Engine.sequence
      else (0, 0.)
    in
    let word s j =
      Int64.to_int32 (Int64.shift_right_logical (Int64.of_int s) (32 * (1 - j)))
    in
    let seed =
      Nx.init Nx.int32 [| batch; 2 |] (fun i -> word (fst (get i.(0))) i.(1))
    in
    let temp = Nx.init Nx.float32 [| batch |] (fun i -> snd (get i.(0))) in
    let fixes =
      List.map (fun (n, piece) -> (num n, List.map dev piece)) c.fixes
    in
    let x =
      {
        number = num c.number;
        cells = List.map dev c.edits;
        ids = dev c.ids;
        pos = dev c.pos;
        row = dev c.row;
        writes = List.map dev c.writes;
      }
    in
    let seed = dev seed and temp = dev temp in
    let pools, books = Option.get !state in
    let books =
      List.fold_left
        (fun b (n, piece) -> fix (Nx.Ptree.donate books_s b) n piece)
        books fixes
    in
    let (h, index), books = embed (Nx.Ptree.donate books_s books) x in
    let h, rev =
      List.fold_left2
        (fun (h, rev) b cache ->
          let h, cache =
            block b (Nx.Ptree.donate cache_s cache) index (Nx.donate h)
          in
          (h, cache :: rev))
        (h, []) p.blocks pools
    in
    let token, (best, second) = head h x.pos seed temp in
    state := Some (List.rev rev, books);
    let token = Nx.to_array token in
    let best = Nx.to_array best and second = Nx.to_array second in
    Array.mapi
      (fun b _ ->
        { token = Int64.to_int token.(b); best = best.(b); second = second.(b) })
      lanes
  in
  (* The old state is dropped and collected before the new one is made, so the
     two never hold the device's memory together. A chain of finalisers frees
     its memory one collection late. *)
  let renew () =
    state := None;
    Gc.full_major ();
    Gc.full_major ();
    state := Some (fresh ())
  in
  (* Every program compiles here, donated as [send] donates: a fix of padding on
     spare books for each shape's cells, and a call of no sequence a shape. *)
  List.iter
    (fun cells ->
      let pad =
        List.map
          (fun _ -> Nx.place at (Nx.full Nx.int64 [| 3; cells |] (-1L)))
          stores
      in
      ignore
        (fix
           (Nx.Ptree.donate books_s (Engine.books e at))
           (Nx.scalar_at at Nx.int64 1L)
           pad))
    (List.sort_uniq compare
       (List.map (fun (s : Engine.shape) -> s.cells) shapes));
  List.iter
    (fun shape ->
      ignore (send (Result.get_ok (Engine.call e shape [])) (fun _ -> (0, 0.))))
    shapes;
  { e; shapes; send; renew }

(* Serving *)

let serve t ~take =
  let e = t.e in
  let jobs = Hashtbl.create 64 and order = ref [] in
  let close s why =
    match Hashtbl.find_opt jobs s with
    | None -> ()
    | Some j ->
        Hashtbl.remove jobs s;
        order := List.filter (( <> ) s) !order;
        Engine.finish e s;
        j.close why
  in
  let admit (ids, j) =
    if not (j.temperature >= 0.) then j.close Refused
    else
      match Engine.admit e ~scope:j.scope ids with
      | Ok s ->
          Hashtbl.replace jobs s j;
          order := !order @ [ s ]
      | Error Too_long -> j.close Length
      | Error _ -> j.close Busy
  in
  (* Gives [s] its token; [true] if the sequence goes on. *)
  let deliver s (c : choice) =
    let j = Hashtbl.find jobs s in
    if c.token < 0 then (
      close s Bad_logits;
      false)
    else if not (j.chosen c) then (
      close s Ended;
      false)
    else if (Engine.numbers e s).length >= Engine.context e then (
      close s Length;
      false)
    else true
  in
  let setting s =
    let j = Hashtbl.find jobs s in
    (j.seed, j.temperature)
  in
  let rec loop ~idle ~failed =
    let arrived = take ~block:idle in
    List.iter admit arrived;
    List.iter
      (fun s ->
        if Atomic.get (Hashtbl.find jobs s).cancel then close s Cancelled)
      !order;
    match Engine.plan e t.shapes !order with
    | None ->
        (* A live sequence is always due, so nothing is live. *)
        if not (idle && arrived = []) then loop ~idle:true ~failed:0
    | Some c -> (
        match t.send c setting with
        | chosen ->
            List.iteri
              (fun b (l : Engine.lane) ->
                let token = chosen.(b) in
                if l.choice && deliver l.sequence token then
                  Engine.push e l.sequence [| token.token |])
              c.lanes;
            loop ~idle:false ~failed:0
        | exception ex ->
            (* The call undone on the state held; then the state lost, all fed
               again; then closed. *)
            prerr_endline (Printexc.to_string ex);
            if failed = 0 then Engine.abandon e c
            else begin
              if failed > 1 then List.iter (fun s -> close s Failed) !order;
              Engine.reset e;
              t.renew ()
            end;
            loop ~idle:false ~failed:(failed + 1))
  in
  loop ~idle:false ~failed:0
