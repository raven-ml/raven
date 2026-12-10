(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Kaun
module Engine = Kaun_engine

type 'd books = 'd Nx.int64_t list * 'd Nx.int64_t

type ('b, 'd) state = {
  model : ((float, 'b, 'd) Nx.t, 'd) Qwen4.State.t;
  books : 'd books;
  ngram : (Nx.host Nx.int64_t, [ `Sequence ]) Cache_index.pool;
  host : Nx.host books; (* The [Sequence] store's table alone. *)
}

type ('b, 'd) t = {
  e : Engine.t;
  fresh : unit -> ('b, 'd) state;
  run : ('b, 'd) state -> Engine.call -> (float, 'b, 'd) Nx.t * ('b, 'd) state;
}

(* A call's inputs on the devices: its run number, its cells, and where its
   tokens sit. *)
type 'd input = {
  number : 'd Nx.int64_t;
  cells : 'd Nx.int64_t list;
  ids : 'd Nx.int64_t;
  pos : 'd Nx.int64_t;
  row : 'd Nx.int64_t;
  writes : 'd Nx.int64_t list;
}
[@@deriving ptree]

let ceil_div x m = (x + m - 1) / m

let make (type b d) ~(at : d Nx.Placement.t) ~rows ~width ~batch
    (cfg : Config.t) (p : ((float, b, d) Nx.t, d) Qwen4.t)
    (dt : (float, b) Nx.dtype) : (b, d) t =
  (* A slot for each column of each row's table, and in the [Sequence] store
     one for each row and each lane. *)
  let count : Cache_index.any_store -> int = function
    | Any (Positions { every; context; _ }) ->
        rows * ceil_div (min width context) every
    | Any Sequence -> rows + batch
  in
  let room = Cache_index.room at in
  let state_s = Nx.Ptree.instantiate (module Qwen4.State) in
  (* The stores and the bytes of a slot, from a state of no slots. *)
  let held =
    Cache_index.stores state_s
      (Qwen4.state cfg ~context:width dt (room (Counts (fun _ -> 0))))
  in
  let declared (s, bytes) =
    match s with
    | Cache_index.Any (Positions { reach; every; context }) ->
        Engine.Positions { reach; every; context; bytes }
    | Any Sequence -> Engine.Sequence { bytes }
  in
  let stores = List.map fst held in
  let e =
    Engine.make ~rows ~width
      (List.map (fun (s, b) -> (declared (s, b), count s)) held)
  in
  (* The n-gram ids' state lies on the host, its slots those of the devices'
     [Sequence] store, which the host's books name: that store's table alone,
     a column a row, and the run number. *)
  let sequence = Cache_index.Any Sequence in
  let at_sequence l =
    List.nth l (Option.get (List.find_index (( = ) sequence) stores))
  in
  let fresh () =
    {
      model = Qwen4.state cfg ~context:width dt (room (Counts count));
      books = Engine.books e at;
      ngram = Ngram.state cfg (Cache_index.room Nx.Host.on (Counts count));
      host = ([ Nx.full Nx.int64 [| rows; 1 |] (-1L) ], Nx.scalar Nx.int64 0L);
    }
  in
  let rope =
    Rope.place at
      (Rope.make ~theta:cfg.theta ~head_dim:cfg.rotary ~context:width ())
  in
  (* The programs. The books go through [fix] and [embed], which set a call's
     cells and check its number; [embed] also makes the index, which crosses
     the other programs as a structure, and each computes its own slots. *)
  let books_s = Nx.Ptree.(pair (list tensor) tensor) in
  let index_s = Nx.Ptree.v Cache_index.walk in
  let layer_s = Nx.Ptree.instantiate (module Qwen4.Layer) in
  let layer_state_s = Nx.Ptree.instantiate (module Qwen4.State.Layer) in
  let ple_s = Nx.Ptree.instantiate (module Qwen4.State.Ple) in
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
        ((Qwen4.streams cfg p x.ids, index), (tables, last)))
  in
  let ple =
    Rune.jit
      Nx.Ptree.(
        instantiate (module Ple)
        @-> ple_s @-> index_s @-> tensor @-> tensor
        @-> returns (pair tensor ple_s))
      (fun q st index rows x ->
        let y, st = Ple.apply cfg q st index ~rows x in
        (Nx.add x y, st))
  in
  let layer select =
    Rune.jit
      Nx.Ptree.(
        layer_s @-> layer_state_s @-> index_s @-> tensor
        @-> returns (pair tensor layer_state_s))
      (Qwen4.layer cfg ~rope ~select)
  in
  let chooses = layer true and reads = layer false in
  (* A Gated DeltaNet layer reads no [select]: one program serves it. *)
  let program (l : _ Qwen4.layer) select =
    match l.mixer with Sparse _ when select -> chooses | _ -> reads
  in
  let head =
    Rune.jit' (fun x ->
        let s = Nx.dim 1 x in
        let logits = Qwen4.logits cfg p (Nx.slice [ A; R (s - 1, s) ] x) in
        Nx.reshape [| Nx.dim 0 x; cfg.vocab |] logits)
  in
  let run st (c : Engine.call) =
    (* The state is consumed first, so that one given again raises before
       anything runs. *)
    let model = Nx.Ptree.donate state_s st.model in
    let books = Nx.Ptree.donate books_s st.books in
    (* On the host: the call's cells in the host's books, its index, the
       tokens' n-gram rows on the devices, and whether a token chooses. *)
    let num n = Nx.scalar Nx.int64 (Int64.of_int n) in
    let host =
      List.fold_left
        (fun b (n, edits) -> Engine.apply b (num n) [ at_sequence edits ])
        st.host c.fixes
    in
    let tables, last =
      Engine.apply host (num c.number) [ at_sequence c.edits ]
    in
    let index, tables =
      Cache_index.make ~row:c.row ~pos:c.pos
        [ (sequence, List.hd tables, at_sequence c.writes) ]
    in
    let ids, ngram = Ngram.ids p.ngram st.ngram index c.ids in
    let rows = Nx.place at (Ngram.rows p.ngram dt ids) in
    let select = Sparse_attention.selects cfg index in
    (* On the devices. *)
    let dev x = Nx.place at x in
    let num n = Nx.scalar_at at Nx.int64 (Int64.of_int n) in
    let books =
      List.fold_left
        (fun b (n, edits) ->
          fix (Nx.Ptree.donate books_s b) (num n) (List.map dev edits))
        books c.fixes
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
    let (h, index), books = embed (Nx.Ptree.donate books_s books) x in
    let step (i, h, q, sts) l s =
      let h, q =
        if i <> cfg.ple_layer then (h, q)
        else ple p.ple (Nx.Ptree.donate ple_s q) index rows (Nx.donate h)
      in
      let h, s =
        program l select l (Nx.Ptree.donate layer_state_s s) index (Nx.donate h)
      in
      (i + 1, h, q, s :: sts)
    in
    let _, h, q, sts =
      List.fold_left2 step (0, h, model.ple, []) p.layers model.layers
    in
    ( head h,
      {
        model = { ple = q; layers = List.rev sts };
        books;
        ngram;
        host = (tables, last);
      } )
  in
  { e; fresh; run }

let engine r = r.e
let state r = r.fresh ()
let run r st c = r.run st c
let model st = st.model
