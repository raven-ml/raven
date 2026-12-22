(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Text = Hugin_text.Text

(* Texts set, by size, alignment and text. *)
module Sets = Map.Make (struct
  type t = float * Text.Layout.halign * Text.Layout.valign * Text.t

  let rank_h : Text.Layout.halign -> int = function
    | `Left -> 0
    | `Center -> 1
    | `Right -> 2

  let rank_v : Text.Layout.valign -> int = function
    | `Top -> 0
    | `Cap -> 1
    | `Middle -> 2
    | `Baseline -> 3
    | `Bottom -> 4

  let compare (s, h, v, t) (s', h', v', t') =
    let c = Float.compare s s' in
    if c <> 0 then c
    else
      let c = Int.compare (rank_h h) (rank_h h') in
      if c <> 0 then c
      else
        let c = Int.compare (rank_v v) (rank_v v') in
        if c <> 0 then c else Text.compare t t'
end)

type t = {
  theme : Theme.t;
  sets : Text.Layout.t Sets.t ref; (* Those set here. *)
  reused : Text.Layout.t Sets.t; (* Those of the texts taken over. *)
}

let v ?reused theme =
  let reused =
    match reused with
    | Some r when Theme.equal r.theme theme -> !(r.sets)
    | _ -> Sets.empty
  in
  { theme; sets = ref Sets.empty; reused }

let theme t = t.theme

let set ~halign ~valign t k text =
  let size = k *. Theme.size t.theme in
  let key = (size, halign, valign, text) in
  match Sets.find_opt key !(t.sets) with
  | Some l -> l
  | None ->
      (* Only the texts used are kept, so a chain of layouts each given the
         previous one holds the texts of its last two at most. *)
      let l =
        match Sets.find_opt key t.reused with
        | Some l -> l
        | None ->
            Text.Layout.v ~halign ~valign ~fonts:(Theme.fonts t.theme) ~size
              text
      in
      t.sets := Sets.add key l !(t.sets);
      l
