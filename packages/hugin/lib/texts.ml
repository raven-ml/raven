(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Box2 = Hugin_gg.Box2
module Text = Hugin_text.Text

(* Texts set, by size, width, alignment and text. *)
module Sets = Map.Make (struct
  type t = float * float * Text.Layout.halign * Text.Layout.valign * Text.t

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

  let compare (s, w, h, v, t) (s', w', h', v', t') =
    let c = Float.compare s s' in
    if c <> 0 then c
    else
      let c = Float.compare w w' in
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

let unmapped l =
  match Text.Layout.missing l with
  | [] -> None
  | us ->
      let char u = Printf.sprintf "U+%04X" (Uchar.to_int u) in
      Some (String.concat ", " (List.map char us))

let flaws text l =
  let missing chars =
    Format.asprintf "the text %a has %s, which no face of the theme has" Text.pp
      text chars
  in
  let unshaped =
    if not (Text.needs_shaping text) then []
    else
      [
        Format.asprintf
          "the text %a has letters that join, change places or run right to \
           left, and each is drawn alone, from left to right"
          Text.pp text;
      ]
  in
  Option.to_list (Option.map missing (unmapped l)) @ unshaped

let theme t = t.theme

let hold ~halign ~valign t size width text =
  let key = (size, width, halign, valign, text) in
  match Sets.find_opt key !(t.sets) with
  | Some l -> l
  | None ->
      (* Only the texts used are kept: a chain of layouts each given the
         previous one holds the texts of its last two at most. *)
      let l =
        match Sets.find_opt key t.reused with
        | Some l -> l
        | None ->
            Text.Layout.v ~width ~halign ~valign ~fonts:(Theme.fonts t.theme)
              ~size text
      in
      t.sets := Sets.add key l !(t.sets);
      l

let set ~halign ~valign ?(width = infinity) t k text =
  let size = k *. Theme.size t.theme in
  let l = hold ~halign ~valign t size infinity text in
  (* A text that fits is one layout at every width. *)
  if Box2.w (Text.Layout.box l) <= width then l
  else hold ~halign ~valign t size width text
