(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops

(* The keys read from the kernel: [made] is the kernel the program is made from,
   [text] its own key, and [last] the last key made of it with the [suffix] that
   key ends with. *)
type keys = {
  made : t;
  text : string;
  last : (string * string) option Atomic.t;
}

(* The schedule's symbolic rules order the operands of a commutative index
   operation by its ranges' numbers in the whole graph, before each kernel
   renumbers its own. Ordered again by the kernel's numbers, kernels that differ
   in that order alone are one kernel, keyed and made alike: the key reads the
   kernel the program is made from, so one key is one source. *)
let keys_of ast =
  let made =
    graph_rewrite ~calls:Skip ~pass:Once ~ctx:() ast
      (After_sources Shape.commutative)
  in
  { made; text = key made; last = Atomic.make None }

module Kernels = Ephemeron.K1.Make (struct
  type t = Ops.t

  let equal = Ops.equal
  let hash = Ops.hash
end)

let kernels = Kernels.create 64
let lock = Mutex.create ()

let keys ast =
  match Mutex.protect lock (fun () -> Kernels.find_opt kernels ast) with
  | Some keys -> keys
  | None ->
      let keys = keys_of ast in
      Mutex.protect lock (fun () -> Kernels.replace kernels ast keys);
      keys

let kernel ast = (keys ast).made

(* The part of a key past its kernel and the sources, kept while the renderer
   and the settings' list stay the same, as the list does while no setting
   changes. *)
let suffixes = Atomic.make None

let suffix (ren : Renderer.t) =
  let shaping = Setting.shaping () in
  match Atomic.get suffixes with
  | Some (r, s, text) when r == ren && s == shaping -> text
  | Some _ | None ->
      let compiler = Renderer.Compiler.cachekey ren.compiler in
      let text =
        String.concat "\n"
          (ren.name
          :: Helpers.Target.key ren.target
          :: Option.value compiler ~default:""
          :: List.map (fun (k, v) -> k ^ "=" ^ v) shaping)
      in
      Atomic.set suffixes (Some (ren, shaping, text));
      text

let v ast ren =
  let keys = keys ast and suffix = suffix ren in
  match Atomic.get keys.last with
  | Some (s, key) when s == suffix -> key
  | Some _ | None ->
      let key =
        String.concat "\n" [ Source_digest.digest; keys.text; suffix ]
      in
      Atomic.set keys.last (Some (suffix, key));
      key
