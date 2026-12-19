(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Table = Hashtbl.Make (struct
  type t = Ops.t

  let equal = ( == )
  let hash = Ops.hash
end)

type entry = { ren : Renderer.t; shaping : (string * string) list; low : Ops.t }
type t = { table : entry Table.t; lock : Mutex.t }

let create () = { table = Table.create 16; lock = Mutex.create () }

let keep t ren ast low =
  let entry = { ren; shaping = Setting.shaping (); low } in
  Mutex.protect t.lock (fun () -> Table.replace t.table ast entry)

(* The settings' list stays the same while no setting changes. *)
let take t ren ast =
  let shaping = Setting.shaping () in
  Mutex.protect t.lock (fun () ->
      match Table.find_opt t.table ast with
      | Some e when e.ren == ren && e.shaping == shaping ->
          Table.remove t.table ast;
          Some e.low
      | Some _ | None -> None)
