(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type 'a t = { make : 'a option -> 'a; last : (int * 'a) option Atomic.t }

let make f = { make = f; last = Atomic.make None }

let rec get x =
  let pid = Unix.getpid () in
  match Atomic.get x.last with
  | Some (p, v) when p = pid -> v
  | last ->
      let v = x.make (Option.map snd last) in
      if Atomic.compare_and_set x.last last (Some (pid, v)) then v else get x
