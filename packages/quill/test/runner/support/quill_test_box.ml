(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The value lives in a weak array, which the walk cannot read; an integer there
   is never collected. *)
type t = { value : int Weak.t; mutable sets : int }

let set_value b n = Weak.set b.value 0 (Some n)

(* Every box made, so that [observe] can refuse anything else. *)
let made = ref []

let make n =
  let b = { value = Weak.create 1; sets = 0 } in
  set_value b n;
  made := b :: !made;
  b

let get b = Option.get (Weak.get b.value 0)

let set b n =
  set_value b n;
  b.sets <- b.sets + 1

let observe b =
  if not (List.memq b !made) then invalid_arg "Quill_test_box.observe";
  b.sets

let all () = !made

(* Enough keys that the last one's index is past the domain-local array the
   runtime starts with, so that its first [get] grows the array. *)
let keys = Array.init 32 (fun i -> Domain.DLS.new_key (fun () -> i))
let local () = Domain.DLS.get keys.(Array.length keys - 1)
let pending = Queue.create ()
let later f = Queue.add f pending

let rec wait () =
  match Queue.take_opt pending with
  | None -> ()
  | Some f ->
      f ();
      wait ()

let holding = ref None
let hold ~signal ~until = holding := Some (signal, until)

let held () =
  match !holding with
  | None -> ()
  | Some (signal, until) ->
      holding := None;
      Out_channel.with_open_bin signal (fun oc -> output_char oc 'x');
      In_channel.with_open_bin until (fun ic -> ignore (input_char ic))

type sealed = Secret.t

let seal = Secret.make

type inner = Quill_test_inner.t

let inner = Quill_test_inner.make
