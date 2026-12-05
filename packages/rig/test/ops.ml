(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Operations on a Polled device, which the failure and interrupt walks run
   through failures. *)

open Windtrap
module B = Rig.Buffer
module Sub = Rig.Submission
module P = Rig_support.Polled
module S = Rig_support

let why = "the walk's failure"

(* How a walk fails an operation: from its [n]-th fallible call on, every call
   faults; its [n]-th call refuses; from its [n]-th call on, every call refuses,
   as a device out of memory does; or a function it gave rig raises [Exit]. *)
type failure = Fault of int | Refuse of int | Exhaust of int | Raise

(* An operation on a device: [prepare d] makes what it needs, and is the
   operation, told the failure it meets. It checks the values it gets, and
   raises on one rig.mli does not allow. [raises] says whether it gives rig a
   function, which raises under [Raise]. *)
type op = {
  name : string;
  opener : string -> Rig.t * P.t;
  prepare : Rig.t -> failure option -> unit;
  raises : bool;
}

let fresh =
  let k = ref 0 in
  fun what ->
    incr k;
    Printf.sprintf "walk:%s:%d" what !k

let page = B.paged_from
let staged_bytes = 1 lsl 12

(* The byte loops apply no closure, which bytecode's walks would pay for at each
   byte of a check. *)
let pattern n =
  let s = Bytes.create n in
  for i = 0 to n - 1 do
    Bytes.unsafe_set s i (Char.unsafe_chr (i land 0xff))
  done;
  Bytes.unsafe_to_string s

let collect () =
  Gc.full_major ();
  Gc.full_major ()

let bytes b =
  B.read b Bigarray.char (fun ba ->
      let s = Bytes.create (Bigarray.Array1.dim ba) in
      for i = 0 to Bytes.length s - 1 do
        Bytes.unsafe_set s i (Bigarray.Array1.unsafe_get ba i)
      done;
      Bytes.unsafe_to_string s)

let filled n =
  let b = B.create Rig.host n in
  B.write b Bigarray.char (fun a ->
      for i = 0 to n - 1 do
        Bigarray.Array1.unsafe_set a i (Char.unsafe_chr (i land 0xff))
      done);
  b

let op ?(opener = fun name -> P.open_ name) ?(raises = false) name prepare =
  { name; opener; prepare; raises }

let pp_failure ppf = function
  | Fault n -> Format.fprintf ppf "a fault at call %d" n
  | Refuse n -> Format.fprintf ppf "a refusal at call %d" n
  | Exhaust n -> Format.fprintf ppf "refusals from call %d" n
  | Raise -> Format.fprintf ppf "a raising function"

let pp_met ppf = function
  | None -> Format.pp_print_string ppf "no failure"
  | Some f -> pp_failure ppf f

(* A refusal may reach a call that answers [None] or [Error]: a call refused
   checks that the walk injected one. *)
let refused what failure =
  let refusing = function Some (Refuse _ | Exhaust _) -> true | _ -> false in
  satisfies ~msg:(what ^ " refused") ~claim:"a refusal the walk injected"
    (Testable.make ~pp:pp_met ~equal:( = ))
    refusing failure

(* Pinned memory is a device's whose memory the host does not address: one whose
   memory the host addresses has none. *)
let create memory =
  let opener =
    match memory with
    | B.Pinned -> Some (fun name -> P.open_ ~host_visible:false name)
    | Device | Mapped -> None
  in
  op ?opener
    (match memory with
    | B.Device -> "create"
    | Pinned -> "create pinned"
    | Mapped -> "create mapped")
    (fun d _ -> equal int 64 (B.length (B.create ~memory d 64)))

let borrow_of ?opener name make =
  op ?opener name (fun d ->
      let b = make () in
      fun failure ->
        match B.borrow d b with
        | Some b' -> equal int (B.length b) (B.length b')
        | None -> refused "a borrow" failure)

(* The device whose memory [borrow peer] borrows, one for every walk of a
   process while it is not lost, opened with the first device that borrows from
   it: a forked child opens its own. *)
let peers = ref None

let peer () =
  let pid = Unix.getpid () in
  match !peers with
  | Some (pid', d) when pid' = pid && Rig.lost d = None -> d
  | _ ->
      let d = fst (P.open_ (fresh (Printf.sprintf "peer:%d" pid))) in
      peers := Some (pid, d);
      d

let borrow_host = borrow_of "borrow host" (fun () -> B.create Rig.host page)

let borrow_peer =
  let opener name =
    ignore (peer ());
    P.open_ name
  in
  borrow_of ~opener "borrow peer" (fun () -> B.create (peer ()) 64)

let bump = Sub.fill ~refs:[| Sub.write 0 ~at:0 |] S.bump ~params:8
let once ?(buffers = [||]) ?(args = [||]) s = Rig.submit s ~buffers ~args

(* The values of [bump]: none, as its entry ref writes the counter's address. *)
let bumps = S.zeros 1

let submit =
  op "submit" (fun d ->
      let arg = B.create d 8 in
      B.write arg Bigarray.char (fun a -> Bigarray.Array1.fill a '\000');
      let s = Sub.make d [| bump |] and buffers = [| arg |] in
      fun _ ->
        Rig.Point.wait (once ~buffers ~args:bumps s);
        equal string "\001\000\000\000\000\000\000\000" (bytes arg))

let waited_for ~ns pt =
  if Rig.Point.wait_for ~ns pt then "reached" else "not reached"

(* A bound on the second wait of [wait_for], far past the time its work
   takes. *)
let long_ns = 10_000_000_000

(* The devices [wait_for] opened, with their drivers. *)
let stallable = ref []

let open_stallable name =
  let opened = P.open_ name in
  stallable := opened :: !stallable;
  opened

let driver_of d = snd (List.find (fun (d', _) -> Rig.equal d d') !stallable)

(* A submit waited for twice with a bound in time: for 1 ns, over work that its
   driver's next sleep does not run, as work that runs long, then for [long_ns],
   whose sleep runs it. The 1 ns wait answers [false] whether or not it sleeps:
   a wait whose clock read no time passed sleeps once, for 1 ms, and the stalled
   sleep leaves the work unrun. A stalled sleep counts as no fallible call, so
   the op makes as many as a failure walk counted. *)
let wait_for =
  op "wait for" ~opener:open_stallable (fun d ->
      let arg = B.create d 8 in
      B.write arg Bigarray.char (fun a -> Bigarray.Array1.fill a '\000');
      let s = Sub.make d [| bump |] and buffers = [| arg |] in
      let p = driver_of d in
      fun _ ->
        let v = once ~buffers ~args:bumps s in
        P.stall p 1;
        let ended = waited_for ~ns:1 v in
        P.stall p 0;
        equal ~msg:"a wait of 1 ns" string "not reached" ended;
        equal ~msg:"a wait of 10 s" string "reached" (waited_for ~ns:long_ns v);
        equal string "\001\000\000\000\000\000\000\000" (bytes arg))

(* A device whose memory the host does not address, which copied through the
   staging memory both ways once, its mappings of host memory refused: what it
   made for those copies lasts as long as the staging memory, for good. *)
let staging ?copies_out name =
  let d, p = P.open_ ~host_visible:false ?copies_out name in
  let on_d = B.create d staged_bytes in
  P.fail_at p 1 (`Refuse 1);
  B.copy ~src:(B.create Rig.host staged_bytes) ~dst:on_d;
  P.fail_at p 1 (`Refuse 1);
  B.copy ~src:on_d ~dst:(B.create Rig.host staged_bytes);
  (d, p)

(* Copies between the host and [d], whose memory the host does not address: [d]
   copies, through its mapping of the host's memory or through the staging
   memory. *)
let copy direction =
  let name =
    match direction with `Into -> "copy into" | `Out_of -> "copy out of"
  in
  op name ~opener:staging (fun d ->
      let on_d = B.create d staged_bytes in
      let src, dst =
        match direction with
        | `Into -> (filled staged_bytes, on_d)
        | `Out_of ->
            B.copy ~src:(filled staged_bytes) ~dst:on_d;
            (on_d, B.create Rig.host staged_bytes)
      in
      fun _ ->
        B.copy ~src ~dst;
        let back = B.create Rig.host staged_bytes in
        B.copy ~src:dst ~dst:back;
        equal string (pattern staged_bytes) (bytes back))

(* A copy out of [d] into host memory by [d]'s driver's copy out, beside its
   queue, read back. *)
let copy_out =
  op "copy out by the driver" ~opener:(staging ~copies_out:true) (fun d ->
      let src = B.create d staged_bytes in
      B.copy ~src:(filled staged_bytes) ~dst:src;
      fun _ ->
        let dst = B.create Rig.host staged_bytes in
        B.copy ~src ~dst;
        equal string (pattern staged_bytes) (bytes dst))

(* A fill of [d]'s memory, which the host does not address: one fill part on
   [d]'s copy engine, read back through the staging memory. *)
let fill =
  op "fill" ~opener:staging (fun d ->
      let on_d = B.create d staged_bytes in
      fun _ ->
        B.fill on_d 'f';
        let back = B.create Rig.host staged_bytes in
        B.copy ~src:on_d ~dst:back;
        equal string (String.make staged_bytes 'f') (bytes back))

(* A queued copy between the host and [d], waited for: as [copy], returning once
   queued. *)
let submit_copy direction =
  let name =
    match direction with
    | `Into -> "submit copy into"
    | `Out_of -> "submit copy out of"
  in
  op name ~opener:staging (fun d ->
      let on_d = B.create d staged_bytes in
      let src, dst =
        match direction with
        | `Into -> (filled staged_bytes, on_d)
        | `Out_of ->
            B.copy ~src:(filled staged_bytes) ~dst:on_d;
            (on_d, B.create Rig.host staged_bytes)
      in
      fun _ ->
        Rig.Point.wait (B.submit_copy ~src ~dst [| B.row staged_bytes |]);
        let back = B.create Rig.host staged_bytes in
        B.copy ~src:dst ~dst:back;
        equal string (pattern staged_bytes) (bytes back))

(* A queued fill of [d]'s memory, waited for, read back through the staging
   memory. *)
let submit_fill =
  op "submit fill" ~opener:staging (fun d ->
      let on_d = B.create d staged_bytes in
      fun _ ->
        Rig.Point.wait (B.submit_fill on_d 'g');
        let back = B.create Rig.host staged_bytes in
        B.copy ~src:on_d ~dst:back;
        equal string (String.make staged_bytes 'g') (bytes back))

(* A queued copy of two boxes between buffers of [d], whose memory the host does
   not address: one submission of a part per box on [d]'s copy engine. *)
let submit_boxes =
  op "submit copy of boxes" ~opener:(P.open_ ~host_visible:false) (fun d ->
      let src = B.create d page and dst = B.create d page in
      B.copy ~src:(filled page) ~dst:src;
      let box =
        {
          B.src_offset = 0;
          dst_offset = 0;
          width = 16;
          rows = page / 32;
          src_pitch = 32;
          dst_pitch = 32;
        }
      in
      fun _ ->
        Rig.Point.wait
          (B.submit_copy ~src ~dst
             [| box; { box with src_offset = 16; dst_offset = 16 } |]);
        let back = B.create Rig.host page in
        B.copy ~src:dst ~dst:back;
        equal string (pattern page) (bytes back))

(* A load, then a wait for work after it: the load queues its code's copy and
   returns, and the code's memory and the copy's staging go back once that work
   is done. *)
let load =
  op "load" (fun d failure ->
      (match Rig.Image.load d "code:64" with
      | Ok p -> (
          match Rig.Image.resolve p "main" with
          | Some _ -> ()
          | None -> fail "main is absent")
      | Error _ -> refused "a load" failure);
      Rig.Point.wait (once (Sub.make d [||])))

let wait_transport =
  op "wait behind a transport" ~opener:(P.open_ ~transport:true) (fun d ->
      let s = Sub.make d [||] in
      fun _ -> Rig.Point.wait (once s))

(* Submits on [d] once a submission that keeps a value, leaving the submission
   unreachable. *)
let[@inline never] submit_kept d =
  Rig.Point.wait (once (Sub.make ~keep:(ref ()) d [||]))

let keep =
  op "keep" (fun d _ ->
      submit_kept d;
      collect ();
      ignore (B.create d 0))

(* A submission with a part under a profile: its hand-over takes a time pair,
   and the profile reads it once the value is reached. *)
let profile =
  op "profile" (fun d ->
      let arg = B.create d 8 in
      let s = Sub.make d [| bump |] and buffers = [| arg |] in
      fun _ ->
        ignore
          (Rig.Profile.take (fun () ->
               Rig.Point.wait (once ~buffers ~args:bumps s))))

(* A submission with a part timed outside a profile: its hand-over takes a time
   pair that the timer alone holds, and the timer's read settles it once the
   value is reached, or the timer gives it back where the submit raised. *)
let time =
  op "time" (fun d ->
      let arg = B.create d 8 in
      let s = Sub.make d [| bump |] and buffers = [| arg |] in
      fun _ ->
        let t = Rig.Timer.make 1 in
        match Rig.Timer.submit t 0 s ~buffers ~args:bumps with
        | _ -> ignore (Rig.Timer.read t)
        | exception e ->
            Rig.Timer.drop t;
            raise e)

(* The memory a function reaches never returns to the cache, so each attempt
   makes its own. *)
let dma =
  op "dma" (fun d ->
      let b = B.create d page in
      fun failure ->
        match B.dma b ~fn:"0000:41:00.0" with
        | Ok (Rig_edge.Bus [ (_, n) ]) -> equal ~msg:"its bytes" int page n
        | Ok _ -> fail "Polled describes a region as one run"
        | Error _ -> refused "a dma" failure)

let ops =
  [
    create B.Device;
    create B.Pinned;
    create B.Mapped;
    borrow_host;
    borrow_peer;
    submit;
    load;
    wait_transport;
    keep;
    profile;
    time;
    dma;
  ]

(* A copy through the staging memory needs [d] to map it, and so does a fill's
   read back. *)
let staged = [ copy `Into; copy `Out_of; copy_out; fill ]

(* The queued copies and fill, each waited for: the copy of boxes on a device's
   copy engine, and the others through staging memory. *)
let queued =
  (submit_boxes, [ submit_copy `Into; submit_copy `Out_of; submit_fill ])

let count call p = List.length (List.filter (( = ) call) (P.log p))

(* The peer device this process opened, if any. *)
let peer_devices () =
  match !peers with
  | Some (pid, peer) when pid = Unix.getpid () -> [ peer ]
  | _ -> []

(* Collects what the caller dropped, then returns memory in the order it comes
   back: the frees of the host's, the peer's and [d]'s caches drain each first,
   which moves [d]'s mappings of their memory into [d]'s cache, which [d]'s free
   returns; the memory they mapped is then unreachable, and the same frees again
   take it back. *)
let settle d =
  let devices = (Rig.host :: peer_devices ()) @ [ d ] in
  collect ();
  List.iter Rig.free_cache devices;
  collect ();
  List.iter Rig.free_cache devices
