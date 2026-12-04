(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The laws every GPU driver keeps, from rig_edge.mli's contract and rig.mli's
   promises, on each driver the machine has. A law reads what it needs of a
   device from its facts: on a device whose queues run no copy it draws no copy
   part, on one that maps no host memory no borrow. Work on a device's first
   queue comes from the driver's test support (Rig_gpu_support.Conformance). *)

open Windtrap
module B = Rig.Buffer
module Sub = Rig.Submission
module P = Rig_support.Polled

let strf = Printf.sprintf

module type Gpu = Rig_gpu_support.Conformance

type work = Rig_gpu_support.work = {
  part : int -> Sub.part;
  buffers : B.t array;
  fixed : (B.t * Rig.access) list;
  keep : Rig_gpu_support.kept;
  init : Sub.t -> Sub.args option;
}

(* Bytes *)

let pattern n seed =
  String.init n (fun i -> Char.chr ((seed + (i * 7)) land 255))

(* Bytes print by their length and digest past a line. *)
let octets =
  let pp ppf s =
    let n = String.length s in
    if n <= 48 then Format.fprintf ppf "%S" s
    else
      Format.fprintf ppf "%d bytes, md5 %s" n (Digest.to_hex (Digest.string s))
  in
  Testable.make ~pp ~equal:String.equal

let put b s = B.copy ~src:(B.of_string s) ~dst:b

let get b =
  let n = B.length b in
  let h = B.create Rig.host n in
  B.copy ~src:b ~dst:h;
  let s = Bytes.create n in
  B.blit_to_bytes h 0 s 0 n;
  Bytes.to_string s

let both = Rig_gpu_support.both

(* [memory] as [d] has it: a kind [d] makes none of ({!Rig.offers}), such
   as Pinned memory where the host addresses [d]'s memory, is its Device
   memory. *)
let has d (memory : B.kind) =
  if Rig.offers d memory then memory else B.Device

(* A buffer of [d]'s memory [memory] holding [s]. *)
let filled ?memory d s =
  let b = B.create ?memory d (String.length s) in
  put b s;
  b

(* [n] bytes of host memory that starts on a page, borrowed by [d], where [d]
   maps host memory. *)
let borrowed d n =
  let h =
    B.view (B.create Rig.host (Int.max n B.paged_from)) ~first:0 ~length:n
  in
  B.borrow d h

(* [n] zeroed bytes of [d]'s memory both address ([both]),
   and a read of them at that address (rig.h's [rig_buffer_host]), which calls
   nothing of rig. The caller keeps the buffer reachable while it reads. *)
let watched d n =
  let b = filled ~memory:(both d) d (String.make n '\000') in
  let a = Rig_support.Reader.host b in
  (b, fun () -> Rig_gpu_support.Host.read a n)

(* Submitting *)

(* Submits [ws] on [d], with each buffer of [uses] fixed with its access: its
   point. The parts follow each other by that memory. *)
let submit d ws ~uses =
  let s, buffers, args = Rig_gpu_support.prepare ~fixed:uses d ws in
  Rig.submit s ~buffers ~args

let empty_point d = Rig.submit (Sub.make d [||]) ~buffers:[||] ~args:[||]

(* Memory that [producer]'s work writes and [d]'s work reads, so that [d]'s work
   follows it: host memory both map, or else [producer]'s own memory that [d]
   maps. The producer's use and [d]'s, or [None] where they share no memory. *)
let linked producer d =
  let h = Rig_support.shared () in
  match (B.borrow producer h, B.borrow d h) with
  | Some p, Some c -> Some ((p, Rig.Read_write), (c, Rig.Read))
  | _ -> (
      let m = B.create producer 64 in
      match B.borrow d m with
      | Some c -> Some ((m, Rig.Read_write), (c, Rig.Read))
      | None -> None)

let copy_part ~dst src =
  Rig_gpu_support.work Sub.(copy ~src:(Buffer src) ~dst:(Buffer dst))

(* Returns once [f ()] holds. A wait that the test's timeout ends prints
   [what]. *)
let await what f =
  Rig_support.naming ("waiting until " ^ what) @@ fun () ->
  while not (f ()) do
    Domain.cpu_relax ()
  done

(* Queues *)

let kind_name : Rig_edge.kind -> string = function
  | Words -> "Words"
  | Fill -> "Fill"
  | Copy -> "Copy"
  | Launch -> "Launch"

(* The queues of a device's facts. *)
let first_queue (qs : Rig_edge.queue list) = (List.hd qs).name

let running kind qs =
  List.filter_map
    (fun (q : Rig_edge.queue) ->
      if List.mem kind q.runs then Some q.name else None)
    qs

(* Whether the device's copy engine is a queue other than [q], so that its
   copies run beside [q]'s work. *)
let beside (f : _ Rig_edge.facts) q =
  match f.copy_engine with
  | Some i -> (List.nth f.queues i).name <> q
  | None -> false

(* A fill that fails: rig_support's countdown over a word holding 1. *)
let failing_fill d =
  let arg = B.create Rig.host B.paged_from in
  B.blit_from_string ("\001" ^ String.make 7 '\000') 0 arg 0 8;
  let fixed = [ (Option.get (B.borrow d arg), Rig.Read_write) ] in
  let part = Sub.fill Rig_support.countdown ~params:8 in
  let init _ =
    let p = Bytes.create 8 in
    Bytes.set_int64_le p 0 (Int64.of_int (Rig_support.Reader.host arg));
    Some (Rig_gpu_support.filling (Bytes.to_string p))
  in
  { part = (fun _ -> part); buffers = [||]; fixed; keep = Kept (); init }

(* Launch work *)

(* The driver's launch binary loaded on the device ([G.launch_binary]), or
   [None] where no queue of the device runs launches. *)
let launcher (module G : Gpu) =
  let load =
    Rig_gpu_support.loader (fun () ->
        match G.launch_binary () with
        | Some b -> b
        | None -> failf "%s runs launches, and has no launch binary" G.class_)
  in
  fun (t : G.t) ->
    match running Rig_edge.Launch (G.D.facts t.g).queues with
    | _ :: _ -> Some (load t.d)
    | [] -> None

(* As [launcher], skipping the law where the device runs no launch. *)
let launches_on launcher t =
  match launcher t with
  | Some l -> l
  | None -> skip ~reason:"the device runs no launch" ()

let u32 x = x land 0xffff_ffff

(* [kernel] of the launcher's binary over [groups] (defaults to one) of
   [threads] (defaults to one), with [params] bytes of parameters, 0 but what
   [store] writes, each [(b, a, at)] of [uses] a buffer at a parameter byte
   with its access. *)
let launch_work image kernel ~params ?(groups = (1, 1, 1))
    ?(threads = (1, 1, 1)) uses store =
  let w = Rig_gpu_support.launching image kernel ~params uses ignore in
  let init _ =
    let p = Bytes.make params '\000' in
    store p;
    Some { Sub.groups; threads; shared = 0; params = p }
  in
  { w with init }

(* [ids] over [groups] of [threads], writing [offset] bytes into [out]. *)
let ids l ~out ~groups ~threads ~offset ~a ~b ~f =
  launch_work l "ids" ~params:24 ~groups ~threads
    [| (out, Rig.Read_write, 0) |]
    (fun p ->
      Bytes.set_int64_le p 0 (Int64.of_int offset);
      Bytes.set_int64_le p 8 (Int64.of_int a);
      Bytes.set_int32_le p 16 (Int32.of_int b);
      Bytes.set_int32_le p 20 (Int32.bits_of_float f))

(* [twice] over [n] words, [offset] bytes into [dst] and [src]. *)
let twice l ~dst ~src n ~offset ~c =
  launch_work l "twice" ~params:24 ~groups:(n, 1, 1)
    [| (dst, Rig.Read_write, 0); (src, Rig.Read, 8) |]
    (fun p ->
      Bytes.set_int64_le p 0 (Int64.of_int offset);
      Bytes.set_int64_le p 8 (Int64.of_int offset);
      Bytes.set_int32_le p 16 (Int32.of_int c))

(* [n] 32-bit words, word [i] holding [f i]. *)
let le32s n f =
  let b = Bytes.create (4 * n) in
  for i = 0 to n - 1 do
    Bytes.set_int32_le b (4 * i) (Int32.of_int (f i))
  done;
  Bytes.to_string b

(* The 32-bit words of [s] from byte [at]. *)
let words s ~at n =
  Array.init n (fun i ->
      u32 (Int32.to_int (String.get_int32_le s (at + (4 * i)))))

(* Facts *)

let facts (module G : Gpu) () =
  G.with_ @@ fun t ->
  let f = G.D.facts t.g in
  not_equal string ~msg:"arch" "" f.arch;
  greater int ~msg:"budget" ~than:0 f.budget;
  let names = List.map (fun (q : Rig_edge.queue) -> q.name) f.queues in
  equal int ~msg:"distinct queue names" (List.length names)
    (List.length (List.sort_uniq compare names));
  is_some ~msg:"the word's host address" (G.D.locate f.word).host;
  equal int ~msg:"the word at open" (Rig.submitted t.d) (G.D.signaled t.g);
  (* Whether memory [memory] has a host address; [None] where the driver makes
     none of it. *)
  let host memory =
    match G.D.alloc t.g memory 64 with
    | None -> None
    | Some r ->
        let h = Option.is_some (G.D.locate r).host in
        G.D.free t.g r;
        Some h
  in
  equal (option bool) ~msg:"Pinned memory's host address" (Some true)
    (host Pinned);
  if f.mapped then
    equal (option bool) ~msg:"Mapped memory's host address" (Some true)
      (host Mapped);
  equal bool ~msg:"Rig.offers Mapped"
    (f.mapped || f.host_addresses)
    (Rig.offers t.d Mapped);
  if not (Rig.offers t.d Mapped) then
    raises_match ~msg:"Mapped memory where none is offered"
      (Exn.invalid_arg ~sub:"no Mapped memory") (fun () ->
        B.create ~memory:Mapped t.d 64);
  equal bool ~msg:"Rig.reaches host" f.host_addresses (Rig.reaches Rig.host t.d);
  if f.host_addresses then
    equal (option bool) ~msg:"Device memory's host address" (Some true)
      (host Device);
  equal int ~msg:"Rig.alignment" f.alignment (Rig.alignment t.d);
  Option.iter (fun n -> greater int ~msg:"cache_bytes" ~than:0 n) f.cache_bytes;
  equal (option int) ~msg:"Rig.cache_bytes" f.cache_bytes (Rig.cache_bytes t.d);
  Option.iter
    (fun n -> greater int ~msg:"compute_units" ~than:0 n)
    f.compute_units;
  equal (option int) ~msg:"Rig.compute_units" f.compute_units
    (Rig.compute_units t.d);
  (* Every region of every kind and size starts on the stated alignment, at its
     address and its host address. *)
  let starts memory n =
    match G.D.alloc t.g memory n with
    | None -> ()
    | Some r ->
        let l = G.D.locate r in
        G.D.free t.g r;
        let on a = a land (f.alignment - 1) = 0 in
        let msg = strf "a region of %d bytes" n in
        equal bool ~msg true
          (Option.fold ~none:true ~some:on l.address
          && Option.fold ~none:true ~some:on l.host)
  in
  List.iter
    (fun memory -> List.iter (starts memory) [ 1; 17; 255; 4097; 1 lsl 20 ])
    (Rig_edge.[ Device; Pinned ] @ if f.mapped then [ Mapped ] else [])

(* A driver's report of the device's memory, where it gives one: its total
   starts the budget and stays, its free lies within it, and a fresh buffer
   lowers its free by at least its bytes. The suite's GPU lock does not stop
   another process, such as a display server, from freeing memory between
   two reads, so a try counts only where the free is back where it started
   once rig returns the buffer. *)
let capacity (module G : Gpu) () =
  G.with_ @@ fun t ->
  match Rig.capacity t.d with
  | None -> ()
  | Some c ->
      equal int ~msg:"the budget at open" c.total (Rig.budget t.d);
      at_least int ~msg:"free" ~than:0 c.free;
      at_most int ~msg:"free" ~than:c.total c.free;
      let n = 16 lsl 20 in
      let free () = require_some ~msg:"capacity" (Rig.capacity t.d) in
      let rec try_ k =
        let before = (free ()).free in
        let b = B.create t.d n in
        let held = free () in
        is_true ~msg:"freed" (B.free b);
        Rig.free_cache t.d;
        let after = (free ()).free in
        equal int ~msg:"the total" c.total held.total;
        if before = after then
          at_least int ~msg:"the free bytes the buffer took" ~than:n
            (before - held.free)
        else if k > 1 then try_ (k - 1)
        else skip ~reason:"other processes changed the free memory" ()
      in
      try_ 3

(* Each kind no queue of the device runs is refused by make, and no value is
   assigned. *)
let refusals (module G : Gpu) () =
  G.with_ @@ fun t ->
  (* A load may copy the code as a submission: values are counted after it. *)
  let bin, kernels = G.binary () in
  let image = require_ok ~pp:Format.pp_print_string (Rig.Image.load t.d bin) in
  let before = Rig.submitted t.d in
  let part : Rig_edge.kind -> Sub.part = function
    | Words -> Sub.words (B.create Rig.host 8)
    | Fill -> (failing_fill t.d).part 0
    | Copy ->
        Sub.(copy ~src:(Buffer (B.create t.d 8)) ~dst:(Buffer (B.create t.d 8)))
    | Launch ->
        Sub.launch
          (require_some (Rig.Image.resolve image (List.hd kernels)))
          ~params:0
  in
  let qs = (G.D.facts t.g).queues in
  List.iter
    (fun k ->
      if running k qs = [] then
        raises_match ~msg:(kind_name k) Exn.invalid_arg (fun () ->
            Sub.make t.d [| part k |]))
    [ Rig_edge.Words; Fill; Copy; Launch ];
  equal int ~msg:"values assigned" before (Rig.submitted t.d)

(* Copies *)

let pp_memory ppf (m : B.kind) =
  Format.pp_print_string ppf
    (match m with
    | Device -> "Device"
    | Pinned -> "Pinned"
    | Mapped -> "Mapped")

let memory = Gen.of_list ~pp:pp_memory [ B.Device; Pinned; Mapped ]

(* Sizes up to past 8 MiB, where a GPU's memory may take 2 MiB pages. *)
let trips =
  let open Gen in
  let bytes =
    of_list ~pp:Format.pp_print_int
      [ 1; 7; 4096; (2 lsl 20) + 7; (8 lsl 20) + 3 ]
  in
  let offset = of_list ~pp:Format.pp_print_int [ 0; 1; 4095 ] in
  with_pp
    (fun ppf (ka, kb, n, (oa, ob)) ->
      Format.fprintf ppf "%a at %d, %a at %d, %d bytes" pp_memory ka oa
        pp_memory kb ob n)
    (let+ ka = memory
     and+ kb = memory
     and+ n = bytes
     and+ offsets = pair offset offset in
     (ka, kb, n, offsets))

(* host -> a -> b -> host, three copies of one submission that follow each
   other by their memory, is the identity. *)
let copies (module G : Gpu) (ka, kb, n, (oa, ob)) =
  G.with_shared @@ fun t ->
  if (G.D.facts t.g).copy_engine = None then
    skip ~reason:"the device has no copy engine" ();
  let at memory o =
    B.view (B.create ~memory:(has t.d memory) t.d (n + o)) ~first:o ~length:n
  in
  let data = pattern n (n + oa) in
  let src = filled ~memory:(both t.d) t.d data in
  let dst = filled ~memory:(both t.d) t.d (String.make n '\000') in
  let a = at ka oa and b = at kb ob in
  let v =
    submit t.d
      [
        copy_part ~dst:a src;
        copy_part ~dst:b a;
        copy_part ~dst b;
      ]
      ~uses:
        [
          (src, Rig.Read);
          (a, Rig.Read_write);
          (b, Rig.Read_write);
          (dst, Rig.Read_write);
        ]
  in
  Rig.Point.wait v;
  equal octets data (get dst)

(* A profile records a copy per copy part, from the device in whose budget the
   memory its bytes leave counts to the one they reach, with its bytes and the
   times of its submission's span where the device times its work. A borrow of
   host memory names the host; memory both address ([both]) names the device
   where the host addresses the device's memory, and the host elsewhere. *)
let profiled_copies (module G : Gpu) () =
  G.with_ @@ fun t ->
  if (G.D.facts t.g).copy_engine = None then
    skip ~reason:"the device has no copy engine" ();
  let n = 4096 in
  let pinned = if Rig.reaches Rig.host t.d then t.d else Rig.host in
  let src, from =
    match borrowed t.d n with
    | Some b -> (b, Rig.host)
    | None -> (filled ~memory:(both t.d) t.d (pattern n 1), pinned)
  in
  let a = B.create t.d n and b = B.create ~memory:(both t.d) t.d n in
  let (), events =
    Rig.Profile.take (fun () ->
        Rig.Point.wait
          (submit t.d
             [ copy_part ~dst:a src; copy_part ~dst:b a ]
             ~uses:[ (src, Rig.Read); (a, Rig.Read_write); (b, Rig.Read_write) ]))
  in
  let copies =
    List.filter_map
      (function
        | Rig.Profile.Copy c -> Some (c.src, c.dst, c.bytes, c.start, c.stop)
        | _ -> None)
      events
  in
  equal
    (list (triple string string int))
    [ (Rig.name from, Rig.name t.d, n); (Rig.name t.d, Rig.name pinned, n) ]
    (List.map (fun (s, d, n, _, _) -> (Rig.name s, Rig.name d, n)) copies);
  let span =
    List.find_map
      (function
        | Rig.Profile.Work s when Rig.equal s.device t.d ->
            Some (s.start, s.stop)
        | _ -> None)
      events
  in
  List.iter
    (fun (_, _, _, start, stop) ->
      match span with
      | Some times ->
          equal (pair int int) ~msg:"the span's times" times (start, stop)
      | None -> at_most int ~msg:"untimed" ~than:stop start)
    copies

(* A chain of copies among three buffers: each copy's source, destination,
   offsets and length. Lengths are 0 or within 16 bytes of a power of two up to
   4 MiB, so that a chain crosses whatever sizes a driver changes engine at. *)
type link = { src : int; so : int; dst : int; do_ : int; n : int }

let pp_link ppf l =
  Format.fprintf ppf "%d@%d -> %d@%d, %d bytes" l.src l.so l.dst l.do_ l.n

let chain =
  let open Gen in
  let length =
    frequency
      [
        (1, constant 0);
        ( 8,
          let+ k = int_range 0 22 and+ j = int_range (-16) 16 in
          Int.max 0 ((1 lsl k) + j) );
      ]
  in
  let link =
    let+ src = int_range 0 2
    and+ step = int_range 1 2
    and+ so = int_range 0 15
    and+ do_ = int_range 0 15
    and+ n = length in
    { src; so; dst = (src + step) mod 3; do_; n }
  in
  let weighted =
    frequency
      [ (3, constant B.Device); (1, constant B.Pinned); (1, constant B.Mapped) ]
  in
  with_pp
    (fun ppf (kinds, links) ->
      Format.fprintf ppf "@[<v>%a@,%a@]"
        (Format.pp_print_list ~pp_sep:Format.pp_print_space pp_memory)
        kinds
        (Format.pp_print_list ~pp_sep:Format.pp_print_cut pp_link)
        links)
    (pair (list ~size:(constant 3) weighted) (list ~size:(int_range 1 6) link))

(* Copies of one submission keep every byte: the buffers end as the copies
   applied in turn to the host's model of them say. *)
let chains (module G : Gpu) (kinds, links) =
  let sizes = [ 1 lsl 18; 2 lsl 20 ] in
  List.iter
    (fun s ->
      cover
        (strf "lengths below and from %d KiB in one chain" (s / 1024))
        (List.exists (fun l -> l.n < s) links
        && List.exists (fun l -> l.n >= s) links))
    sizes;
  let last = List.length links - 1 in
  cover "an empty copy between two others"
    (List.exists Fun.id
       (List.mapi (fun i l -> i > 0 && i < last && l.n = 0) links));
  G.with_shared @@ fun t ->
  if (G.D.facts t.g).copy_engine = None then
    skip ~reason:"the device has no copy engine" ();
  let capacity k =
    List.fold_left
      (fun m l ->
        let m = if l.src = k then Int.max m (l.so + l.n) else m in
        if l.dst = k then Int.max m (l.do_ + l.n) else m)
      1 links
  in
  let model =
    Array.init 3 (fun k -> Bytes.of_string (pattern (capacity k) (31 * k)))
  in
  let buffers =
    Array.of_list
      (List.mapi
         (fun k memory ->
           filled ~memory:(has t.d memory) t.d (Bytes.to_string model.(k)))
         kinds)
  in
  let parts =
    List.map
      (fun l ->
        Bytes.blit model.(l.src) l.so model.(l.dst) l.do_ l.n;
        let view k o = B.view buffers.(k) ~first:o ~length:l.n in
        copy_part ~dst:(view l.dst l.do_) (view l.src l.so))
      links
  in
  Rig.Point.wait (submit t.d parts ~uses:[]);
  Array.iteri
    (fun k b ->
      equal octets ~msg:(strf "buffer %d" k)
        (Bytes.to_string model.(k))
        (get b))
    buffers

(* Readers *)

type agent = Host | Copy_part | Work
type place = Own of B.kind | Borrowed

let pp_agent ppf a =
  Format.pp_print_string ppf
    (match a with Host -> "the host" | Copy_part -> "a copy" | Work -> "work")

let pp_place ppf = function
  | Own m -> pp_memory ppf m
  | Borrowed -> Format.pp_print_string ppf "borrowed host memory"

let accesses =
  let open Gen in
  let agent = of_list ~pp:pp_agent [ Host; Copy_part; Work ] in
  with_pp
    (fun ppf (place, w, r, same) ->
      Format.fprintf ppf "%a written by %a, read by %a%s" pp_place place
        pp_agent w pp_agent r
        (if same then " in one submission" else ""))
    (let+ place =
       of_list ~pp:pp_place [ Own Device; Own Pinned; Own Mapped; Borrowed ]
     and+ w = agent
     and+ r = agent
     and+ same = bool in
     (place, w, r, same))

(* Whatever wrote memory last, the next reader reads that write, round after
   round over one memory. The host writes and reads through rig; a copy runs
   where a queue runs one, work otherwise. *)
let readers (module G : Gpu) (place, writer, reader, same) =
  G.with_shared @@ fun t ->
  let n = 16384 in
  let mem =
    match place with
    | Own memory -> B.create ~memory:(has t.d memory) t.d n
    | Borrowed -> (
        (* A device that maps no host memory has no such place. *)
        match borrowed t.d n with
        | Some b -> b
        | None -> reject ())
  in
  (* [agent]'s part copying [src] into [dst], and the buffers it reads. *)
  let device agent ~dst ~src =
    match (agent, (G.D.facts t.g).copy_engine) with
    | Copy_part, Some _ -> (copy_part ~dst src, [ (src, Rig.Read) ])
    | _ ->
        let p = G.copy_words t ~dst ~src in
        (p, [ (src, Rig.Read) ])
  in
  for round = 1 to 4 do
    let msg = strf "round %d" round in
    let p = pattern n ((8 * round) + 1) in
    let src = filled ~memory:(both t.d) t.d p in
    let out = filled ~memory:(both t.d) t.d (String.make n '\000') in
    match (writer, reader) with
    | Host, Host ->
        put mem p;
        equal octets ~msg p (get mem)
    | Host, r ->
        put mem p;
        let part, reads = device r ~dst:out ~src:mem in
        Rig.Point.wait
          (submit t.d [ part ] ~uses:(reads @ [ (out, Rig.Read_write) ]));
        equal octets ~msg p (get out)
    | w, Host ->
        let part, reads = device w ~dst:mem ~src in
        Rig.Point.wait
          (submit t.d [ part ] ~uses:(reads @ [ (mem, Rig.Read_write) ]));
        equal octets ~msg p (get mem)
    | w, r ->
        let pw, rw = device w ~dst:mem ~src in
        let pr, rr = device r ~dst:out ~src:mem in
        let v =
          if same then
            submit t.d
              [ pw; pr ]
              ~uses:(rw @ rr @ [ (mem, Rig.Read_write); (out, Rig.Read_write) ])
          else begin
            ignore (submit t.d [ pw ] ~uses:(rw @ [ (mem, Rig.Read_write) ]));
            submit t.d [ pr ] ~uses:(rr @ [ (out, Rig.Read_write) ])
          end
        in
        Rig.Point.wait v;
        equal octets ~msg p (get out)
  done

(* Blits *)

let blit_cases =
  let open Gen in
  let bytes = of_list ~pp:Format.pp_print_int [ 4; 4100 ] in
  with_pp
    (fun ppf (m, n) -> Format.fprintf ppf "%a, %d bytes" pp_memory m n)
    (let+ m = memory and+ n = bytes in
     (m, n))

(* Blits and a fill of memory beside work on it that starts 50 ms late: each
   follows the work before it, and the work after it reads what it wrote. *)
let blits (module G : Gpu) (memory, n) =
  G.with_shared @@ fun t ->
  let late = 50_000_000 in
  let mem = B.create ~memory:(has t.d memory) t.d n in
  let read_late o =
    submit t.d
      [ G.spin t ~ns:late; G.copy_words t ~dst:o ~src:mem ]
      ~uses:[ (mem, Rig.Read); (o, Rig.Read_write) ]
  in
  let write_late s =
    let src = filled ~memory:(both t.d) t.d s in
    submit t.d
      [ G.spin t ~ns:late; G.copy_words t ~dst:mem ~src ]
      ~uses:[ (src, Rig.Read); (mem, Rig.Read_write) ]
  in
  let out () = filled ~memory:(both t.d) t.d (String.make n '\000') in
  let x = pattern n 1 and y = pattern n 2 and z = pattern n 3 in
  B.blit_from_string x 0 mem 0 n;
  let before = out () in
  ignore (read_late before);
  B.blit_from_string y 0 mem 0 n;
  let after = out () in
  ignore (read_late after);
  ignore (write_late z);
  let got = Bytes.create n in
  B.blit_to_bytes mem 0 got 0 n;
  ignore (write_late x);
  B.fill mem 'f';
  let filled_out = out () in
  Rig.Point.wait (read_late filled_out);
  equal octets ~msg:"work before a blit reads what came before it" x
    (get before);
  equal octets ~msg:"work after a blit reads it" y (get after);
  equal octets ~msg:"a blit after work reads what it wrote" z
    (Bytes.to_string got);
  equal octets ~msg:"work after a fill reads it" (String.make n 'f')
    (get filled_out)

(* Boxes and fills at the edge *)

(* A box of [rows] rows of [width] bytes, each side at its offset into memory
   of its kind, its pitch [width] plus its pad, the memory [slack] bytes past
   the side's last row. *)
type box = {
  width : int;
  rows : int;
  sides : (Rig_edge.memory * int * int) * (Rig_edge.memory * int * int);
      (** Each side's memory, offset and pad, the source's first. *)
  slack : int;
}

let pp_edge_memory ppf (m : Rig_edge.memory) =
  Format.pp_print_string ppf
    (match m with Device -> "Device" | Pinned -> "Pinned" | Mapped -> "Mapped")

(* Device memory twice as often, so that both sides are Device memory in
   nearly half the draws. *)
let edge_memory =
  Gen.with_pp pp_edge_memory
    Gen.(
      frequency
        [ (2, constant Rig_edge.Device); (1, constant Rig_edge.Pinned) ])

(* The bytes a side's rows span. *)
let span ~width ~rows ~pitch =
  if rows = 0 then 0 else ((rows - 1) * pitch) + width

(* SDMA's sub-window copy bounds a packet's rows at 2^14, and from GC 12 its
   rows and the elements of its rows at 2^16, an element being up to 16
   bytes, and its pitches at 2^16 elements. *)
let sub_window = 1 lsl 14
let sub_window_12 = 1 lsl 16

(* The pad that puts [width] plus it at a multiple of [m], and [k] times [m]
   further. *)
let aligned ~m width k = ((m - (width mod m)) mod m) + (k * m)

(* Boxes of three shapes. A few rows: widths at 0, 1, a few bytes, multiples
   of 4, pages and around SDMA's 14-bit fields, and pads of 0, where rows lie
   end to end, of a few bytes, of whatever puts a pitch at a multiple of 4,
   and around a pitch of 2^16 bytes. Many rows: up to 64 bytes each, at each side of
   [sub_window] and [sub_window_12] rows. Wide rows: two or three, of 16-byte
   elements at each side of those counts. *)
let boxes =
  let open Gen in
  let int = Format.pp_print_int in
  let shape width rows pad =
    let* width = width in
    pair (pair (constant width) rows) (pair (pad width) (pad width))
  in
  let few =
    let width =
      frequency
        [
          (2, constant 0);
          (4, int_range 1 64);
          (2, int_range 65 4096);
          (2, map (fun k -> 4 * k) (int_range 1 16));
          (1, of_list ~pp:int [ 16383; 16384; 16385 ]);
        ]
    in
    let rows =
      frequency [ (2, constant 0); (2, constant 1); (6, int_range 2 6) ]
    in
    let pad width =
      frequency
        [
          (3, constant 0);
          (1, int_range 1 37);
          (2, map (aligned ~m:4 width) (int_range 0 9));
          ( 2,
            map
              (fun k -> sub_window_12 - width + (4 * k))
              (int_range (-1) 1) );
        ]
    in
    shape width rows pad
  in
  let many =
    let around n = of_list ~pp:int [ n - 1; n; n + 1 ] in
    let rows =
      frequency [ (1, around sub_window); (1, around sub_window_12) ]
    in
    let pad width =
      frequency
        [
          (1, constant 0);
          (1, int_range 1 3);
          (2, map (aligned ~m:4 width) (int_range 0 9));
        ]
    in
    shape (int_range 1 64) rows pad
  in
  let wide =
    let width =
      map
        (fun n -> 16 * n)
        (of_list ~pp:int
           [
             sub_window - 1;
             sub_window;
             sub_window + 1;
             sub_window_12 - 1;
             sub_window_12;
             sub_window_12 + 1;
           ])
    in
    let pad _ =
      frequency
        [ (1, constant 0); (1, map (fun k -> 16 * k) (int_range 1 3)) ]
    in
    shape width (int_range 2 3) pad
  in
  let side pad =
    let+ m = edge_memory and+ offset = int_range 0 19 in
    (m, offset, pad)
  in
  let slack = frequency [ (1, constant 0); (2, int_range 1 64) ] in
  with_pp
    (fun ppf b ->
      let (sm, so, sp), (dm, d_o, dp) = b.sides in
      Format.fprintf ppf
        "%d rows of %d bytes, %a at %d pitch %d into %a at %d pitch %d, \
         slack %d"
        b.rows b.width pp_edge_memory sm so (b.width + sp) pp_edge_memory dm
        d_o (b.width + dp) b.slack)
    (let* (width, rows), (sp, dp) =
       frequency [ (6, few); (2, many); (1, wide) ]
     in
     let+ src = side sp and+ dst = side dp and+ slack = slack in
     { width; rows; sides = (src, dst); slack })

(* A copy part of rows and pitches copies each row of its source into its
   place, and writes no other byte of its destination. *)
let edge_boxes (module G : Gpu) b =
  let (sm, so, sp), (dm, d_o, dp) = b.sides in
  let width = b.width and rows = b.rows in
  let src_pitch = width + sp and dst_pitch = width + dp in
  cover "a box of no rows" (rows = 0);
  cover "a box of no width" (width = 0 && rows > 0);
  cover "one row" (rows = 1 && width > 0);
  cover "rows end to end on both sides" (rows > 1 && sp = 0 && dp = 0);
  cover "rows apart" (rows > 1 && (sp > 0 || dp > 0));
  cover "an unaligned offset" (so land 3 <> 0 || d_o land 3 <> 0);
  cover "the last row at the end of its memory"
    (b.slack = 0 && rows > 0 && width > 0);
  cover "Device memory on both sides, rows apart"
    (sm = Device && dm = Device && rows > 1 && (sp > 0 || dp > 0));
  cover "rows apart at pitches of multiples of 4"
    (rows > 1 && width > 0
    && (sp > 0 || dp > 0)
    && src_pitch mod 4 = 0
    && dst_pitch mod 4 = 0);
  cover "an offset in its word plus the width past a pitch of 4-byte words"
    (rows > 1 && width > 0
    && src_pitch mod 4 = 0
    && dst_pitch mod 4 = 0
    && ((so land 3) + width > src_pitch || (d_o land 3) + width > dst_pitch));
  cover "more rows than one packet of 2^14" (rows > sub_window && width > 0);
  cover "2^16 rows or more" (rows >= sub_window_12 - 1 && width > 0);
  cover "a pitch around 2^16 bytes"
    (rows > 1 && width > 0
    && (abs (src_pitch - sub_window_12) <= 4
       || abs (dst_pitch - sub_window_12) <= 4));
  cover "rows of 2^14 elements of 16 bytes or more"
    (rows > 1 && width >= 16 * (sub_window - 1));
  G.with_shared_driver @@ fun g ->
  if (G.D.facts g).copy_engine = None then
    skip ~reason:"the device has no copy engine" ();
  let module E = Rig_gpu_support.Edge (G.D) in
  let e = E.make g in
  Fun.protect ~finally:(fun () -> E.release e) @@ fun () ->
  let bytes offset pitch = offset + span ~width ~rows ~pitch + b.slack in
  let ns = bytes so src_pitch and nd = bytes d_o dst_pitch in
  let src = E.alloc e sm (Int.max ns 1)
  and dst = E.alloc e dm (Int.max nd 1) in
  let from = pattern ns 1 and into = pattern nd 2 in
  E.write e src ~at:0 from;
  E.write e dst ~at:0 into;
  E.run e
    {
      dst = Region dst;
      dst_offset = d_o;
      src = Some (Region src);
      src_offset = so;
      width;
      rows;
      src_pitch;
      dst_pitch;
      fill = None;
    };
  let model = Bytes.of_string into in
  for r = 0 to rows - 1 do
    Bytes.blit_string from (so + (r * src_pitch)) model
      (d_o + (r * dst_pitch))
      width
  done;
  equal octets (Bytes.to_string model) (E.read e dst ~at:0 nd)

(* A fill of [n] bytes of [byte] at [offset] into memory of a kind, [slack]
   bytes before its end. *)
type fill = {
  memory : Rig_edge.memory;
  offset : int;
  n : int;
  slack : int;
  byte : char;
}

(* The bytes a fill writes: 0, each side of the high bit, the top, and one
   whose 32-bit word holds no zero byte. *)
let fill_bytes = [| '\x00'; '\x7f'; '\x80'; '\xff'; 'f' |]

(* Fills of no bytes, one to seven bytes and their ends, and larger fills
   with a body of four-byte words and unaligned ends, of each byte of
   [fill_bytes]. *)
let fills =
  let open Gen in
  let n =
    frequency
      [
        (3, constant 0);
        (6, int_range 1 7);
        (3, int_range 8 64);
        (1, int_range 65533 65539);
      ]
  in
  with_pp
    (fun ppf f ->
      Format.fprintf ppf "%d bytes %C of %a at %d, slack %d" f.n f.byte
        pp_edge_memory f.memory f.offset f.slack)
    (let+ memory = edge_memory
     and+ offset = int_range 0 7
     and+ n = n
     and+ slack = frequency [ (1, constant 0); (2, int_range 1 7) ]
     and+ byte = of_list ~pp:Format.pp_print_char (Array.to_list fill_bytes) in
     { memory; offset; n; slack; byte })

(* A fill part sets each byte of its row to its byte, and writes no other. *)
let edge_fills (module G : Gpu) f =
  cover "a fill of no bytes" (f.n = 0);
  cover "a fill of fewer than 8 bytes" (f.n > 0 && f.n < 8);
  cover "a byte with its high bit set" (f.n > 0 && Char.code f.byte >= 0x80);
  cover "an unaligned start" (f.n > 0 && f.offset land 3 <> 0);
  cover "an unaligned end" (f.n > 0 && (f.offset + f.n) land 3 <> 0);
  cover "a body of words" (f.n >= 8);
  cover "the fill ends its memory" (f.slack = 0 && f.n > 0);
  G.with_shared_driver @@ fun g ->
  if (G.D.facts g).copy_engine = None then
    skip ~reason:"the device has no copy engine" ();
  let module E = Rig_gpu_support.Edge (G.D) in
  let e = E.make g in
  Fun.protect ~finally:(fun () -> E.release e) @@ fun () ->
  let size = f.offset + f.n + f.slack in
  let dst = E.alloc e f.memory (Int.max size 1) in
  let before = pattern size 3 in
  E.write e dst ~at:0 before;
  E.run e
    {
      dst = Region dst;
      dst_offset = f.offset;
      src = None;
      src_offset = 0;
      width = f.n;
      rows = 1;
      src_pitch = 0;
      dst_pitch = f.n;
      fill = Some f.byte;
    };
  let model = Bytes.of_string before in
  Bytes.fill model f.offset f.n f.byte;
  equal octets (Bytes.to_string model) (E.read e dst ~at:0 size)

(* [Buffer.fill] sets each byte of its view, on any memory, and no other. *)
let buffer_fills (module G : Gpu) ((memory : B.kind), f) =
  cover "a fill of no bytes" (f.n = 0);
  cover "an unaligned view" (f.n > 0 && f.offset land 3 <> 0);
  cover "Device memory" (memory = Device && f.n > 0);
  cover "a byte with its high bit set" (f.n > 0 && Char.code f.byte >= 0x80);
  G.with_shared @@ fun t ->
  let size = f.offset + f.n + f.slack in
  let b = filled ~memory:(has t.d memory) t.d (pattern size 4) in
  B.fill (B.view b ~first:f.offset ~length:f.n) f.byte;
  let model = Bytes.of_string (pattern size 4) in
  Bytes.fill model f.offset f.n f.byte;
  equal octets (Bytes.to_string model) (get b)

(* [Buffer.fill] of Device memory past 256 KiB, which a driver may run as a
   kernel of 16-byte stores, sets each byte of its view and no other: from
   each byte after a 16-byte boundary, ending on each, with each byte of
   [fill_bytes] in turn. *)
let large_fills (module G : Gpu) () =
  G.with_ @@ fun t ->
  let n = 256 lsl 10 and slack = 19 in
  let size = 15 + n + 17 + slack in
  let b = B.create t.d size in
  for offset = 0 to 15 do
    List.iter
      (fun length ->
        let c = fill_bytes.((offset + length) mod Array.length fill_bytes) in
        put b (pattern size offset);
        B.fill (B.view b ~first:offset ~length) c;
        let model = Bytes.of_string (pattern size offset) in
        Bytes.fill model offset length c;
        equal octets
          ~msg:(strf "%d bytes %C at %d" length c offset)
          (Bytes.to_string model) (get b))
      [ n; n + 17 ]
  done

(* Device order *)

(* A value's work starts once every earlier value's completed, on every queue.
   Work late by 50 ms then writes [mid], and a copy beside it at the next value
   reads [mid]; and the other way round, a copy after 50 ms of work writes [mid]
   and work at the next value reads it. *)
let device_order (module G : Gpu) () =
  G.with_ @@ fun t ->
  let f = G.D.facts t.g in
  if not (beside f (first_queue f.queues)) then
    skip ~reason:"the device runs no copy beside its first queue" ();
  let n = 4096 in
  let late = 50_000_000 in
  let data = pattern n 3 in
  let src = filled ~memory:(both t.d) t.d data in
  let fresh () = filled t.d (String.make n '\000') in
  let out () = filled ~memory:(both t.d) t.d (String.make n '\000') in
  let sp = G.spin t ~ns:late in
  let mid = fresh () and o = out () in
  let w = G.copy_words t ~dst:mid ~src in
  ignore (submit t.d [ sp; w ] ~uses:[ (src, Rig.Read); (mid, Rig.Read_write) ]);
  Rig.Point.wait
    (submit t.d [ copy_part ~dst:o mid ] ~uses:[ (o, Rig.Read_write) ]);
  equal octets ~msg:"a copy after work" data (get o);
  let sp = G.spin t ~ns:late in
  let mid = fresh () and o = out () in
  ignore
    (submit t.d
       [ sp; copy_part ~dst:mid src ]
       ~uses:[ (src, Rig.Read); (mid, Rig.Read_write) ]);
  let r = G.copy_words t ~dst:o ~src:mid in
  Rig.Point.wait (submit t.d [ r ] ~uses:[ (o, Rig.Read_write) ]);
  equal octets ~msg:"work after a copy" data (get o)

(* Profiles *)

(* A profile taken around a submission records one span of its work on the
   device, which lies within the profile, up to the error its driver states
   (G.clock_error), and lasts at least as long as the work: [late] of work on
   the first queue, alone, and before or after a copy beside it; and a copy
   alone. *)
let spans (module G : Gpu) () =
  let opened = Rig.Profile.now () in
  G.with_ @@ fun t ->
  let f = G.D.facts t.g in
  let late = 20_000_000 and n = 4096 in
  let src = filled ~memory:(both t.d) t.d (pattern n 9) in
  let dst = filled ~memory:(both t.d) t.d (String.make n '\000') in
  let uses = [ (src, Rig.Read); (dst, Rig.Read_write) ] in
  let work () = G.spin t ~ns:late and copy () = copy_part ~dst src in
  let shapes =
    ("work", late, fun () -> [ work () ])
    ::
    (if beside f (first_queue f.queues) then
       [
         ("work, then a copy", late, fun () -> [ work (); copy () ]);
         ("a copy, then work", late, fun () -> [ copy (); work () ]);
         ("a copy", 0, fun () -> [ copy () ]);
       ]
     else [])
  in
  let span (what, lasts, ws) =
    let ws = ws () in
    let t0 = Rig.Profile.now () in
    let (), events =
      Rig.Profile.take (fun () -> Rig.Point.wait (submit t.d ws ~uses))
    in
    let t1 = Rig.Profile.now () in
    let spans =
      List.filter_map
        (function
          | Rig.Profile.Work { device; start; stop; _ } when device == t.d ->
              Some (start, stop)
          | _ -> None)
        events
    in
    match spans with
    | [ (start, stop) ] ->
        let error = G.clock_error ~since:(t1 - opened) in
        at_least int ~msg:(what ^ ": the span's start") ~than:(t0 - error)
          start;
        at_most int ~msg:(what ^ ": the span's stop") ~than:(t1 + error) stop;
        at_least int ~msg:(what ^ ": the span's length") ~than:lasts
          (stop - start)
    | spans ->
        equal int ~msg:(what ^ ": the device's spans") 1 (List.length spans)
  in
  List.iter span shapes

(* Checks that [submit ()]'s work, profiled alone and waited for, has one span
   on [d], which lies within the host's window from before the submit to after
   the wait, up to the error [clock_error] states for a device [opened] then,
   and lasts at least [lasts]. *)
let within d ~opened ~lasts clock_error what submit =
  let t0 = Rig.Profile.now () in
  let (), events = Rig.Profile.take (fun () -> Rig.Point.wait (submit ())) in
  let t1 = Rig.Profile.now () in
  match
    List.filter_map
      (function
        | Rig.Profile.Work { device; start; stop; _ } when device == d ->
            Some (start, stop)
        | _ -> None)
      events
  with
  | [ (start, stop) ] ->
      let error = clock_error ~since:(t1 - opened) in
      at_least int ~msg:(what ^ ": the span's start") ~than:(t0 - error) start;
      at_most int ~msg:(what ^ ": the span's stop") ~than:(t1 + error) stop;
      at_least int ~msg:(what ^ ": the span's length") ~than:lasts (stop - start)
  | spans ->
      equal int ~msg:(what ^ ": the device's spans") 1 (List.length spans)

(* Over 1.2 s, a clock that drifts at twice the 10 ppm its driver states moves
   24 us from the host's, past the 17.5 us at most that driver allows then. *)
let drift_ns = 1_200_000_000

(* A span converted through a measure the device missed is held at the end of
   the span before and lasts no time: one of [spin_ns] shows it. *)
let spin_ns = 100_000

(* A submission's span, profiled alone, lies within the host's window from
   before the submit to after the wait, on the host clock, up to the error its
   driver states, and lasts at least its work: at open; where that error grows
   with time, 1.2 s later, as the clock drifts; and once [G.age] makes the
   device measure its clock again, at the new measure and right after. *)
let spans_after_measure (module G : Gpu) () =
  let opened = Rig.Profile.now () in
  G.with_ @@ fun t ->
  let s, buffers, args = Rig_gpu_support.prepare t.d [ G.spin t ~ns:spin_ns ] in
  let within = within t.d ~opened ~lasts:spin_ns G.clock_error in
  let within what = within what (fun () -> Rig.submit s ~buffers ~args) in
  within "at open";
  let drifts = G.clock_error ~since:drift_ns > G.clock_error ~since:0 in
  if drifts then begin
    Unix.sleepf (Float.of_int drift_ns /. 1e9);
    within "as the clock drifts"
  end;
  let measures = G.age t in
  if not (drifts || measures) then
    skip ~reason:"the device's times neither drift nor take a new measure" ();
  if measures then begin
    within "at the new measure";
    within "after the new measure"
  end

(* A profile stopped while its work runs drops the work's entry, though the
   device still writes the work's times when it ends: the spans of the
   submissions profiled after it each lie within their profile's window, up
   to the error the driver states. *)
let spans_after_stop (module G : Gpu) () =
  let opened = Rig.Profile.now () in
  G.with_ @@ fun t ->
  let n = 64 in
  let src = filled ~memory:(both t.d) t.d (pattern n 5) in
  let dst = filled ~memory:(both t.d) t.d (String.make n '\000') in
  let uses = [ (src, Rig.Read); (dst, Rig.Read_write) ] in
  let s, buffers, args =
    Rig_gpu_support.prepare ~fixed:uses t.d [ G.copy_words t ~dst ~src ]
  in
  let within = within t.d ~opened ~lasts:0 G.clock_error in
  let within what = within what (fun () -> Rig.submit s ~buffers ~args) in
  let spun = ref None in
  raises Exit (fun () ->
      Rig.Profile.take (fun () ->
          spun := Some (submit t.d [ G.spin t ~ns:50_000_000 ] ~uses:[]);
          raise Exit));
  within "the first after the stop";
  within "the second";
  Rig.Point.wait (Option.get !spun)

(* A value read by two nested profiles, the inner one first, has the same
   span in both: the outer read's settle finds the times the inner one's
   wrote, and leaves them. *)
let spans_nested (module G : Gpu) () =
  G.with_ @@ fun t ->
  let on_device events =
    List.filter_map
      (function
        | Rig.Profile.Work { device; start; stop; _ } when device == t.d ->
            Some (start, stop)
        | _ -> None)
      events
  in
  let work = G.spin t ~ns:1_000_000 and inner = ref [] in
  let (), outer =
    Rig.Profile.take (fun () ->
        let (), events =
          Rig.Profile.take (fun () ->
              Rig.Point.wait (submit t.d [ work ] ~uses:[]))
        in
        inner := on_device events)
  in
  equal int ~msg:"the inner profile's spans" 1 (List.length !inner);
  equal (list (pair int int)) ~msg:"the outer profile's spans" !inner
    (on_device outer)

(* A profile around submissions, waited for once: [crossing] of them, then, once
   [G.age] made the device measure its clock again at its next timed submit or
   settle, [many] more. Where a copy runs beside the first queue they are, in
   turn, work, a copy, a copy then work, and work then a copy, so that values
   run on either queue or on both. It records one span of each, and each span
   ends before the next starts, across the measure, since a value's work starts
   once every earlier value's has completed. [many] exceeds every driver's ring
   of stamps, so submits convert stamps as they reuse their slots and the settle
   converts the rest: a driver that measures in settle converts the two through
   different measures. *)
let crossing = 64
let many = 33_000

let spans_across (module G : Gpu) () =
  G.with_ @@ fun t ->
  let f = G.D.facts t.g in
  let n = 64 in
  let src = filled ~memory:(both t.d) t.d (pattern n 4) in
  let dst = filled ~memory:(both t.d) t.d (String.make n '\000') in
  let uses = [ (src, Rig.Read); (dst, Rig.Read_write) ] in
  let prepare ws = Rig_gpu_support.prepare ~fixed:uses t.d ws in
  let work () = G.copy_words t ~dst ~src and copy () = copy_part ~dst src in
  let subs =
    if beside f (first_queue f.queues) then
      [|
        prepare [ work () ];
        prepare [ copy () ];
        prepare [ copy (); work () ];
        prepare [ work (); copy () ];
      |]
    else [| prepare [ work () ] |]
  in
  let submit i =
    let s, buffers, args = subs.(i mod Array.length subs) in
    Rig.submit s ~buffers ~args
  in
  let total = crossing + many in
  let (), events =
    Rig.Profile.take (fun () ->
        for i = 0 to crossing - 1 do
          ignore (submit i)
        done;
        ignore (G.age t : bool);
        for i = crossing to total - 2 do
          ignore (submit i)
        done;
        Rig.Point.wait (submit (total - 1)))
  in
  let spans =
    List.filter_map
      (function
        | Rig.Profile.Work { device; start; stop; _ } when device == t.d ->
            Some (start, stop)
        | _ -> None)
      events
  in
  equal int ~msg:"the device's spans" total (List.length spans);
  let rec follow i = function
    | (_, stop) :: ((start, _) :: _ as rest) ->
        at_most int ~msg:(strf "span %d's stop, at most the next start" i)
          ~than:start stop;
        follow (i + 1) rest
    | _ -> ()
  in
  follow 0 spans

(* Launches *)

(* A launch of [ids] over [groups] of [threads], into a view that starts [first]
   bytes into its buffer, from [offset] bytes into the view; then, in the same
   submission, a launch of [twice] reading those words through the same slot. *)
type geometry = {
  groups : int * int * int;
  threads : int * int * int;
  a : int;
  b : int;
  f : float;
  c : int;
  first : int;
  offset : int;
}

let geometry =
  let pp ppf g =
    let gx, gy, gz = g.groups and tx, ty, tz = g.threads in
    Format.fprintf ppf
      "{ groups = %dx%dx%d; threads = %dx%dx%d; a = %d; b = %d; f = %g; c = \
       %d; first = %d; offset = %d }"
      gx gy gz tx ty tz g.a g.b g.f g.c g.first g.offset
  in
  let open Gen in
  let flat n = map (fun x -> (x, 1, 1)) (int_range 1 n) in
  let* three = bool in
  let groups =
    if three then triple (int_range 1 4) (int_range 1 3) (int_range 1 3)
    else flat 64
  and threads =
    if three then triple (int_range 1 8) (int_range 1 4) (int_range 1 4)
    else flat 256
  in
  with_pp pp
    (let+ groups = groups
     and+ threads = threads
     and+ a = int_range 0 0xffff_ffff
     and+ b = int_range 0 0xffff
     and+ f = map float_of_int (int_range 0 ((1 lsl 24) - 1))
     and+ c = int_range 0 0xffff
     and+ first = of_list [ 0; 4; 256 ]
     and+ offset = of_list [ 0; 8; 4096 ] in
     { groups; threads; a; b; f; c; first; offset })

let launches_conform (module G : Gpu) =
  let launcher = launcher (module G) in
  fun g ->
    let gx, gy, gz = g.groups and tx, ty, tz = g.threads in
    cover "groups along y or z" (gy > 1 || gz > 1);
    cover "threads along y or z" (ty > 1 || tz > 1);
    cover "a view at an offset" (g.first > 0);
    cover "a ref at an offset" (g.offset > 0);
    G.with_shared @@ fun t ->
    let l = launches_on launcher t in
    let n = gx * gy * gz * tx * ty * tz in
    let bytes = g.offset + (4 * n) in
    let base = filled t.d (String.make (g.first + bytes) '\000') in
    let out = B.view base ~first:g.first ~length:bytes in
    let dst = filled t.d (String.make bytes '\000') in
    let first =
      ids l ~out ~groups:g.groups ~threads:g.threads ~offset:g.offset ~a:g.a
        ~b:g.b ~f:g.f
    in
    let second = twice l ~dst ~src:out n ~offset:g.offset ~c:g.c in
    Rig.Point.wait
      (submit t.d [ first; second ]
         ~uses:[ (out, Rig.Read_write); (dst, Rig.Read_write) ]);
    let expected =
      Array.init n (fun k -> u32 (g.a + (g.b * k) + int_of_float g.f))
    in
    equal (array int) ~msg:"ids" expected (words (get out) ~at:g.offset n);
    equal (array int) ~msg:"twice"
      (Array.map (fun x -> u32 ((2 * x) + g.c)) expected)
      (words (get dst) ~at:g.offset n)

(* A launch through a view at an offset off a word stores every word that holds
   a byte of the view, from the word that holds its first byte to the buffer's
   memory's last whole word, which hold no other buffer's bytes: each buffer
   keeps what its own launch stored. Each launch is a submit of its own, in
   either order, so device order puts a later buffer's stores after an earlier
   one's whichever lies first. Where the device maps host memory, a launch
   through a borrow stores the last word of a host buffer that ends inside
   it. *)
let tails (module G : Gpu) =
  let launcher = launcher (module G) in
  fun () ->
    G.with_shared @@ fun t ->
    let l = launches_on launcher t in
    let w = Rig.word in
    let whole n = (n + w - 1) / w in
    let made =
      Array.of_list
        (List.concat_map
           (fun memory ->
             List.map
               (fun n -> filled ~memory t.d (String.make n '\000'))
               [ 1; 3; 4; 5; 6; 7; 9; 255; 257 ])
           (List.sort_uniq compare [ B.Device; both t.d ]))
    in
    let store i =
      let b = made.(i) in
      let k = i mod w mod B.length b in
      let out = B.view b ~first:k ~length:(B.length b - k) in
      let work =
        ids l ~out
          ~groups:(whole (B.length b), 1, 1)
          ~threads:(1, 1, 1) ~offset:(-k) ~a:(i lsl 20) ~b:1 ~f:0.
      in
      submit t.d [ work ] ~uses:[ (out, Rig.Read_write) ]
    in
    let check order =
      List.iter (fun i -> Rig.Point.wait (store i)) order;
      Array.iteri
        (fun i b ->
          let n = B.length b in
          let stored = le32s (whole n) (fun k -> (i lsl 20) + k) in
          equal octets
            ~msg:(strf "buffer %d of %d bytes" i n)
            (String.sub stored 0 n) (get b))
        made
    in
    let order = List.init (Array.length made) Fun.id in
    check order;
    check (List.rev order);
    if (G.D.facts t.g).maps_host then begin
      let n = 65537 in
      let h = B.create Rig.host n in
      B.blit_from_string (String.make n '\000') 0 h 0 n;
      let out = require_some (B.borrow t.d h) in
      let work =
        ids l ~out ~groups:(1, 1, 1) ~threads:(1, 1, 1) ~offset:(n - 1)
          ~a:0x5a ~b:0 ~f:0.
      in
      Rig.Point.wait (submit t.d [ work ] ~uses:[ (out, Rig.Read_write) ]);
      let s = Bytes.create n in
      B.blit_to_bytes h 0 s 0 n;
      equal octets ~msg:"a borrowed host buffer's last byte"
        (String.make (n - 1) '\000' ^ "\x5a")
        (Bytes.to_string s)
    end

(* A launch whose grid or group has no size along an axis is refused before any
   value, and the device stays live. *)
let empty_launches (module G : Gpu) =
  let launcher = launcher (module G) in
  fun () ->
    G.with_ @@ fun t ->
    let l = launches_on launcher t in
    let out = filled t.d (String.make 64 '\000') in
    let before = Rig.submitted t.d in
    let refuses groups threads =
      let gx, gy, gz = groups and tx, ty, tz = threads in
      raises_match ~msg:(strf "%dx%dx%d groups of %dx%dx%d" gx gy gz tx ty tz)
        Exn.invalid_arg (fun () ->
          submit t.d
            [ ids l ~out ~groups ~threads ~offset:0 ~a:0 ~b:0 ~f:0. ]
            ~uses:[ (out, Rig.Read_write) ])
    in
    List.iter
      (fun (groups, threads) -> refuses groups threads)
      [
        ((0, 1, 1), (1, 1, 1));
        ((1, 0, 1), (1, 1, 1));
        ((1, 1, 0), (1, 1, 1));
        ((1, 1, 1), (0, 1, 1));
        ((1, 1, 1), (1, 0, 1));
        ((1, 1, 1), (1, 1, 0));
      ];
    equal int ~msg:"values assigned" before (Rig.submitted t.d);
    equal (option string) ~msg:"the device's loss" None (Rig.lost t.d);
    Rig.Point.wait
      (submit t.d
         [
           ids l ~out ~groups:(1, 1, 1) ~threads:(16, 1, 1) ~offset:0 ~a:1 ~b:1
             ~f:0.;
         ]
         ~uses:[ (out, Rig.Read_write) ]);
    equal (array int) ~msg:"a launch after them"
      (Array.init 16 (fun k -> 1 + k))
      (words (get out) ~at:0 16)

(* 1024 launches in one submission, each with 4096 bytes of parameters, more
   than a driver's queues of a few MiB hold before they grow: launch [i]
   stores [i + 1] into word [i]. *)
let largest_launches (module G : Gpu) =
  let launcher = launcher (module G) in
  fun () ->
    G.with_ @@ fun t ->
    let l = launches_on launcher t in
    let n = 1024 in
    let out = filled t.d (String.make (4 * n) '\000') in
    let launch i =
      launch_work l "ids" ~params:4096
        [| (out, Rig.Read_write, 0) |]
        (fun p ->
          Bytes.set_int64_le p 0 (Int64.of_int (4 * i));
          Bytes.set_int64_le p 8 (Int64.of_int (i + 1)))
    in
    Rig.Point.wait
      (submit t.d (List.init n launch) ~uses:[ (out, Rig.Read_write) ]);
    equal (array int) ~msg:(strf "%d launches' words" n)
      (Array.init n (fun i -> i + 1))
      (words (get out) ~at:0 n)

(* The bytes of [wide]'s parameters: its [out], then words past 4,096 bytes. *)
let wide_bytes = 8192

(* The bytes [extra_params] gives [wide], eight times those it reads. *)
let wide_cap = 65536

(* [wide] loaded on [t], from its driver's [wide_binary], skipping the law
   where [t] runs no launch of it. *)
let wider (module G : Gpu) (t : G.t) =
  match G.wide_binary t with
  | Some b -> require_ok ~pp:Format.pp_print_string (Rig.Image.load t.d b)
  | None -> skip ~reason:"the device runs no launch of wide" ()

(* A launch of [wide] with [n] bytes of parameters, storing words 0 and 1 of
   [out] from its bytes 4,096 and 8,188. *)
let wide l ~out n =
  launch_work l "wide" ~params:n
    [| (out, Rig.Read_write, 0) |]
    (fun p ->
      Bytes.set_int32_le p 4096 41l;
      Bytes.set_int32_le p 8188 43l)

(* [wide] with 8,192 bytes of parameters runs, and its words at bytes 4,096
   and 8,188 reach the kernel. *)
let wide_params (module G : Gpu) =
  let launcher = launcher (module G) in
  fun () ->
    G.with_ @@ fun t ->
    ignore (launches_on launcher t : Rig.Image.t);
    let out = filled t.d (String.make 8 '\000') in
    let w = wide (wider (module G) t) ~out wide_bytes in
    Rig.Point.wait (submit t.d [ w ] ~uses:[ (out, Rig.Read_write) ]);
    equal (array int) [| 41; 43 |] (words (get out) ~at:0 2)

(* [wide] given [wide_cap] bytes, more than it reads, runs: the bytes past the
   8,192 it reads change nothing it reads. *)
let extra_params (module G : Gpu) =
  let launcher = launcher (module G) in
  fun () ->
    G.with_ @@ fun t ->
    ignore (launches_on launcher t : Rig.Image.t);
    let out = filled t.d (String.make 8 '\000') in
    let w = wide (wider (module G) t) ~out wide_cap in
    Rig.Point.wait (submit t.d [ w ] ~uses:[ (out, Rig.Read_write) ]);
    equal (array int) [| 41; 43 |] (words (get out) ~at:0 2)

(* What the image states of [ids], whose parameters end at byte 24, holds: a
   launch that gives fewer bytes is refused, and so is a ref past them.
   A group of the most threads the image states runs, and one more is refused
   at submit. No value is assigned to a refusal. *)
let entry_facts (module G : Gpu) =
  let launcher = launcher (module G) in
  fun () ->
    G.with_ @@ fun t ->
    let l = launches_on launcher t in
    let fn = require_some (Rig.Image.resolve l "ids") in
    equal (option int) ~msg:"the parameters of ids" (Some 24)
      (Rig.Image.params fn);
    let most =
      match Rig.Image.threads fn with
      | Some n -> n
      | None -> failf "%s states no threads of ids" G.class_
    in
    let before = Rig.submitted t.d in
    let make ~params refs = Sub.make t.d [| Sub.launch ~refs fn ~params |] in
    raises ~msg:"20 bytes of parameters"
      (Invalid_argument
         "Rig.Submission.launch: ids takes 24 bytes of parameters; the launch \
          gives 20")
      (fun () -> make ~params:20 [||]);
    raises ~msg:"a ref at 24"
      (Invalid_argument
         "Rig.Submission.launch: a ref at 24 lies past the 24 bytes of \
          parameters ids takes")
      (fun () -> make ~params:32 [| Sub.write 0 ~at:24 |]);
    let s = make ~params:24 [| Sub.write 0 ~at:0 |] in
    let args =
      [|
        {
          Sub.groups = (1, 1, 1);
          threads = (most + 1, 1, 1);
          shared = 0;
          params = Bytes.make 24 '\000';
        };
      |]
    in
    raises ~msg:"one thread more"
      (Invalid_argument
         (strf
            "Rig.submit: ids runs at most %d threads per group; args.(0) sets \
             %dx1x1"
            most (most + 1)))
      (fun () -> Rig.submit s ~buffers:[| B.create t.d 4 |] ~args);
    equal int ~msg:"values assigned" before (Rig.submitted t.d);
    let out = filled t.d (String.make (4 * most) '\000') in
    Rig.Point.wait
      (submit t.d
         [
           ids l ~out ~groups:(1, 1, 1) ~threads:(most, 1, 1) ~offset:0 ~a:0
             ~b:1 ~f:0.;
         ]
         ~uses:[ (out, Rig.Read_write) ]);
    equal (array int) ~msg:"a group of the most threads"
      (Array.init most Fun.id)
      (words (get out) ~at:0 most)

(* A value's work starts once every earlier value's completed, on every queue,
   launches included. A copy beside the launch queue after 50 ms of work writes
   [mid] and a launch at the next value reads it; and the other way round, a
   launch after 50 ms of work writes [mid] and a copy beside it at the next
   value reads it. *)
let launch_order (module G : Gpu) =
  let launcher = launcher (module G) in
  fun () ->
    G.with_ @@ fun t ->
    let l = launches_on launcher t in
    let f = G.D.facts t.g in
    let first = List.hd (running Rig_edge.Launch f.queues) in
    if not (beside f first) then
      skip ~reason:"the device runs no copy beside its launches" ();
    let n = 16384 in
    let late = 50_000_000 in
    let src = filled t.d (le32s n Fun.id) in
    let fresh () = filled t.d (String.make (4 * n) '\000') in
    let sp = G.spin t ~ns:late in
    let mid = fresh () and dst = fresh () in
    ignore
      (submit t.d
         [ sp; copy_part ~dst:mid src ]
         ~uses:[ (src, Rig.Read); (mid, Rig.Read_write) ]);
    Rig.Point.wait
      (submit t.d
         [ twice l ~dst ~src:mid n ~offset:0 ~c:1 ]
         ~uses:[ (mid, Rig.Read); (dst, Rig.Read_write) ]);
    equal (array int) ~msg:"a launch after a copy"
      (Array.init n (fun i -> (2 * i) + 1))
      (words (get dst) ~at:0 n);
    let sp = G.spin t ~ns:late in
    let mid = fresh () and o = fresh () in
    ignore
      (submit t.d
         [
           sp;
           ids l ~out:mid
             ~groups:(n / 64, 1, 1)
             ~threads:(64, 1, 1) ~offset:0 ~a:7 ~b:3 ~f:0.;
         ]
         ~uses:[ (mid, Rig.Read_write) ]);
    Rig.Point.wait
      (submit t.d [ copy_part ~dst:o mid ] ~uses:[ (o, Rig.Read_write) ]);
    equal (array int) ~msg:"a copy after a launch"
      (Array.init n (fun k -> 7 + (3 * k)))
      (words (get o) ~at:0 n)

(* Mapped memory *)

(* Where the driver makes Mapped memory, a launch after each host write of
   it reads that write, and a copy out of it, which runs on the copy engine,
   reads the last: Buffer.write, a second Buffer.write, blit_from_string, a
   copy from host memory and fill. Where the host does not address the
   device's memory, it neither reads nor borrows Mapped memory. *)
let mapped_writes (module G : Gpu) =
  let launcher = launcher (module G) in
  fun () ->
    G.with_ @@ fun t ->
    let f = G.D.facts t.g in
    if not f.mapped then skip ~reason:"the driver makes no Mapped memory" ();
    if f.copy_engine = None then
      skip ~reason:"the device has no copy engine" ();
    let l = launches_on launcher t in
    let n = 16384 in
    let m = B.create ~memory:Mapped t.d (4 * n) in
    let write k =
      B.write m Bigarray.int32 (fun a ->
          for i = 0 to n - 1 do
            a.{i} <- Int32.of_int ((k * i) + 1)
          done)
    in
    let launched () =
      let dst = filled t.d (String.make (4 * n) '\000') in
      Rig.Point.wait
        (submit t.d
           [ twice l ~dst ~src:m n ~offset:0 ~c:1 ]
           ~uses:[ (m, Rig.Read); (dst, Rig.Read_write) ]);
      words (get dst) ~at:0 n
    in
    let doubled g = Array.init n (fun i -> u32 ((2 * g i) + 1)) in
    write 3;
    equal (array int) ~msg:"a launch after a write"
      (doubled (fun i -> (3 * i) + 1))
      (launched ());
    write 5;
    equal (array int) ~msg:"a launch after a rewrite"
      (doubled (fun i -> (5 * i) + 1))
      (launched ());
    equal (array int) ~msg:"a copy out after the rewrite"
      (Array.init n (fun i -> (5 * i) + 1))
      (words (get m) ~at:0 n);
    let p = le32s n (fun i -> (7 * i) + 2) in
    B.blit_from_string p 0 m 0 (4 * n);
    equal (array int) ~msg:"a launch after blit_from_string"
      (doubled (fun i -> (7 * i) + 2))
      (launched ());
    equal octets ~msg:"a copy out after blit_from_string" p (get m);
    let q = le32s n (fun i -> (11 * i) + 3) in
    B.copy ~src:(B.of_string q) ~dst:m;
    equal (array int) ~msg:"a launch after a copy in"
      (doubled (fun i -> (11 * i) + 3))
      (launched ());
    equal octets ~msg:"a copy out after a copy in" q (get m);
    B.fill m '\x01';
    equal (array int) ~msg:"a launch after fill"
      (doubled (fun _ -> 0x01010101))
      (launched ());
    if not f.host_addresses then begin
      raises_match ~msg:"Buffer.read" Exn.invalid_arg (fun () ->
          B.read m Bigarray.char Bigarray.Array1.dim);
      is_none ~msg:"a borrow on the host" (B.borrow Rig.host m)
    end

(* Workspace *)

(* Launches through one workspace, each over its first [k] KiB: a part copies
   the launch's own bytes into it, work after it copies them out. Nothing waits
   between launches: the workspace's stamps order each after the one before. *)
let launches = Gen.list ~size:(Gen.int_range 1 12) (Gen.int_range 1 4)

let workspace (module G : Gpu) sizes =
  G.with_shared @@ fun t ->
  let s = B.create t.d (4 * 1024) in
  let f = G.D.facts t.g in
  let into ~dst ~src =
    if beside f (first_queue f.queues) then copy_part ~dst src
    else G.copy_words t ~dst ~src
  in
  let launch i k =
    let n = k * 1024 in
    let data = pattern n i in
    let src = filled ~memory:(both t.d) t.d data in
    let out = filled ~memory:(both t.d) t.d (String.make n '\000') in
    let ws = B.view s ~first:0 ~length:n in
    let p0 = into ~dst:ws ~src in
    let p1 = G.copy_words t ~dst:out ~src:ws in
    ignore
      (submit t.d
         [ p0; p1 ]
         ~uses:[ (src, Rig.Read); (s, Rig.Read_write); (out, Rig.Read_write) ]);
    (out, data)
  in
  List.iteri
    (fun i (out, data) ->
      B.wait out Read;
      equal octets ~msg:(strf "launch %d" i) data (get out))
    (List.mapi launch sizes)

(* Images *)

let images (module G : Gpu) () =
  G.with_ @@ fun t ->
  let bin, kernels = G.binary () in
  let i = require_ok ~pp:Format.pp_print_string (Rig.Image.load t.d bin) in
  List.iter (fun k -> is_some ~msg:k (Rig.Image.resolve i k)) kernels;
  is_none ~msg:"a function the image lacks" (Rig.Image.resolve i "absent");
  is_error ~msg:"bytes that are no binary" (Rig.Image.load t.d "no binary")

(* The processor time of the process, in seconds. *)
let processor () =
  let t = Unix.times () in
  t.tms_utime +. t.tms_stime

(* A load behind a second of queued work, a hundred values whose word moves
   throughout, gives an image whose kernel then runs as loaded. Where the
   driver places the code in the device's memory ([Place]) and the copy engine
   copies it, the load returns without waiting for the work or the copy
   (rig.mli), so it holds no processor while the work runs, where a spin takes
   the second. Elsewhere rig.mli promises no such load: where the driver's
   library loads the code ([Loaded]) it may wait for the work, and CUDA's may
   busy-wait (rig_cuda.mli). The GPU opens through its driver wrapped to record
   what its [image] answers. A first load, outside the count, compiles what the
   driver compiles. *)
let load_behind_work (module G : Gpu) () =
  let placed = ref false in
  let module Recording = struct
    include G.D

    let image h bin =
      let r = G.D.image h bin in
      (placed :=
         match r with
         | Ok (Rig_edge.Place _) -> true
         | Ok (Loaded _) | Error _ -> false);
      r
  end in
  let t = G.open_as (module Recording) in
  Fun.protect ~finally:(fun () -> G.close t) @@ fun () ->
  let f = G.D.facts t.g in
  if running Rig_edge.Launch f.queues = [] then
    skip ~reason:"the device runs no launch" ();
  let bin =
    match G.launch_binary () with
    | Some b -> b
    | None -> failf "%s runs launches, and has no launch binary" G.class_
  in
  let load () =
    require_ok ~pp:Format.pp_print_string (Rig.Image.load t.d bin)
  in
  ignore (load () : Rig.Image.t);
  let queued =
    List.init 100 (fun _ -> G.submit_work t [ G.spin t ~ns:10_000_000 ])
  in
  let before = processor () in
  let l = load () in
  let used = processor () -. before in
  let n = 64 in
  let out = filled t.d (String.make (4 * n) '\000') in
  Rig.Point.wait
    (submit t.d
       [
         ids l ~out ~groups:(1, 1, 1) ~threads:(n, 1, 1) ~offset:0 ~a:0 ~b:1
           ~f:0.;
       ]
       ~uses:[ (out, Rig.Read_write) ]);
  List.iter Rig.Point.wait queued;
  equal (array int) ~msg:"the kernel's words" (Array.init n Fun.id)
    (words (get out) ~at:0 n);
  if not !placed then
    skip
      ~reason:
        "the driver's library loads the code, and may busy-wait behind queued \
         work, as rig_cuda.mli says CUDA's may"
      ();
  if f.copy_engine = None then
    skip
      ~reason:"the device has no copy engine to copy the code without waiting"
      ();
  less ~msg:"processor seconds during the load" float_exact ~than:0.25 used

(* Timeline *)

let idle_close (module G : Gpu) () =
  let t = G.open_ () in
  let base = Rig.submitted t.d in
  Rig.Point.wait (G.submit t [||]);
  Rig.Point.wait (G.submit t [||]);
  G.close t;
  equal int ~msg:"the word" (base + 2) (Rig.signaled t.d)

(* Opens and closes of a device keep a fixed record per open: rig's line,
   records and reason, and the driver's word and the state reading it needs,
   which live for the process, beside what the vendor's library keeps. Each open
   reads host memory a Polled producer's work wrote, which the device's queue
   waits for where it maps the producer's word: its drain gives the mapping back
   once it is Stopped. A device that maps no host memory waits for the
   producer's point on the host instead. The law bounds the heaps, which a
   mapping a kernel driver holds is not in. A warm run of as many opens fills
   the caches and tables the opens grow to, and each closed device's memory
   returns at its [free_cache]. The bound is per open, so a leak past it fails
   at any count; the count sets the room left to a cache the warm run did not
   fill, eight times what each open keeps below its bound. Over PCI each open
   boots the GPU's GSP, in about 3.6 s: the 16 opens take a minute. *)
let opens = 8

(* What an open keeps of the C heap past its close, per device, a baseline
   measured on each driver's machine: rig's records, about 1 KiB, the driver's
   word and what reading it needs, and the vendor's library's own, which neither
   rig nor the driver can give back. The driver's stop gives back the state it
   made to run work. Metal's library keeps about 30 bytes of CoreAnalytics
   messages, and caches that grow by about 10 KB over the first hundreds of
   opens. *)
let kept_c = 4096

(* What an open keeps of the OCaml heap, per device, a baseline measured on each
   driver's machine: rig's device record and the driver's handle. *)
let kept_ml = 2048

(* Collects, then frees the caches of [ds] and of the host, whose memory the
   opens' producers write. *)
let settle ds =
  Gc.full_major ();
  List.iter Rig.free_cache (Rig.host :: ds)

let open_close (module G : Gpu) () =
  let cycle () =
    let pd, pp = P.open_ "POLLED:cycle" in
    let t = G.open_ () in
    ignore (B.create t.d 1 : B.t);
    let p =
      match linked pd t.d with
      | Some (write, read) ->
          ignore (submit pd [] ~uses:[ write ] : Rig.Point.t);
          submit t.d [] ~uses:[ read ]
      | None ->
          let q = empty_point pd in
          ignore (P.run pp : int);
          Rig.Point.wait q;
          submit t.d [] ~uses:[]
    in
    ignore (P.run pp : int);
    Rig.Point.wait p;
    G.close t;
    Rig.close pd;
    [ t.d; pd ]
  in
  let heap () =
    match Rig_support.heap_bytes () with
    | Some n -> n
    | None -> skip ~reason:"the system counts no C heap" ()
  in
  let live () = (Gc.stat ()).live_words * (Sys.word_size / 8) in
  let cycles () = List.concat (List.init opens (fun _ -> cycle ())) in
  settle (cycles ());
  let c = heap () and ml = live () in
  settle (cycles ());
  at_most int ~msg:"the C heap's growth over the opens"
    ~than:(2 * opens * kept_c) (heap () - c);
  at_most int ~msg:"the OCaml heap's growth over the opens"
    ~than:(2 * opens * kept_ml) (live () - ml)

(* A device whose [make] is given a word outside rig's array has a word of
   its driver's own, or keeps the given word: rig gives it back once, after
   the device stopped, and reads it no more. *)
let own_words = 8

let own_word (module G : Gpu) () =
  let module W = Rig_gpu_support.Watch (G.D) in
  for i = 1 to own_words do
    let t = G.open_own (module W) in
    Rig.Point.wait (G.submit t [||]);
    G.close t;
    Rig.free_cache t.d;
    equal int ~msg:(strf "the word's frees after close %d" i) 1
      (W.word_frees t.g);
    equal int ~msg:"the reads of the word after its free" 0 (W.late_reads t.g)
  done

let stale_seen (module G : Gpu) () =
  G.with_ @@ fun t ->
  let p = G.submit t [||] in
  Rig.Point.wait p;
  G.D.sleep t.g ~seen:(Rig.Point.value p - 1) ~still_ms:600_000

(* Sleeps over work that runs 1 s raise no fault, return with the word unmoved
   while the work runs, and block: 10 of 50 ms take little of the CPU. [G.spin]
   loads its image on this device, and [Rig.Image.load] returns without waiting
   for the copy that places the code, so the wait for an empty point first
   leaves the spin the only unfinished work. A read of the word is checked
   only while the host's clock says the spin, which started after [start],
   cannot have run its second. *)
let long_work (module G : Gpu) () =
  G.with_ @@ fun t ->
  let ns = 1_000_000_000 in
  let p = G.spin t ~ns in
  Rig.Point.wait (empty_point t.d);
  let start = Rig.Profile.now () in
  let done_ = submit t.d [ p ] ~uses:[] in
  let v = Rig.Point.value done_ in
  let cpu = Sys.time () in
  for _ = 1 to 10 do
    G.D.sleep t.g ~seen:(v - 1) ~still_ms:50;
    let word = G.D.signaled t.g in
    if Rig.Profile.now () - start < ns then
      equal int ~msg:"the word while the work runs" (v - 1) word
  done;
  less float_exact ~msg:"CPU seconds of 10 sleeps of 50 ms" ~than:0.25
    (Sys.time () -. cpu);
  Rig.Point.wait done_;
  G.D.sleep t.g ~seen:(v - 1) ~still_ms:600_000

(* A Ctrl-C during a wait for work that runs loses nothing: the wait raises
   Sys.Break, and the next wait reaches the value. *)
let break_in_wait (module G : Gpu) () =
  if Sys.win32 then skip ~reason:"Windows has no SIGINT from a thread" ();
  G.with_ @@ fun t ->
  let p = submit t.d [ G.spin t ~ns:500_000_000 ] ~uses:[] in
  Sys.catch_break true;
  let broke =
    Fun.protect ~finally:(fun () ->
        (* A SIGINT that came after the wait lands here, not in the runner. *)
        (try Rig_support.interrupt_join () with Sys.Break -> ());
        Sys.catch_break false)
    @@ fun () ->
    Rig_support.interrupt_after 0.1;
    match Rig.Point.wait p with () -> false | exception Sys.Break -> true
  in
  equal ~msg:"the wait took Sys.Break" bool true broke;
  equal ~msg:"lost" (option string) None (Rig.lost t.d);
  Rig.Point.wait p;
  at_least ~msg:"the word" int ~than:(Rig.Point.value p) (Rig.signaled t.d)

(* One domain sleeps on the word while another submits: each sleep returns as
   the word moves. *)
let sleep_aside (module G : Gpu) () =
  G.with_ @@ fun t ->
  let n = Rig.submitted t.d + 1000 in
  let sleeper =
    Domain.spawn (fun () ->
        while G.D.signaled t.g < n do
          G.D.sleep t.g ~seen:(G.D.signaled t.g) ~still_ms:1000
        done)
  in
  for _ = 1 to 999 do
    ignore (G.submit t [||])
  done;
  Rig.Point.wait (G.submit t [||]);
  Domain.join sleeper;
  equal int ~msg:"the word" n (G.D.signaled t.g)

(* Handed-over work runs with no further call: the host sees its bytes in its
   own memory, calling nothing of rig after the submit. *)
let runs_alone (module G : Gpu) () =
  G.with_ @@ fun t ->
  let n = 4096 in
  let dst, read = watched t.d n in
  let data = pattern n 5 in
  let src = filled ~memory:(both t.d) t.d data in
  let p = G.copy_words t ~dst ~src in
  let v = submit t.d [ p ] ~uses:[ (src, Rig.Read); (dst, Rig.Read_write) ] in
  await "the work ran" (fun () -> read () = data);
  Rig.Point.wait v;
  ignore (Sys.opaque_identity dst)

(* The driver commits on its own: after a submit, submits alone bring the word
   to its value. *)
let own_commits (module G : Gpu) () =
  G.with_ @@ fun t ->
  let v = Rig.Point.value (G.submit t [||]) in
  await "the word reached the value" (fun () ->
      G.D.signaled t.g >= v
      ||
      (ignore (G.submit t [||]);
       false))

(* Loss *)

(* A fill that fails, behind work still running, loses the device with a reason
   every later use raises, and the word still reaches the failed value. *)
let loss (module G : Gpu) () =
  let t = G.open_ () in
  match running Rig_edge.Fill (G.D.facts t.g).queues with
  | [] ->
      G.close t;
      skip ~reason:"the device's queues run no fill" ()
  | _ :: _ ->
      let p = G.spin t ~ns:100_000_000 in
      let v = Rig.Point.value (submit t.d [ p ] ~uses:[]) in
      let why =
        match G.submit_work t [ failing_fill t.d ] with
        | _ -> fail "a failed fill lost nothing"
        | exception Rig.Lost (_, why) -> why
      in
      not_equal string ~msg:"the reason" "" why;
      equal (option string) ~msg:"lost" (Some why) (Rig.lost t.d);
      raises_match ~msg:"a later use"
        (function Rig.Lost (_, w) -> w = why | _ -> false)
        (fun () -> B.create t.d 64);
      G.close t;
      await "the word reached the failed value" (fun () ->
          Rig.signaled t.d >= v + 1)

(* The hang bound the law's devices declare, at most. *)
let hang_cap_ms = 2_000

(* Work that keeps the word still past the device's hang bound loses the device
   with the reason rig states. The GPU opens through its driver wrapped to
   declare a bound of 2 s at most, where its facts bound hangs, and the work
   would end 2 s past it: the word reaches its value once the driver's stop
   ended the work or it ended, and the GPU opens again. AMD skips through
   amdgpu, whose reset of a GPU after a failed preemption of the hung work
   reaches every process on it; without a kernel driver rig holds the GPU's
   function alone, so a reset reaches this process only. *)
let hung (module G : Gpu) () =
  if G.class_ = "AMD" && not (Rig_amd_support.driverless ()) then
    skip
      ~reason:
        "a failed preemption makes amdgpu reset the GPU for every process on \
         it"
      ();
  let module Capped = struct
    include G.D

    let facts h =
      let f = G.D.facts h in
      { f with hang_ms = Option.map (Int.min hang_cap_ms) f.hang_ms }
  end in
  let t = G.open_as (module Capped) in
  match (G.D.facts t.g).hang_ms with
  | None ->
      G.close t;
      skip ~reason:"nothing bounds the device's hangs" ()
  | Some _ ->
      let ns = 2 * hang_cap_ms * 1_000_000 in
      let p = submit t.d [ G.spin t ~ns ] ~uses:[] in
      let why = strf "no progress for %d ms" hang_cap_ms in
      let hung = function Rig.Lost (_, w) -> w = why | _ -> false in
      raises_match ~msg:"the wait" hung (fun () -> Rig.Point.wait p);
      equal (option string) ~msg:"the loss" (Some why) (Rig.lost t.d);
      await "the word reached the hung value" (fun () ->
          Rig.signaled t.d >= Rig.Point.value p);
      G.close t;
      G.with_ @@ fun t -> Rig.Point.wait (G.submit t [||])

(* How long the law of a device given up spins: 1 s, twice the lose, 100 ms in,
   and the [seen_within_ns] a wait takes to see it, for a loaded machine. On
   CUDA and NV the word reaches the work's value only as the spin ends, so the
   law takes the spin's time. On Metal it spins 400 ms, under the 0.52 s or so
   after which macOS ends a command buffer of a GPU that drives a display. *)
let given_up_spin_ns class_ =
  if class_ = "METAL" then 400_000_000 else 1_000_000_000

(* The most a wait takes to see a loss: one still interval, 200 ms, for its
   sleep or spin to return, and as much again for a loaded machine. *)
let seen_within_ns = 400_000_000

(* Work that runs long ends its wait once another domain loses the device,
   100 ms in, within a still interval; the close then runs the stop, and the
   word reaches the work's value once the stop ended the work or it ended, as
   the driver's interface states. The GPU opens again. AMD skips through
   amdgpu, as [hung] does. *)
let given_up (module G : Gpu) () =
  if G.class_ = "AMD" && not (Rig_amd_support.driverless ()) then
    skip
      ~reason:
        "a failed preemption makes amdgpu reset the GPU for every process on \
         it"
      ();
  let t = G.open_ () in
  let p = submit t.d [ G.spin t ~ns:(given_up_spin_ns G.class_) ] ~uses:[] in
  let why = "given up" in
  let loser =
    Domain.spawn (fun () ->
        Unix.sleepf 0.1;
        let at = Rig.Profile.now () in
        Rig.lose t.d why;
        at)
  in
  let raised =
    match Rig.Point.wait p with
    | () -> None
    | exception Rig.Lost (_, w) -> Some (w, Rig.Profile.now ())
  in
  let lost_at = Domain.join loser in
  (match raised with
  | None -> fail "the wait returned"
  | Some (w, raised_at) ->
      equal string ~msg:"the reason" why w;
      less ~msg:"from the lose to the raise, in ns" int ~than:seen_within_ns
        (raised_at - lost_at));
  G.close t;
  await "the word reached the given-up value" (fun () ->
      Rig.signaled t.d >= Rig.Point.value p);
  G.with_ @@ fun t -> Rig.Point.wait (G.submit t [||])

(* Waits *)

(* A submission whose work reads memory a producer's work writes ([after], its
   use) runs no work before that work's point: the bytes its work writes stay as
   they were while the producer's word, read after them, is below the point.
   [go] makes the producer reach the point; a domain of its own calls it 20 ms
   after it starts to watch, as the consumer may wait in its submit. *)
let holds (module G : Gpu) (t : G.t) point ~after go =
  let pd = Option.get (Rig.Point.device point) and vp = Rig.Point.value point in
  let n = 4096 in
  let dst, read = watched t.G.d n in
  let old = String.make n '\000' in
  let data = pattern n 9 in
  let src = filled ~memory:(both t.d) t.d data in
  let p = G.copy_words t ~dst ~src in
  let finished = Atomic.make false in
  let early = Atomic.make None in
  let sampler =
    Domain.spawn (fun () ->
        let t0 = Rig.Profile.now () in
        let started = ref false in
        while not (Atomic.get finished) do
          let x = read () in
          if Rig.signaled pd < vp && x <> old then
            Atomic.set early (Some "the work ran before the producer's value");
          if (not !started) && Rig.Profile.now () - t0 > 20_000_000 then begin
            started := true;
            go ()
          end;
          Domain.cpu_relax ()
        done;
        if not !started then go ())
  in
  let consumed () =
    Rig.Point.wait
      (submit t.d [ p ] ~uses:[ (src, Rig.Read); (dst, Rig.Read_write); after ])
  in
  Fun.protect
    ~finally:(fun () ->
      Atomic.set finished true;
      Domain.join sampler)
    consumed;
  equal (option string) ~msg:"early" None (Atomic.get early);
  equal octets ~msg:"the work's bytes" data (read ());
  ignore (Sys.opaque_identity dst)

(* The producer, a Polled device, whose work runs when the test runs it. *)
let polled_waits (module G : Gpu) () =
  G.with_ @@ fun t ->
  let pd, pp = P.open_ "POLLED:producer" in
  Fun.protect ~finally:(fun () -> Rig.close pd) @@ fun () ->
  match linked pd t.d with
  | None -> skip ~reason:"the device maps no host memory" ()
  | Some (write, after) ->
      let point = submit pd [] ~uses:[ write ] in
      holds (module G) t point ~after (fun () -> ignore (P.run pp))

(* The second device of [t]'s driver, opened by its driver alone, for [f];
   skips where the machine has none. *)
let with_second (module G : Gpu) f =
  match G.second ~word:(Rig_gpu_support.Host.word ()) with
  | None -> skip ~reason:(strf "the machine has one %s device" G.class_) ()
  | Some (Error why) -> failf "a second %s device: %s" G.class_ why
  | Some (Ok g) -> f g

(* The second device of [t]'s driver, opened in rig as [name], for [f] with
   its handle; skips where the machine has none. *)
let with_second_in_rig (module G : Gpu) name f =
  let none = ref false and made = ref None in
  let make ~word =
    match G.second ~word with
    | None ->
        none := true;
        Error "none"
    | Some r ->
        Result.iter (fun g -> made := Some g) r;
        r
  in
  match Rig.open_ { name; driver = (module G.D); make } with
  | Error _ when !none ->
      skip ~reason:(strf "the machine has one %s device" G.class_) ()
  | Error why -> failf "a second %s device: %s" G.class_ why
  | Ok d -> Fun.protect ~finally:(fun () -> Rig.close d) (fun () ->
      f d (Option.get !made))

(* The producer, another device of the driver, whose work runs 50 ms. *)
let device_waits (module G : Gpu) () =
  G.with_ @@ fun t ->
  with_second_in_rig (module G) (G.class_ ^ ":producer") @@ fun pd g ->
  let tp = { G.d = pd; g } in
  match linked pd t.d with
  | None -> skip ~reason:"the devices share no memory" ()
  | Some (write, after) ->
      let sp = G.spin tp ~ns:50_000_000 in
      let point = submit pd [ sp ] ~uses:[ write ] in
      holds (module G) t point ~after ignore

(* Peers *)

(* [peer g g'] is whether [map_peer g g'] maps Device memory of [g'], and a
   mapping of [g']'s Pinned memory, where [map_peer] gives one, has its host
   address. *)
let peers (module G : Gpu) () =
  G.with_ @@ fun t ->
  with_second (module G) @@ fun g' ->
  Fun.protect ~finally:(fun () -> G.D.stop g' ~fault:None) @@ fun () ->
  let d = require_some (G.D.alloc g' Device 64) in
  let view = Rig_gpu_support.mapped (G.D.map_peer t.g g' d) in
  equal bool ~msg:"peer is map_peer's answer for Device memory"
    (G.D.peer t.g g') (Option.is_some view);
  Option.iter (G.D.free t.g) view;
  let h = require_some (G.D.alloc g' Pinned 64) in
  (match G.D.map_peer t.g g' h with
  | Maps v ->
      equal (option int) ~msg:"the host address of Pinned memory"
        (G.D.locate h).host (G.D.locate v).host;
      G.D.free t.g v
  | Never | No_room -> ());
  G.D.free g' h;
  G.D.free g' d

(* A device that views another's Device memory submits as before once the
   other has stopped: nothing the viewer's submissions read goes with the
   other's stop. *)
let views_past_stop (module G : Gpu) () =
  G.with_ @@ fun t ->
  with_second (module G) @@ fun g' ->
  let stopped = ref false in
  let stop () =
    if not !stopped then begin
      stopped := true;
      G.D.stop g' ~fault:None
    end
  in
  Fun.protect ~finally:stop @@ fun () ->
  let m = require_some (G.D.alloc g' Device 4096) in
  match G.D.map_peer t.g g' m with
  | Never | No_room ->
      G.D.free g' m;
      skip ~reason:"the device does not view the second's Device memory" ()
  | Maps v ->
      Rig.Point.wait (empty_point t.d);
      stop ();
      Rig.Point.wait (empty_point t.d);
      G.D.free t.g v;
      G.D.free g' m

(* [Rig.reaches] between two devices of the driver answers from what they
   learned when they opened: the same once either is closed. *)
let reaches_closed (module G : Gpu) () =
  G.with_ @@ fun t ->
  with_second_in_rig (module G) (G.class_ ^ ":second") @@ fun b _ ->
  let both () = [ Rig.reaches t.d b; Rig.reaches b t.d ] in
  let opened = both () in
  Rig.close b;
  equal (list bool) ~msg:"once the second is closed" opened (both ());
  G.close t;
  equal (list bool) ~msg:"once both are closed" opened (both ())

(* Order *)

(* Submissions of parts, each a copy of words between three buffers: a copy
   part, or work, maybe after a spin, so that work run out of order shows in
   the buffers. rig orders the parts that share memory. The reference copies in
   program order. The system submits back to back on one device all programs
   share, and the word it reads never moves back, never passes the last value,
   and stays there. *)
module Order (G : Gpu) = struct
  type part = {
    work : bool; (* by work, else a copy part *)
    late : bool;
    src : int;
    so : int;
    dst : int;
    do_ : int;
    n : int;
  }

  let buffers = 3
  let size = 65536
  let late_ns = 50_000

  let pp_part ppf p =
    Format.fprintf ppf "{%s%s %d@%d -> %d@%d n=%d}"
      (if p.work then "work" else "copy")
      (if p.late then " late" else "")
      p.src p.so p.dst p.do_ p.n

  let pp ppf subs =
    Format.pp_print_list ~pp_sep:Format.pp_print_space
      (fun ppf ps ->
        Format.fprintf ppf "[%a]"
          (Format.pp_print_list ~pp_sep:Format.pp_print_space pp_part)
          ps)
      ppf subs

  let initial b = pattern size (b * 61)
  let shared = fixture ~teardown:G.close G.open_

  (* Whether the device runs copies. *)
  let copies () =
    let t = shared () in
    (G.D.facts t.g).copy_engine <> None

  (* The reference *)

  type t = { bufs : Bytes.t array }

  let make () = { bufs = Array.init buffers (fun b -> Bytes.of_string (initial b)) }

  let overlap (b, o) (b', o') n n' = b = b' && o < o' + n' && o' < o + n

  let conflict p q =
    overlap (p.dst, p.do_) (q.dst, q.do_) p.n q.n
    || overlap (p.src, p.so) (q.dst, q.do_) p.n q.n
    || overlap (p.dst, p.do_) (q.src, q.so) p.n q.n

  (* The result is one: no part copies over its own source. rig orders every
     two parts that conflict. *)
  let determined_one ps =
    List.for_all
      (fun p -> not (overlap (p.src, p.so) (p.dst, p.do_) p.n p.n))
      ps

  let determined _ subs = List.for_all determined_one subs

  let run_one m ps =
    cover "a copy and work in one submission"
      (List.exists (fun p -> p.work) ps && List.exists (fun p -> not p.work) ps);
    cover "parts that conflict"
      (List.exists
         (fun p -> List.exists (fun q -> p != q && conflict p q) ps)
         ps);
    cover "late work" (List.exists (fun p -> p.late) ps);
    List.iter
      (fun p -> Bytes.blit m.bufs.(p.src) p.so m.bufs.(p.dst) p.do_ p.n)
      ps

  let run m subs =
    cover "several values in flight" (List.length subs > 1);
    List.iter (run_one m) subs

  (* The system *)

  type sys = { t : G.t; copies : bool; regions : B.t array }

  let start () =
    let t = shared () in
    {
      t;
      copies = copies ();
      regions = Array.init buffers (fun b -> filled t.d (initial b));
    }

  (* A part's system parts, in order: a late part is a spin, then its copy. *)
  let pieces s p =
    let dst = B.view s.regions.(p.dst) ~first:p.do_ ~length:p.n
    and src = B.view s.regions.(p.src) ~first:p.so ~length:p.n in
    if (not p.work) && s.copies then
      [ copy_part ~dst src ]
    else
      let c = G.copy_words s.t ~dst ~src in
      if not p.late then [ c ]
      else
        let sp = G.spin s.t ~ns:late_ns in
        [ sp; c ]

  (* Submits [ps]'s system parts. *)
  let submit_one s ps = submit s.t.d (List.concat_map (pieces s) ps) ~uses:[]

  (* Submits [subs] back to back, then waits for each value in turn, reading
     the word before each wait: each read is at least the one before and at
     most the last. *)
  let run_sys s subs =
    let first = Rig.submitted s.t.d + 1 in
    let points = List.map (submit_one s) subs in
    let last = Rig.submitted s.t.d in
    let watch seen p =
      let w = Rig.signaled s.t.d in
      at_least int ~msg:"the word" ~than:seen w;
      at_most int ~msg:"the word" ~than:last w;
      Rig.Point.wait p;
      w
    in
    ignore (List.fold_left watch (first - 1) points : int);
    Rig_gpu_support.still ~msg:"the word" int last
      (fun () -> Rig.signaled s.t.d)
      ~ms:1

  (* Every command checks every live buffer. These synchronous reads share a
     landing buffer so they keep its host mapping and allocate no byte arrays. *)
  let readback = fixture (fun () -> (B.create Rig.host size, Bytes.create size))

  let bytes =
    Testable.make ~equal:Bytes.equal
      ~pp:(fun ppf b -> Testable.pp octets ppf (Bytes.to_string b))

  let invariant m s =
    let host, actual = readback () in
    Array.iteri
      (fun b r ->
        B.copy ~src:r ~dst:host;
        B.blit_to_bytes host 0 actual 0 size;
        equal bytes ~msg:(strf "buffer %d" b) m.bufs.(b) actual)
      s.regions

  (* Parts copy whole words at word offsets, as work does. *)
  let parts =
    let open Gen in
    let word x = x land lnot 3 in
    let part =
      let+ work = bool
      and+ late = frequency [ (2, constant false); (1, constant true) ]
      and+ src = int_range 0 (buffers - 1)
      and+ dst = int_range 0 (buffers - 1)
      and+ n = one_of [ int_range 4 64; int_range 4 16384 ]
      and+ so = int_range 0 (size - 16384)
      and+ do_ = int_range 0 (size - 16384) in
      {
        work;
        late = work && late;
        src;
        so = word so;
        dst;
        do_ = word do_;
        n = word n;
      }
    in
    let submission = list ~size:(int_range 0 3) part in
    with_pp pp (list ~size:(int_range 1 4) submission)

  let order = abstract "o" ~invariant

  let commands =
    [
      command "start" (Gen.unit @-> makes order) make start;
      command "submit" ~pre:determined
        (order ^-> parts @-> returns unit)
        run run_sys;
    ]
end

(* The drivers *)

let laws (module G : Gpu) =
  let module O = Order (G) in
  let g = (module G : Gpu) in
  group G.class_
    [
      test "the facts are well formed" (facts g);
      test "a capacity report starts the budget and counts a buffer"
        (capacity g);
      test "make refuses work no queue of the device runs"
        (refusals g);
      prop ~count:30
        "copies through any two memories on copy queues are the identity" trips
        (copies g);
      test "a profile records each copy part with its bytes and span times"
        (profiled_copies g);
      prop ~count:50
        "a copy keeps every byte at any offset and length, in queue order"
        chain (chains g);
      prop ~count:30
        "whatever wrote memory last, the next reader reads that write" accesses
        (readers g);
      prop ~count:10
        "a blit or a fill follows the work before it, and work after it reads \
         it"
        blit_cases (blits g);
      (* Three pieces of the staging memory that Device memory the host does
         not address goes through. *)
      test "a blit or a fill of three staging pieces is ordered as one"
        (fun () -> blits g (Device, (64 lsl 20) + 8));
      prop ~count:100
        "a copy part copies each row of its box into place, and no other byte"
        boxes (edge_boxes g);
      prop ~count:60 "a fill part sets each byte of its row, and no other"
        fills (edge_fills g);
      prop ~count:60 "a fill sets each byte of its view, and no other"
        (Gen.pair memory fills)
        (buffer_fills g);
      test "a fill past 256 KiB sets each byte of its view, and no other"
        (large_fills g);
      test "a value's work starts once every earlier value's completed"
        (device_order g);
      test "a profile around a submission records a span that bounds its work"
        (spans g);
      test
        "spans follow each other across the ring of stamps and any new \
         measure, on either queue"
        (spans_across g);
      test "a span lies within its window as the clock drifts and is measured"
        (spans_after_measure g);
      test "spans after a profile stopped while its work ran lie within theirs"
        (spans_after_stop g);
      test "a value read by nested profiles has one span in both"
        (spans_nested g);
      prop ~count:30
        "a launch writes what its grid and parameters say, and a launch after \
         it reads that"
        geometry (launches_conform g);
      test
        "a launch stores each word that holds a byte of its buffer, into no \
         other buffer"
        (tails g);
      test "a launch of no size along an axis is refused" (empty_launches g);
      test "a device runs 1024 launches of 4 KiB of parameters at once"
        (largest_launches g);
      test
        "a launch gives the parameters, and a submit sets at most the \
         threads, its image states"
        (entry_facts g);
      test "a launch of 8,192 bytes of parameters runs" (wide_params g);
      test "a launch of 64 KiB of parameters to a kernel of 8 KiB runs"
        (extra_params g);
      test "a value's launches start once every earlier value's work completed"
        (launch_order g);
      test "a launch and a copy out read each host write of Mapped memory"
        (mapped_writes g);
      prop ~count:30 "a launch reads what its submission wrote into a workspace"
        launches (workspace g);
      test "an image names its kernels, and bytes no binary are an error"
        (images g);
      test
        "a load behind queued work runs its kernel, and holds no processor \
         where the copy engine copies the code"
        (load_behind_work g);
      test "a close of an idle device leaves the word at the last value"
        (idle_close g);
      test "opens and closes keep a fixed record per open" (open_close g);
      test "a word of the driver's own goes back once, after its stop"
        (own_word g);
      test "sleep returns at once when the word differs from seen"
        (stale_seen g);
      test "sleeps over long work raise no fault, and block" (long_work g);
      test "sleep returns as the word moves while another domain submits"
        (sleep_aside g);
      test "a Ctrl-C in a wait loses nothing, and the next wait reaches it"
        (break_in_wait g);
      test "handed-over work runs with no further call" (runs_alone g);
      test "the driver commits on its own while work is submitted"
        (own_commits g);
      test
        "a failed fill loses the device with a reason, and the word reaches \
         its value"
        (loss g);
      test "work past the hang bound loses the device, which opens again"
        (hung g);
      test
        "a device given up during long work ends its wait, closes and opens \
         again"
        (given_up g);
      test "work that reads a Polled device's write runs after it"
        (polled_waits g);
      test "work that reads another device's write runs after it"
        (device_waits g);
      test "peer is whether map_peer maps Device memory" (peers g);
      test "a device viewing another's Device memory submits after its stop"
        (views_past_stop g);
      test "reaches between two devices answers the same once they close"
        (reaches_closed g);
      stateful ~count:100 ~steps:20
        "values complete in order and the word never moves backwards (sampled)"
        O.commands;
    ]

let gpus : (module Gpu) list =
  [
    (module Rig_metal_support);
    (module Rig_cuda_support);
    (module Rig_nv_support);
    (module Rig_amd_support);
  ]

let () = exit (run "rig_conformance" (List.map laws gpus))
