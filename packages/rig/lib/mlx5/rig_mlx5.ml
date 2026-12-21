(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The driver data of each object follows Linux v6.12's
   include/uapi/rdma/mlx5-abi.h and rdma-core v56.0's providers/mlx5/verbs.c,
   and posting, polling and arming rdma-core's qp.c and cq.c.
   The kernel's side is Linux v6.12's drivers/infiniband/hw/mlx5: main.c
   (contexts and access regions), qp.c and cq.c (the user rings). *)

module A = Rig_mlx5_abi
module D = Defs

let strf = Printf.sprintf
let ( let* ) = Result.bind

external pages : int -> int = "caml_rig_mlx5_pages"
external free : int -> int -> unit = "caml_rig_mlx5_free"
external view : int -> int -> A.buffer = "caml_rig_mlx5_view"
external address : A.buffer -> int = "caml_rig_mlx5_address"

external ring_stub : int -> int -> int -> int -> unit = "caml_rig_mlx5_ring"
[@@noalloc]

external consumed : int -> int -> unit = "caml_rig_mlx5_consumed" [@@noalloc]
external posted : int -> int -> unit = "caml_rig_mlx5_posted" [@@noalloc]

external arm_stub : int -> int -> int -> int -> unit = "caml_rig_mlx5_arm"
[@@noalloc]

external acquire : unit -> unit = "caml_rig_mlx5_acquire" [@@noalloc]

(* Types *)

type memory = Path.memory =
  | Host of A.buffer
  | Dmabuf of { fd : int; offset : int; bytes : int }

type access = Path.access = Local | Remote_write | Remote
type order = Path.order = In_order | Any_order
type address = Path.address = Lid of int | Gid of string

type endpoint = Path.endpoint = {
  qp : int;
  psn : int;
  address : address;
  mtu : int;
}

type kernel_event = Path.kernel_event =
  | Completed of int
  | Cq_error of int
  | Qp_failed of int * string
  | Nic_failed
  | Port_changed of string

type transition = Path.transition =
  | Reset
  | Init of { access : access }
  | Ready_to_receive of {
      peer : endpoint;
      mtu : int;
      gid : int option;
      served : int;
    }
  | Ready_to_send of { psn : int; timeout : int; retries : int; reads : int }

type context = Path.context = {
  answer : string;
  port : [ `Infiniband of int | `Ethernet of (int * string) list ];
  mtu : int;
  reads : int;
  served : int;
  cqes : int;
  message : int;
}

type registered = Path.registered = { handle : int; local : int; remote : int }

type path = Path.t = {
  name : string;
  bus : string;
  page : int;
  context : string -> int -> (context, string) result;
  map : int -> int -> (int, string) result;
  register : access -> order -> memory -> (registered, string) result;
  cq :
    entries:int ->
    tag:int ->
    string ->
    int ->
    (int * (unit -> int) * string, string) result;
  qp :
    cq:int ->
    sends:int ->
    receives:int ->
    tag:int ->
    string ->
    int ->
    (int * int * string, string) result;
  modify : int -> transition -> (unit, string) result;
  destroy : [ `Region | `Cq | `Qp ] -> int -> (unit, string) result;
  wait : int -> kernel_event list;
  reported : unit -> unit;
  close : unit -> unit;
}

(* Memory a ring and its doorbell record live in: the ring's bytes rounded up to
   pages, then a page whose first 8 bytes are the record. *)
type ring = { mem : int; size : int; buf : A.buffer; record : int }

type t = {
  path : path;
  facts : context; (* the port and limits *)
  uar : int array; (* the host address of each system page of registers *)
  per_page : int; (* access regions per system page *)
  register_size : int;
  sends : int; (* the most entries a queue pair's send ring holds *)
  receives : int; (* the most entries its receive ring holds *)
  gid : int option; (* the index of the RoCE v2 identifier queue pairs use *)
  address : address; (* the port's, as peers name it *)
  random : Random.State.t;
  lock : Mutex.t; (* guards [rings], [cqs], [qps], [tags], [random], [held] *)
  closed : bool Atomic.t;
  mutable tags : int;
  mutable rings : ring list; (* mapped *)
  mutable cqs : (int * cq) list; (* by tag *)
  mutable qps : (int * qp) list; (* by tag *)
}

and region = {
  nic : t;
  handle : int;
  lkey : int;
  rkey : int;
  address : int;
  bytes : int;
  access : access;
  mutable gone : (unit, string) result option; (* its deregister's answer *)
}

and cq = {
  c_nic : t;
  c_handle : int;
  c_number : int;
  c_tag : int;
  c_entries : int;
  c_ring : ring;
  mutable count : int; (* completions consumed *)
  sequence : unit -> int; (* the events the path took from the kernel *)
  members : qp list Atomic.t;
  mutable held : int;
      (* entries of its queue pairs, those being made and those [destroy] could
         not destroy included *)
  mutable c_destroyed : (unit, string) result option; (* its destroy's answer *)
}

(* A queue pair's memory holds its receive ring, then its send ring at
   [sends_at], as Linux's drivers/infiniband/hw/mlx5/qp.c places them. *)
and qp = {
  q_nic : t;
  q_cq : cq;
  q_handle : int;
  q_number : int;
  q_tag : int;
  q_entries : int; (* of its send ring *)
  q_receives : int; (* of its receive ring, 0 for none *)
  q_ring : ring;
  sends_at : int;
  register : int; (* the host address of its doorbell register *)
  psn : int;
  posted : int Atomic.t; (* the send ring's producer count *)
  completed : int Atomic.t; (* entries whose slots are free again *)
  received : int Atomic.t; (* the receive ring's producer count *)
  taken : int Atomic.t; (* receives whose slots are free again *)
  mutable rung : int;
  mutable moved : bool; (* once a connect may have changed its state *)
  mutable connected : bool;
  mutable q_destroyed : (unit, string) result option; (* its destroy's answer *)
}

(* Locks

   A NIC's lock counts among the locks its thread holds (rig_hold in
   rig_edge.h), from before its take to after its give, so that a call from a
   signal handler, finaliser or Gc.Memprof callback inside it, of rig's or of
   this library's, is refused as it starts and never waits for the lock its own
   thread holds. Its sections only read and change the NIC's lists, and unmap a
   ring that leaves them. *)

external reraise : exn -> 'a = "%reraise"

(* [take m] takes [m], counted from before the take, so that a signal handler
   that runs inside a contended take sees it held. An exception that ends the
   take gives the count back first, having taken nothing: one a handler
   raised, or the error-checking [Mutex]'s [Sys_error] for a take by the
   thread that holds [m], which only a call that skipped its check makes and
   which raises [Invalid_argument]. *)
let take m =
  Rig_edge_primitive.hold ();
  match Mutex.lock m with
  | () -> ()
  | exception e -> (
      Rig_edge_primitive.unhold ();
      match e with
      | Sys_error why when String.starts_with ~prefix:"Mutex.lock:" why ->
          invalid_arg
            "Rig_mlx5: a lock taken again by the thread that holds it, from a \
             signal handler, finaliser or Gc.Memprof callback"
      | e -> reraise e)

(* Gives [m] back, then its count, with nothing between that allocates or
   polls. *)
let give m =
  Mutex.unlock m;
  Rig_edge_primitive.unhold ()

(* [with_lock nic f] is [f ()] holding [nic]'s lock, taken as the last step
   before the handler and given back as the first step of both exits, where
   nothing allocates or polls, so an exception anywhere in [f], an
   asynchronous one too, leaves the lock free and the count right. *)
let with_lock nic f =
  take nic.lock;
  match f () with
  | x ->
      give nic.lock;
      x
  | exception e ->
      give nic.lock;
      reraise e

(* A function a caller outside rig makes, and that may take a lock, runs as
   [guarded fn f]: inside a lock it raises [Invalid_argument] naming [fn],
   having done nothing, since the call comes from a signal handler,
   finaliser or Gc.Memprof callback inside that lock and would wait for it or
   see its section half done. Otherwise it runs [f] with the thread's signals
   blocked ([rig_mask] and [rig_unmask] in [rig_edge.h]), which only the
   driver's waits unblock. *)
let guarded fn f =
  if Rig_edge_primitive.holds () <> 0 then
    invalid_arg
      ("Rig_mlx5." ^ fn
     ^ ": called from a signal handler, finaliser or Gc.Memprof callback \
        inside a lock of the calling thread's");
  Rig_edge_primitive.mask ();
  match f () with
  | r ->
      Rig_edge_primitive.unmask ();
      r
  | exception e ->
      Rig_edge_primitive.unmask ();
      reraise e

let alive fn nic =
  if Atomic.get nic.closed then
    invalid_arg (strf "Rig_mlx5.%s: %s is closed" fn nic.path.name)

(* The memory of the host regions of every open NIC, reached from here so that a
   NIC the program drops without closing it keeps its memory too: the kernel
   still has it registered, and peers may write it. *)
let kept : (region * A.buffer) list Atomic.t = Atomic.make []

let rec keep change =
  let l = Atomic.get kept in
  if not (Atomic.compare_and_set kept l (change l)) then keep change

let tag nic =
  with_lock nic (fun () ->
      nic.tags <- nic.tags + 1;
      nic.tags)

let round_up n m = (n + m - 1) / m * m
let rec pow2_at_least n k = if k >= n then k else pow2_at_least n (2 * k)

(* [entries ~least n most] is [n] rounded up to a power of two no smaller than
   [least], if that is at most [most]. [n] is checked before it is rounded, so
   that a huge [n] never doubles past [max_int]. *)
let entries ~least n most =
  if n > most then None
  else
    let e = pow2_at_least (max n least) 1 in
    if e > most then None else Some e

(* A ring stays mapped until the kernel says that it holds no object over it, or
   the NIC closes. Linux's drivers/infiniband/hw/mlx5/doorbell.c pins a doorbell
   record's page once per address and file, and keeps it while an object has a
   record there: a new ring mapped at the address of one unmapped too soon would
   have its record in the page pinned before, which the process no longer
   writes, and the NIC would never see its counts. *)
let ring_of nic bytes =
  let page = nic.path.page in
  let size = round_up bytes page + page in
  let mem = pages size in
  if mem < 0 then
    Error (strf "allocating %d bytes of rings: errno %d" size (-mem))
  else begin
    let ring =
      { mem; size; buf = view mem bytes; record = mem + round_up bytes page }
    in
    with_lock nic (fun () -> nic.rings <- ring :: nic.rings);
    Ok ring
  end

let unmap r = free r.mem r.size

(* Unmaps [r], once: it leaves the list and is unmapped with nothing between
   that allocates. *)
let free_ring nic r =
  with_lock nic (fun () ->
      if List.memq r nic.rings then begin
        let rest = List.filter (fun r' -> r' != r) nic.rings in
        nic.rings <- rest;
        unmap r
      end)

(* [made nic ring answer] is [answer], the kernel's to a request for an object
   over [ring], which is freed if the kernel refused. *)
let made nic ring answer =
  if Result.is_error answer then free_ring nic ring;
  answer

(* What an object's destroy or deregister is, from the step before its
   request to the kernel until the kernel's answer is stored: a later call
   answers it and issues no request, whose handle the kernel may have given
   another object since. A constant, so that the store allocates nothing. *)
let cut = Some (Error "an exception ended the first destroy")

(* Driver data *)

let data size fields =
  let b = Bytes.make size '\000' in
  List.iter
    (fun ((at, n), v) ->
      for i = 0 to n - 1 do
        Bytes.set b (at + i) (Char.unsafe_chr ((v lsr (8 * i)) land 0xff))
      done)
    fields;
  Bytes.to_string b

let read s (at, n) =
  if at + n > String.length s then 0
  else
    let v = ref 0 in
    for i = n - 1 downto 0 do
      v := (!v lsl 8) lor Char.code s.[at + i]
    done;
    !v

(* NICs *)

let name nic = nic.path.name
let bus nic = nic.path.bus
let max_message nic = nic.facts.message

let link nic =
  match nic.facts.port with
  | `Infiniband _ -> `Infiniband
  | `Ethernet _ -> `Ethernet

(* A process asks for one access region's shared registers: queue pairs share
   them, and a doorbell, an 8-byte store to an uncached page, needs no register
   of its own. *)
let registers = D.mlx5_non_fp_bfregs_per_uar

(* The identifier RoCE v2 routes by: the first that maps an IPv4 address, else
   the first. *)
let ipv4_mapped (_, g) =
  String.length g = 16
  && String.sub g 0 10 = String.make 10 '\000'
  && String.sub g 10 2 = "\xff\xff"

let port_address = function
  | `Infiniband lid -> Ok (None, Lid lid)
  | `Ethernet [] -> Error "the port has no RoCE v2 global identifier"
  | `Ethernet (first :: _ as gs) ->
      let i, g = Option.value ~default:first (List.find_opt ipv4_mapped gs) in
      Ok (Some i, Gid g)

let make p =
  guarded "make" @@ fun () ->
  let attempt () =
    let module R = D.Ucontext_resp in
    let req =
      data D.Ucontext_req.sizeof
        [
          (D.Ucontext_req.total_num_bfregs, registers);
          (D.Ucontext_req.max_cqe_version, D.mlx5_cqe_version_v0);
          (D.Ucontext_req.lib_caps, D.mlx5_lib_cap_4k_uar);
        ]
    in
    let* facts = p.context req R.sizeof in
    let* gid, address = port_address facts.port in
    let resp = facts.answer in
    (* A kernel that gives no access region size, or no count of regions per
       page, maps one region per page. *)
    let per_page =
      if read resp R.log_uar_size = 0 || read resp R.num_uars_per_page = 0 then
        1
      else read resp R.num_uars_per_page
    in
    let total = read resp R.tot_bfregs in
    let per_sys_page = per_page * registers in
    if total < per_sys_page then
      Error
        (strf "the kernel gave %d doorbell registers, fewer than a page's %d"
           total per_sys_page)
    else
      let rec map_pages i acc =
        if i = total / per_sys_page then Ok (Array.of_list (List.rev acc))
        else
          let* at = p.map (A.Uar.mapping ~page:p.page i) p.page in
          map_pages (i + 1) (at :: acc)
      in
      let* uar = map_pages 0 [] in
      Ok
        {
          path = p;
          facts;
          uar;
          per_page;
          register_size = read resp R.bf_reg_size;
          sends = read resp R.max_send_wqebb;
          receives = read resp R.max_recv_wr;
          gid;
          address;
          random = Random.State.make_self_init ();
          lock = Mutex.create ();
          closed = Atomic.make false;
          tags = 0;
          rings = [];
          cqs = [];
          qps = [];
        }
  in
  match attempt () with
  | Ok _ as r -> r
  | Error e ->
      p.close ();
      Error (strf "%s: %s" p.name e)
  | exception e ->
      p.close ();
      raise e

let close nic =
  guarded "close" @@ fun () ->
  if not (Atomic.exchange nic.closed true) then begin
    let rings, qps = with_lock nic (fun () -> (nic.rings, nic.qps)) in
    (* A child of [fork] holds the NIC's file open, and the kernel keeps its
       objects as long. The NIC moves bytes only through queue pairs, so these
       go whether or not the file's close destroys the rest. *)
    Fun.protect ~finally:nic.path.close (fun () ->
        List.iter (fun (_, q) -> ignore (nic.path.destroy `Qp q.q_handle)) qps);
    List.iter unmap rings;
    keep (List.filter (fun (r, _) -> r.nic != nic))
  end

(* Opening, through Linux's RDMA subsystem *)

let mlx5_driver = "mlx5_core"
let is_mlx5 root name = Uverbs.driver_name root name = Some mlx5_driver

let names_under ~root () =
  let* names = Uverbs.devices root in
  Ok (List.filter (is_mlx5 root) names)

let names () = names_under ~root:"/" ()

let device root name =
  if Uverbs.exists root name then Ok ()
  else Error (strf "%s: no RDMA device of this name" name)

let path ?(root = "/") name =
  guarded "path" @@ fun () ->
  let* () = device root name in
  Uverbs.open_ ~root name

let open_under ~root name =
  guarded "open_" @@ fun () ->
  let* () = device root name in
  let* () =
    if is_mlx5 root name then Ok ()
    else Error (strf "%s: the %s driver does not hold it" name mlx5_driver)
  in
  let* p = Uverbs.open_ ~root name in
  make p

let open_ name = open_under ~root:"/" name

(* Regions *)

module Region = struct
  type nonrec memory = memory =
    | Host of A.buffer
    | Dmabuf of { fd : int; offset : int; bytes : int }

  type nonrec access = access = Local | Remote_write | Remote
  type nonrec order = order = In_order | Any_order

  type t = region

  let register nic access order m =
    guarded "Region.register" @@ fun () ->
    alive "Region.register" nic;
    let address, bytes =
      match m with
      | Host b -> (address b, Bigarray.Array1.dim b)
      | Dmabuf { fd; offset; bytes } ->
          if fd < 0 then
            invalid_arg (strf "Rig_mlx5.Region.register: descriptor %d" fd);
          (offset, bytes)
    in
    if bytes <= 0 || address < 0 then
      invalid_arg
        (strf "Rig_mlx5.Region.register: %d bytes at 0x%x" bytes address);
    let* (g : registered) = nic.path.register access order m in
    let r =
      {
        nic;
        handle = g.handle;
        lkey = g.local;
        rkey = g.remote;
        address;
        bytes;
        access;
        gone = None;
      }
    in
    (match m with Host b -> keep (List.cons (r, b)) | Dmabuf _ -> ());
    Ok r

  (* A region the kernel keeps registered keeps its bigarray: the NIC may still
     write its pages. A later call answers as the first did, so that it never
     says the NIC is done with memory it may still write. *)
  let deregister r =
    guarded "Region.deregister" @@ fun () ->
    alive "Region.deregister" r.nic;
    match r.gone with
    | Some answer -> answer
    | None ->
        r.gone <- cut;
        let answer = r.nic.path.destroy `Region r.handle in
        r.gone <- Some answer;
        (* The kernel may already have reused the handle for another region. *)
        if Result.is_ok answer then keep (List.remove_assq r);
        answer

  let check fn r at n =
    alive ("Region." ^ fn) r.nic;
    if Option.is_some r.gone then
      invalid_arg (strf "Rig_mlx5.Region.%s: deregistered" fn);
    if at < 0 || n < 0 || at > r.bytes || n > r.bytes - at then
      invalid_arg
        (strf "Rig_mlx5.Region.%s: %d bytes at %d of %d" fn n at r.bytes)

  let local r at n : A.Entry.local =
    check "local" r at n;
    { address = r.address + at; bytes = n; key = r.lkey }

  let remote r at : A.Entry.remote =
    check "remote" r at 0;
    if at = r.bytes then
      invalid_arg (strf "Rig_mlx5.Region.remote: offset %d" at);
    if r.access = Local then
      invalid_arg "Rig_mlx5.Region.remote: a local region";
    { address = r.address + at; key = r.rkey }
end

(* Completion queues *)

(* A completion queue or queue pair that calls may use: its NIC open, itself not
   destroyed. *)
let live_cq fn cq =
  alive fn cq.c_nic;
  if Option.is_some cq.c_destroyed then
    invalid_arg (strf "Rig_mlx5.%s: destroyed" fn)

let live_qp fn q =
  alive fn q.q_nic;
  if Option.is_some q.q_destroyed then
    invalid_arg (strf "Rig_mlx5.%s: destroyed" fn)

module Cq = struct
  type t = cq

  (* The consumer count a queue's doorbell record holds is 24 bits wide, and
     rdma-core's providers/mlx5/verbs.c refuses a queue past 2^24 completions,
     whatever the NIC holds. *)
  let counted = 1 lsl 24

  let make nic n =
    guarded "Cq.make" @@ fun () ->
    alive "Cq.make" nic;
    if n < 1 then invalid_arg (strf "Rig_mlx5.Cq.make: %d entries" n);
    let most = min nic.facts.cqes counted in
    let* entries =
      Option.to_result
        ~none:
          (strf "%s: a completion queue holds at most %d completions"
             nic.path.name most)
        (entries ~least:2 n most)
    in
    let* ring = ring_of nic (entries * A.Completion.size) in
    for i = 0 to entries - 1 do
      A.Completion.invalidate ring.buf (i * A.Completion.size)
    done;
    let tag = tag nic in
    let d =
      data D.Create_cq.sizeof
        [
          (D.Create_cq.buf_addr, ring.mem);
          (D.Create_cq.db_addr, ring.record);
          (D.Create_cq.cqe_size, A.Completion.size);
        ]
    in
    let* handle, sequence, resp =
      made nic ring (nic.path.cq ~entries ~tag d D.Create_cq_resp.sizeof)
    in
    let cq =
      {
        c_nic = nic;
        c_handle = handle;
        c_number = read resp D.Create_cq_resp.cqn;
        c_tag = tag;
        c_entries = entries;
        c_ring = ring;
        count = 0;
        sequence;
        members = Atomic.make [];
        held = 0;
        c_destroyed = None;
      }
    in
    with_lock nic (fun () -> nic.cqs <- (tag, cq) :: nic.cqs);
    Ok cq

  (* A completion of entry [index] of [q] frees the slots up to it: the latest
     posted entry with those low 16 bits, which a ring of at most 2^15 entries
     makes the one. Only a poll of the pair's queue raises [completed], one
     at a time, as [count] needs: a store serves, which polls nothing between
     the poll's count and it. *)
  let complete q index =
    let posted = Atomic.get q.posted in
    let last = posted - 1 - ((posted - 1 - index) land 0xffff) in
    if last + 1 > Atomic.get q.completed then Atomic.set q.completed (last + 1)

  (* A completion frees the slots of the ring it names. The receives of a
     queue pair complete in order, so each frees the oldest, as Linux's
     drivers/infiniband/hw/mlx5/cq.c takes them; one of another kind frees
     none. *)
  let free_slots q (c : A.Completion.t) =
    match c.status with
    | Done | Failed { ring = Send; _ } -> complete q c.index
    | Received _ | Failed { ring = Receive; _ } ->
        ignore (Atomic.fetch_and_add q.taken 1 : int)
    | Unexpected _ -> ()

  let rec owner n = function
    | [] -> None
    | q :: rest -> if q.q_number = n then Some q else owner n rest

  let poll cq =
    live_cq "Cq.poll" cq;
    let at = cq.count land (cq.c_entries - 1) * A.Completion.size in
    if
      not
        (A.Completion.owned cq.c_ring.buf at ~count:cq.count
           ~entries:cq.c_entries)
    then None
    else begin
      acquire ();
      let c = A.Completion.read cq.c_ring.buf at in
      let some = Some c and q = owner c.qp (Atomic.get cq.members) in
      (* The completion is consumed and its slots freed with nothing between
         that allocates, so that an exception leaves both or neither. *)
      cq.count <- cq.count + 1;
      consumed (cq.c_ring.record + A.Doorbell.consumed) cq.count;
      (match q with Some q -> free_slots q c | None -> ());
      some
    end

  let arm cq =
    live_cq "Cq.arm" cq;
    let word, number =
      A.Doorbell.arm ~sequence:(cq.sequence ()) ~count:cq.count
        ~cq:cq.c_number
    in
    arm_stub
      (cq.c_ring.record + A.Doorbell.armed)
      (cq.c_nic.uar.(0) + A.Uar.cq_doorbell)
      word number

  (* A later call answers as the first did. *)
  let destroy cq =
    guarded "Cq.destroy" @@ fun () ->
    let nic = cq.c_nic in
    alive "Cq.destroy" nic;
    let answer =
      match cq.c_destroyed with
      | Some answer -> answer
      | None ->
          if Atomic.get cq.members <> [] then
            invalid_arg
              "Rig_mlx5.Cq.destroy: a queue pair of it is not destroyed";
          cq.c_destroyed <- cut;
          let answer = nic.path.destroy `Cq cq.c_handle in
          cq.c_destroyed <- Some answer;
          answer
    in
    (* Made again by each call, so that one an exception ended is finished by
       the next. *)
    with_lock nic (fun () -> nic.cqs <- List.remove_assoc cq.c_tag nic.cqs);
    if Result.is_ok answer then free_ring nic cq.c_ring;
    answer
end

(* Queue pairs *)

module Qp = struct
  type t = qp
  type nonrec address = address = Lid of int | Gid of string

  type nonrec endpoint = endpoint = {
    qp : int;
    psn : int;
    address : address;
    mtu : int;
  }

  (* A queue pair's context gives its send ring's size as a 4-bit log
     ([log_sq_size] of the [qpc] layout in Linux's
     include/linux/mlx5/mlx5_ifc.h), so a ring holds at most 2^15 entries,
     whatever the NIC holds. [room] is the ring's size, which a ring of at
     most 2^15 keeps below 2^16, where the 16-bit producer count of the
     doorbell record and the 16-bit [wqe_counter] of a completion (mlx5dv.h)
     would wrap. *)
  let counted = 1 lsl 15

  (* A peer's request is retried 7 times, each after 4.096 us * 2^timeout: 1.07
     s on InfiniBand, 67 ms on RoCE, where a lost packet is likelier and a
     switch's buffers shorter. *)
  let retries = 7
  let timeout = function `Infiniband _ -> 18 | `Ethernet _ -> 14

  (* A receive ring takes at least one basic block, so at least 4 receives,
     as rdma-core's providers/mlx5/verbs.c sizes it. Its context gives its
     size as a 4-bit log, as the send ring's, so it too holds at most
     [counted], and its entries' size as the log [rq_wqe_shift]. *)
  let least_receives = A.Entry.size / A.Receive.size

  let rec log2 n = if n <= 1 then 0 else 1 + log2 (n / 2)

  let make cq ~receives n =
    guarded "Qp.make" @@ fun () ->
    let nic = cq.c_nic in
    live_cq "Qp.make" cq;
    if n < 1 then invalid_arg (strf "Rig_mlx5.Qp.make: %d entries" n);
    if receives < 0 then
      invalid_arg (strf "Rig_mlx5.Qp.make: %d receives" receives);
    let most = min nic.receives counted in
    let* receives =
      if receives = 0 then Ok 0
      else
        Option.to_result
          ~none:
            (strf "%s: a queue pair holds at most %d receives" nic.path.name
               most)
          (entries ~least:least_receives receives most)
    in
    let most = min nic.sends counted in
    let* entries =
      Option.to_result
        ~none:
          (strf "%s: a queue pair holds at most %d entries" nic.path.name most)
        (entries ~least:1 n most)
    in
    let held = entries + receives in
    let reserve () =
      if cq.held + held > cq.c_entries then
        invalid_arg
          (strf "Rig_mlx5.Qp.make: %d entries beside %d, past the queue's %d"
             held cq.held cq.c_entries);
      cq.held <- cq.held + held
    and back () = cq.held <- cq.held - held in
    let sends_at = receives * A.Receive.size in
    let attempt () =
      let* ring = ring_of nic (sends_at + (entries * A.Entry.size)) in
      let tag = tag nic in
      let d =
        data D.Create_qp.sizeof
          [
            (D.Create_qp.buf_addr, ring.mem);
            (D.Create_qp.db_addr, ring.record);
            (D.Create_qp.sq_wqe_count, entries);
            (D.Create_qp.rq_wqe_count, receives);
            ( D.Create_qp.rq_wqe_shift,
              if receives = 0 then 0 else log2 A.Receive.size );
            (D.Create_qp.uidx, D.mlx5_ib_default_uidx);
          ]
      in
      let* handle, number, resp =
        made nic ring
          (nic.path.qp ~cq:cq.c_handle ~sends:entries ~receives ~tag d
             D.Create_qp_resp.sizeof)
      in
      let page, at =
        A.Uar.register ~per_page:nic.per_page ~size:nic.register_size
          (read resp D.Create_qp_resp.bfreg_index)
      in
      if page >= Array.length nic.uar then begin
        let kept =
          match nic.path.destroy `Qp handle with
          | Ok () ->
              free_ring nic ring;
              ""
          | Error e -> ", and " ^ e
        in
        Error
          (strf "the kernel gave a doorbell register on page %d, unmapped%s"
             page kept)
      end
      else
        let psn =
          with_lock nic (fun () -> Random.State.bits nic.random land 0xff_ffff)
        in
        let q =
          {
            q_nic = nic;
            q_cq = cq;
            q_handle = handle;
            q_number = number;
            q_tag = tag;
            q_entries = entries;
            q_receives = receives;
            q_ring = ring;
            sends_at;
            register = nic.uar.(page) + at;
            psn;
            posted = Atomic.make 0;
            completed = Atomic.make 0;
            received = Atomic.make 0;
            taken = Atomic.make 0;
            rung = 0;
            moved = false;
            connected = false;
            q_destroyed = None;
          }
        in
        (* Published by two stores with nothing between that allocates, the
           last step before the return. *)
        let ok = Ok q in
        with_lock nic (fun () ->
            let qps = (tag, q) :: nic.qps
            and members = q :: Atomic.get cq.members in
            nic.qps <- qps;
            Atomic.set cq.members members);
        ok
    in
    (* The queue's room is taken before the kernel makes the pair, so that makes
       at once never hold more than the queue, and given back unless the pair is
       published: by any exception, since a pair it leaves unpublished was never
       connected and completes nothing. The step after the take is the
       handler's, and nothing allocates in the give-back's section. *)
    with_lock nic reserve;
    match attempt () with
    | Ok _ as r -> r
    | Error _ as e ->
        with_lock nic back;
        e
    | exception e ->
        with_lock nic back;
        reraise e

  let number q =
    live_qp "Qp.number" q;
    q.q_number

  let endpoint q =
    live_qp "Qp.endpoint" q;
    let nic = q.q_nic in
    { qp = q.q_number; psn = q.psn; address = nic.address; mtu = nic.facts.mtu }

  let connect q access (e : endpoint) =
    guarded "Qp.connect" @@ fun () ->
    let nic = q.q_nic in
    live_qp "Qp.connect" q;
    if q.connected then invalid_arg "Rig_mlx5.Qp.connect: connected";
    (match (nic.facts.port, e.address) with
    | `Ethernet _, Gid g when String.length g <> 16 ->
        invalid_arg
          (strf "Rig_mlx5.Qp.connect: a global identifier of %d bytes"
             (String.length g))
    | `Infiniband _, Lid _ | `Ethernet _, Gid _ -> ()
    | _ -> invalid_arg "Rig_mlx5.Qp.connect: an address of another link layer");
    let p = nic.path and f = nic.facts in
    let steps =
      [
        Init { access };
        Ready_to_receive
          { peer = e; mtu = min f.mtu e.mtu; gid = nic.gid; served = f.served };
        Ready_to_send
          { psn = q.psn; timeout = timeout f.port; retries; reads = f.reads };
      ]
    in
    (* A connect that an error or an exception ended may have left the pair
       initialised or ready to receive, from which no initialisation goes: the
       next starts from reset. [moved] is stored before the first change. *)
    let steps = if q.moved then Reset :: steps else steps in
    q.moved <- true;
    let* () =
      List.fold_left
        (fun r t -> Result.bind r (fun () -> p.modify q.q_handle t))
        (Ok ()) steps
    in
    q.connected <- true;
    Ok ()

  let room q (ring : A.ring) =
    live_qp "Qp.room" q;
    match ring with
    | Send -> q.q_entries - (Atomic.get q.posted - Atomic.get q.completed)
    | Receive -> q.q_receives - (Atomic.get q.received - Atomic.get q.taken)

  let length (e : A.Entry.t) =
    match e.op with
    | Write { src = l; _ } | Read { dst = l; _ } | Send { src = l } -> l.bytes
    | Write_inline { data; _ } -> String.length data

  let post q e =
    live_qp "Qp.post" q;
    if not q.connected then invalid_arg "Rig_mlx5.Qp.post: not connected";
    if room q Send = 0 then invalid_arg "Rig_mlx5.Qp.post: the ring is full";
    if length e > q.q_nic.facts.message then
      invalid_arg
        (strf "Rig_mlx5.Qp.post: %d bytes, more than the port's %d" (length e)
           q.q_nic.facts.message);
    let index = Atomic.get q.posted in
    A.Entry.write q.q_ring.buf
      (q.sends_at + (index land (q.q_entries - 1) * A.Entry.size))
      ~qp:q.q_number ~index e;
    Atomic.set q.posted (index + 1)

  (* The receive is the NIC's once the record counts it, which the NIC reads
     as a message arrives: no register is rung, as rdma-core's
     providers/mlx5/qp.c posts receives. *)
  let receive q l =
    live_qp "Qp.receive" q;
    if not q.connected then invalid_arg "Rig_mlx5.Qp.receive: not connected";
    if q.q_receives = 0 then
      invalid_arg "Rig_mlx5.Qp.receive: the queue pair has no receive ring";
    if room q Receive = 0 then
      invalid_arg "Rig_mlx5.Qp.receive: the ring is full";
    let index = Atomic.get q.received in
    A.Receive.write q.q_ring.buf
      (index land (q.q_receives - 1) * A.Receive.size)
      l;
    Atomic.set q.received (index + 1);
    posted (q.q_ring.record + A.Doorbell.receive) (index + 1)

  let ring q =
    live_qp "Qp.ring" q;
    let posted = Atomic.get q.posted in
    if posted <> q.rung then begin
      let last = (posted - 1) land (q.q_entries - 1) in
      ring_stub
        (q.q_ring.record + A.Doorbell.send)
        posted q.register
        (q.q_ring.mem + q.sends_at + (last * A.Entry.size));
      q.rung <- posted
    end

  (* A queue pair the kernel keeps may still complete its entries, so they keep
     their room in its queue, and it stays listed for the NIC's close. *)
  let destroy q =
    guarded "Qp.destroy" @@ fun () ->
    let nic = q.q_nic in
    alive "Qp.destroy" nic;
    let answer =
      match q.q_destroyed with
      | Some answer -> answer
      | None ->
          q.q_destroyed <- cut;
          let answer = nic.path.destroy `Qp q.q_handle in
          q.q_destroyed <- Some answer;
          answer
    in
    (* The pair leaves the lists, and its room the queue, by stores with
       nothing between that allocates, once: it is listed in [members] until
       then. Each call makes it, so that one an exception ended is finished
       by the next. *)
    with_lock nic (fun () ->
        let members = Atomic.get q.q_cq.members in
        if List.memq q members then begin
          let qps = List.remove_assoc q.q_tag nic.qps
          and rest = List.filter (fun m -> m != q) members in
          if Result.is_ok answer then begin
            nic.qps <- qps;
            q.q_cq.held <- q.q_cq.held - q.q_entries - q.q_receives
          end;
          Atomic.set q.q_cq.members rest
        end);
    if Result.is_ok answer then free_ring nic q.q_ring;
    answer
end

(* Events *)

type event = Completion of Cq.t | Failure of string | Port of string

let wait nic ~ms =
  guarded "wait" @@ fun () ->
  alive "wait" nic;
  if ms < 0 then invalid_arg (strf "Rig_mlx5.wait: %d ms" ms);
  let find tags tag = with_lock nic (fun () -> List.assoc_opt tag (tags ())) in
  let qp_name tag =
    match find (fun () -> nic.qps) tag with
    | Some q -> strf "queue pair 0x%x" q.q_number
    | None -> "a destroyed queue pair"
  in
  let event = function
    | Completed tag -> (
        match find (fun () -> nic.cqs) tag with
        | Some c -> Some (Completion c)
        | None -> None)
    | Cq_error tag ->
        let what =
          match find (fun () -> nic.cqs) tag with
          | Some c -> strf "completion queue 0x%x" c.c_number
          | None -> "a destroyed completion queue"
        in
        Some (Failure (strf "%s: %s overflowed" nic.path.name what))
    | Qp_failed (tag, kind) ->
        Some (Failure (strf "%s: %s: %s" nic.path.name (qp_name tag) kind))
    | Nic_failed -> Some (Failure (strf "%s: the NIC failed" nic.path.name))
    | Port_changed s -> Some (Port (strf "%s: port 1 %s" nic.path.name s))
  in
  (* The kernel may report only events of objects since destroyed: the wait goes
     on until one of the NIC's, or the end of its time. The path keeps the
     events until [reported], the last step before the return, so an
     exception anywhere before leaves them to the next wait. *)
  let now = Rig_clock.now () in
  (* [now] plus [ms] saturates: an [ms] near [max_int] would wrap and end the
     wait at once. *)
  let deadline =
    if ms > (max_int - now) / 1_000_000 then max_int else now + (ms * 1_000_000)
  in
  let rec go () =
    let left = deadline - Rig_clock.now () in
    let left = if left <= 0 then 0 else ((left - 1) / 1_000_000) + 1 in
    match List.filter_map event (nic.path.wait left) with
    | [] when left > 0 ->
        nic.path.reported ();
        go ()
    | events ->
        nic.path.reported ();
        events
  in
  go ()
