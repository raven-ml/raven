(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A function opened through VFIO, and the container that maps system memory for
   it behind an IOMMU. VFIO's requests raise Unix.Unix_error with their errno
   when refused, ENOSYS without Linux. *)

let strf = Printf.sprintf

(* The IOMMU models. *)
type model = Type1v2 | No_iommu

(* The regions of a function. *)
type region = Bar of int | Config
type fd = Unix.file_descr

external api_version : unit -> int = "caml_rig_pci_vfio_api_version"
external version : fd -> int = "caml_rig_pci_vfio_version"
external supports : fd -> model -> bool = "caml_rig_pci_vfio_supports"
external set_iommu : fd -> model -> unit = "caml_rig_pci_vfio_set_iommu"
external viable : fd -> bool = "caml_rig_pci_vfio_viable"
external set_container : fd -> fd -> unit = "caml_rig_pci_vfio_set_container"
external device_fd : fd -> string -> fd = "caml_rig_pci_vfio_open_device"

(* [region fd r] is [r]'s size, its offset in the function's file, whether it
   maps, and [Some areas] if only those [(offset, bytes)] parts of it map. *)
external region : fd -> region -> int * int * bool * (int * int) list option
  = "caml_rig_pci_vfio_region"

(* [msi device efd] routes the function's first MSI vector to [efd]. *)
external msi : fd -> fd -> unit = "caml_rig_pci_vfio_msi"
external reset : fd -> unit = "caml_rig_pci_vfio_reset"

(* [iommu container] is the page sizes the IOMMU maps as a bitmap, 0 if it does
   not say, and the [(first, last)] device address ranges it maps, [[]] if it
   does not say. *)
external iommu : fd -> int * (int * int) list = "caml_rig_pci_vfio_iommu"

(* [map container va iova n] maps, readable and writable, the [n] bytes at [va]
   at the device address [iova]; the kernel pins them. *)
external map : fd -> int -> int -> int -> unit = "caml_rig_pci_vfio_map"
external unmap : fd -> int -> int -> unit = "caml_rig_pci_vfio_unmap"
external eventfd : unit -> fd = "caml_rig_pci_eventfd"
external wait : fd -> int -> bool = "caml_rig_pci_wait"

(* The longest wait poll takes, in milliseconds: an int's. A negative one would
   wait without bound. *)
let most_ms = 0x7fff_ffff
let wait efd ms = wait efd (Int.min ms most_ms)

(* Opening the function may reset it, which takes up to seconds. A name with a
   NUL byte names no function: the kernel would read a shorter one. *)
let open_device group bus : fd =
  if String.contains bus '\000' then
    raise (Unix.Unix_error (ENODEV, "ioctl", bus));
  device_fd group bus

let page = Sysmem.page
let round_page n = (n + page - 1) / page * page

(* Descriptors *)

(* A take opens at most six descriptors: physically, its configuration file
   and its lock, and through no-IOMMU VFIO the group, the container, the
   function and the eventfd. *)
let most_fds = 6

(* The first [n] of [slots], in the order they opened. *)
type fds = { slots : fd array; mutable n : int }

let fds () = { slots = Array.make most_fds Unix.stdin; n = 0 }

(* Allocates nothing, so that a descriptor recorded as the step after its
   open is never lost to an exception. *)
let opened r fd =
  if r.n = most_fds then invalid_arg "Vfio.opened: more than six descriptors";
  Array.unsafe_set r.slots r.n fd;
  r.n <- r.n + 1

(* Each descriptor is dropped as its close returns, with nothing between
   that allocates or polls, so that a close called again after an exception
   closes the rest and none twice: their numbers may be files opened since.
   Linux frees a descriptor whatever its close answers, but for EBADF, which a
   descriptor that was not open gives, and only a bug of this library's
   closes such a one (close(2), NOTES). *)
let rec close_fds r =
  if r.n > 0 then
    let fd = Array.unsafe_get r.slots (r.n - 1) in
    match Unix.close fd with
    | () ->
        r.n <- r.n - 1;
        close_fds r
    | exception (Unix.Unix_error (EBADF, _, _) as e) ->
        r.n <- r.n - 1;
        Fail.bug "closing a descriptor of a take" (fun () -> raise e)
    | exception Unix.Unix_error _ ->
        r.n <- r.n - 1;
        close_fds r

(* Closes the descriptor opened last. *)
let close_last r =
  let fd = Array.unsafe_get r.slots (r.n - 1) in
  r.n <- r.n - 1;
  try Unix.close fd with Unix.Unix_error _ -> ()

let last r = Array.unsafe_get r.slots (r.n - 1)

(* Messages *)

(* Opens the VFIO file [file] of [bus], naming the step that grants it. *)
let open_file bus file =
  match Unix.openfile file [ O_RDWR; O_CLOEXEC ] 0 with
  | fd -> fd
  | exception Unix.Unix_error (((EACCES | EPERM) as e), _, _) ->
      Fail.fail
        "opening %s: %s; give the user the file with a udev rule, or run as \
         root; a no-IOMMU group also needs CAP_SYS_RAWIO"
        file (Unix.error_message e)
  | exception Unix.Unix_error (ENOENT, _, _) ->
      Fail.fail "%s does not exist; bind %s to vfio-pci" file bus
  | exception Unix.Unix_error (EBUSY, _, _) ->
      Fail.fail "%s is open in another process; find it: lsof %s" file file
  | exception Unix.Unix_error (e, _, _) ->
      Fail.fail "opening %s: %s" file (Unix.error_message e)

(* VFIO takes an IOMMU group whole: every function of it bound to vfio-pci or to
   a driver VFIO accepts. *)
let not_viable files bus g =
  match Sysfs.group_holders files g with
  | [] -> strf "IOMMU group %s of %s is not viable" g bus
  | held ->
      strf
        "IOMMU group %s of %s also holds %s, bound to other drivers; VFIO \
         takes a group whole: bind each to vfio-pci"
        g bus
        (String.concat ", " (List.map (fun (f, d) -> strf "%s (%s)" f d) held))

(* Opening *)

(* [bus]'s group file for the model [m], its descriptor on [fds] as it opens,
   closed unless the group is viable. *)
let open_group files fds bus m =
  let g =
    match Sysfs.group files bus with
    | Some g -> g
    | None -> Fail.fail "%s is bound to vfio-pci but in no IOMMU group" bus
  in
  let file =
    match m with
    | Type1v2 -> Sysfs.vfio_file files g
    | No_iommu -> Sysfs.noiommu_file files g
  in
  (* VFIO's own file first: without it no group of the machine opens. *)
  let vfio = Sysfs.vfio_file files "vfio" in
  if not (Sys.file_exists vfio) then
    Fail.fail "%s does not exist; bind %s to vfio-pci" vfio bus;
  opened fds (open_file bus file);
  let group = last fds in
  let status = "reading the status of " ^ file in
  match Fail.step status (fun () -> viable group) with
  | true -> file
  | false ->
      close_last fds;
      Fail.fail "%s" (not_viable files bus g)
  | exception e ->
      close_last fds;
      raise e

(* A new container with the model [m] that holds [group], open at [file]. *)
let new_container files bus file group m =
  let container = open_file bus (Sysfs.vfio_file files "vfio") in
  match
    let v =
      Fail.step "checking VFIO's API version" (fun () -> version container)
    in
    if v <> api_version () then
      Fail.fail "VFIO speaks API version %d, expected %d" v (api_version ());
    if
      not
        (Fail.step "checking VFIO's IOMMU models" (fun () ->
             supports container m))
    then
      Fail.fail "%s"
        (match m with
        | No_iommu ->
            "VFIO is not in its no-IOMMU mode; turn it on: echo 1 | sudo tee \
             /sys/module/vfio/parameters/enable_unsafe_noiommu_mode"
        | Type1v2 ->
            "VFIO has no type 1 IOMMU; load it: sudo modprobe \
             vfio_iommu_type1");
    Fail.step
      ("attaching " ^ file ^ " to a VFIO container")
      (fun () -> set_container group container);
    (* Linux attaches a group to an IOMMU only where the IOMMU also remaps the
       function's interrupts, so that it cannot raise another's. *)
    match set_iommu container m with
    | () -> ()
    | exception Unix.Unix_error (EPERM, _, _) when m = Type1v2 ->
        Fail.fail
          "the IOMMU of %s does not remap interrupts, so Linux refuses it to \
           VFIO; enable interrupt remapping in the firmware settings, or \
           accept the risk: echo 1 | sudo tee \
           /sys/module/vfio_iommu_type1/parameters/allow_unsafe_interrupts"
          bus
    | exception Unix.Unix_error (e, _, _) ->
        Fail.fail "attaching %s to a VFIO container: %s" file
          (Unix.error_message e)
  with
  | () -> container
  | exception e ->
      Unix.close container;
      raise e

(* The function [bus] of [group], whose first MSI vector goes to a new eventfd:
   their descriptors, each on [fds] as it opens. *)
let open_device fds bus group =
  let what = "opening " ^ bus ^ " through VFIO" in
  opened fds (Fail.step what (fun () -> open_device group bus));
  let device = last fds in
  opened fds (Fail.step "creating an eventfd" eventfd);
  let efd = last fds in
  Fail.step ("routing the interrupt of " ^ bus) (fun () -> msi device efd);
  (device, efd)

(* Opens [bus]'s group in a container of its own with the IOMMU model [m], then
   the function, whose first MSI vector goes to an eventfd. Each descriptor goes
   on [fds] as it opens. Is the container, the function's descriptor and the
   eventfd. *)
let open_function files fds bus m =
  let file = open_group files fds bus m in
  let group = last fds in
  opened fds (new_container files bus file group m);
  let container = last fds in
  let device, efd = open_device fds bus group in
  (container, device, efd)

(* The offset of BAR [i] in [device]'s file, if VFIO maps its [n] bytes from
   [off]. The parts of a BAR it maps are whole pages, so the pages that hold
   those bytes map too. *)
let bar_offset bus device i off n =
  let size, offset, mappable, areas =
    Fail.step (strf "reading region %d of %s" i bus) (fun () ->
        region device (Bar i))
  in
  let inside (o, k) = off >= o && off + n <= o + k in
  if (not mappable) || off + n > size then
    Fail.fail "VFIO does not map BAR %d of %s" i bus;
  (match areas with
  | Some areas when not (List.exists inside areas) ->
      Fail.fail "VFIO maps parts of BAR %d of %s, and none holds [0x%x, 0x%x)" i
        bus off (off + n)
  | _ -> ());
  offset

let config_offset bus device =
  let _, offset, _, _ =
    Fail.step ("reading the configuration space of " ^ bus) (fun () ->
        region device Config)
  in
  offset

(* Containers *)

(* Device addresses behind an IOMMU are taken from 4 GiB up to 2^44. 44 bits is
   the narrowest DMA mask Linux gives a function this library drives: amdgpu's
   for GC 11 and GC 12.0 (gmc_v11_0.c, gmc_v12_0.c), where GC 9.4.2 and later
   take 48 (gmc_v9_0.c), GC 12.1 52, NVIDIA's GPUs 47 from Turing to Ada and 52
   from Hopper (open-gpu-kernel-modules' hwproject.h,
   NV_CHIP_EXTENDED_SYSTEM_PHYSICAL_ADDRESS_BITS), and mlx5 and bnxt 64. An
   address a device truncates to 32 bits falls below 4 GiB, where nothing is
   mapped, and faults. The window is the largest part of that range the IOMMU
   maps. *)
let iova_low = 1 lsl 32
let iova_high = 1 lsl 44

(* The window of an IOMMU that maps pages of [page_sizes], a bitmap, at the
   [(first, last)] device address ranges, all of them if [[]]: [(base, n)]. *)
let window bus page_sizes ranges =
  let smallest = page_sizes land -page_sizes in
  if smallest > page then
    Fail.fail
      "the IOMMU of %s maps no page smaller than %d bytes, and system pages \
       are %d bytes"
      bus smallest page;
  let ranges = if ranges = [] then [ (0, max_int) ] else ranges in
  let piece (first, last) =
    let a = round_page (Int.min iova_high (Int.max first iova_low)) in
    let b =
      if last >= iova_high - 1 then iova_high else (last + 1) / page * page
    in
    if a < b then Some (a, b - a) else None
  in
  let best acc (a, n) =
    match acc with Some (_, m) when m >= n -> acc | _ -> Some (a, n)
  in
  match List.fold_left best None (List.filter_map piece ranges) with
  | None ->
      Fail.fail
        "the IOMMU of %s maps no device addresses between 4 GiB and 16 TiB"
        bus
  | Some w -> w

let iova bus fd =
  let page_sizes, ranges =
    Fail.step ("reading the IOMMU of " ^ bus) (fun () -> iommu fd)
  in
  window bus page_sizes ranges

(* VFIO's container is an IOMMU's address space, which several groups may
   share: one container per machine holds every function the process takes
   behind an IOMMU there, so that system memory several of them reach maps,
   pins and counts once. A group that a container refuses, such as one behind
   another IOMMU, or whose IOMMU leaves out part of the container's window,
   joins the next container that takes it, or one of its own. Mappings are
   counted by their (address, bytes), as Function counts pins, because DMA
   memory and a pin may be the same pair, for one function or several. Each
   function counts its own maps of each pair, so that its release gives back
   exactly those: the count of a pair is the sum of its functions'. *)

(* A container's mapping of a pair: its device addresses, [-1] until taken,
   whether the kernel mapped it, and its functions' counts. A mapping is
   bound before its addresses are taken, and they before the map, and each
   step is recorded with nothing between it and its record that allocates or
   polls, so that an exception between steps leaves a mapping no count holds,
   which the next map of the pair makes anew. *)
type mapping = {
  mutable iova : int;
  mutable mapped : bool;
  mutable count : int;
}

(* A function's count of its maps of one pair. *)
type tally = { mutable held : int }

type container = {
  fd : fd;
  window : int * int; (* its device addresses: (base, n) *)
  iova : Tlsf.t; (* under [mutex] *)
  maps : mapping Tables.Range.t;
  mutex : Lock.t;
  pid : int; (* the process that opened it *)
  mutable users : int; (* the functions it holds, under [containers_lock] *)
  mutable closed : bool; (* once its last function is released *)
}

(* A function behind an IOMMU, in its container. *)
type t = {
  c : container;
  bus : string;
  device : fd;
  tallies : tally Tables.Range.t; (* under [c.mutex] *)
  mutable released : bool;
  mutable left : bool; (* once [close] left the container *)
}

(* The containers, with the root of their machine's files. A child of fork
   inherits the list and the parent's descriptors, which share their IOMMU
   address space with the parent's: it joins only containers it opened. *)
let containers : (string * container) list ref = ref []
let containers_lock = Lock.create ()

let container files bus fd =
  match iova bus fd with
  | (base, n) as window ->
      let c =
        {
          fd;
          window;
          iova = Tlsf.create ~base n;
          maps = Tables.Range.create 64;
          mutex = Lock.create ();
          pid = Unix.getpid ();
          users = 0;
          closed = false;
        }
      in
      containers := (Sysfs.root files, c) :: !containers;
      c
  | exception e ->
      Unix.close fd;
      raise e

(* Whether [c]'s IOMMU still maps the whole of [c]'s window: a group joining
   it leaves out the device addresses its own IOMMU does not map, and Linux
   refuses the join only where they hold a mapping already. *)
let keeps bus c =
  match iommu c.fd with
  | page_sizes, ranges ->
      let base, n = window bus page_sizes ranges in
      let b, m = c.window in
      base <= b && b + m <= base + n
  | exception (Unix.Unix_error _ | Fail.Failed _) -> false

(* The container of [bus]'s group, open at [file], with a count for the
   function: the first of the machine's that this process opened, takes the
   group and keeps its window, or a new one. The group's descriptor is the
   last of [fds]: a group taken out again by closing its file opens anew. *)
let join files fds bus file =
  let root = Sysfs.root files and pid = Unix.getpid () in
  let reopen () =
    close_last fds;
    opened fds (open_file bus file)
  in
  let rec next = function
    | [] -> container files bus (new_container files bus file (last fds) Type1v2)
    | c :: rest -> (
        match set_container (last fds) c.fd with
        | exception Unix.Unix_error _ -> next rest
        | () when keeps bus c -> c
        | () ->
            reopen ();
            next rest)
  in
  let mine (r, c) = if r = root && c.pid = pid then Some c else None in
  let c = next (List.filter_map mine !containers) in
  c.users <- c.users + 1;
  c

(* Drops a count of [c]'s functions, closing it with the last, which removes
   every mapping it holds. It leaves the list before it is marked closed, so
   that no take joins a closed container, whose descriptor's number another
   file may have taken. The count drops last, with nothing between the close
   and it that allocates or polls, so that a leave an exception ended is made
   again whole and closes the descriptor once. Linux frees a descriptor
   whatever its close answers, but for EBADF, which a descriptor that was not
   open gives (close(2), NOTES): [leave] is [false] then, which only a bug of
   this library's makes. *)
let leave c =
  Lock.protect containers_lock @@ fun () ->
  if c.users = 1 then begin
    containers := List.filter (fun (_, c') -> c' != c) !containers;
    Lock.protect c.mutex (fun () -> c.closed <- true);
    let open_ =
      match Unix.close c.fd with
      | () -> true
      | exception Unix.Unix_error (EBADF, _, _) -> false
      | exception Unix.Unix_error _ -> true
    in
    c.users <- 0;
    open_
  end
  else begin
    c.users <- c.users - 1;
    true
  end

let bad_close () =
  Fail.bug "closing a VFIO container" (fun () ->
      raise (Unix.Unix_error (EBADF, "close", "")))

(* Opens [bus] behind its IOMMU, its descriptors but its container's on [fds]
   as each opens: the group, the function and the eventfd its interrupts
   signal. *)
let open_ files fds bus =
  let file = open_group files fds bus Type1v2 in
  let c = Lock.protect containers_lock (fun () -> join files fds bus file) in
  match
    let device, efd = open_device fds bus (last fds) in
    ( {
        c;
        bus;
        device;
        tallies = Tables.Range.create 16;
        released = false;
        left = false;
      },
      efd )
  with
  | r -> r
  | exception e ->
      if not (leave c) then bad_close ();
      raise e

let give_back c iova =
  if not (Tlsf.free c.iova iova) then
    invalid_arg (strf "Vfio: no device addresses at 0x%x" iova)

(* A mapping is aligned to the largest power of two not above its size, from
   a page, so that the IOMMU maps large ranges with large pages. *)
let alignment n =
  let rec go b = if b > n / 2 then b else go (b * 2) in
  Int.max page (go 1)

(* [table]'s binding of [k], made by [make] if missing. *)
let bound table k make =
  match Tables.Range.find table k with
  | v -> v
  | exception Not_found ->
      let v = make () in
      Tables.Range.replace table k v;
      v

(* Takes off [c] the mapping [m] of the [n] bytes at [a] that no function
   counts any more: its binding first, so that an exception after leaves no
   binding a later map would count for device addresses the IOMMU no longer
   maps, only a leak. A closed container has unmapped it already. *)
let drop bus c a n (m : mapping) =
  Tables.Range.remove c.maps (a, n);
  if m.mapped && not c.closed then
    Fail.bug (strf "unmapping %d bytes for %s" n bus) (fun () ->
        unmap c.fd m.iova n);
  if m.iova >= 0 then give_back c m.iova

(* Device addresses and a map for the pair of [m], which no map made or one
   an exception cut before its record. A cut map the kernel made is unmapped
   first, which unmaps nothing where it made none. *)
let make_mapping bus c ~below a n (m : mapping) =
  if m.iova >= 0 then begin
    (try unmap c.fd m.iova n with Unix.Unix_error _ -> ());
    m.mapped <- false;
    give_back c m.iova;
    m.iova <- -1
  end;
  (match Tlsf.alloc ~align:(alignment n) ~below c.iova n with
  | Some iova -> m.iova <- iova
  | None -> ());
  if m.iova < 0 then false
  else
    match map c.fd a m.iova n with
    | () ->
        m.mapped <- true;
        true
    (* Mapping memory pins it: the kernel counts the pinned bytes against the
       process's locked-memory limit (ENOMEM) and the mapping against the
       container's dma_entry_limit (ENOSPC). *)
    | exception Unix.Unix_error ((ENOMEM | ENOSPC), _, _) -> false
    | exception Unix.Unix_error (e, _, _) ->
        drop bus c a n m;
        Fail.fail "mapping %d bytes for %s: %s" n bus (Unix.error_message e)

(* The device address at which [t]'s container maps the [n] bytes at [a],
   ending at or below [below], mapping them for the first count, or [-1]. A
   mapping another function made past [below] serves none. [t]'s tally and
   the mapping's count change together, and the answer is unboxed: nothing
   after the count allocates, so a caller learns of a count by its answer
   alone. *)
let map_dma fn bus t ~below a n =
  let c = t.c in
  Lock.protect c.mutex @@ fun () ->
  if t.released then Fail.err_released fn bus;
  let k = bound t.tallies (a, n) (fun () -> { held = 0 }) in
  let m =
    bound c.maps (a, n) (fun () -> { iova = -1; mapped = false; count = 0 })
  in
  if m.count > 0 && m.iova > below - n then -1
  else if m.count = 0 && not (make_mapping bus c ~below a n m) then begin
    drop bus c a n m;
    -1
  end
  else begin
    m.count <- m.count + 1;
    k.held <- k.held + 1;
    m.iova
  end

(* Drops [k] of [t]'s maps of the pair, unmapping it with the last count.
   [c.mutex] is held. *)
let uncount bus t (a, n) tally k =
  let c = t.c in
  match Tables.Range.find c.maps (a, n) with
  | exception Not_found -> ()
  | m ->
      tally.held <- tally.held - k;
      m.count <- m.count - k;
      if tally.held = 0 then Tables.Range.remove t.tallies (a, n);
      if m.count = 0 then drop bus c a n m

let unmap_dma bus t a n =
  Lock.protect t.c.mutex @@ fun () ->
  match Tables.Range.find t.tallies (a, n) with
  | exception Not_found -> ()
  | tally -> if tally.held > 0 then uncount bus t (a, n) tally 1

let device t = t.device

(* [left] is recorded as [leave] returns, and the bug it reports raised
   after. *)
(* [t] gives back its maps first, each pair as one step, so that a close an
   exception ended gives back the rest when called again. *)
let close t =
  Lock.protect t.c.mutex (fun () ->
      t.released <- true;
      Tables.Range.fold (fun k tally l -> (k, tally) :: l) t.tallies []
      |> List.iter (fun (k, tally) -> uncount t.bus t k tally tally.held));
  if not t.left then begin
    let open_ = leave t.c in
    t.left <- true;
    if not open_ then bad_close ()
  end
