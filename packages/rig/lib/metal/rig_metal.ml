(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf
let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

(* The C side. A device is the address of its C state, as an int; a Metal object
   is a retained pointer, a pipeline's as an int; a buffer is its location, its
   object as handle; an entry's launch is the address of its C state, struct
   rig_metal_entry, which holds its pipeline. *)

type buffer = Rig_edge.location

external gpus : unit -> int = "caml_rig_metal_count"
external open_device : nativeint -> int = "caml_rig_metal_open"
external device_facts : int -> int * int * int = "caml_rig_metal_facts"
external alloc_buffer : int -> int -> buffer option = "caml_rig_metal_alloc"

(* The stub's answer is [Never], the first constant constructor, or a block of
   tag 0 holding the buffer, which is [Maps]: the driver answers it as it is,
   allocating nothing once the buffer exists. *)
external map_buffer : int -> int -> int -> buffer Rig_edge.mapping
  = "caml_rig_metal_map_host"

external free_buffer : int -> nativeint -> unit = "caml_rig_metal_free"
[@@noalloc]

external release : int -> unit = "caml_rig_metal_release" [@@noalloc]

external load : int -> string -> int -> string * nativeint * string array
  = "caml_rig_metal_image"

external start : nativeint -> string -> string -> int = "caml_rig_metal_start"
[@@noalloc]
external wait_build : int -> int -> bool = "caml_rig_metal_wait"
external take_build : int -> int = "caml_rig_metal_take"
external entry_code : int -> int = "caml_rig_metal_entry_code" [@@noalloc]
external entry_threads : int -> int = "caml_rig_metal_entry_threads" [@@noalloc]
external entry_params : int -> int = "caml_rig_metal_entry_params" [@@noalloc]

external release_image : Rig_edge.entry array -> int array -> nativeint -> unit
  = "caml_rig_metal_unload"
[@@noalloc]

external make_icb :
  int -> nativeint -> int array -> int array -> nativeint array
  = "caml_rig_metal_icb"

external release_icb : nativeint -> unit = "caml_rig_metal_icb_release"

external signaled_word : (int[@untagged]) -> (int[@untagged])
  = "caml_rig_metal_signaled_byte" "caml_rig_metal_signaled"
[@@noalloc]

external sleep_word : int -> int -> int -> int = "caml_rig_metal_sleep"
external failure : int -> string = "caml_rig_metal_failure"
external stop_ring : int -> unit = "caml_rig_metal_stop"
external split : unit -> nativeint = "caml_rig_metal_split"

let split = split ()

(* Locks *)

(* Every lock is a [Mutex.t] that [locked], or a [take] and a [give], hold,
   counted among the locks its thread holds (rig_hold in rig_edge.h). Locks
   nest in one order: an entry takes its image's, then its device's, and no
   section takes any other. An [icb] and an opener's [make], which callers
   outside rig make, run inside [guarded].

   An image's lock is held while a function's build is queued, so that
   calls for one function from several domains start one build, and no call
   waits for Metal holding it. A device's lock is held while an icb records
   its dispatches, so that no unload, free or stop releases what it records.
   Both run OCaml code and Metal's synchronous work. A call of rig's from a
   callback during one raises. *)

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
            "Rig_metal: a lock taken again by the thread that holds it, from a \
             signal handler, finaliser or Gc.Memprof callback"
      | e -> reraise e)

(* Gives [m] back, then its count, with nothing between that allocates or
   polls. *)
let give m =
  Mutex.unlock m;
  Rig_edge_primitive.unhold ()

(* [locked m f r] is [f r] holding [m]. [m] is taken as the last step before
   the handler and given back as the first step of both exits, where nothing
   allocates or polls, so an exception anywhere in [f], an asynchronous one
   too, leaves it free for the next call and the stop, and the count right.
   [f] is a toplevel function, so a call makes no closure. *)
let locked m f r =
  take m;
  match f r with
  | x ->
      give m;
      x
  | exception e ->
      give m;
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
      (fn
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

exception Fault of string

(* Memory *)

(* A region is its location, made once by the C side, so [locate] allocates
   nothing. It is live while its device's [regions] holds a cell of its
   handle that its free has not zeroed. *)
type region = Rig_edge.location

let locate (r : region) = r

(* Opening *)

module Codes = Map.Make (Int)
module Handles = Map.Make (Nativeint)

(* The bytes an icb may address in a region, [0] once the region is freed. *)
type cell = { mutable bytes : int }

(* What an icb checks its dispatches against, until the device stops, under
   the device's guard. The handle outlives the device in its properties, so
   stop drops them. Each map changes by one store of a map made first, so an
   exception leaves it whole. *)
type tables = {
  mutable pipelines : (int * image) Codes.t;
      (* the pipelines entries gave, with each one's most threads per
         threadgroup and its image; an icb records those of loaded images *)
  mutable unloads : int;
      (* the images unloaded since [pipelines] last dropped their
         pipelines *)
  mutable regions : cell Handles.t;
      (* the cells of the regions' handles, its allocations and mappings;
         an icb addresses those not freed *)
  mutable frees : int;
      (* the regions freed since [regions] last dropped their cells *)
}

(* An image's entries, [none] until its first [entry], and its builds, [0]
   until a [prepare] starts one, under [guard]. A build stays in its slot until
   the unload: after its entry took the pipeline, or with Metal's refusal,
   which every later [entry] raises again. A [prepare] starts a build holding
   [guard], so calls for one function from several domains make one pipeline.
   [values] are the words of its header, 4 bytes each, which specialise each
   build. [tables] and [device_guard] are its device's, which guards
   [unloaded]. *)
and image = {
  library : nativeint;
  values : string;
  names : string array;
  entries : Rig_edge.entry array;
  builds : int array;
  guard : Mutex.t;
  tables : tables option ref;
  device_guard : Mutex.t;
  mutable unloaded : bool;
}

let none = { Rig_edge.code = 0; launch = 0n; params = None; threads = None }

type t = {
  self : int;
  facts : region Rig_edge.facts;
  cap : Rig_metal_abi.t;
  guard : Mutex.t;
      (* held over [tables] by an icb, an entry's [keep], an allocation's or
         mapping's [enter], a free, an unload and the stop *)
  tables : tables option ref; (* [None] once stop began *)
}

let device_name i =
  if i < 0 then invalid_argf "Rig_metal.gpu: GPU %d is negative" i;
  if i = 0 then "METAL" else strf "METAL:%d" i

(* The most threads per threadgroup of [p], a pipeline of a loaded image in
   [pipelines], else [0]. An icb asks it of every dispatch, so it allocates
   nothing. *)
let limit pipelines p =
  match Codes.find p pipelines with
  | l, i -> if i.unloaded then 0 else l
  | exception Not_found -> 0

(* Why dispatch [i] cannot be recorded with a [bytes]-byte argument buffer:
   [Invalid_argument] for a pipeline [entry] never gave or an offset outside the
   buffer, [Some why] for more threads than its pipeline allows. *)
let refusal pipelines bytes i (d : Rig_metal_abi.dispatch) =
  let max = limit pipelines d.pipeline in
  if max = 0 then
    invalid_argf
      "Rig_metal_abi.icb: dispatch %d's pipeline is of no image the device \
       loaded"
      i;
  if d.offset >= bytes then
    invalid_argf
      "Rig_metal_abi.icb: dispatch %d's offset %d lies outside the buffer's %d \
       bytes"
      i d.offset bytes;
  (* The product of three sizes can overflow, so each is compared with the bound
     divided by the ones before it; every size is at least 1. *)
  let tx, ty, tz = d.threads in
  if tx > max || ty > max / tx || tz > max / (tx * ty) then
    Some
      (strf
         "dispatch %d asks for %dx%dx%d threads per threadgroup, expected at \
          most %d in all"
         i tx ty tz max)
  else None

(* Under the device's guard: the icb of [ds], whose pipelines and sizes are
   [pipelines] and [sizes], with the argument buffer [buffer], if [tables]
   allows it. *)
let recorded (self, tables, buffer, ds, pipelines, sizes) =
  match !tables with
  | None -> Error "the device was stopped"
  | Some { pipelines = live; regions; _ } -> (
      let bytes =
        match Handles.find_opt buffer regions with
        | Some { bytes } when bytes > 0 -> bytes
        | _ ->
            invalid_arg
              "Rig_metal_abi.icb: the argument buffer is no live region of the \
               device"
      in
      let why = ref None in
      for i = 0 to Array.length ds - 1 do
        let r = refusal live bytes i ds.(i) in
        if Option.is_none !why then why := r
      done;
      match !why with
      | Some why -> Error why
      | None -> (
          match make_icb self buffer pipelines sizes with
          | [||] -> Error "Metal made no indirect command buffer"
          | objects ->
              let native = objects.(0) in
              let commands = Array.sub objects 2 (Array.length ds) in
              Ok
                (Rig_metal_abi.icb ~handle:objects.(1) ~commands
                   ~collect:(fun () -> release_icb native))))

(* Compiled code calls a device's [icb] beside every other call, so [icb],
   [stop], an [unload] and a [free] exclude each other under the device's
   [guard]: once the stop began, the unload took the image or the free took the
   region, the pipelines [icb] would retain or its buffer may be released. The
   caller may write [ds] meanwhile, so [icb] reads each dispatch once, into its
   own copy, and checks and records that copy: a dispatch read again could hold
   a pipeline the checks never saw. *)
let icb self guard tables align buffer (ds : Rig_metal_abi.dispatch array) =
  guarded "Rig_metal_abi.icb" @@ fun () ->
  let ds = Array.copy ds in
  let sizes = Array.make (7 * Array.length ds) 0 in
  let record i (d : Rig_metal_abi.dispatch) =
    let gx, gy, gz = d.groups and tx, ty, tz = d.threads in
    if d.offset < 0 || d.offset mod align <> 0 then
      invalid_argf
        "Rig_metal_abi.icb: dispatch %d's offset %d, expected a non-negative \
         multiple of %d"
        i d.offset align;
    if gx < 1 || gy < 1 || gz < 1 || tx < 1 || ty < 1 || tz < 1 then
      invalid_argf
        "Rig_metal_abi.icb: dispatch %d has groups %dx%dx%d and threads \
         %dx%dx%d, expected each at least 1"
        i gx gy gz tx ty tz;
    Array.blit [| d.offset; gx; gy; gz; tx; ty; tz |] 0 sizes (7 * i) 7
  in
  Array.iteri record ds;
  let pipelines =
    Array.map (fun (d : Rig_metal_abi.dispatch) -> d.pipeline) ds
  in
  locked guard recorded (self, tables, buffer, ds, pipelines, sizes)

(* The minimum constant buffer offset alignment of Apple GPU families, from the
   Metal feature set tables (May 21, 2026, page 7). The tables list none for Mac
   families; 256 meets every smaller power of two and costs only padding. *)
let apple_align = 4
let mac_align = 256

(* Apple documents no alignment for a shared buffer's first byte; Metal places
   one below a page at a multiple of 256 bytes, larger ones at a page. The
   driver states 256, which rig checks of each region. *)
let region_align = 256

(* The causes of open's failures, by the stubs' codes; the last is the host's
   lack of memory. *)
let open_failures =
  [|
    "Metal exists on macOS only";
    "no GPU of this Mac supports Metal";
    "a device needs macOS 15 or later, for residency sets";
    "the GPU belongs to no Apple or Mac GPU family";
    "the GPU's Apple family is below Apple6, which residency sets need";
    "Metal made no command queue";
    "Metal made no fence";
    "Metal made no residency set";
  |]

let no_memory = Array.length open_failures + 1

let count () = Ok (gpus ())

(* The handlers write the word from the host: no work addresses it. *)
let open_ ~word i =
  guarded "Rig_metal.gpu" @@ fun () ->
  if i < 0 then invalid_argf "Rig_metal.gpu: GPU %d is negative" i;
  if i > 0 then Error (strf "no such GPU; Metal sees %d" (gpus ()))
  else
    let guard = Mutex.create () in
    let self = open_device word in
    if self = -no_memory then raise Out_of_memory
    else if self < 0 then Error open_failures.(-self - 1)
    else
      let family, budget, cores = device_facts self in
      let word =
        {
          Rig_edge.address = None;
          host = Some (Nativeint.to_int word);
          handle = 0n;
        }
      in
      let arch = if family > 0 then strf "Apple%d" family else "Mac2" in
      let align = if family > 0 then apple_align else mac_align in
      let tables =
        ref
          (Some
             {
               pipelines = Codes.empty;
               unloads = 0;
               regions = Handles.empty;
               frees = 0;
             })
      in
      let icb = icb self guard tables align in
      let cap = { Rig_metal_abi.align; icb; split } in
      let facts =
        {
          Rig_edge.arch;
          budget;
          queues = [ { name = "COMPUTE:0"; runs = [ Fill; Launch ] } ];
          copy_engine = None;
          completion = Host;
          waits = { stores = false; hosts = false };
          may_block = true;
          hang_ms = None;
          maps_host = true;
          host_addresses = true;
          mapped = false;
          alignment = region_align;
          (* Metal states no unit it takes a buffer's memory in. *)
          granules = [ (0, 4) ];
          (* No public API of Metal states the GPU's caches. *)
          cache_bytes = None;
          compute_units = (if cores > 0 then Some cores else None);
          counters = [];
          capability = Rig_metal_abi.declare cap;
          word;
          bus = None;
          edge = Nativeint.of_int self;
        }
      in
      Ok { self; facts; cap; guard; tables }

(* Facts *)

let key = Type.Id.make ()
let facts d = d.facts
let capability d = d.cap

(* Memory *)

(* The cells of [t] without those of freed regions, once a region was freed
   since they last went. *)
let alive t =
  if t.frees = 0 then t.regions
  else Handles.filter (fun _ c -> c.bytes > 0) t.regions

(* Under [d.guard]: makes the [n]-byte region [handle] one an icb addresses.
   The two stores follow each other with nothing between them that
   allocates or polls. *)
let live (d, handle, n) =
  match !(d.tables) with
  | Some t ->
      let regions = Handles.add handle { bytes = n } (alive t) in
      t.regions <- regions;
      t.frees <- 0
  | None -> ()

(* Makes [d]'s [n]-byte region [r] live, or frees it if an exception, such
   as an asynchronous one where the table allocates, keeps it out. *)
let enter d (r : region) n =
  match locked d.guard live (d, r.handle, n) with
  | () -> ()
  | exception e ->
      free_buffer d.self r.handle;
      reraise e

let alloc d _ n =
  if n < 1 then invalid_argf "Rig_metal.alloc: %d bytes, expected at least 1" n;
  match alloc_buffer d.self n with
  | None -> None
  | Some r as some ->
      enter d r n;
      some

let map_host d p n =
  if n < 1 then
    invalid_argf "Rig_metal.map_host: %d bytes, expected at least 1" n;
  match map_buffer d.self p n with
  | (Never | No_room) as refused -> refused
  | Maps r as mapped ->
      enter d r n;
      mapped

let peer _ _ = false

let map_peer _ _ _ = Rig_edge.Never

(* The cell of no region, which [cell] answers so that it allocates
   nothing. *)
let no_region = { bytes = 0 }

(* The cell of [d]'s region [r], or [no_region] for a device stopped. Read
   without the guard: every map stored since [r] was entered holds the one
   cell of [r]'s handle, until [r]'s free zeroes it. *)
let cell d (r : region) =
  match !(d.tables) with
  | None -> no_region
  | Some t -> (
      match Handles.find r.handle t.regions with
      | c -> c
      | exception Not_found -> no_region)

(* Zeroes [r]'s cell under [d.guard], so that no icb addresses [r], then
   frees [r]'s buffer; the next [enter] drops the cell. [cell] allocates
   nothing, and nothing from the take of the guard to its give allocates or
   polls, so no exception ends the free halfway: one that ends the take,
   such as one a signal handler raised inside a contended take, ends it
   before it changed anything. *)
let free d r =
  let c = cell d r in
  take d.guard;
  c.bytes <- 0;
  (match !(d.tables) with Some t -> t.frees <- t.frees + 1 | None -> ());
  free_buffer d.self r.handle;
  give d.guard

(* Metal states the memory it recommends a device keep allocated and what
   the device's own resources hold, never free memory. *)
let capacity _ = None

(* Images *)

(* A specialised metallib starts with [magic], then a count [n] and [n]
   values, each a little-endian 32-bit word, then the metallib. *)
let magic = "RMSC"

let values n = if n = 1 then "1 value" else strf "%d values" n

(* [Ok (values, at)], the bytes of [b]'s values and where its metallib
   starts, or [Error why] for a header that breaks the format. *)
let header b =
  let len = String.length b in
  if not (String.starts_with ~prefix:magic b) then Ok ("", 0)
  else if len < 8 then Error "the specialised metallib ends inside its count"
  else
    let n = Int32.to_int (String.get_int32_le b 4) land 0xffff_ffff in
    let at = 8 + (4 * n) in
    if at > len then
      Error
        (strf "the specialised metallib's %s pass its %d bytes" (values n) len)
    else if at = len then
      Error
        (strf "no metallib follows the specialised metallib's %s" (values n))
    else Ok (String.sub b 8 (4 * n), at)

(* The metallib of [b] from [at], specialised by [values]. *)
let library d b (values, at) =
  match load d.self b at with
  | "", library, names ->
      let entries = Array.make (Array.length names) none in
      let builds = Array.make (Array.length names) 0 in
      let guard = Mutex.create () in
      let tables = d.tables and device_guard = d.guard in
      Ok
        (Rig_edge.Loaded
           {
             library;
             values;
             names;
             entries;
             builds;
             guard;
             tables;
             device_guard;
             unloaded = false;
           })
  | why, _, _ -> Error why

let image d b = Result.bind (header b) (library d b)

(* The index of [f] in [names] from [k], or [-1]. *)
let rec index names f k =
  if k = Array.length names then -1
  else if String.equal (Array.unsafe_get names k) f then k
  else index names f (k + 1)

(* The pipelines of [t] without those of unloaded images, once an image was
   unloaded since they last went. *)
let loaded t =
  if t.unloads = 0 then t.pipelines
  else Codes.filter (fun _ (_, i) -> not i.unloaded) t.pipelines

(* Under [i.device_guard]: makes [e], whose pipeline runs at most [threads]
   threads per threadgroup, [i]'s [k]-th entry, and its pipeline one an icb
   records. The stores of values made first follow each other with nothing
   between them that allocates or polls, so an exception leaves the tables
   and [i]'s entries in step. *)
let keep ((i : image), k, (e : Rig_edge.entry), threads) =
  match !(i.tables) with
  | None -> i.entries.(k) <- e
  | Some t ->
      let pipelines = Codes.add e.code (threads, i) (loaded t) in
      t.pipelines <- pipelines;
      t.unloads <- 0;
      i.entries.(k) <- e

(* [started i f still_ms] under [i.guard]: [f]'s build, which it starts
   unless [f] has one, or [0] if [f] has an entry or is none of [i]'s. A build
   that could not start leaves the slot empty: it is [0] at [still_ms = 0],
   which reports nothing, and raises [Out_of_memory] above. *)
let started (i : image) f still_ms =
  let k = index i.names f 0 in
  if k < 0 || i.entries.(k).code <> 0 then 0
  else begin
    if i.builds.(k) = 0 then i.builds.(k) <- start i.library f i.values;
    if i.builds.(k) = 0 && still_ms > 0 then raise Out_of_memory;
    i.builds.(k)
  end

(* Whether Metal answered the build [b], after a wait of at most [still_ms]
   with the thread's signals unblocked, as [sleep] waits: a signal's handler
   runs as the wait returns, and its exception ends the prepare, whose build
   stays in its slot for the next. *)
let answered b still_ms =
  Rig_edge_primitive.unblock ();
  let r = wait_build b still_ms in
  Rig_edge_primitive.block ();
  r

(* Holds [i.guard] for the start alone, taken without a closure, in
   [locked]'s form. The build outlives the wait in its slot, since rig
   unloads no image while a call on it runs. *)
let prepare (i : image) f ~still_ms =
  take i.guard;
  match started i f still_ms with
  | exception x ->
      give i.guard;
      reraise x
  | 0 ->
      give i.guard;
      true
  | b ->
      give i.guard;
      answered b still_ms

(* [entry i f] under [i.guard]: the entry of [f]'s build, which a prepare
   found answered, holding the build's pipeline; the build stays in its slot,
   so a refusal stays for every later call. The entry is [i]'s once [keep]
   stored it: an exception before, such as an asynchronous one where the entry
   allocates, releases it, and the next call takes the pipeline again. *)
let entry_held (i : image) f =
  let k = index i.names f 0 in
  if k < 0 then Rig_edge.Absent
  else if i.entries.(k).code <> 0 then Entry i.entries.(k)
  else
    match take_build i.builds.(k) with
    | 0 ->
        invalid_argf
          "Rig_metal.entry: %S was asked for before a prepare of it answered \
           true"
          f
    | made -> (
        match
          let params = entry_params made and threads = entry_threads made in
          let e =
            {
              Rig_edge.code = entry_code made;
              launch = Nativeint.of_int made;
              params = (if params < 0 then None else Some params);
              threads = Some threads;
            }
          in
          let answer = Rig_edge.Entry e in
          locked i.device_guard keep (i, k, e, threads);
          answer
        with
        | answer -> answer
        | exception x ->
            release made;
            reraise x)
    | exception Failure why ->
        invalid_argf "Rig_metal.entry: no pipeline of %S: %s" f why

(* Holds [i.guard], taken without a closure, in [locked]'s form. *)
let entry (i : image) f =
  take i.guard;
  match entry_held i f with
  | e ->
      give i.guard;
      e
  | exception x ->
      give i.guard;
      reraise x

(* Takes [i]'s pipelines out of the ones an icb records, then releases them,
   its builds and its library; a build not answered yet is freed by its
   answer, so the unload waits for none. rig unloads an image once, so from
   the take of the guard to its give the unload allocates nothing and polls
   nowhere: an exception cannot end it with pipelines held, or with one an icb
   still records. One that ends the take ends it before it changed anything.
   The next entry drops them from the device's table. *)
let unload d (i : image) =
  take d.guard;
  i.unloaded <- true;
  (match !(d.tables) with Some t -> t.unloads <- t.unloads + 1 | None -> ());
  release_image i.entries i.builds i.library;
  give d.guard

(* Timeline and loss *)

let signaled d = signaled_word d.self

(* The sleep's wait runs with the thread's signals unblocked. It holds no
   runtime check of pending signals, so a signal's handler runs as the
   sleep returns. *)
let sleep d ~seen ~still_ms =
  Rig_edge_primitive.unblock ();
  let r =
    match sleep_word d.self seen still_ms with
    | r ->
        Rig_edge_primitive.block ();
        r
    | exception e ->
        Rig_edge_primitive.block ();
        reraise e
  in
  if r <> 0 then raise (Fault (failure d.self))

(* Ends what the device runs, under [d.guard], taken without a closure. An
   exception that ends a contended take, such as one a signal handler raised,
   ends the stop before [halt]: the ring runs on, and rig gives the device's
   memory back only as the word, which the ring's completions write, shows
   the work done. *)
let halt d =
  d.tables := None;
  stop_ring d.self

let stop d ~fault:_ = locked d.guard halt d

external grow_arena : int -> int = "caml_rig_metal_grow"

let dma _ _ ~fn:_ = Error "Metal gives no other device DMA to its buffers"
let flush _ = ()

(* Its room answers RIG_GROW for parameters its arena does not hold. An arena
   Metal places off 256 bytes, where the launches' parameters start, faults
   the device. *)
let grow d =
  match grow_arena d.self with
  | 0 -> Rig_edge.Grown
  | n when n > 0 -> Short n
  | at ->
      raise
        (Fault
           (Printf.sprintf
              "Metal placed a parameter arena at 0x%x, off the 256 bytes its \
               launches' parameters start on"
              (-at)))

(* Its trim frees in C what the arena grew into. *)
let retire _ = ()

module Driver = struct
  type nonrec t = t
  type nonrec region = region
  type nonrec image = image

  exception Fault = Fault

  let key = key
  let facts = facts
  let alloc = alloc
  let free = free
  let capacity = capacity
  let locate = locate
  let peer = peer
  let map_peer = map_peer
  let map_host = map_host
  let dma = dma
  let flush = flush
  let image = image
  let entry = entry
  let prepare = prepare
  let unload = unload
  let signaled = signaled
  let sleep = sleep
  let stop = stop
  let grow = grow
  let retire = retire
end

(* Packed once: a pack copies Driver unless it lists the signature's items
   exactly, in order. *)
let driver = (module Driver : Rig_edge.Driver with type t = t)

let gpu i : t Rig_edge.opener =
  {
    name = device_name i;
    driver;
    make = (fun ~word -> open_ ~word i);
  }

(* For rig's tests *)

external pipelines : unit -> int = "caml_rig_metal_pipelines"
external settle : unit -> unit = "caml_rig_metal_settle"
external hold_builds : bool -> unit = "caml_rig_metal_hold"

let held (i : image) =
  let n = ref 0 in
  take i.guard;
  for k = 0 to Array.length i.names - 1 do
    if i.entries.(k).code <> 0 || i.builds.(k) <> 0 then incr n
  done;
  give i.guard;
  !n
external buffers : unit -> int = "caml_rig_metal_buffers"
external runs : unit -> int = "caml_rig_metal_runs"
external arena_of : int -> nativeint = "caml_rig_metal_arena"

let arena d = arena_of d.self

type gate

external gate_of : int -> gate = "caml_rig_metal_gate"
external gate_handle : gate -> nativeint = "caml_rig_metal_gate_handle"
external open_gate : gate -> unit = "caml_rig_metal_open_gate"
external hold_fill : unit -> nativeint = "caml_rig_metal_hold_fill"

let gate d = gate_of d.self
let hold = hold_fill ()

external holds_of : int -> int = "caml_rig_metal_holds"

let holds d = holds_of d.self

external command_buffer : unit -> nativeint = "caml_rig_metal_command_buffer"

let command_buffer = command_buffer ()

external shader_cache : unit -> string = "caml_rig_metal_shader_cache"

module Ring = struct
  type t

  external make : int -> t = "caml_rig_metal_ring_make"
  external commit : t -> last:bool -> int = "caml_rig_metal_ring_commit"

  external complete : t -> int -> failed:bool -> unit
    = "caml_rig_metal_ring_complete"

  external word : t -> int = "caml_rig_metal_ring_word"
  external times : t -> int -> int * int = "caml_rig_metal_ring_times"
  external failure : t -> string option = "caml_rig_metal_ring_failure"
  external sleep : t -> string option = "caml_rig_metal_ring_sleep"
  external stop : t -> bool = "caml_rig_metal_ring_stop"
end
