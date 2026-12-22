(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The path *)

let pci_firmware =
  Option.map (String.split_on_char ':') (Sys.getenv_opt "RIG_AMD_PCI_FIRMWARE")

let driverless () = Option.is_some pci_firmware

let gpus () =
  match pci_firmware with
  | Some _ -> Result.value (Rig_amd_pci.count ()) ~default:0
  | None -> Result.value (Rig_amd_amdgpu.count ()) ~default:0

let gpu () =
  match pci_firmware with
  | Some firmware -> Rig_amd_pci.gpu ~firmware 0
  | None -> Rig_amd_amdgpu.gpu 0

let traced_gpu () =
  Option.map
    (fun firmware -> Rig_amd_pci.gpu ~firmware ~trace:true 0)
    pci_firmware

let open_gpu ~word = (gpu ()).make ~word

(* KFD's files *)

let strf = Printf.sprintf
let ( // ) = Filename.concat

(* The names in [dir], or [Error e] if it cannot be read. *)
let names dir =
  match Sys.readdir dir with
  | names -> Ok (Array.to_list names)
  | exception Sys_error e -> Error e

let lines f =
  match In_channel.with_open_text f In_channel.input_lines with
  | lines -> Some lines
  | exception Sys_error _ -> None

(* The value of the field [k] among the lines [k v] of [ls]. *)
let field ls k =
  List.find_map
    (fun l ->
      match String.split_on_char ' ' l with
      | [ k'; v ] when k' = k -> int_of_string_opt v
      | _ -> None)
    ls

let kfd = "/sys/class/kfd/kfd"

(* A GPU node of KFD's topology: its directory, its GPU id, and its PCI
   function's domain and location. *)
type node = { dir : string; id : int; domain : int; location : int }

let node n =
  let dir = kfd // "topology/nodes" // n in
  match (lines (dir // "properties"), lines (dir // "gpu_id")) with
  | Some p, Some [ id ] -> (
      match (int_of_string_opt id, field p "domain", field p "location_id") with
      | Some id, Some domain, Some location when id <> 0 ->
          Some { dir; id; domain; location }
      | _ -> None)
  | _ -> None

(* The GPU nodes of KFD's topology, or [Error why]. *)
let gpu_nodes () =
  Result.map (List.filter_map node) (names (kfd // "topology/nodes"))

(* The PCI address "DDDD:BB:DD.F" as its domain and its bus and device,
   [bus << 5 | device]. *)
let slot bus =
  Scanf.sscanf_opt bus "%x:%x:%x.%x%!" (fun d b dev _ -> (d, (b lsl 5) lor dev))

(* Whether [n] is a node of the GPU at [bus]. A node's location_id is the
   function's [bus << 8 | device << 3 | function], with the partition's
   number in the function's bits on a GPU of several partitions
   (kfd_topology_add_device), so a node is matched by bus and device. *)
let at bus n = slot bus = Some (n.domain, n.location lsr 3)

let vram i =
  match List.nth_opt (Result.value (Rig_amd_amdgpu.buses ()) ~default:[]) i with
  | None -> None
  | Some bus -> (
      let pid = string_of_int (Unix.getpid ()) in
      let bytes n = lines (kfd // "proc" // pid // strf "vram_%d" n.id) in
      let count n =
        match bytes n with
        | Some [ v ] -> int_of_string_opt v
        | Some _ | None -> None
      in
      match gpu_nodes () with
      | Error _ -> None
      | Ok ns ->
          let counts = List.map count (List.filter (at bus) ns) in
          if counts = [] || List.mem None counts then None
          else Some (List.fold_left (fun s c -> s + Option.get c) 0 counts))

(* The level and bytes of a cache that the node directory [dir] lists, its
   size stated in KiB. *)
let cache dir c =
  match lines (dir // "caches" // c // "properties") with
  | None -> None
  | Some p -> (
      match (field p "level", field p "size") with
      | Some level, Some kib -> Some (level, kib * 1024)
      | _ -> None)

let caches bus =
  match gpu_nodes () with
  | Error _ -> None
  | Ok ns -> (
      match List.find_opt (at bus) ns with
      | None -> None
      | Some n ->
          let cs = Result.value (names (n.dir // "caches")) ~default:[] in
          Some (List.filter_map (cache n.dir) cs))

let queues () =
  let dir = kfd // "proc" // string_of_int (Unix.getpid ()) // "queues" in
  Result.to_option (Result.map List.length (names dir))

module D = Rig_amd

include Rig_gpu_support.Make (struct
  module D = Rig_amd

  let class_ = "AMD"
  let present () = gpus () > 0
  let open_ = open_gpu
end)

let reached g v =
  let rec loop () =
    let seen = signaled g in
    if seen < v then begin
      Rig_amd.sleep g ~seen ~still_ms:200;
      loop ()
    end
  in
  loop ()

let words_part ws =
  let b = Bigarray.(Array1.create int32 c_layout (Array.length ws)) in
  Array.iteri (fun i w -> b.{i} <- Int32.of_int w) ws;
  Rig.Submission.words (Rig.Buffer.of_bigarray b)

(* Conformance *)

let fixture f =
  In_channel.with_open_bin ("../amd/fixtures/" ^ f) In_channel.input_all

let kernels_bin () = fixture "kernels_gfx1201.hsaco"
let work_bin () = fixture "work_gfx1201.hsaco"
let binary () = (kernels_bin (), [ "empty"; "double_index"; "spin"; "wild" ])
let second ~word = if driverless () then None else Some (open_gpu ~word)

(* Each fixture, loaded once on each device. *)
let kernels = Rig_gpu_support.loader kernels_bin
let work = Rig_gpu_support.loader work_bin

(* [name] of the fixture [load] loads over one group of 64 work-items, with
   [params] bytes of parameters [store] stores. *)
let launching t load name ~params uses store =
  Rig_gpu_support.launching (load t.d) name ~params ~threads:64 uses store

(* work.cl's [copy dst src n delay] copies [n] words. *)
let copy_words t ~dst ~src =
  let w =
    launching t work "copy" ~params:24
      [| (dst, Rig.Read_write, 0); (src, Rig.Read, 8) |]
      (fun p ->
        Bytes.set_int32_le p 16 (Int32.of_int (Rig.Buffer.length src / 4));
        Bytes.set_int32_le p 20 0l)
  in
  w

(* rig_amd.mli, through KFD: "5 us once a measure within the bound is taken,
   plus the line's rate error over the time since the latest measure, at most
   62.5 ms. That rate error is at most 10 us over the measures' distance, 10
   ppm, and the clock's own until they are a second apart." The clock's own is
   taken within the same 10 ppm. A time through KFD also holds the constant's
   error: half the round trip through the compute queue it came from, taken as
   within 20 us (15 us on an R9700), plus the 5 us of the read within the bound
   it was taken against. With no kernel driver the device measures at open only,
   by such a round trip, taken as within 10 us since no other program's work
   shares a GPU that no kernel driver holds, plus the clock's rate error since
   open. *)
let clock_error _ ~since =
  if driverless () then 5_000 + (since / 100_000)
  else 5_000 + 625 + 10_000 + 5_000

(* rig_amd.mli: through KFD a device converts its stamps through its first
   measure, at open, and its latest, "once they lie a second apart", measuring
   at most every 62.5 ms; with no kernel driver it measures at open only. *)
let measures_apart_s = 1.

let age _ =
  if driverless () then false
  else begin
    Unix.sleepf (measures_apart_s +. 0.2);
    true
  end

(* kernels.cl's [spin flag n] sleeps [n] times 127 x 64 cycles, at most 2.1 us
   at 4 GHz, then sets its flag, a word of its own here. *)
let spin t ~ns =
  let flag = Rig_gpu_support.arguments t.d (String.make 8 '\000') in
  let w =
    launching t kernels "spin" ~params:12
      [| (flag, Rig.Read_write, 0) |]
      (fun p -> Bytes.set_int32_le p 8 (Int32.of_int ((ns / 2000) + 1)))
  in
  w

let launch_binary () = Some (fixture "launch_gfx1201.hsaco")
let wide_binary _ = launch_binary ()

(* The C entries *)

module Edge = struct
  (* The C representation: queue, kind, launch entry, code address, block
     offset, parameter count, copy destination, source and bytes, counts of
     after indices and words, then those indices and words. *)
  type part = { ints : int array; block : string }

  let index = function
    | "COMPUTE:0" -> 0
    | "COPY:0" -> 1
    | q -> invalid_arg ("Rig_amd_support.Edge: queue " ^ q)

  let rig_words = 1
  let rig_c_call = 2
  let rig_copy = 3
  let rig_launch = 4

  (* The ints' indices used to place a part's parameter block. *)
  let block_at = 4
  let block_align = 16

  let make ~queue ~kind ~after ?(launch = 0n) ?(code = 0) ?(params = 0)
      ?(dst = 0) ?(src = 0) ?(copy = 0) words =
    let head =
      [|
        queue;
        kind;
        Nativeint.to_int launch;
        code;
        0;
        params;
        dst;
        src;
        copy;
        Array.length after;
        Array.length words;
      |]
    in
    {
      ints =
        Array.concat
          [ head; after; Array.map (fun w -> w land 0xffff_ffff) words ];
      block = "";
    }

  let words ~queue ?(after = [||]) ws =
    make ~queue:(index queue) ~kind:rig_words ~after ws

  let copy ?(after = [||]) ~dst ~src n =
    make ~queue:1 ~kind:rig_copy ~after ~dst ~src ~copy:n [||]

  let launch ?(after = [||]) (e : Rig_edge.entry) ~groups:(gx, gy, gz)
      ~threads:(tx, ty, tz) ?(shared = 0) params refs =
    let header = Bytes.create 32 in
    List.iteri
      (fun i v -> Bytes.set_int32_le header (4 * i) (Int32.of_int v))
      [ gx; gy; gz; tx; ty; tz; shared; 0 ];
    let words =
      Array.concat (List.map (fun (at, slot) -> [| at; slot |]) refs)
    in
    let p =
      make ~queue:0 ~kind:rig_launch ~after ~launch:e.launch ~code:e.code
        ~params:(String.length params) words
    in
    (* As rig_edge.h's rig_block_bytes lays a block out: its header, its
       parameters and its place, each up to a multiple of 16 bytes. *)
    let n = (String.length params + 15) land lnot 15 in
    let padded = params ^ String.make (n - String.length params) '\000' in
    { p with block = Bytes.to_string header ^ padded ^ String.make n '\000' }

  (* The parts' ints with each launch's block offset, and the args. *)
  let args ps =
    let b = Buffer.create 256 in
    let place p =
      if p.block = "" then p.ints
      else begin
        while Buffer.length b mod block_align <> 0 do
          Buffer.add_char b '\000'
        done;
        let ints = Array.copy p.ints in
        ints.(block_at) <- Buffer.length b;
        Buffer.add_string b p.block;
        ints
      end
    in
    let ints = Array.map place ps in
    (ints, Buffer.contents b)

  let raw ~queue ?(work = `None) ?(after = [||]) () =
    match work with
    | `None -> make ~queue ~kind:0 ~after [||]
    | `Words n -> make ~queue ~kind:rig_words ~after (Array.make n 0)
    | `C_call -> make ~queue ~kind:rig_c_call ~after [||]
    | `Copy n -> make ~queue ~kind:rig_copy ~after ~copy:n [||]

  external room_c : nativeint -> int array array -> string -> int
    = "rig_amd_test_room"

  external submit_c :
    nativeint ->
    int ->
    int array ->
    int array array ->
    string ->
    int array ->
    string option = "rig_amd_test_submit_byte" "rig_amd_test_submit"

  let room g ps =
    let ints, args = args ps in
    match room_c (Rig_amd.facts g).edge ints args with
    | 0 -> `Fits
    | 1 -> `Later
    | 3 -> `Grow
    | _ -> `Never

  let submit g ~v ?(waits = [||]) ?(slots = [||]) ps =
    let w =
      Array.concat (Array.to_list (Array.map (fun (a, x) -> [| a; x |]) waits))
    in
    let ints, args = args ps in
    let r = submit_c (Rig_amd.facts g).edge v w ints args slots in
    match r with None -> `Ok | Some why -> `Failed why
end
