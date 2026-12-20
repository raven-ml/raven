open Tolk

let program_of_lines r sink uops =
  let info = Shape.program_info_of_sink ~target:r.Renderer.target sink in
  (* A host kernel is launched with its arguments as bytes, as code generation
     packs them for such a renderer: each parameter of the linear order is
     replaced by its read from the bytes, which come first. *)
  let sink, uops =
    if not r.packed_args then (sink, uops)
    else
      let reads =
        Ops.src (Codegen.pack_args (Ops.sink info.params) info.params)
      in
      let image = Ops.Tbl.create 64 in
      List.iter2 (fun p v -> Ops.Tbl.replace image p v) info.params reads;
      let rebuilt u =
        match Ops.Tbl.find_opt image u with
        | Some v -> v
        | None ->
            let v =
              Ops.replace u
                ~src:
                  (List.map
                     (fun s ->
                       Option.value (Ops.Tbl.find_opt image s) ~default:s)
                     (Ops.src u))
            in
            Ops.Tbl.replace image u v;
            v
      in
      let body =
        List.filter_map
          (fun u ->
            if List.exists (Ops.equal u) info.params then None
            else Some (rebuilt u))
          uops
      in
      let first = Ops.toposort ~calls:Skip (Ops.sink reads) in
      let first = List.filter (fun u -> Ops.op u <> Op.Sink) first in
      (rebuilt sink, first @ body)
  in
  Codegen.compile
    (Ops.v Op.Program
       ~src:[ sink; Ops.v Op.Linear ~src:uops ]
       ~arg:(Program info))
    r

let program r uops =
  let sink = List.find (fun u -> Ops.op u = Op.Sink) (List.rev uops) in
  let sink =
    match Ops.arg sink with
    | Ops.Kernel _ -> sink
    | _ -> Ops.replace sink ~arg:(Ops.Kernel (Ops.kernel_info ()))
  in
  (* An instruction set selects from a graph, which it puts in order itself. *)
  if Option.is_some r.Renderer.isa then
    Codegen.compile (Codegen.linearize ~optimize:false sink r) r
  else program_of_lines r sink uops

let stored = function
  | `Bool b -> `Int (if b then Bigint.one else Bigint.zero)
  | v -> v

(* Elements as their bytes, little-endian *)

let unsigned dt =
  match Dtype.itemsize dt with
  | 1 -> Dtype.Uint8
  | 2 -> Dtype.Uint16
  | 4 -> Dtype.Uint32
  | 8 -> Dtype.Uint64
  | n -> invalid_arg (Printf.sprintf "no host element of %d bytes" n)

let bits dt (v : Dtype.value) =
  match (dt, v) with
  | Dtype.Bool, `Bool b -> Bigint.of_int (Bool.to_int b)
  | _ -> (
      match Dtype.bitcast dt (unsigned dt) v with
      | `Int z -> z
      | _ -> invalid_arg "an element's bits are no integer")

let of_bits dt z : Dtype.value =
  match dt with
  | Dtype.Bool -> `Bool (not (Bigint.equal z Bigint.zero))
  | _ -> Dtype.bitcast (unsigned dt) dt (`Int z)

let encode dt values =
  let size = Dtype.itemsize dt in
  let bytes =
    Bigarray.Array1.create Bigarray.char Bigarray.c_layout
      (max 1 (Array.length values * size))
  in
  Array.iteri
    (fun i v ->
      let z = bits dt v in
      for k = 0 to size - 1 do
        let byte =
          Bigint.to_int
            (Bigint.logand (Bigint.shift_right z (8 * k)) (Bigint.of_int 0xff))
        in
        bytes.{(i * size) + k} <- Char.chr byte
      done)
    values;
  bytes

let decode dt n bytes =
  let size = Dtype.itemsize dt in
  Array.init n (fun i ->
      let z = ref Bigint.zero in
      for k = size - 1 downto 0 do
        z :=
          Bigint.logor (Bigint.shift_left !z 8)
            (Bigint.of_int (Char.code bytes.{(i * size) + k}))
      done;
      of_bits dt !z)

(* Buffers of values *)

let filled b bytes =
  let n = Bigarray.Array1.dim bytes in
  Rig.Buffer.blit_from_string
    (String.init n (Bigarray.Array1.get bytes))
    0 b 0 n;
  b

let buffer d dt values =
  let bytes = encode dt values in
  filled (Rig.Buffer.create d (Bigarray.Array1.dim bytes)) bytes

let values dt b =
  let n = Rig.Buffer.length b in
  let bytes = Bytes.create n in
  Rig.Buffer.blit_to_bytes b 0 bytes 0 n;
  let a =
    Bigarray.Array1.init Bigarray.char Bigarray.c_layout n (Bytes.get bytes)
  in
  decode dt (n / Dtype.itemsize dt) a

(* A buffer of [n] bytes of [d] that starts [phase] bytes past 64. The kernels
   these tests run, recorded from tinygrad, access vectors up to that width,
   wider than the host's alignment ([Rig.alignment]), so it views [n] bytes at
   [phase] of a buffer of at least 128, which starts on 128 on the host
   ([Rig.Buffer.create]) and on its alignment, a page or more, on a GPU. *)
let aligned ?(phase = 0) d n =
  Rig.Buffer.view
    (Rig.Buffer.create d (max (phase + n) 128))
    ~first:phase ~length:n

(* A buffer of [d] holding [values] as the parameter [p], at its phase. *)
let storage d (p : Ops.param_arg) ~size:n values =
  if Array.length values <> n then
    invalid_arg
      (Printf.sprintf "slot %d holds %d elements, not %d" p.slot n
         (Array.length values));
  let bytes = encode p.dtype values in
  filled (aligned ~phase:p.phase d (Bigarray.Array1.dim bytes)) bytes

let contents (p : Ops.param_arg) ~size b = Array.sub (values p.dtype b) 0 size

(* The buffer parameters of [prg], in slot order, each with its size. *)
let buffer_params prg =
  List.filter_map
    (fun u ->
      match Ops.arg u with
      | Ops.Param p when p.addrspace <> Dtype.Alu -> Some (p, Shape.max_numel u)
      | _ -> None)
    (Shape.kernel_params prg)

(* Whether [d] runs a host's programs, which this machine may be unable to
   compile: a host, of this machine or another, or a software device. *)
let runs_host_code d =
  Rig.runs_on_host d
  ||
  match Tolk_engine.target d with
  | t -> t.device = "CPU"
  | exception (Device.Uncomputable _ | Invalid_argument _) -> false

let target d =
  (* A GPU's compiler that does not compile fails its tests. *)
  match Tolk_engine.compiles d with
  | Error reason when runs_host_code d -> Windtrap.skip ~reason ()
  | Ok () | Error _ -> (
      match Tolk_engine.target d with
      | t -> t
      | exception (Device.Uncomputable _ as e) ->
          Windtrap.skip ~reason:(Printexc.to_string e) ())

let renderer d =
  ignore (target d);
  Tolk_engine.renderer d

(* The target the engine compiles C for, under MACHINE_CODE too: a target of
   instructions names no system, and C compiled for none calls a Windows
   library's functions, such as [frexp], by the wrong convention. *)
let clang () =
  Clang.here "x86_64,x86-64";
  let off = [ Setting.B (Setting.machine_code, false) ] in
  Cstyle.clang (Setting.context off (fun () -> Tolk_engine.target Rig.host))

let instructions () =
  let t = Tolk_engine.target Rig.host in
  let renderer, make =
    match Rig.instruction_set Rig.host with
    | "arm64" -> ("ARM64", Arm64.renderer)
    | "riscv64" -> ("RISCV64", Riscv64.renderer)
    | _ -> ("X86", X86.renderer)
  in
  match make { t with renderer } with
  | exception Invalid_argument reason -> Windtrap.skip ~reason ()
  | r -> Renderer.with_isa (Allocation.checked (Option.get r.isa)) r

let on ?vars d prg buffers =
  let info =
    match Ops.arg prg with
    | Ops.Program info -> info
    | _ -> invalid_arg "not a compiled program"
  in
  let params = buffer_params prg in
  let initial ((p : Ops.param_arg), size) =
    match List.assoc_opt p.slot buffers with
    | Some values -> values
    | None -> Array.make size (Dtype.truncate p.dtype (`Int Bigint.zero))
  in
  let memory =
    List.map
      (fun ((p, size) as pn) -> (pn, storage d p ~size (initial pn)))
      params
  in
  (* The call passes each buffer parameter as the run's slot of its number, and
     each positional scalar as itself, which [vars] binds; a positional scalar
     that is no parameter, as the rows of a host program in blocks, which only
     its launch reads, too. An unused slot holds the [int32] [0]. *)
  let launched =
    match Ops.arg (Ops.nth prg 0) with
    | Ops.Kernel { split = Some { iterations = Ops.Sym n; _ }; _ } ->
        Shape.variables n
    | _ -> []
  in
  let positional =
    List.filter_map
      (fun v ->
        match Ops.arg v with
        | Ops.Param p
          when Ops.op v = Op.Param && p.addrspace = Dtype.Alu && p.slot >= 0 ->
            Some (p.slot, v)
        | _ -> None)
      (info.params @ launched)
  in
  let width slots = List.fold_left (fun n s -> max n (s + 1)) 0 slots in
  let buffer_slots = List.map (fun ((p : Ops.param_arg), _) -> p.slot) params in
  let device = (Tolk_engine.target d).device in
  let arg slot =
    match
      List.find_opt (fun ((p : Ops.param_arg), _) -> p.slot = slot) params
    with
    | Some (p, size) ->
        Shape.param ~shape:[ Int size ] ~device ~phase:p.phase ~align:p.align
          slot p.dtype
    | None -> (
        match List.assoc_opt slot positional with
        | Some u -> u
        | None -> Ops.const ~dtype:Dtype.Int32 (`Int Bigint.zero))
  in
  let slots = width (buffer_slots @ List.map fst positional) in
  let call = Ops.call prg (List.init slots arg) in
  let s = Tolk_engine.link_call ~devices:(fun _ -> d) call in
  let buffers = Array.make (width buffer_slots) None in
  List.iter
    (fun (((p : Ops.param_arg), _), b) -> buffers.(p.slot) <- Some b)
    memory;
  Tolk_engine.run ?vars s buffers;
  List.map
    (fun (((p : Ops.param_arg), size), b) -> (p.slot, contents p ~size b))
    memory

let on_host ?vars prg buffers = on ?vars Rig.host prg buffers

(* Test devices *)

let opened =
  lazy
    (("CPU", Rig.host)
    :: List.map
         (fun n -> (n, Result.get_ok (Rig.software n)))
         [ "CPU:1"; "CPU:2"; "CPU:3" ])

let devices () = Lazy.force opened
