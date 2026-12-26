(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Kernels written in NVIDIA's instructions. Without a GPU, their lists are
   checked: the registers after allocation, and the waits once settled. On one,
   they run against the same kernels compiled by NVIDIA and against the
   interpreter. *)

open Windtrap
open Tolk
open Selection_kernels

let renderer =
  lazy
    (let target = Kernel_calls.target_of_string "CUDA:NVIDIA:sm_89" in
     Checked.renderer (Nvidia.renderer target))

(* Compiles [k] and checks its waits. *)
let is_checked k =
  let prg = compile (Lazy.force renderer) k in
  match Ops.arg (List.hd (List.rev (Ops.src prg))) with
  | Ops.Bytes image ->
      let cubin = require_ok (Rig_nv_abi.Cubin.of_string image) in
      let name = List.hd (Rig_nv_abi.Cubin.kernels cubin) in
      let k = require_some (Rig_nv_abi.Cubin.kernel cubin name) in
      let code = Rig_nv_abi.Cubin.image cubin ~base:0 in
      Timing.nvidia ~registers:k.registers (String.sub code k.code k.code_bytes)
  | _ -> fail "a program without a cubin"

(* A thread's own elements, or its group's, at an index that adds [min_int] in
   32 bits. Its bytes pass the 32 bits of an address there. *)
let displaced_near addrspace =
  let n = 4 in
  let i = range n and k = range ~axis:1 n in
  let own = Shape.placeholder ~slot:3 ~addrspace [ n ] Float64 in
  let filled = Ops.store (at own k) (Ops.const ~dtype:Float64 (`Float 1.)) in
  let from = Ops.after own [ Ops.end_ filled [ k ] ] in
  let past = Ops.load (at (buffer 1 n Int32) i) [] in
  let x = Ops.load (at from (Ops.add past (i32 (-0x80000000)))) [] in
  sink "near" [ Ops.end_ (Ops.store (at (buffer 0 n Float64) i) x) [ i ] ]

let lists =
  group "registers and waits are right"
    [
      cases "of an operation"
        ~id:(fun (c : computation) -> c.name)
        computations
        (fun c -> is_checked (one ~threads:8 c 4));
      cases "of a kernel"
        ~id:(fun (k : kernel) -> k.name)
        (kernels @ chosen @ folded)
        (fun k -> is_checked k.sink);
      cases "of a constant of more than 32 bits by an address of 32"
        ~id:(function Dtype.Local -> "shared memory" | _ -> "the frame")
        Dtype.[ Local; Reg ]
        (fun space -> is_checked (displaced_near space));
      cases "of threads that leave a loop" ~id:(Printf.sprintf "%d values held")
        [ 1; 300 ] (fun held -> is_checked (leaving ~threads:8 ~held));
    ]

(* The predicate that [test] makes of two elements of a type, and the
   instructions it takes: one, or one for each half of 64 bits, and none that
   computes on predicates. *)
let comparisons =
  let is_compare line =
    List.exists
      (fun name -> contains name line)
      [ "isetp"; "fsetp"; "dsetp"; "hsetp2" ]
  in
  let less = ("less", Ops.lt) and equal_to = ("equal", Ops.eq) in
  let at_most =
    ("at most", fun x y -> Ops.bitwise_or (Ops.lt x y) (Ops.eq x y))
  in
  let opposite (name, test) =
    ("not " ^ name, fun x y -> Ops.logical_not (test x y))
  in
  let on tests dts =
    List.concat_map (fun t -> List.map (fun dt -> (t, dt)) dts) tests
  in
  let ints = Dtype.[ Int8; Int32; Uint32; Int64; Uint64 ] in
  let floats = Dtype.[ Float16; Bfloat16; Float32; Float64 ] in
  let plain = [ less; equal_to ] in
  cases "a comparison takes one instruction, as its opposite does"
    ~id:(fun ((name, _), dt) -> Format.asprintf "%s, of %a" name Dtype.pp dt)
    (on (plain @ List.map opposite plain) (ints @ floats)
    @ on [ at_most; opposite at_most ] floats)
    (fun ((_, test), dt) ->
      let load slot = Ops.load (at (buffer slot 1 dt) (Ops.int 0)) [] in
      let out = at (buffer 0 1 Dtype.Bool) (Ops.int 0) in
      let k = sink "compared" [ Ops.store out (test (load 1) (load 2)) ] in
      let listed = lines (listing (compile (Lazy.force renderer) k)) in
      let count has = List.length (List.filter has listed) in
      let is_long = Dtype.is_int dt && Dtype.bitsize dt = 64 in
      equal int (if is_long then 2 else 1) (count is_compare);
      equal int 0 (count (contains "plop3")))

(* The lesser and the greater of an integer and another, or a constant, as the
   selections that ask for them. *)
let extrema =
  let ints = Dtype.[ Int8; Uint8; Int16; Uint16; Int32; Uint32 ] in
  let named = function true -> "least" | false -> "greatest" in
  let other = function true -> "a constant" | false -> "another" in
  let both f = List.concat_map f [ true; false ] in
  cases "the least or the greatest of integers takes one instruction"
    ~id:(fun (dt, least, by_constant) ->
      Format.asprintf "%s of %a and %s" (named least) Dtype.pp dt
        (other by_constant))
    (List.concat_map
       (fun dt -> both (fun l -> both (fun c -> [ (dt, l, c) ])))
       ints)
    (fun (dt, least, by_constant) ->
      let load slot = Ops.load (at (buffer slot 1 dt) (Ops.int 0)) [] in
      let x = load 1 in
      let y =
        if by_constant then Ops.const ~dtype:dt (`Int (Bigint.of_int 7))
        else load 2
      in
      let below = if least then Ops.lt x y else Ops.lt y x in
      let out = at (buffer 0 1 dt) (Ops.int 0) in
      let k = sink "extremum" [ Ops.store out (Ops.where below x y) ] in
      let listed = lines (listing (compile (Lazy.force renderer) k)) in
      let count name = List.length (List.filter (contains name) listed) in
      equal (list int) ~msg:"imnmx, isetp, sel" [ 1; 0; 0 ]
        (List.map count [ "imnmx"; "isetp"; "sel " ]))

(* A thread that divides ordinary operands reads the lines up to [exit] without
   a jump taken. *)
let rare_after_exit =
  test "the work of a division's rare operands stands after the exit" (fun () ->
      let load slot = Ops.load (at (buffer slot 1 Float32) (Ops.int 0)) [] in
      let quotient = Ops.alu (load 1) Op.Fdiv [ load 2 ] in
      let out = at (buffer 0 1 Float32) (Ops.int 0) in
      let k = sink "divided" [ Ops.store out quotient ] in
      let listed = lines (listing (compile (Lazy.force renderer) k)) in
      let is_exit = contains "exit" and is_jump = contains "bra " in
      let before = List.take_while (Fun.negate is_exit) listed in
      let after = List.drop_while (Fun.negate is_exit) listed in
      equal int 1 (List.length (List.filter is_jump before));
      equal int 1 (List.length (List.filter is_jump after)))

(* Each of 20 sums adds the products of 8 values by those of a row of a matrix,
   as a thread computes several elements of a product. All but the last product
   by a value can leave it to the next, 152 in all, and as many groups of
   threads run as where they don't. *)
let products_in_turn =
  test "products by one factor follow one another" (fun () ->
      let rows = 20 and columns = 8 in
      let load slot n k =
        Ops.load (at (buffer slot n Dtype.Float32) (Ops.int k)) []
      in
      let sum row =
        let factor k = load 2 (rows * columns) ((columns * row) + k) in
        List.init columns (fun k -> Ops.mul (load 1 columns k) (factor k))
        |> List.fold_left Ops.O.( + ) (load 3 rows row)
      in
      let store row =
        Ops.store (at (buffer 0 rows Float32) (Ops.int row)) (sum row)
      in
      let k = sink "products" [ Ops.group (List.init rows store) ] in
      let listed = lines (listing (compile (Lazy.force renderer) k)) in
      let products = List.filter (contains "fmul") listed in
      let keeping = List.filter (contains "keep") products in
      equal int (rows * columns) (List.length products);
      greater int ~than:120 (List.length keeping))

(* A list that holds [n] registers names at least the file's first [n], and a
   thread takes all up to the highest, with two that the processor keeps. A
   group in step in each quarter of a processor is 128 threads, and a launch
   admits 1024. *)
let room_for_groups =
  test "a thread may hold what the groups that a launch admits leave it"
    (fun () ->
      let isa =
        match (Lazy.force renderer).output with
        | Instructions isa -> isa
        | Source _ -> fail "a compiler writes the instructions"
      in
      let room ?(shared = 0) ~workgroups held =
        let buffer = Shape.placeholder ~slot:0 ~addrspace:Local [ shared ] in
        let lines = if shared = 0 then [] else [ buffer Dtype.Uint8 ] in
        match isa.pace with
        | Some (Waits { room; _ }) ->
            List.nth (room lines ~workgroups ~threads:128 [ 0; 0; held ]) 2
        | _ -> fail "no thread waits"
      in
      let registers = Array.of_list (List.nth (isa.files 1) 2).registers in
      let most = Array.length registers in
      let admitted held =
        let taken = (Ops.param_arg_of registers.(held - 1)).slot + 1 + 2 in
        let admits n =
          taken <= Rig_nv_abi.Launch.max_registers ~threads:(128 * n)
        in
        List.length (List.filter admits (List.init 8 succ))
      in
      for held = 1 to most do
        let msg = Printf.sprintf "%d registers held" held in
        let may = Int.min most (room ~workgroups:1_000_000 held) in
        equal int ~msg (admitted held) (admitted may);
        if may < most && admitted held < 8 then
          less int ~msg ~than:(admitted held) (admitted (may + 1));
        (* A workgroup is one group in each quarter of a processor. *)
        at_least int ~msg ~than:most (room ~workgroups:1 held);
        (* As many run at once as have their shared memory. *)
        let shares (kib, n) =
          let may = room ~shared:(kib * 1024) ~workgroups:1_000_000 held in
          equal int ~msg
            (Int.min n (admitted held))
            (admitted (Int.min most may))
        in
        List.iter shares [ (24, 4); (32, 3); (48, 2) ]
      done;
      (* An order may hold more than a thread has, some of it on the stack: one
         group runs. *)
      let past held =
        at_least int
          ~msg:(Printf.sprintf "%d registers held" held)
          ~than:most
          (room ~workgroups:1_000_000 held)
      in
      List.iter past [ most + 1; 509; 510; 100_000 ])

(* The sizes at which one kernel, made to state them, took an RTX 5000 Ada the
   same time or longer, and the last of each step with the next, where the
   blocks' own and the driver's 1 KiB are 100 KiB. *)
let blocks_at_once =
  cases "a processor runs the workgroups that have their shared memory"
    ~id:(fun (bytes, n) -> Printf.sprintf "%d of %d bytes" n bytes)
    [
      (16384, 5);
      (18432, 5);
      (19456, 5);
      (19457, 4);
      (19600, 4);
      (24576, 4);
      (24577, 3);
      (32768, 3);
      (32784, 3);
      (33024, 3);
      (33025, 2);
      (34816, 2);
      (49152, 2);
      (50176, 2);
      (50177, 1);
      (101376, 1);
      (101377, 0);
    ]
    (fun (shared_bytes, n) ->
      equal int n (Rig_nv_abi.Launch.max_blocks ~shared_bytes))

let machine kind = Vendor.machine kind ~widths:[ 1 ] ~threads:[ 1 ]

(* The element at [from] of a buffer of [values], copied to one place of another
   or in a loop to each of its places. *)
type place = At of int | Each

type copy = {
  dt : Dtype.t;
  values : Dtype.value array;
  from : int;
  into : place;
}

let copy =
  let open Gen in
  let* dt = of_list ~pp:Dtype.pp every in
  let* n = int_range 1 9 in
  let constant_place = of_list (List.filter (fun k -> k < n) [ 0; 3; n - 1 ]) in
  let+ values = array ~size:(constant n) (Dtypes.value_of dt)
  and+ from = constant_place
  and+ into = one_of [ map (fun k -> At k) constant_place; constant Each ] in
  { dt; values; from; into }

let pp_copy ppf c =
  Format.fprintf ppf "%a, %d of %d to %s" Dtype.pp c.dt c.from
    (Array.length c.values)
    (match c.into with At k -> string_of_int k | Each -> "each")

let copies kind =
  let m = machine kind in
  let drawn = Gen.(list ~size:(int_range 1 4) copy) in
  let pp = Format.pp_print_list pp_copy in
  prop "elements at constant places" ~count:60 (Gen.with_pp pp drawn)
    (fun copies ->
      let copied k c =
        let n = Array.length c.values in
        let x =
          Ops.load (at (buffer ((2 * k) + 1) n c.dt) (Ops.int c.from)) []
        in
        let set i = Ops.store (at (buffer (2 * k) n c.dt) i) x in
        match c.into with
        | At place -> set (Ops.int place)
        | Each ->
            let i = range ~axis:k n in
            Ops.end_ (set i) [ i ]
      in
      let prg =
        compile (m.renderer ()) (sink "copies" (List.mapi copied copies))
      in
      let inputs = List.mapi (fun k c -> ((2 * k) + 1, c.values)) copies in
      let out = m.run prg inputs in
      cover "one place" (List.exists (fun c -> c.into <> Each) copies);
      cover "a loop" (List.exists (fun c -> c.into = Each) copies);
      cover "one element"
        (List.exists (fun c -> Array.length c.values = 1) copies);
      List.iteri
        (fun k c ->
          let want i _ =
            match c.into with
            | At p when p <> i -> Run.stored (of_int c.dt 0)
            | _ -> Run.stored c.values.(c.from)
          in
          equal
            ~msg:(Format.asprintf "%a" pp_copy c)
            (array Dtypes.value) (Array.mapi want c.values)
            (Array.map Run.stored (List.assoc (2 * k) out)))
        copies)

let stored (m : Selection_suite.machine) name effects inputs =
  List.assoc 0 (m.run (compile (m.renderer ()) (sink name effects)) inputs)

(* An access holds a displacement of 24 bits. *)
let past_a_displacement kind =
  test "an element 8 MiB into its buffer" (fun () ->
      let n = (1 lsl 20) + 2 in
      let x = Ops.load (at (buffer 1 n Float64) (Ops.int (n - 1))) [] in
      let store = Ops.store (at (buffer 0 1 Float64) (Ops.int 0)) x in
      let value k = `Float (Float.of_int k) in
      let out =
        stored (machine kind) "far" [ store ] [ (1, Array.init n value) ]
      in
      equal (array Dtypes.value) [| value (n - 1) |] out)

(* Each of [n] trips stores four values in turn, each at one of two places that
   the kernel loads, so that some are at one place, where the last stays. Two of
   them take longer to compute than those stored after them. *)
let scattered n =
  let i = range n in
  let element slot dt k =
    Ops.load (at (buffer slot (4 * n) dt) Ops.O.((i * int 4) + int k)) []
  in
  let store before k =
    let place = Ops.O.(element 1 Dtype.Int32 k land i32 1) in
    let x = element 2 Dtype.Float32 k in
    let x =
      if k mod 2 = 0 then Ops.alu x Op.Fdiv [ element 3 Float32 k ] else x
    in
    let out = Ops.after (buffer 0 (2 * n) Float32) before in
    [ Ops.store (at out Ops.O.((i * int 2) + place)) x ]
  in
  let last = List.fold_left store [] [ 0; 1; 2; 3 ] in
  {
    name = "stores in turn that may be at one place";
    sink = sink "scattered" [ Ops.end_ (List.hd last) [ i ] ];
    sizes = [ (1, Int32, 4 * n); (2, Float32, 4 * n); (3, Float32, 4 * n) ];
  }

(* Each thread of a workgroup copies [n] elements into shared memory, or zeros
   where [gated] and its place is odd, and reads those of the next thread. The
   copies of 8 bytes and of 16 are asynchronous. *)
let copied_ahead ~gated dt n =
  let groups = 3 and threads = 8 in
  let size = groups * threads * n in
  let group = range groups in
  let thread = Ops.range ~axis_type:Local (Int threads) [ 1 ] in
  let run buf from = Ops.v Shrink ~src:[ buf; from; Ops.int n ] in
  let shared = Shape.placeholder ~slot:2 ~addrspace:Local [ threads * n ] dt in
  let row = Ops.O.(((group * int threads) + thread) * int n) in
  let from =
    if gated then
      Shape.valid row (Ops.lt (Ops.mod_ thread (Ops.int 2)) (Ops.int 1))
    else row
  in
  let copy =
    Ops.store
      (run shared Ops.O.(thread * int n))
      (Ops.load (run (buffer 1 size dt) from) [])
  in
  let next = Ops.O.(Ops.mod_ (thread + int 1) (int threads) * int n) in
  let read = Ops.load (run (Ops.after shared [ copy ]) next) [] in
  {
    name =
      Format.asprintf "%d of %a%s copied ahead" n Dtype.pp dt
        (if gated then " or zeros" else "");
    sink =
      sink "ahead"
        [
          Ops.end_
            (Ops.store (run (buffer 0 size dt) row) read)
            [ group; thread ];
        ];
    sizes = [ (1, dt, size) ];
  }

(* Each thread of a workgroup leaves a value and its double in a shared buffer
   each, and adds those of the next thread. *)
let shared_twice =
  let threads = 8 in
  let thread = Ops.range ~axis_type:Local (Int threads) [ 1 ] in
  let x = Ops.load (at (buffer 1 threads Float32) thread) [] in
  let left slot x =
    let shared = Shape.placeholder ~slot ~addrspace:Local [ threads ] Float32 in
    Ops.after shared [ Ops.store (at shared thread) x ]
  in
  let next = Ops.mod_ Ops.O.(thread + int 1) (Ops.int threads) in
  let read shared = Ops.load (at shared next) [] in
  let sum = Ops.add (read (left 2 x)) (read (left 3 (Ops.add x x))) in
  let out = Ops.store (at (buffer 0 threads Float32) thread) sum in
  {
    name = "two shared buffers";
    sink = sink "shared_twice" [ Ops.end_ out [ thread ] ];
    sizes = [ (1, Float32, threads) ];
  }

(* The place of a shared buffer is in no register: each access adds it. *)
let shared_places =
  test "a load or a store adds its shared buffer's place" (fun () ->
      let prg = compile (Lazy.force renderer) shared_twice.sink in
      let added line =
        let line = List.hd (String.split_on_char ';' line) in
        match String.split_on_char ',' line with
        | [ _; _; n ] when contains "lds." line ->
            int_of_string_opt (String.trim n)
        | [ _; n; _ ] when contains "sts." line ->
            int_of_string_opt (String.trim n)
        | _ -> None
      in
      let places = List.filter_map added (lines (listing prg)) in
      equal (list int) [ 0; 0; 32; 32 ] (List.sort Int.compare places))

(* Each thread of a workgroup leaves [n] elements in each of two shared buffers,
   the last thread at the first place, and adds those that the next left. A
   place [last - 4 * thread] is a displacement and a register that is negative.
   The elements are doubled first or, where [copied], as they were loaded: 8
   bytes and 16 are then copied asynchronously. *)
let mirrored ~copied dt n =
  let threads = 8 in
  let size = threads * n in
  let thread = Ops.range ~axis_type:Local (Int threads) [ 1 ] in
  let run buf from = Ops.v Shrink ~src:[ buf; from; Ops.int n ] in
  let row t = Ops.O.(t * int n) in
  let last = Ops.int (4 * (threads - 1)) and back = Ops.int (-4) in
  let place t = Ops.O.(last + (t * back)) in
  let next = Ops.mod_ Ops.O.(thread + int 1) (Ops.int threads) in
  let left slot =
    let x = Ops.load (run (buffer (slot - 2) size dt) (row thread)) [] in
    let x = if copied then x else Ops.add x x in
    let shared = Shape.placeholder ~slot ~addrspace:Local [ 4 * threads ] dt in
    let stored = Ops.store (run shared (place thread)) x in
    Ops.load (run (Ops.after shared [ stored ]) (place next)) []
  in
  let sum = Ops.add (left 3) (left 4) in
  let out = Ops.store (run (buffer 0 size dt) (row thread)) sum in
  {
    name =
      Format.asprintf "%d of %a%s from the last place" n Dtype.pp dt
        (if copied then " copied" else "");
    sink = sink "mirrored" [ Ops.end_ out [ thread ] ];
    sizes = [ (1, dt, size); (2, dt, size) ];
  }

(* Runs of 1, 2, 4, 8 and 16 bytes. *)
let from_the_last kind =
  let runs =
    Dtype.[ (Uint8, 1); (Int16, 1); (Float32, 1); (Float64, 1); (Float32, 4) ]
  in
  List.concat_map
    (fun copied ->
      List.map (fun (dt, n) -> Vendor.agrees kind (mirrored ~copied dt n)) runs)
    [ false; true ]

(* Each thread of a workgroup leaves the double of [n] elements in shared memory
   and, where its place is even, copies [n] others over them, or zeros where
   [gated] and it is past the first half. It reads those of the next thread. *)
let copied_over ~gated dt n =
  let threads = 8 in
  let size = threads * n in
  let thread = Ops.range ~axis_type:Local (Int threads) [ 1 ] in
  let run buf from = Ops.v Shrink ~src:[ buf; from; Ops.int n ] in
  let row t = Ops.O.(t * int n) in
  let loaded slot from = Ops.load (run (buffer slot size dt) from) [] in
  let shared = Shape.placeholder ~slot:3 ~addrspace:Local [ size ] dt in
  let doubled =
    let x = loaded 1 (row thread) in
    Ops.store (run shared (row thread)) (Ops.add x x)
  in
  let is_even = Ops.lt (Ops.mod_ thread (Ops.int 2)) (Ops.int 1) in
  let copy =
    let into = Shape.valid (row thread) is_even in
    let in_first_half = Ops.lt thread (Ops.int (threads / 2)) in
    let from =
      if gated then Shape.valid (row thread) in_first_half else row thread
    in
    Ops.store (run (Ops.after shared [ doubled ]) into) (loaded 2 from)
  in
  let next = row (Ops.mod_ Ops.O.(thread + int 1) (Ops.int threads)) in
  let read = Ops.load (run (Ops.after shared [ copy ]) next) [] in
  let out = Ops.store (run (buffer 0 size dt) (row thread)) read in
  {
    name =
      Format.asprintf "%d of %a%s copied where a gate holds" n Dtype.pp dt
        (if gated then " or zeros" else "");
    sink = sink "over" [ Ops.end_ out [ thread ] ];
    sizes = [ (1, dt, size); (2, dt, size) ];
  }

let runs_copied = Dtype.[ (Float32, 2); (Float32, 4); (Float16, 4) ]

let gated_copies =
  test "a copy that a gate guards is asynchronous" (fun () ->
      let check gated (dt, n) =
        let { sink; _ } = copied_over ~gated dt n in
        let prg = compile (Lazy.force renderer) sink in
        let listed = lines (listing prg) in
        let count name = List.length (List.filter (contains name) listed) in
        equal ~msg:"copies" int 1 (count "ldgsts.");
        equal ~msg:"loads" int 1 (count "ldg.")
      in
      List.iter (check false) runs_copied;
      List.iter (check true) runs_copied)

let copies_ahead kind =
  let of_type (dt, n) =
    List.map
      (fun gated -> Vendor.agrees kind (copied_ahead ~gated dt n))
      [ false; true ]
  in
  let over gated (dt, n) = Vendor.agrees kind (copied_over ~gated dt n) in
  List.map (over false) runs_copied
  @ List.map (over true) runs_copied
  @ List.concat_map of_type
      Dtype.
        [ (Float32, 2); (Float32, 4); (Float16, 4); (Uint8, 16); (Int32, 1) ]

let tensor_products kind =
  let of_core n (core : Tc.t) =
    let { Tc.dtype_in; dtype_out; _ } = core and _, _, tile = Tc.dims core in
    let product sizes =
      Vendor.agrees kind
        ~under:[ B (Setting.allow_tf32, true) ]
        (tensor_product ~core:n sizes dtype_in dtype_out)
    in
    group
      (Printf.sprintf "core %d, %d at a time" n tile)
      (List.map product
         [ (32, 32, 32); (32, 16, 14); (30, 16, 16); (16, 13, 24) ])
  in
  List.mapi of_core (Tc.cuda "sm_89")

(* The floats of 8 bits are read from bytes, and each result is stored as its
   bits, or -1 for a NaN, whose sign is any. *)
let small_floats kind =
  let small = Dtype.(fp8_ocp @ fp8_fnuz) in
  let is_small dt = Dtype.mem dt small in
  let every = small @ Dtype.[ Float16; Bfloat16; Float32; Float64 ] in
  let bits x = Ops.cast (Ops.bitcast x Uint8) Int32 in
  let of_type from =
    let n = 256 in
    let i = range n in
    let held = if is_small from then Dtype.Uint8 else from in
    let x = Ops.load (at (buffer 1 n held) i) [] in
    let x = if is_small from then Ops.bitcast x from else x in
    let store k x =
      let x =
        if is_small (Ops.dtype x) then
          Ops.where (Ops.ne x x) (i32 (-1)) (bits x)
        else x
      in
      Ops.store (at (buffer (k + 2) n (Ops.dtype x)) i) x
    in
    let casts =
      List.filter (fun into -> is_small from || is_small into) every
      |> List.map (Ops.cast x)
    in
    let less = Ops.lt x (Ops.const ~dtype:from (`Float 0.)) in
    let stores = List.mapi store (less :: Ops.add x x :: casts) in
    Vendor.agrees kind
      {
        name = Format.asprintf "%a cast, doubled and compared" Dtype.pp from;
        sink = sink "small_floats" [ Ops.end_ (Ops.group stores) [ i ] ];
        sizes = [ (1, held, n) ];
      }
  in
  List.map of_type every

let () =
  let on kind =
    group ("on " ^ kind)
      [
        Vendor.agrees kind (elementwise 1024);
        Vendor.agrees kind (first Uint32);
        group "launches of programs" (List.map (Vendor.agrees kind) launches);
        copies kind;
        past_a_displacement kind;
        Vendor.agrees kind (scattered 64);
        group "shared memory"
          ((Vendor.agrees kind shared_twice :: from_the_last kind)
          @ copies_ahead kind);
        group "tensor cores" (tensor_products kind);
        group "floats of 8 bits" (small_floats kind);
      ]
  in
  (* An operation on 4 lanes is selected as 4 on one, and [copies] loads and
     stores one element. No instruction is a whole group's, so a group of one
     thread, as the kernels above are of, has the instructions of one of 8. *)
  let suite =
    Selection_suite.tests (Vendor.machine "CUDA" ~widths:[ 4 ] ~threads:[ 8 ])
  in
  exit
    (run "Tolk.Nvidia selected"
       [
         lists;
         comparisons;
         extrema;
         rare_after_exit;
         products_in_turn;
         room_for_groups;
         blocks_at_once;
         shared_places;
         gated_copies;
         on "CUDA";
         on "NV";
         group "in NVIDIA's instructions" suite;
       ])
