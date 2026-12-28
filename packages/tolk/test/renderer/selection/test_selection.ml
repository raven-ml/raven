open Windtrap
open Tolk
open Selection_kernels

(* The host's instructions, run on it. The suites beside this one hold each
   instruction set's listings. *)

let host renderer =
  {
    Selection_suite.renderer;
    run = (fun prg buffers -> Run.on_host prg buffers);
    widths;
    threads = [ 1 ];
  }

(* A host's instructions keep constants beside their code. *)
let reads_its_table opts =
  let bytes = "\x03\x09\x01\xff" in
  let want = Array.init 4 (fun i -> of_int Uint8 (Char.code bytes.[i])) in
  let prg = compile (Run.instructions ()) (table ~opts bytes) in
  equal (array Dtypes.value) want (List.assoc 0 (Run.on_host prg []))

(* The place [k] of a buffer of [n] elements, as [plus] added in [of_]. *)
let place =
  let open Gen in
  let* of_ = of_list ~pp:Dtype.pp Dtype.ints in
  let* n = frequency [ (1, int_range 1 128); (1, int_range 129 300) ] in
  let least = constant (Dtype.min of_) in
  let most = min (n - 1) (Dtype.Value.to_int (Dtype.max Int8)) in
  let+ plus = frequency [ (3, Dtypes.value_of of_); (1, least) ]
  and+ k = int_range 0 most in
  (of_, n, plus, k)

let pp_place ppf (of_, n, plus, k) =
  Format.fprintf ppf "%d of %d, %a added in %a" k n (Testable.pp Dtypes.value)
    plus Dtype.pp of_

(* A machine adds the terms at 64 bits, whichever set it has. *)
let sums_to_its_index (of_, n, plus, k) =
  let x = Shape.param ~addrspace:Alu 1 of_ in
  let i = Ops.add x (Ops.const ~dtype:of_ (plus :> Dtype.const)) in
  let storage = buffer 0 n Uint8 in
  let pointer _ = fail "no place in a place" in
  let m = Selection.address ~pointer (at storage i) in
  let before = Dtype.truncate of_ Dtype.Value.(of_int k + -plus) in
  let value u =
    match Interpreter.eval ~params:[ (1, before) ] u with
    | #Dtype.value as v -> Dtype.Value.to_z v
    | `Invalid -> fail "no value"
  in
  let index = Option.fold m.index ~none:Bigint.zero ~some:value in
  let is_apart = not (Int64.equal m.disp 0L) in
  let is_zero = Bigint.equal (Dtype.Value.to_z plus) Bigint.zero in
  cover "a constant apart" is_apart;
  cover "a constant apart, of more elements than the type counts"
    (is_apart && of_ = Int8 && n > 128);
  cover "none apart from a signed sum"
    ((not is_apart) && (not is_zero) && Dtype.mem of_ Dtype.sints);
  equal Uops.uop ~msg:"its base" storage m.base;
  equal int ~msg:"its scale" 1 m.scale;
  equal Dtypes.z (Bigint.of_int k)
    (Bigint.signed_extract Bigint.(index + of_int64 m.disp) 0 64)

(* An index of 64 bits, from [least] to [most], cut to [cut]: at either end it
   is the value the cut leaves, and it is read as it was only where [cut] holds
   both ends. *)
let cut_ranges =
  let ranges cut =
    let bottom = Dtype.Value.to_z (Dtype.min cut) in
    let top = Dtype.Value.to_z (Dtype.max cut) in
    [
      (cut, bottom, top, true);
      (cut, Bigint.pred bottom, top, false);
      (cut, bottom, Bigint.succ top, false);
    ]
  in
  List.concat_map ranges Dtype.[ Int32; Uint32 ]

let range_name (cut, least, most, _) =
  Format.asprintf "%a to %a at %a" Bigint.pp_print least Bigint.pp_print most
    Dtype.pp cut

let extends_what_it_cut (cut, least, most, is_kept) =
  let vmin_vmax = (`Int least, `Int most) in
  let x = Shape.param ~addrspace:Alu ~vmin_vmax 1 Int64 in
  let index = Selection.Upper_cleared.extended_index (Ops.cast x cut) in
  let holds_at n =
    let want = Dtype.truncate cut (`Int n) in
    match Interpreter.eval ~params:[ (1, `Int n) ] index with
    | #Dtype.value as v -> equal Dtypes.value want v
    | `Invalid -> fail "no value"
  in
  equal bool ~msg:"read as it was" is_kept (index == x);
  List.iter holds_at [ least; most ]

(* What an element at a place adds to: the buffer itself, or the address of a
   run of it or of a constant table. The effects before it order this and not
   what the address is computed from. *)
let adds_to_storage addrspace =
  let buffer = Shape.placeholder ~slot:0 ~addrspace [ 16 ] Float32 in
  let i = range 4 in
  let filled =
    Ops.end_
      (Ops.store (at buffer i) (Ops.const ~dtype:Float32 (`Float 1.)))
      [ i ]
  in
  let after = Ops.after buffer [ filled ] in
  let run = Ops.v Op.Shrink ~src:[ after; Ops.int 4; Ops.int 8 ] in
  let in_register = Shape.param ~addrspace:Alu 9 Dtype.Uint64 in
  let base x =
    let pointer (m : Selection.memory) =
      equal Uops.uop ~msg:"no effect in a pointer" (Ops.without_after m.base)
        m.base;
      in_register
    in
    (Selection.address ~pointer (at x (Ops.int 1))).base
  in
  equal Uops.uop ~msg:"a buffer" buffer (base buffer);
  equal Uops.uop ~msg:"a buffer after its stores" after (base after);
  equal Uops.uop ~msg:"a run of a buffer after its stores"
    (Ops.after in_register [ filled ])
    (base run);
  let table = Ops.v ~arg:(Bytes "table") Op.Binary in
  equal Uops.uop ~msg:"a constant table" in_register (base table)

(* Every high half of a float32 is one to round, and up only where the low half
   is more than half of a step, or is that and leaves the high one odd. So these
   low halves, around none, half and a whole step, stand for all. *)
let rounds_to_bfloat16 () =
  let low = [| 0; 1; 0x7fff; 0x8000; 0x8001; 0xffff |] in
  let n = 0x10000 * Array.length low in
  let given i =
    ((i / Array.length low) lsl 16) lor low.(i mod Array.length low)
  in
  let i = range n in
  let x = Ops.bitcast (at (buffer 1 n Uint32) i) Float32 in
  let rounded = Ops.bitcast (Ops.cast x Bfloat16) Uint16 in
  let store = Ops.store (at (buffer 0 n Uint16) i) rounded in
  let k = sink ~opts:[ upcast 0 16 ] "rounded" [ Ops.end_ store [ i ] ] in
  let out =
    Run.on_host
      (compile (Run.instructions ()) k)
      [ (1, Array.init n (fun i -> of_int Uint32 (given i))) ]
  in
  let is_nan bits = bits land 0x7fff > 0x7f80 in
  let wrong i got =
    let x = given i and got = Dtype.Value.to_int got in
    let high = x lsr 16 and low = x land 0xffff in
    let up = low > 0x8000 || (low = 0x8000 && high land 1 = 1) in
    let want = high + Bool.to_int up in
    let agrees =
      if x land 0x7fff_ffff > 0x7f80_0000 then is_nan got else got = want
    in
    if agrees then None
    else Some (Printf.sprintf "%#x gives %#x, not %#x" x got want)
  in
  let out = Array.to_seq (List.assoc 0 out) in
  equal (list string) []
    (List.of_seq (Seq.take 8 (Seq.filter_map Fun.id (Seq.mapi wrong out))))

let renderer (device, renderer, arch) =
  Device.renderer { Helpers.Target.empty with device; renderer; arch }

let nvidia = ("CUDA", "NVIDIA", "sm_89")
let amd = ("AMD", "AMD", "gfx1201")
let x86 = ("CPU", "X86", "x86_64,x86-64-v3")

let sets =
  let set ((_, name, _) as target) =
    Selection_suite.selected name (fun () -> renderer target)
  in
  List.map set
    [
      nvidia;
      amd;
      x86;
      ("CPU", "ARM64", "arm64,generic");
      ("CPU", "RISCV64", "riscv64,rv64gc,v");
    ]

(* A set, a word it rotates, and the instruction that does. *)
let rotating =
  let host = Dtype.[ Uint32; Uint64 ] and gpu = [ Dtype.Uint32 ] in
  let set target dts mnemonic =
    List.map (fun dt -> (target, dt, mnemonic)) dts
  in
  List.concat
    [
      set nvidia gpu "shf.l.u64.hi";
      set amd gpu "v_alignbit_b32";
      set x86 host "rorx";
      set ("CPU", "ARM64", "arm64,generic") host "extr";
      set ("CPU", "RISCV64", "riscv64,rva23u64") host "rori";
    ]

let rotates_in_one (((device, _, _) as target), dt, mnemonic) =
  let r = renderer target in
  let threads = if device = "CPU" then 1 else 8 in
  let rotating (read, dts) op =
    let dts =
      String.concat " " (List.map (Format.asprintf "%a" Dtype.pp) dts)
    in
    let name = Printf.sprintf "%s rotating by 7%s %s" (Op.name op) read dts in
    let c = List.find (fun (c : computation) -> c.name = name) computations in
    let listed = lines (listing (compile r (one ~threads c 1))) in
    List.length (List.filter (contains mnemonic) listed)
  in
  let each ((read, _) as computed) =
    equal (list int) ~msg:("a rotation" ^ read) [ 1; 1; 1 ]
      (List.map (rotating computed) Op.[ Add; Or; Xor ])
  in
  List.iter each
    [ ("", [ dt ]); (", added", [ dt; dt ]); (", with other bits", [ dt; dt ]) ]

let is_no_rotation dt =
  let x = Shape.param 0 dt and w = Dtype.bitsize dt in
  let by n =
    let k n = Shape.const_like x (`Int (Bigint.of_int n)) in
    let left = Ops.alu x Shl [ k n ] and right = Ops.alu x Shr [ k (w - n) ] in
    Option.map snd (Selection.rotation (Ops.alu left Or [ right ]))
  in
  equal
    (list (option int))
    [ None; Some (w - 1); Some 1; None ]
    (List.map by [ 0; 1; w - 1; w ])

let few () = Checked.holding_few (Run.instructions ())

let () =
  exit
    (run "Selection"
       (cases "a kernel reads its table"
          ~id:(function [] -> "byte by byte" | _ -> "as a vector")
          [ []; [ upcast 0 4 ] ]
          reads_its_table
       :: test "a float32 is rounded to bfloat16 to nearest, to even at half"
            rounds_to_bfloat16
       :: prop "an index in its storage is its terms' sum at 64 bits" ~count:400
            (Gen.with_pp pp_place place)
            sums_to_its_index
       :: cases "an index cut to 32 bits has the value the cut leaves"
            ~id:range_name cut_ranges extends_what_it_cut
       :: cases
            "an element adds to its buffer, and in a run of one to its address"
            ~id:(Format.asprintf "%a" Dtype.pp_addr_space)
            Dtype.[ Global; Local; Private ]
            adds_to_storage
       :: group "every set" sets
       :: cases "a word rotated by a constant takes one instruction"
            ~id:(fun ((_, name, _), dt, _) ->
              Format.asprintf "%a on %s" Dtype.pp dt name)
            rotating rotates_in_one
       :: cases "a word rotated by none or all of its bits is no rotation"
            ~id:(Format.asprintf "%a" Dtype.pp)
            Dtype.[ Uint32; Uint64 ]
            is_no_rotation
       :: group "listed for a processor that holds few"
            (Selection_suite.kernels (host few))
       :: Selection_suite.tests (host Run.instructions)))
