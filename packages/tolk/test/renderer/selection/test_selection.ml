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

(* A launch of [groups] blocks of [threads] iterations each runs those of the
   loop's own it numbers: blocks past the loop's end run none. *)
let runs_its_blocks (groups, threads) =
  let n = 10 in
  let i = range n in
  let x = Ops.add (at (buffer 1 n Int32) i) (i32 100) in
  let prg =
    compile (Run.instructions ())
      (sink "blocks" [ Ops.end_ (Ops.store (at (buffer 0 n Int32) i) x) [ i ] ])
  in
  let image = require_ok (Rig.Image.load Rig.host (Uops.binary_of prg)) in
  let fn = require_some (Rig.Image.resolve image Codegen.symbol) in
  let s =
    Rig.Submission.(
      make Rig.host
        [| launch ~refs:[| write 0 ~at:0; read 1 ~at:8 |] fn ~params:24 |])
  in
  let params = Bytes.make 24 '\000' in
  Bytes.set_int32_le params 20 (Int32.of_int n);
  let ints f = Array.init n (fun i -> of_int Int32 (f i)) in
  let out = Run.buffer Rig.host Int32 (ints (fun _ -> -1)) in
  let buffers = [| out; Run.buffer Rig.host Int32 (ints Fun.id) |] in
  let args =
    {
      Rig.Submission.groups = (groups, 1, 1);
      threads = (threads, 1, 1);
      shared = 0;
      params;
    }
  in
  ignore (Rig.submit s ~buffers ~args:[| args |] : Rig.Point.t);
  let want = ints (fun i -> if i < groups * threads then 100 + i else -1) in
  equal (array Dtypes.value) want (Run.values Int32 out)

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
  let base, c, deps = Selection.terms (at (buffer 0 n Uint8) i) in
  let before = Dtype.truncate of_ Dtype.Value.(of_int k + -plus) in
  let value u =
    match Interpreter.eval ~params:[ (1, before) ] u with
    | #Dtype.value as v -> Dtype.Value.to_z v
    | `Invalid -> fail "no value"
  in
  let base = Option.fold base ~none:Bigint.zero ~some:value in
  let is_apart = not (Int64.equal c 0L) in
  let is_zero = Bigint.equal (Dtype.Value.to_z plus) Bigint.zero in
  cover "a constant apart" is_apart;
  cover "a constant apart, of more elements than the type counts"
    (is_apart && of_ = Int8 && n > 128);
  cover "none apart from a signed sum"
    ((not is_apart) && (not is_zero) && Dtype.mem of_ Dtype.sints);
  equal int ~msg:"effects before it" 0 (List.length deps);
  equal Dtypes.z (Bigint.of_int k)
    (Bigint.signed_extract Bigint.(base + of_int64 c) 0 64)

let few () = Checked.holding_few (Run.instructions ())

let () =
  let blocks =
    cases "a launch runs the iterations its blocks number, of 10"
      ~id:(fun (h, w) -> Printf.sprintf "%d x %d" h w)
      [ (1, 10); (3, 4); (10, 1); (4, 4); (7, 2); (2, 3) ]
      runs_its_blocks
  in
  exit
    (run "Selection"
       (blocks
       :: cases "a kernel reads its table"
            ~id:(function [] -> "byte by byte" | _ -> "as a vector")
            [ []; [ upcast 0 4 ] ]
            reads_its_table
       :: prop "an index in its storage is its terms' sum at 64 bits" ~count:400
            (Gen.with_pp pp_place place)
            sums_to_its_index
       :: group "listed for a processor that holds few"
            (Selection_suite.kernels (host few))
       :: Selection_suite.tests (host Run.instructions)))
