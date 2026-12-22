open Windtrap
open Tolk
open Selection_kernels

(* The host's instructions, run on it. The suites beside this one hold each
   instruction set's listings. *)

let host =
  {
    Selection_suite.renderer = Run.instructions;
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
let reads_its_table () =
  let bytes = "\x03\x09\x01\xff" in
  let want = Array.init 4 (fun i -> of_int Uint8 (Char.code bytes.[i])) in
  let prg = compile (Run.instructions ()) (table bytes) in
  equal (array Dtypes.value) want (List.assoc 0 (Run.on_host prg []))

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
       :: test "a kernel reads its table" reads_its_table
       :: Selection_suite.tests host))
