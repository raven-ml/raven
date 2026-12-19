(* Tests of Tolk_engine on another machine's host: the other machine is rig's
   test agent, a real process on the loopback (Remote_job). *)

open Windtrap
open Tolk
module Engine = Tolk_engine

(* Another machine's host compiles for its arch: on x86-64 its level, which
   Clang takes as its processor, on arm64 the base architecture, each with the
   features its arch names, untuned. *)
let compiles_for_its_arch () =
  let h = Remote_job.shared_host () in
  (* The target alone, which needs no Clang. *)
  let t =
    match Engine.target h with
    | t -> t
    | exception (Device.Uncomputable _ as e) ->
        skip ~reason:(Printexc.to_string e) ()
  in
  let processor =
    match String.split_on_char '+' (Rig.arch h) with
    | "arm64" :: features -> "generic" :: features
    | "riscv64" :: features -> "rv64gc" :: features
    | level :: features when Rig.instruction_set h = "x86_64" ->
        level :: features
    | _ -> fail ("an arch this test has no target for: " ^ Rig.arch h)
  in
  equal string (String.concat "," (Rig.instruction_set h :: processor)) t.arch;
  equal string "CPU" t.device;
  let renderer =
    match Rig.instruction_set h with
    | _ when not (Setting.value Setting.machine_code) -> "CLANG"
    | "x86_64" -> "X86"
    | "arm64" -> "ARM64"
    | "riscv64" -> "RISCV64"
    | _ -> "CLANG"
  in
  equal string renderer t.renderer

(* out[i] = a[i] * n + b[i] for [size] elements, where out, a and b are the
   parameters 0, 1 and 2 and n a variable. *)
let axpy size =
  let open Ops.O in
  let buffer slot = Shape.placeholder ~slot [ size ] Float32 in
  let n =
    Ops.variable ~dtype:Int32 "n" (Dtype.Value.of_int 0)
      (Dtype.Value.of_int 100)
  in
  let i = Ops.range ~axis_type:Weak (Int size) [ 0 ] in
  let at b = Ops.index (buffer b) [ i ] in
  Ops.sink ~kernel:(Ops.kernel_info ~name:"axpy" ())
    [ Ops.end_ (Ops.store (at 0) ((at 1 * Ops.cast n Float32) + at 2)) [ i ] ]

(* A time of a schedule on another machine's host is its kernel's time there,
   which lies within the host's times around the call, and runs the schedule
   once there: one submit of its launch's values. *)
let timed () =
  let h = Remote_job.shared_host () in
  let size = 1024 in
  let prg = Codegen.to_program (axpy size) (Run.renderer h) in
  let s =
    Engine.link_call
      ~devices:(fun _ -> h)
      (Ops.call prg
         (List.init 3 (fun slot ->
              Shape.param ~shape:[ Ops.Int size ] ~device:(Rig.name h) slot
                Float32)))
  in
  let slots = Engine.slots s in
  let before = Rig.submitted h in
  let t0 = Rig_clock.now () in
  let t = Engine.time ~vars:[ ("n", 3) ] s slots in
  let window = Float.of_int (Rig_clock.now () - t0) *. 1e-9 in
  greater ~msg:"the time" float_exact ~than:0. t;
  at_most ~msg:"the time" float_exact ~than:window t;
  equal ~msg:"its submits" int (before + 1) (Rig.submitted h)

let () =
  exit
    (run "Tolk_engine on another machine's host"
       [
         test "another machine's host compiles for its arch"
           compiles_for_its_arch;
         test "a time is its kernel's time there, within the call" timed;
       ])
