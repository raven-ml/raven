(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

(* [answer phrase] is what the toplevel prints for [phrase]. *)
let answer phrase =
  let b = Buffer.create 64 in
  let ppf = Format.formatter_of_buffer b in
  let phrase = !Toploop.parse_toplevel_phrase (Lexing.from_string phrase) in
  ignore (Toploop.execute_phrase true ppf phrase);
  Format.pp_print_flush ppf ();
  Buffer.contents b

(* Device sets *)

(* Each test opens software devices of its own names: a lost device stays
   lost. *)
let with_devices names f =
  let ds = List.map (fun n -> Result.get_ok (Rig.software n)) names in
  Fun.protect
    ~finally:(fun () -> List.iter Rig.close ds)
    (fun () -> f ds (Nx.devices ds))

let set_reads =
  test "work on a set leaves it as observed" @@ fun () ->
  with_devices [ "nx-top-reads-0"; "nx-top-reads-1" ] @@ fun _ (module S) ->
  let before = Nx_top.observe_devices S.v in
  let x = Nx.place (S.split ~axis:0) (Nx.arange Nx.float32 0 8 1) in
  ignore (Nx.to_array (Nx.place Nx.Host.on (Nx.mul x x)) : float array);
  ignore (Nx.Devices.to_list S.v, Nx.Devices.has_kernels S.v);
  equal int before (Nx_top.observe_devices S.v)

let one_device =
  test "a set of one device changes as the device's observation does"
  @@ fun () ->
  with_devices [ "nx-top-one" ] @@ fun ds (module S) ->
  let d = List.hd ds in
  let observed () = (Rig_top.observe d, Nx_top.observe_devices S.v) in
  let _, set = observed () in
  Rig.set_budget d 4096;
  let budget, set' = observed () in
  Rig.lose d "lost on purpose";
  let lost, set'' = observed () in
  equal (list int) [ 4096; -1 ] [ budget; lost ];
  not_equal int ~msg:"budget set" set set';
  not_equal int ~msg:"lost" set' set'';
  not_equal int ~msg:"lost and budget set" set set''

(* A change of the second device's state changes the set's, as the first's
   does. *)
let changes =
  cases "a set changes when one of its devices does" ~id:fst
    [
      ("budget-first", fun d _ -> Rig.set_budget d 1);
      ("budget-second", fun _ e -> Rig.set_budget e 1);
      ("lost-first", fun d _ -> Rig.lose d "lost on purpose");
      ("lost-second", fun _ e -> Rig.lose e "lost on purpose");
    ]
  @@ fun (what, change) ->
  let names = List.map (Printf.sprintf "nx-top-%s-%d" what) [ 0; 1 ] in
  with_devices names @@ fun ds (module S) ->
  let before = Nx_top.observe_devices S.v in
  change (List.nth ds 0) (List.nth ds 1);
  not_equal int before (Nx_top.observe_devices S.v)

(* Two devices that both change: the second pair of budgets is one that an
   ordered hash of the devices' budgets takes for the first. *)
let both_change =
  test "a set changes when two of its devices do" @@ fun () ->
  with_devices [ "nx-top-both-0"; "nx-top-both-1" ] @@ fun ds (module S) ->
  let d = List.nth ds 0 and e = List.nth ds 1 in
  Rig.set_budget d 1;
  Rig.set_budget e 1;
  let before = Nx_top.observe_devices S.v in
  Rig.set_budget d 5;
  Rig.set_budget e 1281520200437342465;
  not_equal int before (Nx_top.observe_devices S.v)

let () =
  exit
  @@ run "nx_top"
       [
         set_reads;
         one_device;
         changes;
         both_change;
         test "installs Nx.pp in a toplevel without a notebook's directives"
           (fun () ->
             equal bool false
               (Option.is_some (Toploop.get_directive "install_observer"));
             equal bool false
               (Option.is_some (Toploop.get_directive "install_wait"));
             equal string
               "val t : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = float32 \
                [2] [1, 2]\n"
               (answer "let t = Nx.create Nx.float32 [| 2 |] [| 1.; 2. |];;"));
       ]
