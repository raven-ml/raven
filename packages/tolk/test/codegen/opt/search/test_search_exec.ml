(* Execution tests of Tolk.Search: kernels searched on the host, timed by the
   engine, compute what their unoptimised programs compute. *)

open Windtrap
open Tolk

let host = lazy (Cstyle.clang (Run.target Rig.host))
let devices _ = Rig.host
let part = lazy (Tolk_engine.part Rig.host)

let applied_opts prg =
  match Ops.arg (Ops.nth prg 0) with
  | Kernel info -> info.applied_opts
  | _ -> failf "the program %a has no kernel" Ops.pp prg

(* The engine's linking and timing of a kernel's programs on the host, on the
   slots of the first one timed. *)
let timing () =
  let slots = ref None in
  let link call = Tolk_engine.link_call ~devices call in
  let time ~vars s =
    if Option.is_none !slots then slots := Some (Tolk_engine.slots s);
    Tolk_engine.time ~vars s (Option.get !slots)
  in
  (link, time)

(* The search a compile runs, timed by [link] and [time]. *)
let beam ~link ~time ~samples width k =
  Search.beam_search ~part:(Lazy.force part) ~link ~time ~samples width k

(* The samples of a kernel without scalars. *)
let no_scalars = { Search.args = []; vars = [] }

let with_info f k =
  match Ops.arg k with
  | Kernel info -> Ops.replace k ~arg:(Kernel (f info))
  | _ -> failf "%a is no kernel" Ops.pp k

let run k prg =
  Run.on_host ~vars:(Kernel_opts.variables k) prg (Kernel_opts.inputs k)

(* Each scalar of [k] sampled at its greatest value, as {!run} binds it: a
   positional one by its slot, a variable by its name. *)
let greatest k =
  let sample (s : Search.samples) v =
    let x = List.assoc (Ops.expr v) (Kernel_opts.variables k) in
    match Ops.arg v with
    | Param { name = Some n; _ } -> { s with vars = (n, x) :: s.vars }
    | Param p -> { s with args = (p.slot, x) :: s.args }
    | _ -> s
  in
  List.fold_left sample no_scalars (Shape.variables k)

let values = list (pair int (array Dtypes.value))

let searched name =
  let k = Golden.sink (name ^ ".golden") in
  let unoptimised =
    Codegen.to_program
      (with_info (fun i -> { i with opts_to_apply = Some [] }) k)
      (Lazy.force host)
  in
  (* A search times anew: a result kept by an earlier run would hide what this
     one finds. *)
  let link, time = timing () in
  let prg =
    Setting.context
      [ B (Setting.ignore_beam_cache, true) ]
      (fun () ->
        Codegen.to_program ~beam:(beam ~link ~time) ~samples:(greatest k)
          (with_info (fun i -> { i with beam = 2 }) k)
          (Lazy.force host))
  in
  greater int ~msg:"optimisations" ~than:0 (List.length (applied_opts prg));
  equal values (run k unoptimised) (run k prg)

let scalar_arguments =
  cases "a search runs candidates on the named and positional scalars given"
    ~id:string_of_int [ 1; 4 ] (fun slot ->
      let z n = `Int (Bigint.of_int n) in
      let named = Ops.variable ~dtype:Int32 "n" (z 3) (z 9) in
      let positional =
        Shape.param ~addrspace:Alu ~vmin_vmax:(z (-7), z (-1)) slot Int32
      in
      let output = Shape.param ~shape:[ Ops.Int 4 ] 0 Float32 in
      let r = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
      let value = Ops.cast (Ops.add named positional) Float32 in
      let ast =
        Ops.sink
          ~kernel:(Ops.kernel_info ~beam:2 ())
          [ Ops.end_ (Ops.store (Ops.index output [ r ]) value) [ r ] ]
      in
      let measured = ref 0 in
      let link call = Tolk_engine.link_call ~devices call in
      let time ~vars s =
        let slots = Tolk_engine.slots s in
        Tolk_engine.run ~vars s slots;
        equal (array Dtypes.value)
          (Array.make 4 (`Float 2.))
          (Run.values Float32 (Option.get slots.(0)));
        incr measured;
        1.
      in
      let prg =
        Setting.context
          [ B (Setting.ignore_beam_cache, true) ]
          (fun () ->
            Codegen.to_program ~beam:(beam ~link ~time)
              ~samples:{ args = [ (slot, -7) ]; vars = [ ("n", 9) ] }
              ast (Lazy.force host))
      in
      greater int ~than:0 !measured;
      (* The chosen program still reads its argument on every call. *)
      List.iter
        (fun scalar ->
          let args =
            List.init (slot + 1) (fun i ->
                if i = slot then Ops.const ~dtype:Int32 (z scalar)
                else Shape.param ~shape:[ Int 4 ] ~device:"CPU" i Float32)
          in
          let s = Tolk_engine.link_call ~devices (Ops.call prg args) in
          let slots = Tolk_engine.slots s in
          Tolk_engine.run ~vars:[ ("n", 3) ] s slots;
          equal (array Dtypes.value)
            (Array.make 4 (`Float (float_of_int (3 + scalar))))
            (Run.values Float32 (Option.get slots.(0))))
        [ -7; -1 ])

(* [out[r, i]] sums [j] over [j < x[i]]: a loop whose trips are what the storage
   of [x] holds. Its [rows] axis reads no bound, so a search would have
   candidates that upcast it. [~read:`Index] reads [x] through a bare index, as
   a scheduled kernel reads memory, [`Load] through an explicit load. *)
let loaded_trips ?beam ?(read = `Load) () =
  let rows = 4 and width = 64 in
  let x = Shape.placeholder ~slot:1 [ width ] Uint8
  and out = Shape.placeholder ~slot:0 [ rows * width ] Float32 in
  let r = Ops.range ~axis_type:Weak (Int rows) [ 0 ]
  and i = Ops.range ~axis_type:Weak (Int width) [ 1 ] in
  let at = Ops.index x [ i ] in
  let at = match read with `Load -> Ops.load at [] | `Index -> at in
  let bound = Ops.cast at Int32 in
  let j = Ops.range ~axis_type:Weak ~dtype:Int32 (Sym bound) [ 2 ] in
  let sum = Ops.reduce (Ops.cast j Float32) Op.Add [ j ] in
  let at = Ops.index out [ Ops.O.((r * Ops.int width) + i) ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"loaded_trips" ?beam ())
    [ Ops.end_ (Ops.store at sum) [ r; i ] ]

(* [out[i, j] = Σ_k a[i, k] b[k, j]] for the rows of the blocks of 64 whose flag
   [fl[i / 64]] holds, and no value elsewhere: a routed product, whose blocks of
   rows routed to no expert hold padding. Code generation runs the sum's loop
   only where the flag holds, so its trips are what the storage of [fl] holds.
   [routed] reads [fl] at the rows' block, [~gate:`Rows] gates the sum by the
   rows' own index instead, which no storage holds. Memory is read through bare
   indices, as a scheduled kernel reads it. *)
let routed ?beam ?(gate = `Flags) () =
  let m = 128 and k = 64 and n = 16 and block = 64 in
  let param slot size dt = Shape.param ~shape:[ Ops.Int size ] slot dt in
  let out = param 0 (m * n) Float32
  and a = param 1 (m * k) Float32
  and b = param 2 (k * n) Float32
  and fl = param 3 (m / block) Int32 in
  let open Ops.O in
  let ld x at = Ops.index x [ at ] in
  let i = Ops.range ~axis_type:Weak (Int m) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int n) [ 1 ]
  and kk = Ops.range ~axis_type:Weak (Int k) [ 2 ] in
  let sum =
    Ops.reduce (ld a ((i * int k) + kk) * ld b ((kk * int n) + j)) Op.Add [ kk ]
  in
  let on =
    match gate with
    | `Flags -> ld fl (i // int block) <> Ops.int ~dtype:Int32 0
    | `Rows -> i < int Stdlib.(m / 2)
  in
  let v = Ops.where on sum (Shape.const_like sum `Invalid) in
  let store = Ops.store (Ops.index out [ (i * int n) + j ]) v in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"routed" ?beam ())
    [ Ops.end_ store [ i; j ] ]

let opt_names prg = List.map (Format.asprintf "%a" Opt.pp) (applied_opts prg)

(* The programs [kernel ~beam:2 ()] searched times, and its optimisations. *)
let timed_programs kernel =
  let measured = ref 0 in
  let link call = Tolk_engine.link_call ~devices call in
  let time ~vars:_ _ =
    incr measured;
    1.
  in
  let searched =
    Setting.context
      [ B (Setting.ignore_beam_cache, true) ]
      (fun () ->
        Codegen.to_program ~beam:(beam ~link ~time) ~samples:no_scalars
          (kernel ~beam:2 ()) (Lazy.force host))
  in
  (!measured, opt_names searched)

let gated_by_memory =
  group "a gate read from memory"
    [
      test
        "a kernel whose sum a gate read from memory selects is not searched, \
         and takes the heuristic's optimisations" (fun () ->
          let measured, searched =
            timed_programs (fun ~beam () -> routed ~beam ())
          in
          equal int ~msg:"programs timed" 0 measured;
          let hand =
            opt_names (Codegen.to_program (routed ()) (Lazy.force host))
          in
          greater int ~msg:"the heuristic's optimisations" ~than:0
            (List.length hand);
          equal (list string) hand searched);
      test "a kernel whose sum a gate of its indices selects is searched"
        (fun () ->
          let measured, _ =
            timed_programs (fun ~beam () -> routed ~beam ~gate:`Rows ())
          in
          greater int ~msg:"programs timed" ~than:0 measured);
    ]

let memory_bound =
  cases
    "a kernel whose loop's bound reads memory is not searched, and takes the \
     heuristic's optimisations"
    ~id:(function `Load -> "load" | `Index -> "index")
    [ `Load; `Index ]
    (fun read ->
      let measured = ref 0 in
      let link call = Tolk_engine.link_call ~devices call in
      let time ~vars:_ _ =
        incr measured;
        1.
      in
      let searched =
        Setting.context
          [ B (Setting.ignore_beam_cache, true) ]
          (fun () ->
            Codegen.to_program ~beam:(beam ~link ~time) ~samples:no_scalars
              (loaded_trips ~beam:2 ~read ())
              (Lazy.force host))
      in
      equal int ~msg:"programs timed" 0 !measured;
      let hand =
        opt_names (Codegen.to_program (loaded_trips ~read ()) (Lazy.force host))
      in
      greater int ~msg:"the heuristic's optimisations" ~than:0
        (List.length hand);
      equal (list string) hand (opt_names searched))

let () =
  exit
    (Windtrap.run "Tolk.Search on the host"
       [
         scalar_arguments;
         memory_bound;
         gated_by_memory;
         cases "a searched kernel computes what its unoptimised kernel computes"
           ~id:Fun.id
           [ "symbolic"; "add_small"; "sum_rows"; "variable_rows"; "pad_7x7" ]
           searched;
       ])
