(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Sub = Rig.Submission

let backend () =
  match Nx_kernels_support.metal () with
  | Some b -> b
  | None -> Windtrap.skip ~reason:"no Metal GPU nx.metal computes on" ()

let device () = (backend ()).device

let declared =
  Nx_metal.Plan.gpu ~cores:Nx_metal.Plan.fewest_cores
    ~granted:(fun k _ -> Nx_metal.Kernels.threads k)
    ()

let harness =
  lazy
    (match Rig.Image.load (device ()) Harness.metallib with
    | Ok image -> image
    | Error why -> failwith ("the harness does not load: " ^ why))

type word = A of Rig.Buffer.t | W of int

(* One launch's submission: a write ref for each address, its slot the address's
   rank among them. *)
let launch kernel ~groups ~threads ~shared words =
  let d = device () in
  let f =
    match Rig.Image.resolve (Lazy.force harness) kernel with
    | Some f -> f
    | None -> invalid_arg ("Nx_metal_support.launch: no kernel " ^ kernel)
  in
  let ws = Array.of_list words in
  let buffers =
    Array.of_list
      (List.filter_map (function A b -> Some b | W _ -> None) words)
  in
  let slot = ref 0 in
  let refs =
    Array.of_list
      (List.concat
         (List.mapi
            (fun i -> function
              | A _ ->
                  incr slot;
                  [ Sub.write (!slot - 1) ~at:(8 * i) ]
              | W _ -> [])
            words))
  in
  let s = Sub.make d [| Sub.launch ~refs f ~params:(8 * Array.length ws) |] in
  let params = Bytes.make (8 * Array.length ws) '\000' in
  Array.iteri
    (fun i w ->
      let v = match w with A _ -> 0 | W v -> v in
      Bytes.set_int64_le params (8 * i) (Int64.of_int v))
    ws;
  let args =
    { Sub.groups = (groups, 1, 1); threads = (threads, 1, 1); shared; params }
  in
  Rig.Point.wait (Rig.submit s ~buffers ~args:[| args |])

(* Parts

   The bounds are global, so concurrent [parted]s count themselves and the last
   to end restores them. *)

let parts_lock = Mutex.create ()
let parting = ref 0
let budgeted = ref false

let parted ?budget ?(launches = Nx_metal.Plan.part_launches)
    ?(seconds = Nx_metal.Plan.part_budget) f =
  let module Plan = Nx_metal.Plan in
  Mutex.protect parts_lock (fun () ->
      if !parting = 0 then begin
        Plan.bound_parts ~launches ~seconds;
        Option.iter Plan.bound_budget budget;
        budgeted := Option.is_some budget
      end;
      incr parting);
  let restore () =
    Mutex.protect parts_lock (fun () ->
        decr parting;
        if !parting = 0 then begin
          Plan.bound_parts ~launches:Plan.part_launches
            ~seconds:Plan.part_budget;
          if !budgeted then Plan.bound_budget Plan.budget
        end)
  in
  Fun.protect ~finally:restore f

(* Budgets *)

(* [g] groups of [l]'s: its cost over its groups, the last counted whole, times
   [g], with its [lone] and at most [g] of its [lones]. *)
let groups g (l : Nx_metal.Plan.traced) =
  let x, y, z = l.groups in
  let n = x * y * z in
  let share v = g * ((v + n - 1) / n) in
  {
    l.cost with
    bytes = share l.cost.bytes;
    ops = share l.cost.ops;
    lones = Int.min g l.cost.lones;
  }

(* The most of [time l] over [ls]. *)
let most time ls = List.fold_left (fun t l -> Float.max t (time l)) 0. ls

(* Budgets, at the gpu the device's calls are planned for: a group's time; a
   launch's of [cores - 1], [cores] and [cores + 1] groups, about the first
   wave's end, past which a core runs two groups; the longest launch's. *)
let at_budgets f =
  let module Plan = Nx_metal.Plan in
  let gpu = Nx_metal.gpu (device ()) in
  let cores = Plan.cores gpu in
  let want, ls = Plan.traced f in
  let of_groups g (l : Plan.traced) =
    Plan.seconds ~gpu ~threads:l.threads ~groups:(g, 1, 1) ~resident:l.resident
      (groups g l)
  in
  let longest (l : Plan.traced) =
    Plan.seconds ~gpu ~threads:l.threads ~groups:l.groups ~resident:l.resident
      l.cost
  in
  let one = most (of_groups 1) ls in
  let waves =
    List.map (fun g -> most (of_groups g) ls) [ cores - 1; cores; cores + 1 ]
  in
  let ts =
    List.filter (fun t -> t <= Plan.budget) (one :: most longest ls :: waves)
  in
  let cut = ref false in
  List.iter
    (fun t ->
      let got, cs = Plan.traced (fun () -> parted ~budget:t f) in
      if List.length cs > List.length ls then cut := true;
      let kernels =
        String.concat ", "
          (List.map
             (fun (l : Plan.traced) -> Nx_metal.Kernels.name l.kernel)
             cs)
      in
      let figures =
        String.concat ", "
          (List.map
             (fun (l : Plan.traced) ->
               let x, y, z = l.groups in
               Printf.sprintf "%s of %d groups, %g s a group"
                 (Nx_metal.Kernels.name l.kernel)
                 (x * y * z)
                 (of_groups 1 l))
             ls)
      in
      let msg =
        Printf.sprintf "at %g s, launches %s; unbounded %s" t kernels figures
      in
      Windtrap.(equal ~msg (array (array string)) want got))
    (List.sort_uniq Float.compare ts);
  Windtrap.cover "a call cut into more launches" !cut
