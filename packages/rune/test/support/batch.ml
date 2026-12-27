(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module T = Nx.Ptree

type ('r, 'd) call =
  | Call :
      ('a, 'd) T.t * 'a * ('b, 'd) T.t * ('a -> 'b) * ('b -> 'r list)
      -> ('r, 'd) call

let call s x s' f read = Call (s, x, s', f, fun y -> [ read y ])

let join (Call (s, x, s', f, read)) (Call (t, y, t', g, read')) =
  Call
    ( T.pair s t,
      (x, y),
      T.pair s' t',
      (fun (a, b) -> (f a, g b)),
      fun (c, d) -> read c @ read' d )

(* Joined as a balanced tree, so that the structure's depth is logarithmic in
   the number of calls. *)
let rec joined = function
  | [] -> invalid_arg "Batch.joined"
  | [ c ] -> c
  | cs ->
      let half = List.length cs / 2 in
      join (joined (List.take half cs)) (joined (List.drop half cs))

(* The host's programs compile, but the calls' was evaluated. *)
exception Evaluated

(* The joined calls' results read, or what their trace or program raised. *)
let compile calls =
  let (Call (s, x, s', f, read)) = joined calls in
  let before = Rune.evaluations () in
  let y =
    match Rune.jit T.(s @-> returns s') f x with
    | y -> Ok y
    | exception e -> Error e
  in
  (* The calls' devices are their arguments', which a call does not name. A
     program that raises the failure of the host's compiler, as a missing
     Clang's, or that is evaluated where the host's programs cannot compile,
     skips the test; any other compiler's failure is the test's to judge. *)
  let evaluated = Rune.evaluations () > before in
  (match (y, Tolk_engine.compiles Rig.host) with
  | Error (Tolk.Renderer.Compiler.Compile_error msg), Error reason
    when String.includes ~affix:reason msg ->
      Windtrap.skip ~reason ()
  | _, Error reason when evaluated -> Windtrap.skip ~reason ()
  | _, (Ok () | Error _) -> ());
  if evaluated then Error Evaluated else Result.map read y

(* Each call's result read, or its failure. A program of several calls that does
   not compile, or is evaluated, tells none of them apart: each then runs alone,
   and the program's failure is every call's where none fails so. *)
let rec outcomes = function
  | [] -> []
  | calls -> (
      match compile calls with
      | Ok rs -> List.map Result.ok rs
      | Error (Evaluated | Tolk.Renderer.Compiler.Compile_error _ as e)
        when List.compare_length_with calls 1 > 0 ->
          let alone = List.concat_map (fun c -> outcomes [ c ]) calls in
          if List.exists Result.is_error alone then alone
          else List.map (fun _ -> Error e) calls
      | Error e -> List.map (fun _ -> Error e) calls)

let fail = function
  | Evaluated -> Windtrap.fail "the program was evaluated"
  | e -> raise e

let results calls =
  List.map
    (fun r () -> match r with Ok r -> r | Error e -> fail e)
    (outcomes calls)

let run calls = List.map (fun r -> r ()) (results calls)

let chunks n xs =
  if n < 1 then invalid_arg "Batch.chunks: n < 1";
  let[@tail_mod_cons] rec split = function
    | [] -> []
    | xs -> List.take n xs :: split (List.drop n xs)
  in
  split xs

let table ~per call rows =
  let group rows =
    let results = lazy (Array.of_list (results (List.map call rows))) in
    List.mapi (fun i row -> (row, fun () -> (Lazy.force results).(i) ())) rows
  in
  List.concat_map group (chunks per rows)

(* What reads [c]'s result, kept where [c] is one of [examples]. *)
let reader ~per call examples =
  let kept = table ~per call examples in
  fun c ->
    match List.assq_opt c kept with
    | Some r -> r
    | None -> fun () -> List.hd (run [ call c ])

let law ~per call examples check =
  let read = reader ~per call examples in
  fun c -> check c (read c)

let apart ~per call call' examples check =
  let read = reader ~per call examples in
  let read' = reader ~per call' examples in
  fun c ->
    let r = read c and r' = read' c in
    check c (fun () ->
        let x = r () in
        (x, r' ()))

type 'd check =
  | Check : ('r, 'd) call * bool * ((unit -> 'r) -> unit) -> 'd check

let check ?(alone = false) c k = Check (c, alone, k)

(* A check's call whose result read is its check, ready to run. *)
let checking (Check (Call (s, x, s', f, read), _, k)) =
  Call (s, x, s', f, fun y -> List.map (fun r () -> k (fun () -> r)) (read y))

let checked cs =
  List.iter2
    (fun (Check (_, _, k)) -> function
      | Ok check -> check ()
      | Error e -> k (fun () -> fail e))
    cs
    (outcomes (List.map checking cs))

let checks cs =
  let alone, joint = List.partition (fun (Check (_, a, _)) -> a) cs in
  checked joint;
  List.iter (fun c -> checked [ c ]) alone

let each call k cs = checks (List.map (fun c -> check (call c) (k c)) cs)

let drawn n gen = Windtrap.Gen.list ~size:(Windtrap.Gen.constant n) gen

let one_of_each gens =
  let cons g gs = Windtrap.Gen.(map (fun (x, xs) -> x :: xs) (pair g gs)) in
  List.fold_right cons gens (Windtrap.Gen.constant [])
