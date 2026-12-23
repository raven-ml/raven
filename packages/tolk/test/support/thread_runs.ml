open Tolk

type guard = Holds of Ops.t | Trip of Ops.t

type line = {
  u : Ops.t;
  at : int;
  trips : (Ops.t * int) list;
  guards : guard list;
}

let extent u = Dtype.Value.to_int (Ops.vmax u) + 1

let iter ~trips program f =
  let program = Array.of_list program in
  let closes r e = Ops.is Op.End e && List.memq r (List.tl (Ops.src e)) in
  (* The lines from [i] to [stop], at the trips [around] of the ranges around
     them. *)
  let rec from around guards i stop =
    if i < stop then
      let u = program.(i) in
      match Ops.op u with
      | Op.Range ->
          let close = ref (i + 1) in
          while not (closes u program.(!close)) do
            incr close
          done;
          List.iter
            (fun t -> from ((u, t) :: around) (Trip u :: guards) (i + 1) !close)
            (trips u);
          from around guards (!close + 1) stop
      | Op.If -> from around (Holds (Ops.nth u 0) :: guards) (i + 1) stop
      | Op.Endif -> from around (List.tl guards) (i + 1) stop
      | _ ->
          f { u; at = i; trips = around; guards };
          from around guards (i + 1) stop
  in
  from [] [] 0 (Array.length program)

let value env u =
  let ( let* ) = Option.bind in
  let rec all = function
    | [] -> Some []
    | u :: us ->
        let* v = const u in
        let* vs = all us in
        Some (v :: vs)
  and const u =
    match Ops.op u with
    | Op.Const -> Some (Ops.value u)
    | Op.Special | Op.Range | Op.Param ->
        let* n = List.assq_opt u env in
        Some (`Int (Bigint.of_int n))
    | Op.Cast | Op.After -> const (Ops.nth u 0)
    | o when Op.Set.mem o Op.Set.alu ->
        let* vs = all (Ops.src u) in
        Some (Ops.exec_alu o (Ops.dtype u) vs)
    | _ -> None
  in
  match const u with
  | Some (`Int z) -> Some (Bigint.to_int z)
  | Some (`Bool b) -> Some (Bool.to_int b)
  | _ -> None

let runs value guards =
  let holds = function
    | Holds u -> Option.map (fun v -> v = 1) (value u)
    | Trip r -> (
        match (value r, value (Ops.nth r 0)) with
        | Some t, Some n -> Some (t < n)
        | _ -> None)
  in
  let both a b =
    match (a, b) with
    | Some false, _ | _, Some false -> Some false
    | Some true, b -> b
    | None, _ -> None
  in
  List.fold_left (fun known g -> both known (holds g)) (Some true) guards
