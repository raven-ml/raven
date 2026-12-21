open Tolk
module Tbl = Ops.Tbl

let slot r = (Ops.param_arg_of r).slot

let is_physical r =
  Ops.is Op.Buffer r && Ops.addrspace r = Some Dtype.Reg && slot r >= 0

let split r =
  match Isa.part_of r with
  | Some (whole, first, units) -> (whole, first, Some units)
  | None -> (r, 0, None)

let offset r =
  let _, first, _ = split r in
  first

let of_list isa lines =
  let widths = Tbl.create 64 in
  let state (d : Isa.defined) =
    let whole, _, _ = split d.name in
    Tbl.replace widths whole
      (match d.choices with c :: _ -> Isa.units c | [] -> 1)
  in
  let defines u = Ops.is Op.Call u || Ops.is Op.Buffer u in
  List.iter
    (fun u -> if defines u then List.iter state (Isa.defined isa u))
    lines;
  fun r ->
    if is_physical r then
      List.init (Isa.units r) (fun k -> Isa.reg (slot r + k))
    else
      let whole, first, units = split r in
      match Tbl.find_opt widths whole with
      | None | Some 1 -> [ whole ]
      | Some width ->
          List.init (Option.value units ~default:width) (fun k ->
              Isa.part whole (first + k))
