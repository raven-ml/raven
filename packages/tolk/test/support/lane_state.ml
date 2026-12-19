open Windtrap
open Tolk

(* What is set on the paths to a line: nothing on one of them, other lanes on
   some than on others, or so many of a type on all. *)
type state = Unset | Other | Set of int * int

let join a b =
  if a = b then a else if a = Unset || b = Unset then Unset else Other

let pp = function
  | Unset -> "perhaps none"
  | Other -> "others on another path"
  | Set (n, vtype) -> Printf.sprintf "%d of type %#x" n vtype

(* By the manual: the base-2 logarithm of a lane's bytes is in bits 3 to 5, and
   bits 0 to 2 are 0 for a whole register and 7 for half of one. *)
let fits ~vector_bits n vtype =
  let bits = n * (8 lsl ((vtype lsr 3) land 7)) in
  bits <= if vtype land 7 = 0 then vector_bits else vector_bits / 2

let mnemonic u =
  Option.map (fun c -> List.hd (String.split_on_char ' ' c)) (Isa.code u)

let integer u = Int64.to_int (Selection.integer u)

(* The state after the line [u], numbered [i], from that before it. [jump] is
   told of each state that a jump takes to a place. *)
let step ~vector_bits ~jump i state u =
  let expect holds what =
    if not holds then
      failf "line %d, %s: %s are set where it needs %s" i
        (Option.get (Isa.code u))
        (pp state) what
  in
  let set n vtype =
    expect (fits ~vector_bits n vtype) "lanes that fit";
    Set (n, vtype)
  in
  match (mnemonic u, Ops.src_without_body u) with
  | Some "vsetivli", [ _; n; vtype ] -> set (integer n) (integer vtype)
  | Some "vsetvli", [ _; n; vtype ] ->
      (* The number is a constant added to zero. *)
      set (integer (Ops.nth n 2)) (integer vtype)
  | Some "jalr", _ -> Unset
  | Some "vmv1r.v", _ ->
      expect (state <> Unset) "a type";
      state
  | Some ("beq" | "bne" | "blt" | "bge" | "bltu" | "bgeu"), place :: _ ->
      jump place state;
      state
  | _ ->
      let finds (n, vtype) =
        match state with
        | Set (n', vtype') -> n = n' && (vtype = 0 || vtype = vtype')
        | Unset | Other -> false
      in
      Option.iter
        (fun (n, vtype) -> expect (finds (n, vtype)) (pp (Set (n, vtype))))
        (Riscv64.lanes_read u);
      state

let check ~vector_bits prg =
  let lines = Ops.src (Ops.nth prg 1) in
  (* What the jumps to each place bring there. *)
  let places = Ops.Tbl.create 16 in
  let brought place state =
    Option.fold (Ops.Tbl.find_opt places place) ~none:state ~some:(join state)
  in
  let is_settled = ref false in
  let jump place state =
    let state = brought place state in
    if Ops.Tbl.find_opt places place <> Some state then begin
      is_settled := false;
      Ops.Tbl.replace places place state
    end
  in
  let line (i, state) u =
    let state =
      if Isa.is_label u then brought (List.hd (Ops.src_without_body u)) state
      else step ~vector_bits ~jump i state u
    in
    (i + 1, state)
  in
  (* What a jump back brings is known once the lines before it have run, and
     only takes from what is known. *)
  while not !is_settled do
    is_settled := true;
    ignore (List.fold_left line (0, Unset) lines)
  done
