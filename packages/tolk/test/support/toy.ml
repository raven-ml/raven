open Tolk
module Tbl = Ops.Tbl

type machine = { general : int; vector : int }

(* Registers *)

let first_vector = 32

(* Where the frame starts. No value may take it. *)
let stack_pointer = Isa.reg 31
let general m = List.init m.general Isa.reg
let vector m = List.init m.vector (fun i -> Isa.reg (first_vector + i))

let file m ~lanes dt =
  if lanes > 1 || Dtype.is_float dt then vector m else general m

(* The registers an instruction finds an operand in, or leaves its result in. *)
let dividend = 0
let count = 1
let remainder = 2

let general_but m taken =
  List.filteri (fun i _ -> not (List.mem i taken)) (general m)

(* Instructions *)

let is = Ops.is
let i32 n = Ops.int ~dtype:Int32 n
let first u = List.hd (Ops.src_without_body u)
let operands u = List.tl (Ops.src_without_body u)

let name_and_lanes u =
  match Option.map (String.split_on_char '.') (Isa.code u) with
  | Some [ name; lanes ] -> (name, int_of_string lanes)
  | Some [ name ] -> (name, 1)
  | _ -> ("", 1)

let name u = fst (name_and_lanes u)

let imm u =
  if Ops.is_literal (Ops.without_after u) then Ops.ins u "imm" [] else u

let ins ?dtype ?regs ?(lanes = 1) u name srcs =
  let code = if lanes > 1 then Printf.sprintf "%s.%d" name lanes else name in
  Ops.ins ?dtype ?regs (imm u) code (List.map imm srcs)

let cmp a b =
  let b = if Ops.is_literal (Ops.without_after b) then b else imm b in
  Ops.ins ~dtype:Void (imm a) "cmp" [ b ]

let is_compare u = name u = "cmp"
let select a b flags = Ops.ins (imm b) "sel" [ imm a; flags ]
let reads_flags u = List.mem (name u) [ "sel"; "jge"; "jne" ]

let writes u : Isa.writes =
  match name u with
  | "SUB" | "XOR" | "AND" | "SHL" | "SHR" | "fma" | "sel" | "div" | "inc" ->
      Over_first
  (* As an instruction that writes its result before it has read all. *)
  | "away" -> Apart
  | "onto" -> Over_first_alone
  | _ -> Over_any

let shift m op a b =
  let others = Isa.one_of (general_but m [ count ]) in
  let a = Isa.copy ~reg:others (imm a)
  and b = Isa.copy ~reg:(Isa.one_of [ Isa.reg count ]) (imm b) in
  Ops.ins ~regs:[ others ] a (Op.name op) [ b ]

let div m a b =
  let quotient = Isa.one_of [ Isa.reg dividend ]
  and rest = Isa.one_of [ Isa.reg remainder ] in
  let a = Isa.copy ~reg:quotient (imm a)
  and divisor = Isa.one_of (general_but m [ dividend; remainder ]) in
  let b = Isa.copy ~reg:divisor (imm b) in
  Ops.ins ~regs:[ quotient; rest ] a "div" [ b ]

let set m buf x =
  let buf = Ops.without_after buf in
  let dt = Ops.dtype buf and lanes = Shape.max_numel buf in
  let slot = (Ops.param_arg_of buf).slot in
  Isa.copy ~reg:(Isa.vreg slot dt (file m ~lanes dt)) (imm x)

(* Selection *)

let rec in_registers u =
  match Ops.op u with
  | Op.After | Op.Index | Op.Shrink -> in_registers (Ops.nth u 0)
  | Op.Buffer -> Ops.addrspace u = Some Dtype.Reg
  | _ -> false

let is_storage u =
  match Ops.addrspace u with
  | Some (Global | Local | Private) -> true
  | _ -> false

let is_address u = (is Op.Index u || is Op.Shrink u) && is_storage (Ops.nth u 0)

let address at =
  if not (is_address at) then at
  else
    let buf = Ops.nth at 0 in
    let size = Dtype.itemsize (Ops.dtype buf) in
    Ops.ins ~dtype:Uint64 buf "lea" [ imm (Ops.nth at 1); i32 size ]

let isel m u =
  let dtype = Ops.dtype u and lanes = Shape.max_numel in
  let same x name srcs = ins ~dtype ~lanes:(lanes u) x name srcs in
  match (Ops.op u, Ops.src u) with
  | Op.Param, _ when is_storage u ->
      Some (Ops.ins ~dtype:Uint64 (i32 (Ops.param_arg_of u).slot) "arg" [])
  | Op.Special, [ bound ] -> Some (same bound "SPECIAL" [])
  | Op.Load, [ at ] when in_registers at ->
      Option.map Isa.copy (Isa.register_of at)
  | Op.Load, [ at ] -> Some (same (address at) "ld" [])
  | Op.Store, [ at; x ] when in_registers at ->
      let stored buf =
        let x = Ops.after (imm x) [ buf ] in
        Ops.after (Ops.v Op.Noop) [ set m buf x ]
      in
      Option.map stored (Isa.register_of at)
  | Op.Store, [ at; x ] ->
      Some (ins ~dtype:Void ~lanes:(lanes x) (address at) "st" [ x ])
  | Op.Index, [ x; i ] when not (in_registers x || is_storage x) ->
      Some (Ops.ins ~dtype x "lane" [ i ])
  | Op.Stack, x :: rest -> Some (same x "STACK" rest)
  | Op.Where, [ c; a; b ] when is_address a || is_address b ->
      Some (Ops.where c (address a) (address b))
  | Op.Where, [ c; a; b ] when is Op.Cmplt c && lanes u = 1 ->
      Some (select a b (cmp (Ops.nth c 0) (Ops.nth c 1)))
  | Op.Mulacc, [ a; b; acc ] -> Some (same acc "fma" [ a; b ])
  | Op.Wmma, [ a; b; acc ] -> Some (same acc "WMMA" [ a; b ])
  | ((Op.Shl | Op.Shr) as o), [ a; b ] when lanes u = 1 -> Some (shift m o a b)
  | Op.Truncdiv, [ a; b ] when lanes u = 1 -> Some (Isa.copy (div m a b))
  | Op.Cast, [ x ] when not (Ops.is_literal u) -> Some (same x "CAST" [])
  | Op.Backedge, [ body; loop; again ] ->
      let held = cmp again (Ops.bool ~dtype:Bool false) in
      Some (Ops.ins ~dtype:Void loop "jne" [ body; held ])
  | o, x :: rest when Op.Set.mem o Op.Set.alu -> Some (same x (Op.name o) rest)
  | _ -> None

(* Lists *)

(* The registers the value of an instruction may take. *)
let choices m u =
  let lanes =
    if Isa.is_copy u then Shape.max_numel (Ops.without_after (first u))
    else snd (name_and_lanes u)
  in
  file m ~lanes (Ops.dtype u)

(* The node that the label of each trip's start is of, as the range's own is
   that of the exit. *)
let trips range = Ops.v Op.Noop ~src:[ range ]

(* A loop that counts starts from zero before its label, and is left there if
   its end may not be above. It runs again while its count is below its end. *)
let start_loop m (ctx : Isa.linear_ctx) u =
  let dtype = Ops.dtype u in
  if dtype = Void then (u, [ u; Isa.label u ])
  else
    let reg = Isa.vreg (ctx.vregs ()) dtype (general m) in
    let count = Ops.ins ~regs:[ reg ] (Ops.int ~dtype 0) "imm" [] in
    let bound = Ops.nth u 0 in
    let test =
      match Selection.literal (Ops.without_after bound) with
      | Some n when Int64.compare n 0L > 0 -> []
      | _ ->
          let flags = cmp count bound in
          [ flags; Ops.ins ~dtype:Void u "jge" [ flags ] ]
    in
    let trips = trips u in
    (Ops.after count [ u ], (count :: u :: test) @ [ trips; Isa.label trips ])

let end_loop u =
  let count = Ops.nth u 1 in
  let next = Ops.ins ~regs:(Isa.regs (Ops.nth count 0)) count "inc" [] in
  let range = Ops.nth count 1 in
  let flags = cmp next (Ops.nth range 0) in
  let u = Ops.replace u ~src:[ Ops.nth u 0; range; trips range; flags ] in
  (u, [ next; flags; u ])

let stack_buffer m (ctx : Isa.linear_ctx) u =
  let reg = Isa.vreg (ctx.vregs ()) Uint64 (general m) in
  let offset = [ i32 ctx.stack_size; i32 1 ] in
  let bytes = Shape.max_numel u * Dtype.itemsize (Ops.dtype u) in
  ctx.stack_size <- ctx.stack_size + bytes;
  let at = Ops.ins ~dtype:Uint64 ~regs:[ reg ] stack_pointer "lea" offset in
  (at, [ at ])

let any = Ops.Upat.v ~op:Op.Set.all ~name:"u" ()

let each f =
  Ops.Pattern_matcher.(
    fold (fun () -> [ rule_ctx any (fun ctx m -> f ctx (m "u")) ]))

let before_allocation m ctx u =
  match Ops.op u with
  | Op.Buffer when not (in_registers u) -> Some (stack_buffer m ctx u)
  | Op.Call when is_compare u -> Some (u, [])
  | Op.Call when List.mem (name u) [ "jge"; "jz" ] -> (
      let place = first u in
      match Ops.src place with
      (* A jump out of a loop is to its range, below the count. *)
      | [ _; range ] when is Op.After place && is Op.Range range ->
          let u = Ops.replace u ~src:(Ops.body u :: range :: operands u) in
          Some (u, [ u ])
      (* A branch puts its jump in the list. *)
      | _ -> Some (u, []))
  | Op.Call -> Some (Isa.listed ~choices:(choices m) ctx u)
  | Op.Range -> Some (start_loop m ctx u)
  | Op.End when is Op.After (Ops.nth u 1) -> Some (end_loop u)
  | _ -> None

let move u r = Ops.ins ~regs:[ r ] u "mov" []

let after_allocation _ u =
  match Ops.op u with
  | Op.End ->
      let range = Ops.nth u 1 in
      let back = Ops.ins ~dtype:Void (Ops.nth u 2) "jne" [ Ops.nth u 3 ] in
      Some (u, [ back; Isa.label range ])
  | Op.Call when Isa.is_copy u ->
      let r = Isa.rdef u in
      let moved = move (first u) r in
      Some (moved, if Isa.rdef (first u) == r then [] else [ moved ])
  | Op.Call
    when Isa.is_over_first (writes u) && Isa.rdef (first u) != Isa.rdef u ->
      let r = Isa.rdef u in
      let over = Ops.cast r (Ops.dtype (first u)) in
      let u' = Ops.replace u ~src:(Ops.body u :: over :: operands u) in
      let from = Isa.rdef (first u) in
      let moves =
        List.init (Isa.units r) (fun k -> move (Isa.part from k) (Isa.part r k))
      in
      Some (u', moves @ [ u' ])
  | _ -> None

(* The frame *)

let offset n = Ops.int ~dtype:Int64 n
let spill slot r = Ops.ins ~dtype:Void r "spill" [ offset slot ]
let fill slot r = Ops.ins ~regs:[ r ] (offset slot) "fill" []

(* A sum or a product reads its last operand from a slot, whose offset it then
   has in place of the register. *)
let in_slot = "@"

let from_memory u k load =
  let name, lanes = name_and_lanes u and regs = Isa.regs u in
  let before = List.take (k - 1) (operands u) in
  if
    fst (name_and_lanes load) = "fill"
    && List.mem name [ "ADD"; "MUL" ]
    && k = List.length (operands u)
  then
    let code = Printf.sprintf "%s%s.%d" name in_slot lanes in
    let srcs = before @ [ first load ] in
    Some (Ops.ins ~dtype:(Ops.dtype u) ~regs (first u) code srcs)
  else None

let assign_spill_slot (ctx : Isa.linear_ctx) r =
  let is_vector = (Ops.param_arg_of r).slot >= first_vector in
  let slot = ctx.stack_size in
  ctx.stack_size <- (slot + if is_vector then 32 else 8);
  slot

let in_frame (ctx : Isa.linear_ctx) lines =
  Ops.ins ~dtype:Void (offset ctx.stack_size) "enter" [] :: lines

let jump _ c place =
  Ops.ins ~dtype:Void place "jge" [ cmp c (Ops.bool ~dtype:Bool false) ]

let isa m : Isa.t =
  Isa.with_branches ~jump
    {
      isel_matcher =
        (fun _ ->
          Ops.Pattern_matcher.(
            v (fun () -> [ rule any (fun b -> isel m (b "u")) ])));
      reads_lanes = false;
      pre_regalloc_matcher = each (before_allocation m);
      files =
        Fun.const [ { Isa.registers = general m @ vector m; overflow = Frame } ];
      guards = false;
      choices = choices m;
      writes;
      assign_spill_slot;
      spill;
      fill;
      from_memory;
      insert_linearized = in_frame;
      post_regalloc_matcher = each after_allocation;
      asm = (fun _ _ -> "");
    }

(* Machines of other files *)

let aligned n units =
  let is_unit k = List.memq (Isa.reg k) units in
  let starts_run r =
    let first = (Ops.param_arg_of r).slot in
    first mod Isa.block n = 0
    && List.for_all (fun k -> is_unit (first + k)) (List.init n Fun.id)
  in
  List.filter starts_run units
  |> List.map (fun r -> Isa.reg ~units:n (Ops.param_arg_of r).slot)

type others = { predicates : int; scalars : int; tokens : int }

let registers_from first n = List.init n (fun k -> Isa.reg (first + k))
let predicates o = registers_from 64 o.predicates
let scalars o = registers_from 72 o.scalars
let tokens o = registers_from 80 o.tokens

let with_others o m : Isa.t =
  let general : Isa.file = { registers = general m; overflow = Frame } in
  let scalars : Isa.file = { registers = scalars o; overflow = Into general } in
  {
    (isa m) with
    files =
      Fun.const
        [
          { Isa.registers = tokens o; overflow = Refused };
          { registers = predicates o; overflow = Into scalars };
          scalars;
          general;
          { registers = vector m; overflow = Frame };
        ];
  }

let renderer ?(wrap = Fun.id) m =
  let code_for_op =
    List.map
      (fun o -> (o, fun _ _ -> ""))
      Op.
        [
          Sqrt;
          And;
          Or;
          Xor;
          Shl;
          Shr;
          Neg;
          Sub;
          Fdiv;
          Cmplt;
          Cmpne;
          Cmpeq;
          Mulacc;
          Max;
        ]
  in
  Renderer.v ~name:"TOY" ~code_for_op ~vector_lanes:max_int
    ~registers:{ count = m.vector; bytes = 32 }
    ~render:(fun _ -> "")
    ~isa:(wrap (isa m))
    ~has_local:false ~global_max:[]
    (Kernel_calls.target_of_string "TOY:TOY:toy")

(* Running lists *)

exception Wrong of string

let wrong fmt = Printf.ksprintf (fun s -> raise (Wrong s)) fmt

type store = { slot : int; element : int; value : Dtype.value }

(* The frame and each argument's storage are apart by more than any index. *)
let apart = 1 lsl 40
let frame = apart
let argument slot = (slot + 2) * apart

type state = {
  inputs : (int * Dtype.value array) list;
  units : Ops.t -> Ops.t list;
  registers : Dtype.value array Tbl.t;
  memory : (int, Dtype.value) Hashtbl.t;
  spilled : (int, Dtype.value array) Hashtbl.t;
  mutable flags : Ops.t option; (* the compare that set them *)
  mutable holds : bool;
  mutable trace : store list;
}

let number n : Dtype.value = `Int (Bigint.of_int n)

let defined : Dtype.const -> Dtype.value = function
  | #Dtype.value as v -> v
  | `Invalid -> wrong "an instruction computes no value"

let int_of = function
  | [| `Int z |] -> Bigint.to_int z
  | _ -> wrong "an index or an address is no integer"

let alu op dtype args =
  (match (op, args) with
  | (Op.Truncdiv | Op.Truncmod), [ _; `Int d ] when Bigint.sign d = 0 ->
      wrong "an instruction divides by 0"
  | _ -> ());
  defined (Ops.exec_alu op dtype (args : Dtype.value list :> Dtype.const list))

let convert ~into from (x : Dtype.value) =
  defined
    (Interpreter.eval
       (Ops.cast (Ops.const ~dtype:from (x :> Dtype.const)) into))

let read st s =
  let x = Ops.without_after s in
  if Ops.is_literal x then [| defined (Ops.value x) |]
  else
    match Isa.vdef s with
    | None -> wrong "an operand is in no register"
    | Some r when r == stack_pointer -> [| number frame |]
    | Some r ->
        let find r =
          match Tbl.find_opt st.registers r with
          | Some x -> x
          | None -> wrong "an instruction reads a register nothing wrote"
        in
        Array.concat (List.map find (st.units r))

(* Writes [x] into the register [r], whose units share its lanes alike. *)
let write st r x =
  let units = st.units r in
  let n = List.length units in
  let lanes = Array.length x / n in
  if lanes * n <> Array.length x then
    wrong "a value of %d lanes is in %d units" (Array.length x) n;
  List.iteri
    (fun k unit ->
      Tbl.replace st.registers unit (Array.sub x (k * lanes) lanes))
    units

(* A physical register on a line of its own holds, from there, a value of each
   unit by its slot. *)
let from_start st r =
  let value unit = [| number (1000 + (Ops.param_arg_of unit).slot) |] in
  List.iter
    (fun unit -> Tbl.replace st.registers unit (value unit))
    (st.units r)

let load st dtype at =
  match Hashtbl.find_opt st.memory at with
  | Some x -> x
  | None -> (
      let slot = (at / apart) - 2 in
      let element = at mod apart / Dtype.itemsize dtype in
      match List.assoc_opt slot st.inputs with
      | Some xs when element < Array.length xs -> xs.(element)
      | _ -> wrong "a load reads storage nothing wrote")

let store st ~size at x =
  Hashtbl.replace st.memory at x;
  if at >= argument 0 then
    let slot = (at / apart) - 2 and element = at mod apart / size in
    st.trace <- { slot; element; value = x } :: st.trace

let filled st slot =
  match Hashtbl.find_opt st.spilled (int_of slot) with
  | Some x -> x
  | None -> wrong "an instruction reads a slot nothing wrote"

(* What [u] returns. *)
let rec compute st u name srcs =
  let dtype = Ops.dtype u and lanes = snd (name_and_lanes u) in
  let each f =
    let lane k x = if Array.length x = 1 then x.(0) else x.(k) in
    [ Array.init lanes (fun k -> f (List.map (lane k) srcs)) ]
  in
  match (name, srcs) with
  | "mov", [ _ ] when Isa.units (Isa.rdef u) > 1 ->
      wrong "a move is of one unit"
  | ("mov" | "copy" | "imm"), [ x ] -> [ x ]
  | "arg", [ slot ] -> [ [| number (argument (int_of slot)) |] ]
  | "lea", [ base; i; size ] ->
      [ [| number (int_of base + (int_of i * int_of size)) |] ]
  | "ld", [ at ] ->
      let at k = int_of at + (k * Dtype.itemsize dtype) in
      [ Array.init lanes (fun k -> load st dtype (at k)) ]
  | "fill", [ slot ] -> [ filled st slot ]
  | _, [ x; slot ] when String.ends_with ~suffix:in_slot name ->
      let name = String.sub name 0 (String.length name - 1) in
      compute st u name [ x; filled st slot ]
  | "lane", [ x; i ] -> [ [| x.(int_of i) |] ]
  | "STACK", xs -> [ Array.concat xs ]
  | "inc", [ x ] -> [ [| alu Op.Add dtype [ x.(0); number 1 ] |] ]
  | "sel", [ b; a; _ ] -> [ (if st.holds then a else b) ]
  | ("away" | "onto"), [ _; _ ] -> each (alu Op.Sub dtype)
  | "fma", [ _; _; _ ] ->
      each (function
        | [ acc; a; b ] -> alu Op.Mulacc dtype [ a; b; acc ]
        | _ -> assert false)
  | "div", [ a; b ] ->
      let part op = [| alu op dtype [ a.(0); b.(0) ] |] in
      [ part Op.Truncdiv; part Op.Truncmod ]
  | "CAST", [ _ ] ->
      let from = Ops.dtype (first u) in
      each (fun xs -> convert ~into:dtype from (List.hd xs))
  | _ -> (
      match Op.of_string name with
      | Ok op -> each (alu op dtype)
      | Error _ -> wrong "no instruction is named %s" name)

let keeps_flags u =
  Isa.is_copy u || Isa.is_label u
  || List.mem (name u)
       [
         "imm"; "arg"; "lea"; "mov"; "fill"; "spill"; "jge"; "jne"; "jz"; "jmp";
       ]

(* Runs the instruction [u], and is the label it jumps to, if it does. *)
let step st ~allocated u =
  let flags_of u = List.hd (List.rev (operands u)) in
  if reads_flags u then
    begin match st.flags with
    | Some c when c == flags_of u -> ()
    | _ -> wrong "%s reads the flags of another instruction" (name u)
    end;
  if not (keeps_flags u) then st.flags <- None;
  let value s = if Ops.dtype s = Void then [||] else read st s in
  let values u = List.map value (Ops.src_without_body u) in
  match name u with
  | "label" | "enter" -> None
  | "jmp" -> Some (first u)
  | "jge" -> if st.holds then None else Some (first u)
  | "jne" -> if st.holds then Some (first u) else None
  | "jz" ->
      let x = int_of (value (List.hd (operands u))) in
      if x = 0 then Some (first u) else None
  | "cmp" ->
      let a, b =
        match values u with
        | [ a; b ] -> (a.(0), b.(0))
        | _ -> wrong "a compare reads two values"
      in
      (* below for a count or a selection, and unlike for a condition *)
      let op =
        if a = `Bool true || a = `Bool false then Op.Cmpne else Op.Cmplt
      in
      st.flags <- Some u;
      st.holds <- alu op Bool [ a; b ] = `Bool true;
      None
  | "st" ->
      let at, x =
        match values u with
        | [ at; x ] -> (int_of at, x)
        | _ -> wrong "a store reads an address and a value"
      in
      let size = Dtype.itemsize (Ops.dtype (Ops.nth u 2)) in
      Array.iteri (fun k x -> store st ~size (at + (k * size)) x) x;
      None
  | "spill" ->
      let slot =
        match values u with [ _; s ] -> int_of s | _ -> assert false
      in
      Hashtbl.replace st.spilled slot (read st (first u));
      None
  | _ ->
      let results = compute st u (name u) (values u) in
      let written =
        List.map
          (fun (d : Isa.defined) -> d.name)
          (Isa.defined (isa { general = 1; vector = 1 }) u)
      in
      if allocated then begin
        if Isa.is_over_first (writes u) && Isa.rdef (first u) != Isa.rdef u then
          wrong "%s does not write over its first operand" (name u);
        let units s = Option.fold (Isa.vdef s) ~none:[] ~some:st.units in
        let is_result s =
          List.exists (fun r -> List.memq r (units s)) (units u)
        in
        let is_shared =
          match writes u with
          | Apart -> List.exists is_result (Ops.src_without_body u)
          | Over_first_alone -> List.exists is_result (operands u)
          | Over_any | Over_first -> false
        in
        if is_shared then wrong "%s writes over an operand" (name u)
      end;
      List.iter2 (write st) written results;
      None

let run ?(inputs = []) lines =
  let units = Units.of_list (isa { general = 1; vector = 1 }) lines in
  let lines = Array.of_list lines in
  let allocated = Array.exists (fun u -> name u = "enter") lines in
  let st =
    {
      inputs;
      units;
      registers = Tbl.create 64;
      memory = Hashtbl.create 64;
      spilled = Hashtbl.create 16;
      flags = None;
      holds = false;
      trace = [];
    }
  in
  (* Where each label is, by what it marks. A loop not yet lowered ends with its
     jump back, and its exit after that, as a branch's is after its end. *)
  let places = Tbl.create 16 in
  Array.iteri
    (fun i u ->
      if Isa.is_label u then Tbl.replace places (first u) i
      else if is Op.End u then Tbl.replace places (Ops.nth u 1) (i + 1)
      else if is Op.Endif u then
        Tbl.replace places (Ops.nth (Ops.nth u 0) 0) (i + 1))
    lines;
  let place mark =
    match Tbl.find_opt places mark with
    | Some i -> i
    | None -> wrong "a jump has no label"
  in
  let rec go i =
    if i < Array.length lines then
      let u = lines.(i) in
      let jump =
        match Ops.op u with
        | Op.Call -> step st ~allocated u
        | Op.End -> if st.holds then Some (Ops.nth u 2) else None
        | Op.Buffer when Isa.regs u <> [] ->
            from_start st u;
            None
        | _ -> None
      in
      go (Option.fold jump ~none:(i + 1) ~some:place)
  in
  go 0;
  List.rev st.trace
