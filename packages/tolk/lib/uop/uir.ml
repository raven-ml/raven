(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops

let strf = Printf.sprintf
let to_string pp x = Format.asprintf "%a" pp x

(* Colours *)

let rgb hex =
  Helpers.Rgb
    ( int_of_string ("0x" ^ String.sub hex 0 2),
      int_of_string ("0x" ^ String.sub hex 2 2),
      int_of_string ("0x" ^ String.sub hex 4 2) )

let uops_colors =
  Op.
    [
      (Load, "ffc0c0");
      (Store, "87CEEB");
      (Const, "e0e0e0");
      (Reduce, "FF5B5B");
      (Range, "c8a0e0");
      (Barrier, "ff8080");
      (If, "c8b0c0");
      (Special, "c0c0ff");
      (Index, "CEF9B7");
      (Stack, "D8F9E4");
      (Wmma, "efefc0");
      (Threefry, "ffff80");
      (Buffer, "B0BDFF");
      (Extern, "7FA8D8");
      (Getaddr, "9DB1F0");
      (Copy, "ff90c0");
      (Native, "bf71b6");
      (Call, "00B7C8");
      (Param, "14686F");
      (Source, "c0c0c0");
      (Binary, "404040");
      (Linear, "7DF4FF");
      (Alloc, "C07788");
      (Program, "a0a0a0");
      (Stage, "FFC14D");
      (After, "8A7866");
      (End, "524C46");
      (Backedge, "464752");
    ]

let op_color o =
  match List.assoc_opt o uops_colors with
  | Some hex -> Some (rgb hex)
  | None when Op.Set.mem o Op.Set.alu -> Some (rgb "ffffc0")
  | None when Op.Set.mem o Op.Set.movement -> Some (rgb "D8F9E4")
  | None -> None

(* Values *)

(* A value in an argument: a literal written as it is (a number, a boolean), a
   name written bare (a type, an address space, an axis, an operation), a
   string, bare if it is a word, a list, a node, written [%i] if an earlier line
   holds it, and any other object, written as its repr between backticks. *)
type value =
  | Lit of string
  | Name of string
  | Str of string
  | List of value list
  | Node of t
  | Object of string

(* An enumeration's name, without its type: [LOOP] for [AxisType.LOOP]. *)
let member s =
  let dot = String.index s '.' + 1 in
  String.sub s dot (String.length s - dot)

let const_text c = String.lowercase_ascii (to_string Dtype.pp_const c)
let const c = Lit (const_text c)
let int n = Lit (string_of_int n)
let sint = function Int n -> int n | Sym u -> Node u

(* A bound float is held as a constant, an object: [`ConstFloat(1.5)`]. *)
let bound = function
  | `Float _ as c -> Object (to_string pp_arg (Const c))
  | c -> const c

let flag k b = if b then [ (k, Lit "true") ] else []
let some k f = function Some x -> [ (k, f x) ] | None -> []

let addrspace = function
  | Dtype.Global -> []
  | a -> [ ("addrspace", Name (member (to_string Dtype.pp_addr_space a))) ]

let keywords = [ "true"; "false"; "inf"; "nan"; "invalid" ]

(* A letter or [_], then letters, digits and [_:.,+-]. *)
let is_word s =
  let first = function 'a' .. 'z' | 'A' .. 'Z' | '_' -> true | _ -> false in
  let rest = function
    | 'a' .. 'z' | 'A' .. 'Z' | '0' .. '9' | '_' | ':' | '.' | ',' | '+' | '-'
      ->
        true
    | _ -> false
  in
  s <> "" && first s.[0] && String.for_all rest s && not (List.mem s keywords)

let backticked s =
  let b = Buffer.create (String.length s + 2) in
  Buffer.add_char b '`';
  String.iter
    (function
      | '\n' -> Buffer.add_char b ' '
      | '`' -> Buffer.add_string b "\\x60"
      | c -> Buffer.add_char b c)
    s;
  Buffer.add_char b '`';
  Buffer.contents b

let rec value_text ref = function
  | Lit s | Name s -> s
  | Str s when is_word s -> s
  | Str s -> to_string pp_arg (String s)
  | List vs -> "[" ^ String.concat " " (List.map (value_text ref) vs) ^ "]"
  | Node u -> (
      match ref u with Some r -> r | None -> backticked (to_string pp u))
  | Object s -> backticked s

(* Arguments *)

let param_fields (p : param_arg) =
  List.concat
    [
      [ ("slot", int p.slot); ("dtype", Name (Dtype.name p.dtype)) ];
      some "vmin_vmax" (fun (lo, hi) -> List [ const lo; const hi ]) p.vmin_vmax;
      some "name" (fun n -> Str n) p.name;
      addrspace p.addrspace;
      some "device" (fun d -> Str d) p.device;
      flag "volatile" p.volatile;
      flag "bind_on_realize" p.bind_on_realize;
      some "val" bound p.bound;
      (if p.phase = 0 then [] else [ ("phase", int p.phase) ]);
      (if p.align = 16 then [] else [ ("align", int p.align) ]);
    ]

let opt o = Object ("tinygrad.codegen.opt:" ^ to_string Opt.pp o)

let kernel_fields (k : kernel_info) =
  List.concat
    [
      [ ("name", Str k.name) ];
      (match k.applied_opts with
      | [] -> []
      | os -> [ ("applied_opts", List (List.map opt os)) ]);
      some "opts_to_apply" (fun os -> List (List.map opt os)) k.opts_to_apply;
      some "estimates"
        (fun e -> Object ("tinygrad.renderer:" ^ to_string pp_estimates e))
        k.estimates;
      (if k.beam = 0 then [] else [ ("beam", int k.beam) ]);
      flag "optimized" k.optimized;
      (if k.kernel then [] else [ ("kernel", Lit "false") ]);
      some "split"
        (fun s -> List [ sint s.iterations; int s.lo; int s.hi ])
        k.split;
      flag "row" k.row;
    ]

let call_fields (c : call_info) =
  List.concat
    [
      flag "precompile" c.precompile;
      flag "inline" c.inline;
      flag "loop" c.loop;
      (match c.write with
      | [] -> []
      | w ->
          [ ("write", List (List.map (fun (n, i) -> List [ int n; int i ]) w)) ]);
    ]

let native_fields = function
  | Symbol c -> [ ("code", Str c) ]
  | Format c -> [ ("code", Str c); ("fmt", Lit "true") ]

let stage_fields (s : stage_opts) =
  List.concat
    [
      [
        ("device", match s.device with Some d -> Str d | None -> Object "None");
      ];
      addrspace s.addrspace;
      flag "removable" (s.keep = Removable || s.keep = Broadcast);
      flag "broadcast" (s.keep = Broadcast);
      flag "argument" (s.keep = Argument);
    ]

let program_fields (p : program_info) =
  let ints k = function [] -> [] | ns -> [ (k, List (List.map int ns)) ] in
  let target = to_string Helpers.Target.pp p.target in
  List.concat
    [
      [ ("global_size", List (List.map sint p.global_size)) ];
      (match p.local_size with
      | [ Int 1; Int 1; Int 1 ] -> []
      | s -> [ ("local_size", List (List.map sint s)) ]);
      (match p.params with
      | [] -> []
      | ps -> [ ("params", List (List.map (fun u -> Node u) ps)) ]);
      ints "globals" p.globals;
      ints "outs" p.outs;
      ints "ins" p.ins;
      (if target = "" then [] else [ ("target", Str target) ]);
    ]

let axis_type t = Object (to_string Axis_type.pp t)

let wmma_value (w : wmma) =
  let m, n, k = w.dims in
  let axes l =
    List
      (List.map
         (fun ((t, ids), size) ->
           List [ List (axis_type t :: List.map int ids); int size ])
         l)
  in
  List
    [
      List [ int m; int n; int k ];
      Object (repr_dtype w.dtype_in);
      int w.threads;
      (match w.upcast_axes with
      | Some (a, b, c) -> List [ axes a; axes b; axes c ]
      | None -> Object "None");
    ]

(* The key of an argument that is one value. *)
let key = function
  | Op.Cast | Op.Bitcast -> "dtype"
  | Op.Copy | Op.Getaddr -> "device"
  | Op.Special -> "name"
  | _ -> "arg"

let arg_text ref u =
  let fields l =
    String.concat " " (List.map (fun (k, v) -> k ^ "=" ^ value_text ref v) l)
  in
  let one v = fields [ (key (op u), v) ] in
  match arg u with
  | No_arg -> ""
  | Const c -> const_text c
  | Range { axis_type = t; axis_id } ->
      fields
        (( "slot",
           match axis_id with
           | [ id ] -> int id
           | ids -> List (List.map int ids) )
        ::
        (if t = Axis_type.Loop then []
         else [ ("axis", Name (member (to_string Axis_type.pp t))) ]))
  | Reduce { op; num_axes } ->
      fields
        (("op", Name (String.lowercase_ascii (Op.name op)))
        :: (if num_axes = 0 then [] else [ ("pop", int num_axes) ]))
  | Param p -> fields (param_fields p)
  | Kernel k -> fields (kernel_fields k)
  | Call c -> fields (call_fields c)
  | Native n -> fields (native_fields n)
  | Stage s -> fields (stage_fields s)
  | Program p -> fields (program_fields p)
  | Dtype dt ->
      if key (op u) = "dtype" then one (Name (Dtype.name dt))
      else one (Object (repr_dtype dt))
  | Device s | String s -> one (Str s)
  | Bytes _ as a -> one (Object (to_string pp_arg a))
  | Wmma w -> one (wmma_value w)
  | Disjoint -> one (Lit "true")

(* Lines *)

(* A constant has no line: it is written in its users, and so is a stack of
   constants, as a list. *)
let inline u =
  op u = Op.Const
  || (op u = Op.Stack && List.for_all (fun s -> op s = Op.Const) (src u))

let listing ~color ?root uops =
  let nodes = List.filter (fun u -> not (inline u)) uops in
  let table = Tbl.create 64 in
  List.iteri (fun i u -> Tbl.replace table u i) nodes;
  let rec src_text u =
    if not (inline u) then strf "%%%d" (Tbl.find table u)
    else if op u = Op.Const then const_text (value u)
    else "[" ^ String.concat " " (List.map src_text (src u)) ^ "]"
  in
  let line i u =
    let name = String.lowercase_ascii (Op.name (op u)) in
    let name =
      match op_color (op u) with
      | Some c when color -> Helpers.colored c name
      | _ -> name
    in
    (* A node in an argument is its line's number if an earlier line holds
       it. *)
    let ref v =
      match Tbl.find_opt table v with
      | Some j when j < i -> Some (strf "%%%d" j)
      | _ -> None
    in
    let arg = match arg_text ref u with "" -> [] | a -> [ a ] in
    String.concat " "
      ((strf "%%%d = %s" i name :: List.map src_text (src u)) @ arg)
  in
  let lines = List.mapi line nodes in
  (* A root with no line of its own is its value. *)
  let last =
    match root with
    | Some r when inline r ->
        [ strf "%%%d = %s" (List.length nodes) (src_text r) ]
    | _ -> []
  in
  String.concat "\n" (lines @ last)

let render_nodes ?(color = true) uops = listing ~color uops

let render ?(color = true) root =
  listing ~color ~root (toposort ~calls:Enter root)
