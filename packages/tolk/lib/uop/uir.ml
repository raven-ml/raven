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

(* Each operation's colour, as tinygrad lists it. *)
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

(* The arithmetic and the movements have one colour each; the other operations
   have none. *)
let op_color o =
  match List.assoc_opt o uops_colors with
  | Some hex -> Some (rgb hex)
  | None when Op.Set.mem o Op.Set.alu -> Some (rgb "ffffc0")
  | None when Op.Set.mem o Op.Set.movement -> Some (rgb "D8F9E4")
  | None -> None

(* Values *)

(* An argument's value, before [value_text] writes it. *)
type value =
  | Bare of string
  | Str of string
  | List of value list
  | Node of t
  | Object of string

let const_text c = String.lowercase_ascii (to_string Dtype.pp_const c)
let const c = Bare (const_text c)
let int n = Bare (string_of_int n)
let bool b = Bare (string_of_bool b)
let sint = function Int n -> int n | Sym u -> Node u

(* A bound float is held as a constant, an object: [`ConstFloat(1.5)`]. *)
let bound = function
  | `Float _ as c -> Object (to_string pp_arg (Const c))
  | c -> const c

let keywords = [ "true"; "false"; "inf"; "nan"; "invalid" ]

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
  let s = String.map (function '\n' -> ' ' | c -> c) s in
  "`" ^ String.concat "\\x60" (String.split_on_char '`' s) ^ "`"

(* [line_of u] is the line that holds [u], if an earlier one does. *)
let rec value_text line_of = function
  | Bare s -> s
  | Str s when is_word s -> s
  | Str s -> to_string pp_arg (String s)
  | List vs -> "[" ^ String.concat " " (List.map (value_text line_of) vs) ^ "]"
  | Node u -> (
      match line_of u with Some l -> l | None -> backticked (to_string pp u))
  | Object s -> backticked s

(* Fields *)

(* Each field is left out where it equals its default: [false], [None], the
   empty list, or [default]. *)
let flag k b = if b then [ (k, bool true) ] else []
let optional k f = function Some x -> [ (k, f x) ] | None -> []
let items k f = function [] -> [] | l -> [ (k, List (List.map f l)) ]
let changed k f ~default v = if v = default then [] else [ (k, f v) ]

let addrspace = function
  | Dtype.Global -> []
  | a -> [ ("addrspace", Bare (Dtype.addr_space_name a)) ]

(* Arguments *)

(* The records are taken apart whole, so that a field added to one is a build
   error here until it is written. *)

let param_fields (p : param_arg) =
  let {
    slot;
    dtype;
    vmin_vmax;
    name;
    addrspace = space;
    device;
    volatile;
    bound = value;
    phase;
    align;
  } =
    p
  in
  let d = param_arg ~slot dtype in
  List.concat
    [
      [ ("slot", int slot); ("dtype", Bare (Dtype.name dtype)) ];
      optional "vmin_vmax"
        (fun (lo, hi) -> List [ const lo; const hi ])
        vmin_vmax;
      optional "name" (fun n -> Str n) name;
      addrspace space;
      optional "device" (fun s -> Str s) device;
      flag "volatile" volatile;
      optional "val" bound value;
      changed "phase" int ~default:d.phase phase;
      changed "align" int ~default:d.align align;
    ]

let optimisation o = Object ("tinygrad.codegen.opt:" ^ to_string Opt.pp o)

let kernel_fields (k : kernel_info) =
  let {
    name;
    applied_opts;
    opts_to_apply;
    estimates;
    beam;
    optimized;
    kernel;
    split;
    row;
  } =
    k
  in
  let d = kernel_info () in
  List.concat
    [
      [ ("name", Str name) ];
      items "applied_opts" optimisation applied_opts;
      optional "opts_to_apply"
        (fun os -> List (List.map optimisation os))
        opts_to_apply;
      optional "estimates"
        (fun e -> Object ("tinygrad.renderer:" ^ to_string pp_estimates e))
        estimates;
      changed "beam" int ~default:d.beam beam;
      flag "optimized" optimized;
      changed "kernel" bool ~default:d.kernel kernel;
      optional "split"
        (fun { iterations; lo; hi } -> List [ sint iterations; int lo; int hi ])
        split;
      flag "row" row;
    ]

let call_fields (c : call_info) =
  let { precompile; inline; makes; frees; write } = c in
  List.concat
    [
      flag "precompile" precompile;
      flag "inline" inline;
      items "makes" int makes;
      items "frees" int frees;
      items "write" (fun (n, i) -> List [ int n; int i ]) write;
    ]

let native_fields n =
  match n.code with
  | Symbol c -> [ ("code", Str c) ]
  | Instruction c -> [ ("code", Str c); ("ins", bool true) ]
  | Format c -> [ ("code", Str c); ("fmt", bool true) ]
  | Address -> []

let stage_fields (s : stage_opts) =
  let { device; addrspace = space; keep } = s in
  List.concat
    [
      [
        ("device", match device with Some d -> Str d | None -> Object "None");
      ];
      addrspace space;
      flag "removable" (keep = Removable || keep = Broadcast);
      flag "broadcast" (keep = Broadcast);
    ]

let program_fields (p : program_info) =
  let { global_size; local_size; params; globals; outs; ins; target } = p in
  let target = to_string Helpers.Target.pp target in
  List.concat
    [
      [ ("global_size", List (List.map sint global_size)) ];
      (match local_size with
      | [ Int 1; Int 1; Int 1 ] -> []
      | s -> [ ("local_size", List (List.map sint s)) ]);
      items "params" (fun u -> Node u) params;
      items "globals" int globals;
      items "outs" int outs;
      items "ins" int ins;
      changed "target" (fun t -> Str t) ~default:"" target;
    ]

let axis_type t = Object (to_string Axis_type.pp t)

(* The identity of a merged range is a list: [slot=[1 2]]. *)
let range_fields t ids =
  ("slot", match ids with [ id ] -> int id | ids -> List (List.map int ids))
  :: (if t = Axis_type.Loop then [] else [ ("axis", Bare (Axis_type.name t)) ])

let reduce_fields op num_axes =
  ("op", Bare (String.lowercase_ascii (Op.name op)))
  :: changed "pop" int ~default:0 num_axes

let wmma_value (w : wmma) =
  let { dims = m, n, k; dtype_in; threads; upcast_axes } = w in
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
      Object (repr_dtype dtype_in);
      int threads;
      (match upcast_axes with
      | Some (a, b, c) -> List [ axes a; axes b; axes c ]
      | None -> Object "None");
    ]

(* The key of an argument that is one value. *)
let key = function
  | Op.Cast | Op.Bitcast -> "dtype"
  | Op.Copy | Op.Getaddr -> "device"
  | Op.Special -> "name"
  | _ -> "arg"

let arg_text line_of u =
  let text l =
    String.concat " "
      (List.map (fun (k, v) -> k ^ "=" ^ value_text line_of v) l)
  in
  let one v = text [ (key (op u), v) ] in
  match arg u with
  | No_arg -> ""
  | Const c -> const_text c
  | Range r -> text (range_fields r.axis_type r.axis_id)
  | Reduce r -> text (reduce_fields r.op r.num_axes)
  | Param p -> text (param_fields p)
  | Kernel k -> text (kernel_fields k)
  | Call c -> text (call_fields c)
  | Native n -> text (native_fields n)
  | Stage s -> text (stage_fields s)
  | Program p -> text (program_fields p)
  | Dtype dt when key (op u) = "dtype" -> one (Bare (Dtype.name dt))
  | Dtype dt -> one (Object (repr_dtype dt))
  | Device s | String s -> one (Str s)
  | Bytes _ as a -> one (Object (to_string pp_arg a))
  | Wmma w -> one (wmma_value w)
  | Disjoint -> one (bool true)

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
    let line_of v =
      match Tbl.find_opt table v with
      | Some j when j < i -> Some (strf "%%%d" j)
      | _ -> None
    in
    let arg = match arg_text line_of u with "" -> [] | a -> [ a ] in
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
