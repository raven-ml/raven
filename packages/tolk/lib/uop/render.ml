(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let strf = Printf.sprintf
let to_string pp x = Format.asprintf "%a" pp x
let str_const c = to_string Dtype.pp_const c

(* Infix operators *)

let syms =
  Op.
    [
      (Add, "+");
      (Sub, "-");
      (Div, "//");
      (Mod, "%");
      (Shl, "<<");
      (Shr, ">>");
      (Mul, "*");
      (Cmplt, "<");
      (Cmpne, "!=");
      (Cmpeq, "==");
      (And, "&");
      (Or, "|");
      (Xor, "^");
    ]

(* Comparisons have no precedence: Python chains them rather than associating
   them to the left. *)
let precedence =
  Op.
    [
      (Mul, 1);
      (Div, 1);
      (Mod, 1);
      (Add, 2);
      (Sub, 2);
      (Shl, 3);
      (Shr, 3);
      (And, 4);
      (Xor, 5);
      (Or, 6);
    ]

let strip_binary_parens x left right =
  let code a b = strf "(%s%s%s)" a (List.assoc (op x) syms) b in
  match List.assoc_opt (op x) precedence with
  | None -> code left right
  | Some p ->
      let prec i =
        Option.value ~default:99 (List.assoc_opt (op (nth x i)) precedence)
      in
      code
        (if prec 0 <= p then Helpers.strip_parens left else left)
        (if prec 1 < p then Helpers.strip_parens right else right)

(* Movements *)

let repr_ints = function
  | [ n ] -> strf "(%d,)" n
  | ns -> "(" ^ String.concat ", " (List.map string_of_int ns) ^ ")"

let tuple = function
  | [ p ] -> "(" ^ p ^ ",)"
  | ps -> "(" ^ String.concat "," ps ^ ")"

(* The rules take the text of a node as a function, [text]. *)
let render_marg text x =
  let size = function Int n -> string_of_int n | Sym a -> text a in
  match marg x with
  | Permute axes -> repr_ints axes
  | Reshape s | Expand s -> tuple (List.map size s)
  | Pad b | Shrink b ->
      tuple (List.map (fun (a0, a1) -> strf "(%s, %s)" (size a0) (size a1)) b)

(* Rules *)

(* Each index of an access, in brackets: [[i][j + 1]]. *)
let render_index srcs =
  String.concat "" (List.map (fun s -> "[" ^ Helpers.strip_parens s ^ "]") srcs)

let renderer =
  let open Pattern_matcher in
  let x o = Upat.op o ~name:"x" and xs os = Upat.v ~op:os ~name:"x" () in
  let src text m i = text (nth (m "x") i) in
  (* Storage without a name is its letter and its slot: [b3], [a2]. *)
  let storage m =
    let x = m "x" in
    match arg x with
    | Param { name = Some n; _ } -> Some n
    | Param p ->
        Some (strf "%s%d" (if op x = Op.Alloc then "a" else "b") p.slot)
    | _ -> None
  in
  fold (fun () ->
      [
        rule
          (xs (Op.Set.of_list [ Op.Param; Op.Extern ]))
          (fun m -> Some (expr (m "x")));
        rule (xs (Op.Set.of_list [ Op.Buffer; Op.Alloc ])) storage;
        rule_ctx (x Op.After) (fun text m -> Some (src text m 0));
        rule (x Op.Special) (fun m ->
            match arg (m "x") with String s -> Some s | _ -> None);
        rule (Upat.op Op.Range ~dtype:[ Dtype.Void ] ~name:"x") (fun m ->
            Some (strf "loop%d" (List.hd (axis_id (m "x")))));
        rule (x Op.Range) (fun m -> Some ("r" ^ range_str (m "x")));
        rule (x Op.Const) (fun m -> Some (str_const (value (m "x"))));
        (* The cast states the width, the weak constant carries the value. *)
        rule
          (Upat.f (Upat.cvar "c") Op.Cast)
          (fun m -> Some (str_const (value (m "c"))));
        rule_ctx (x Op.Cast) (fun text m ->
            Some (strf "(%s)(%s)" (Dtype.name (dtype (m "x"))) (src text m 0)));
        rule_ctx (x Op.Neg) (fun text m -> Some (strf "(-%s)" (src text m 0)));
        rule_ctx (x Op.Recip) (fun text m ->
            Some (strf "(1/%s)" (src text m 0)));
        rule_ctx
          (xs (Op.Set.of_list [ Op.Max; Op.Truncdiv; Op.Truncmod ]))
          (fun text m ->
            let name = String.lowercase_ascii (Op.name (op (m "x"))) in
            Some (strf "%s(%s, %s)" name (src text m 0) (src text m 1)));
        rule_ctx (x Op.Mulacc) (fun text m ->
            Some
              (strf "(%s*%s+%s)" (src text m 0) (src text m 1) (src text m 2)));
        rule_ctx (x Op.Where) (fun text m ->
            Some
              (strf "(%s if %s else %s)" (src text m 1) (src text m 0)
                 (src text m 2)));
        rule_ctx (xs Op.Set.movement) (fun text m ->
            let name = String.lowercase_ascii (Op.name (op (m "x"))) in
            Some
              (strf "%s.%s(%s)" (src text m 0) name (render_marg text (m "x"))));
        rule_ctx
          (xs (Op.Set.of_list (List.map fst syms)))
          (fun text m ->
            Some (strip_binary_parens (m "x") (src text m 0) (src text m 1)));
        rule_ctx
          (xs (Op.Set.of_list [ Op.Index; Op.Stage ]))
          (fun text m ->
            Some (render_index (List.map text (List.tl (Ops.src (m "x"))))));
        rule_ctx
          (Upat.load (Upat.op Op.Index ~name:"idx") [])
          (fun text m -> Some (text (nth (m "idx") 0) ^ text (m "idx")));
        rule_ctx
          (Upat.load
             (Upat.op Op.Index ~name:"idx")
             [ Upat.var "alt"; Upat.var "gate" ])
          (fun text m ->
            Some
              (strf "(%s%s if %s else %s)"
                 (text (nth (m "idx") 0))
                 (text (m "idx"))
                 (text (m "gate"))
                 (text (m "alt"))));
        rule_ctx (x Op.Stack) (fun text m ->
            Some
              ("{" ^ String.concat "," (List.map text (Ops.src (m "x"))) ^ "}"));
        rule (xs Op.Set.all) (fun m -> Some (to_string pp (m "x")));
      ])

(* A node's text is made when the text of another asks for it: the bound of a
   range, which is printed nowhere, may be large. *)
let render ?(simplify = true) u =
  let texts = Tbl.create 64 in
  let rec text u =
    match Tbl.find_opt texts u with
    | Some s -> s
    | None ->
        let s = Option.get (Pattern_matcher.rewrite renderer text u) in
        Tbl.replace texts u s;
        s
  in
  text (if simplify then Shape.simplify u else u)
