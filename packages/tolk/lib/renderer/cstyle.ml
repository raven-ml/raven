(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let strf = Printf.sprintf
let is o u = Op.equal (op u) o

(* The integer [s] holds from its [i]th character on. *)
let number_from i s =
  if (String.length s < i) [@mutate off "an empty suffix is no integer either"]
  then None
  else Setting.parse_int (String.sub s i (String.length s - i))

let dedup l =
  List.rev (List.fold_left (fun a x -> if List.mem x a then a else x :: a) [] l)

let const_str u = Format.asprintf "%a" Dtype.pp_const (value u)

let cval u =
  match value u with
  | #Dtype.value as v -> v
  | `Invalid -> invalid_arg "the invalid constant has no value"

let is_ptr = function Some (Dtype.Global | Dtype.Local) -> true | _ -> false
let alu_but_where = Op.Set.diff Op.Set.alu (Op.Set.of_list [ Op.Where ])

(* The unsigned integer as wide as [dt]. *)
let uint_sized dt =
  match
    List.find_opt (fun u -> Dtype.itemsize u = Dtype.itemsize dt) Dtype.uints
  with
  | Some u -> u
  | None ->
      invalid_arg
        (Format.asprintf "no unsigned integer is as wide as %a" Dtype.pp dt)

(* Python's str.format on positional arguments: {} and {i}, {{ and }}. *)
let format fmt args =
  let b = Buffer.create 64 and next = ref 0 and n = String.length fmt in
  let fail why = invalid_arg (strf "%S %s" fmt why) in
  let rec go i =
    if i < n then
      match fmt.[i] with
      | ('{' | '}') as c when i + 1 < n && fmt.[i + 1] = c ->
          Buffer.add_char b c;
          go (i + 2)
      | '}' -> fail "has a single }"
      | '{' -> (
          match String.index_from_opt fmt i '}' with
          | None -> fail "has an unmatched {"
          | Some j -> (
              let k =
                match String.sub fmt (i + 1) (j - i - 1) with
                | "" ->
                    incr next;
                    Some (!next - 1)
                | k -> int_of_string_opt k
              in
              match Option.bind k (List.nth_opt args) with
              | Some arg ->
                  Buffer.add_string b arg;
                  go (j + 1)
              | None -> fail "names no argument"))
      | c ->
          Buffer.add_char b c;
          go (i + 1)
  in
  go 0;
  Buffer.contents b

(* Languages *)

type lang = {
  kernel_typedef : int -> string;
      (* the kernel's qualifiers, of its launch bounds *)
  buffer_prefix : string; (* the address space of a global pointer *)
  buffer_suffix : string; (* after a global parameter's type *)
  smem_prefix : string; (* the address space of shared memory *)
  smem_prefix_for_cast : bool; (* whether a pointer to it states it too *)
  var_prefix : string; (* before a scalar parameter's type *)
  barrier : string; (* a workgroup's barrier statement *)
  code_for_workitem : (char * (char -> string)) list;
      (* a group's ['g'] or a thread's ['l'] index, by its axis character *)
  extra_args : string list; (* parameters after the kernel's own *)
  float4 : string -> string; (* the constructor of a vector type *)
  float4_style : string * string; (* the brackets around a vector's lanes *)
  gep_arr_threshold : int;
      (* a vector of more lanes reads a lane as [v[i]], of fewer as [v.x] *)
  type_map : (Dtype.t * string) list; (* each scalar type's name *)
  infinity : string; (* the expression of a float's infinity *)
  nan : string; (* the expression of a float's NaN *)
  inline_prefix : string; (* the qualifier of a call body's function *)
  noinline : string; (* the attribute of a body compiled out of line *)
  suffix64 : string; (* the suffix of a 64-bit integer literal, after [u] *)
  bitcast : string -> string -> string -> string;
      (* [bitcast t s x] reads [x], of type [s], as a [t] *)
  promoted : Dtype.t list; (* scalars whose operations compute wider *)
  vector_names : (Dtype.t * string) list;
      (* the element names of vector types, where they are not type_map's *)
  byte_words : bool;
      (* whether a vector of bytes is held in integer words
         ({!Renderer.byte_words}) *)
  code_for_op : (Op.t * (string list -> Dtype.t -> string)) list;
      (* the text of each operation from its operands' texts and its type *)
  string_rewrite : (ctx, string) Pattern_matcher.t;
      (* the text of each node, or [None] where the language cannot write it *)
}

and ctx = {
  lang : lang;
  r : string Tbl.t; (* each rendered node's name or text *)
  narrowed : unit Tbl.t; (* the inlined operations cast to their type *)
  masks : int Tbl.t; (* the lane width of each mask, in bytes *)
  converted : Dtype.t list Tbl.t; (* the float types each float converts to *)
}

let rendered ctx u =
  match Tbl.find_opt ctx.r u with
  | Some s -> s
  | None ->
      invalid_arg (strf "%s is used before it is rendered" (Op.name (op u)))

let ( .%{} ) = rendered

(* Whether a vector of [sz] elements of [dt] is one integer word, or for 16
   bytes four of them ({!Renderer.byte_words}). *)
let word l dt sz =
  l.byte_words && Dtype.equal dt Dtype.Uint8 && (sz = 2 || sz = 4 || sz = 16)

let render_dtype ?(sz = 1) ?(addrspace = Some Dtype.Alu) ?(override_ptr = false)
    l dt =
  let prefix =
    match addrspace with
    | Some Dtype.Local when l.smem_prefix_for_cast -> l.smem_prefix
    | Some Dtype.Global -> l.buffer_prefix
    | _ -> ""
  in
  let suffix = if is_ptr addrspace || override_ptr then "*" else "" in
  (* A data type is a constant constructor, so identity is equality. *)
  let name =
    match List.assq_opt dt l.type_map with
    | Some name -> name
    | None -> invalid_arg (strf "the language has no type %s" (Dtype.name dt))
  in
  if word l dt sz then
    (* two bytes are a short, four an int, sixteen a vector of four ints *)
    let w = if sz = 2 then Dtype.Uint16 else Dtype.Uint32 in
    let lanes = if sz = 16 then "4" else "" in
    prefix ^ List.assq w l.type_map ^ lanes ^ suffix
  else if sz > 1 then
    let element =
      match List.assq_opt dt l.vector_names with
      | Some element -> element
      | None -> String.map (function ' ' -> '_' | c -> c) name
    in
    prefix ^ element ^ string_of_int sz ^ suffix
  else prefix ^ name ^ suffix

let render_scalar l dt = render_dtype l ~addrspace:(Some Dtype.Reg) dt

let render_type l u =
  let addrspace = addrspace u in
  render_dtype l (dtype u) ~sz:(max_numel u) ~addrspace
    ~override_ptr:(is Op.Index u && addrspace = Some Dtype.Reg)

(* The address of an access, cast to a pointer to the access's type where it
   moves more lanes than the pointer's type, or a type other than it. *)
let render_ptr ctx u =
  if max_numel u > 1 || not (Dtype.equal (dtype u) (dtype (nth u 0))) then
    let t =
      render_dtype ctx.lang (dtype u) ~sz:(max_numel u) ~addrspace:(addrspace u)
        ~override_ptr:true
    in
    strf "((%s)(%s))" t ctx.%{u}
  else ctx.%{u}

let render_access ctx u = "*" ^ render_ptr ctx u

let volatile p =
  match arg p with Param { volatile = true; _ } -> "volatile " | _ -> ""

let param_type l p =
  volatile p
  ^ render_dtype l (dtype p) ~addrspace:(addrspace p)
      ~override_ptr:(addrspace p <> Some Dtype.Alu)

let render_cast ctx u v = strf "(%s)(%s)" (render_type ctx.lang u) v

(* Whether the value [u] is one integer word of bytes, or four. *)
let is_word l u = word l (dtype u) (max_numel u)

let render_index ctx buf idx =
  if addrspace buf = Some Dtype.Alu then
    (* lane access in C; a word's lane [i] is its bits from [8 i] *)
    match (op idx, src idx) with
    | Op.Cast, [ c ] when is Op.Const c && is_word ctx.lang buf ->
        let i = Dtype.Value.to_int (cval c) in
        if max_numel buf > 4 then
          strf "((unsigned char)(%s.%c>>%du))" ctx.%{buf}
            "xyzw".[i / 4]
            (8 * (i mod 4))
        else strf "((unsigned char)(%s>>%du))" ctx.%{buf} (8 * i)
    | Op.Cast, [ c ] when is Op.Const c ->
        let lane = Dtype.Value.to_int (cval c) in
        if max_numel buf > ctx.lang.gep_arr_threshold then
          strf "%s[%d]" ctx.%{buf} lane
        else strf "%s.%c" ctx.%{buf} "xyzwabcd".[lane]
    | _ -> strf "(%s)[%s]" ctx.%{buf} ctx.%{idx}
  else strf "(%s+%s)" ctx.%{buf} ctx.%{idx}

let render_buffer ?(spare = 0) ctx x =
  let prefix =
    if addrspace x = Some Dtype.Local then ctx.lang.smem_prefix else ""
  in
  strf "%s%s %s[%d];" prefix
    (render_dtype ctx.lang (dtype x))
    ctx.%{x} (max_numel x + spare)

let wmma_name u =
  match arg u with
  | Wmma { dims = n, m, k; dtype_in; _ } ->
      strf "WMMA_%d_%d_%d_%s_%s" n m k (Dtype.name dtype_in)
        (Dtype.name (dtype u))
  | _ -> invalid_arg "a WMMA without its tensor core argument"

(* Base rewrite *)

let rule = Pattern_matcher.rule
let cast_of ?dtype ?name p = Upat.op ?dtype ?name ~src:[ p ] Op.Cast
let c = Upat.cvar "c"

(* The language's NaN or infinity of the sign of [v]. *)
let special l v =
  if Float.is_nan v then l.nan
  else if Float.sign_bit v then "-" ^ l.infinity
  else l.infinity

(* The constant [c] as a float32 literal, or [None] for a NaN, which the base
   rule writes from its bits. *)
let f32_literal l c =
  match cval c with
  | `Float v when Float.is_nan v -> None
  | `Float v when not (Float.is_finite v) -> Some (special l v)
  | _ -> Some (const_str c ^ "f")

(* A NaN constant is a bitcast of its bits, which a conversion of the language's
   NaN would lose: its sign and payload, a signalling NaN's quiet bit included.
   A float64 NaN with bits 0x7ff0000020000000 is [__builtin_bit_cast(double,
   (unsigned long)(0x7ff0000020000000ul))]. *)
let nan_const ctx x v =
  let dt = dtype x in
  let u = uint_sized dt in
  let bits = Dtype.Value.to_z (Dtype.bitcast dt u (`Float v)) in
  let suffix =
    if Dtype.equal u Dtype.Uint64 then "u" ^ ctx.lang.suffix64 else "u"
  in
  ctx.lang.bitcast (render_type ctx.lang x) (render_scalar ctx.lang u)
    (strf "0x%Lx%s" (Bigint.to_int64 (Bigint.signed_extract bits 0 64)) suffix)

(* An integer constant is the value its type holds, the integer part of a float
   wrapped to the type's width, written as a literal of the type: a suffix
   states a 64-bit or unsigned type, a cast a narrower one, and the least int64
   is a difference, its magnitude being no signed literal. An infinity or a NaN
   has no integer value, and converts as the program runs. *)
let int_const ctx x (v : Dtype.value) =
  let dt = dtype x in
  match v with
  | `Float f when not (Float.is_finite f) ->
      strf "(%s)" (render_cast ctx x (special ctx.lang f))
  | _ -> (
      let n = Dtype.truncate dt (`Int (Dtype.Value.to_z v)) in
      let s = Format.asprintf "%a" Dtype.pp_const n in
      match dt with
      | Int64 when Dtype.Value.(n = Dtype.min Int64) ->
          strf "(-9223372036854775807%s-1)" ctx.lang.suffix64
      | Int64 -> s ^ ctx.lang.suffix64
      | Uint64 -> s ^ "u" ^ ctx.lang.suffix64
      | Uint32 -> s ^ "u"
      | Uint8 | Uint16 -> strf "(%s)" (render_cast ctx x (s ^ "u"))
      | Int8 | Int16 -> strf "(%s)" (render_cast ctx x s)
      | _ -> s)

(* The function of a call body: the name its lowering gave it. *)
let body_name body =
  match arg body with
  | String s -> s
  | _ -> invalid_arg "a call body without its name"

let associative = Op.Set.of_list Op.[ Add; Mul; Xor; Or; And ]

let base_rewrite =
  let r = rule_ctx in
  let str p s = r p (fun _ _ -> Some s) in
  Pattern_matcher.fold (fun () ->
      [
        (* local and register buffers, and constant bytes *)
        r (Upat.op ~name:"x" Op.Buffer) (fun ctx m ->
            Some (render_buffer ctx (m "x")));
        r (Upat.op ~name:"x" Op.Binary) (fun ctx m ->
            match arg (m "x") with
            | Bytes b ->
                let byte c = strf "\\x%02x" (Char.code c) in
                let hex =
                  String.concat ""
                    (List.map byte (List.of_seq (String.to_seq b)))
                in
                Some
                  (strf "const unsigned char %s[] = \"%s\";" ctx.%{m "x"} hex)
            | _ -> None);
        (* loops and branches *)
        str (Upat.op ~dtype:[ Dtype.Void ] Op.Range) "for (;;) {";
        r (Upat.op ~name:"x" Op.Range) (fun ctx m ->
            let x = m "x" in
            Some
              (strf "for (%s %s = 0; %s < %s; %s++) {"
                 (render_scalar ctx.lang (dtype x))
                 ctx.%{x} ctx.%{x}
                 ctx.%{nth x 0}
                 ctx.%{x}));
        r
          (Upat.op
             ~src:
               [
                 Upat.wild; Upat.op Op.Range; Upat.var ~dtype:[ Dtype.Bool ] "c";
               ]
             Op.Backedge)
          (fun ctx m -> Some (strf "  if (!(%s)) { break; }\n}" ctx.%{m "c"}));
        r (Upat.op ~name:"x" Op.If) (fun ctx m ->
            Some (strf "if (%s) {" ctx.%{nth (m "x") 0}));
        str (Upat.v ~op:(Op.Set.of_list [ Op.Endif; Op.End ]) ()) "}";
        (* constants: a float's infinity or NaN, then each type's literal *)
        r (cast_of ~dtype:Dtype.floats ~name:"x" c) (fun ctx m ->
            match value (m "c") with
            | `Float v when Float.is_nan v -> Some (nan_const ctx (m "x") v)
            | `Float v when not (Float.is_finite v) ->
                Some
                  (strf "(%s)" (render_cast ctx (m "x") (special ctx.lang v)))
            | _ -> None);
        r (cast_of ~dtype:[ Dtype.Float32 ] c) (fun _ m ->
            Some (const_str (m "c") ^ "f"));
        r (cast_of ~dtype:Dtype.ints ~name:"x" c) (fun ctx m ->
            Some (int_const ctx (m "x") (cval (m "c"))));
        r (cast_of ~dtype:[ Dtype.Bool ] c) (fun _ m ->
            Some (if Dtype.Value.to_bool (cval (m "c")) then "1" else "0"));
        (* a narrow float's constant is a float literal converted *)
        r
          (cast_of
             ~dtype:(Dtype.fp8s @ [ Dtype.Bfloat16; Dtype.Float16 ])
             ~name:"x" c)
          (fun ctx m ->
            Some
              (strf "(%s)" (render_cast ctx (m "x") (const_str (m "c") ^ "f"))));
        (* any other constant is its literal *)
        r (cast_of c) (fun _ m -> Some (const_str (m "c")));
        (* conversions *)
        r (Upat.op ~name:"x" Op.Cast) (fun ctx m ->
            let x = m "x" in
            Some (strf "(%s)" (render_cast ctx x ctx.%{nth x 0})));
        r (Upat.op ~name:"x" Op.Bitcast) (fun ctx m ->
            let x = m "x" in
            if is_ptr (addrspace x) then
              let t =
                render_dtype ctx.lang (dtype x) ~addrspace:(addrspace x)
              in
              Some (strf "((%s)(%s))" t ctx.%{nth x 0})
            else None);
        r (Upat.op ~name:"x" Op.Bitcast) (fun ctx m ->
            let x = m "x" in
            let s = nth x 0 in
            Some
              (ctx.lang.bitcast (render_type ctx.lang x)
                 (render_type ctx.lang s) ctx.%{s}));
        (* a buffer passed by its address *)
        r (Upat.op ~name:"x" Op.Refparam) (fun ctx m ->
            let x = m "x" in
            Some (strf "((%s)(%s))" (param_type ctx.lang x) ctx.%{nth x 1}));
        (* barriers and work-item indices *)
        r (Upat.op Op.Barrier) (fun ctx _ -> Some ctx.lang.barrier);
        r (Upat.op ~name:"x" Op.Special) (fun ctx m ->
            let x = m "x" in
            let index s f =
              strf "%s; /* %s */"
                (f s.[String.length s - 1])
                (Render.render (nth x 0))
            in
            match arg x with
            | String s ->
                Option.map (index s)
                  (List.assoc_opt s.[0] ctx.lang.code_for_workitem)
            | _ -> None);
        (* addresses, lanes and vectors *)
        r
          (Upat.op ~src:[ Upat.var "buf"; Upat.var "idx" ] Op.Index)
          (fun ctx m -> Some (render_index ctx (m "buf") (m "idx")));
        r
          (Upat.op
             ~src:[ Upat.var "buf"; Upat.var "idx"; cast_of (Upat.op Op.Const) ]
             Op.Shrink)
          (fun ctx m -> Some (render_index ctx (m "buf") (m "idx")));
        r (Upat.op ~name:"x" Op.Stack) (fun ctx m ->
            let x = m "x" and l = ctx.lang in
            if not (is_word l x) then
              let first, last = l.float4_style in
              let lanes = String.concat "," (List.map (rendered ctx) (src x)) in
              Some (l.float4 (render_type l x) ^ first ^ lanes ^ last)
            else
              (* A word is an or of its bytes, each shifted to its place;
                 sixteen bytes are four such words. *)
              let four = max_numel x > 4 in
              let t =
                if four then List.assq Dtype.Uint32 l.type_map
                else render_type l x
              in
              let byte i y =
                strf "(((%s)(%s))<<%du)" t ctx.%{y} (8 * (i mod 4))
              in
              let bytes = List.mapi byte (src x) in
              if not four then
                Some (strf "((%s)(%s))" t (String.concat "|" bytes))
              else
                let word i =
                  String.concat "|" (List.filteri (fun j _ -> j / 4 = i) bytes)
                in
                Some
                  (strf "make_%s(%s)" (render_type l x)
                     (String.concat "," (List.init 4 word))));
        (* load/store *)
        r
          (Upat.op ~src:[ Upat.var "bidx" ] Op.Load)
          (fun ctx m -> Some (strf "(%s)" (render_access ctx (m "bidx"))));
        r
          (Upat.op
             ~src:[ Upat.var "bidx"; Upat.var "var"; Upat.var "gate" ]
             Op.Load)
          (fun ctx m ->
            Some
              (strf "(%s?%s:%s)"
                 ctx.%{m "gate"}
                 (render_access ctx (m "bidx"))
                 ctx.%{m "var"}));
        r
          (Upat.op ~src:[ Upat.var "bidx"; Upat.var "var" ] Op.Store)
          (fun ctx m ->
            Some (strf "%s = %s;" (render_access ctx (m "bidx")) ctx.%{m "var"}));
        (* tensor cores and arithmetic *)
        r (Upat.op ~name:"x" Op.Wmma) (fun ctx m ->
            let x = m "x" in
            Some
              (strf "__%s(%s, %s, %s)" (wmma_name x)
                 ctx.%{nth x 0}
                 ctx.%{nth x 1}
                 ctx.%{nth x 2}));
        r (Upat.v ~op:Op.Set.alu ~name:"x" ()) (fun ctx m ->
            let x = m "x" in
            (* C groups a chain from the left, so only the first operand drops
               its parentheses: [(a*b)*c] is [a*b*c], and [a*(b*c)], which a
               float rounds and overflows differently, keeps them. *)
            let operand i v =
              if
                i = 0
                && is (op x) v
                && Op.Set.mem (op x) associative
                && not (Tbl.mem ctx.narrowed v)
              then Helpers.strip_parens ctx.%{v}
              else ctx.%{v}
            in
            Option.map
              (fun f -> f (List.mapi operand (src x)) (dtype x))
              (List.assoc_opt (op x) ctx.lang.code_for_op));
        (* a division is written whether or not the target lists it, which
           decides only whether code generation makes reciprocals divisions *)
        r
          (Upat.op ~src:[ Upat.var "a"; Upat.var "b" ] Op.Fdiv)
          (fun ctx m -> Some (strf "(%s/%s)" ctx.%{m "a"} ctx.%{m "b"}));
        (* call native code or an external function by symbol: the NATIVE body
           names the callee, the sources are the arguments and set the types;
           code in the target's language is its format string of the
           arguments *)
        r
          (Upat.op ~name:"x" ~allow_any_len:true
             ~src:[ Upat.op ~name:"f" Op.Native ]
             Op.Call)
          (fun ctx m ->
            let x = m "x" and l = ctx.lang in
            let args = List.tl (src x) in
            match arg (m "f") with
            | Native (Format code) ->
                Some (format code (List.map (rendered ctx) args))
            | Native (Symbol code) ->
                let types = List.map (render_type l) args in
                let values =
                  List.map2 (fun t y -> strf "(%s)(%s)" t ctx.%{y}) types args
                in
                Some
                  (strf "((%s(*)(%s))(%s))(%s)%s"
                     (render_scalar l (dtype x))
                     (String.concat ", " types) code
                     (String.concat ", " values)
                     (if Dtype.equal (dtype x) Dtype.Void then ";" else ""))
            | _ -> None);
        (* call a body of the program with the argument of each of its
           parameters' slots, in the order its function lists them *)
        r
          (Upat.op ~name:"x" ~allow_any_len:true
             ~src:[ Upat.op ~name:"body" Op.Linear ]
             Op.Call)
          (fun ctx m ->
            let x = m "x" and body = m "body" in
            let argument u =
              match arg u with
              | Param p when is Op.Param u -> Some ctx.%{nth x (p.slot + 1)}
              | _ -> None
            in
            Some
              (strf "%s(%s);" (body_name body)
                 (String.concat ", " (List.filter_map argument (src body)))));
      ])

(* Integer arithmetic *)

(* The operations whose result wraps at its type's width. *)
let wrapping = Op.Set.of_list Op.[ Add; Sub; Mul; Neg; Shl; Mulacc ]

(* [x] computed in the integer type [u], its operands converted, and its result
   converted back to its type. *)
let computed_in u x =
  cast (replace x ~src:(List.map (fun s -> cast s u) (src x))) (dtype x)

(* C promotes an unsigned char or short to int, whose overflow is undefined:
   65535 * 65535 overflows it. The operations that wrap compute in an unsigned
   int and narrow after. *)
let pm_narrow_uint =
  Pattern_matcher.v (fun () ->
      [
        rule
          (Upat.v ~op:wrapping ~dtype:Dtype.[ Uint8; Uint16 ] ~name:"x" ())
          (fun m -> Some (computed_in Dtype.Uint32 (m "x")));
      ])

(* C computes an operation on a signed integer in [int], or in [long long] for a
   64-bit one, and leaves its overflow undefined, as it does a left shift of a
   negative value: a compiler takes either for impossible, and folds [x + y < x]
   to [y < 0]. Such an operation computes in the unsigned type of that width,
   which wraps, and converts back. One whose operands' bounds keep its exact
   result in the type and a shifted value from being negative, as an index's do,
   stays as it is. *)
let pm_wrap_signed =
  let computed dt =
    if Dtype.itemsize dt = 8 then Dtype.Int64 else Dtype.Int32
  in
  let defined x =
    let open Dtype.Value in
    let c = computed (dtype x) in
    let inside v = Dtype.min c <= v && v <= Dtype.max c in
    let corners f (lo0, hi0) (lo1, hi1) =
      [ f lo0 lo1; f lo0 hi1; f hi0 lo1; f hi0 hi1 ]
    in
    match (op x, List.map (operand_bounds x) (src x)) with
    | Op.Add, [ p; q ] -> List.for_all inside (corners ( + ) p q)
    | Op.Sub, [ p; q ] -> List.for_all inside (corners ( - ) p q)
    | Op.Mul, [ p; q ] -> List.for_all inside (corners ( * ) p q)
    | Op.Neg, [ (lo, hi) ] -> inside (-lo) && inside (-hi)
    | Op.Mulacc, [ p; q; (lo, hi) ] ->
        List.for_all
          (fun v -> inside v && inside (v + lo) && inside (v + hi))
          (corners ( * ) p q)
    | Op.Shl, [ (lo, hi); _ ] ->
        (* a count of another type keeps its own bounds *)
        let k0 = vmin (nth x 1) and k1 = vmax (nth x 1) in
        of_int 0 <= lo
        && of_int 0 <= k0
        && k1 < of_int (Dtype.bitsize c)
        && inside (hi * `Int (Bigint.shift_left Bigint.one (to_int k1)))
    | _ -> false
  in
  Pattern_matcher.v (fun () ->
      [
        rule (Upat.v ~op:wrapping ~dtype:Dtype.sints ~name:"x" ()) (fun m ->
            let x = m "x" in
            if defined x then None
            else Some (computed_in (uint_sized (computed (dtype x))) x));
      ])

(* C leaves a division by zero undefined, and a signed division of the least
   value by -1; x86 traps on both, on a vector lane of any width too. A shift by
   a count at or past the width of its operand, or of its lane, is undefined as
   well. tolk's quotient by zero is 0 and its remainder the dividend; the least
   value's quotient by -1 wraps to it and its remainder is 0; such a shift is
   the exact shift wrapped: 0, or -1 for a negative value shifted right. A
   division whose divisor's bounds reach 0 divides by [where (d <> 0) d 1] and
   selects its value at 0 after. One whose operands' bounds reach the least
   value and -1 computes on magnitudes in the unsigned type and takes its sign
   after: -2^31 / -1 is 2^31 / 1, negated to -2^31. A shift whose count's bounds
   leave the width shifts by the count's low bits and selects the result past
   it. *)
let pm_defined_div_shift =
  let zero = Dtype.Value.of_int 0 in
  let reaches v (lo, hi) = Dtype.Value.(lo <= v && v <= hi) in
  (* The constants a guard selects are stacks of the operation's lanes: a
     quotient by a constant 0, or a shift by a constant count at or past the
     width, folds to its value there, which a store then reads whole, and a
     store, unlike an elementwise operation or an index, does not read a scalar
     expanded to its lanes as the scalar. *)
  let not_zero d = alu d Op.Cmpne [ vconst_like d (`Int Bigint.zero) ] in
  let nonzero d = where (not_zero d) d (vconst_like d (`Int Bigint.one)) in
  (* [nonzero d], which bounds cannot tell from 0 *)
  let is_nonzero d =
    match (op d, src d) with
    | Op.Where, [ c; t; f ] ->
        Op.equal (op c) Op.Cmpne
        && nth c 0 == t
        && reaches zero (vmin (nth c 1), vmax (nth c 1))
        && Dtype.Value.(vmin (nth c 1) = vmax (nth c 1))
        && not (reaches zero (vmin f, vmax f))
    | _ -> false
  in
  (* [x] on its operands' magnitudes in the unsigned type, its sign taken after:
     a quotient's is negative where exactly one operand is, a remainder's where
     the dividend is. *)
  let on_magnitudes x ~by_zero =
    let a = nth x 0 and b = nth x 1 in
    let negative v = O.(v < int 0) and minus v = alu v Op.Neg [] in
    let magnitude v =
      let w = cast v (uint_sized (dtype x)) in
      where (negative v) (minus w) w
    in
    let d = magnitude b in
    let r = alu (magnitude a) (op x) [ (if by_zero then nonzero d else d) ] in
    let sign =
      if Op.equal (op x) Op.Truncdiv then
        alu (negative a) Op.Cmpne [ negative b ]
      else negative a
    in
    cast (where sign (minus r) r) (dtype x)
  in
  let division x =
    let a = nth x 0 and b = nth x 1 and dt = dtype x in
    let bounds = operand_bounds x b in
    let by_zero = reaches zero bounds && not (is_nonzero b) in
    let overflow =
      List.mem dt Dtype.sints
      && reaches (Dtype.min dt) (operand_bounds x a)
      && reaches (Dtype.Value.of_int (-1)) bounds
    in
    if not (by_zero || overflow) then None
    else
      let r =
        if overflow then on_magnitudes x ~by_zero
        else alu a (op x) [ nonzero b ]
      in
      if not by_zero then Some r
      else
        let at_zero =
          if Op.equal (op x) Op.Truncdiv then vconst_like x (`Int Bigint.zero)
          else a
        in
        Some (where (not_zero b) r at_zero)
  in
  let shift x =
    let a = nth x 0 and k = nth x 1 and dt = dtype x in
    let w = Dtype.bitsize dt in
    if Dtype.Value.(of_int 0 <= vmin k && vmax k < of_int w) then None
    else
      let last = O.int (w - 1) in
      let inside = O.(k < int w) and low n = O.(n land last) in
      if Op.equal (op x) Op.Shr && List.mem dt Dtype.sints then
        Some (replace x ~src:[ a; low (where inside k last) ])
      else
        Some
          (where inside
             (replace x ~src:[ a; low k ])
             (vconst_like x (`Int Bigint.zero)))
  in
  Pattern_matcher.v (fun () ->
      [
        rule
          (Upat.v
             ~op:(Op.Set.of_list Op.[ Truncdiv; Truncmod ])
             ~dtype:Dtype.ints ~name:"x" ())
          (fun m -> division (m "x"));
        rule
          (Upat.v
             ~op:(Op.Set.of_list Op.[ Shl; Shr ])
             ~dtype:Dtype.ints ~name:"x" ())
          (fun m -> shift (m "x"));
      ])

(* Non-native floats *)

let create_non_native_float_pats ?(casting = true) dts =
  Pattern_matcher.v (fun () ->
      (* An operation whose operands meet at an emulated type computes in
         float32: each operand is committed to that type, a weak constant
         included, then widened, and the result is cast back to the operation's
         type. *)
      let computed =
        rule (Upat.v ~op:alu_but_where ~name:"x" ()) (fun m ->
            let x = m "x" in
            let dt = promo_dtype (src x) in
            if not (Dtype.mem dt dts) then None
            else
              let widened s = cast (ccast s dt) Dtype.Float32 in
              let wide = replace x ~src:(List.map widened (src x)) in
              Some (cast wide (dtype x)))
      in
      (* A conversion to or from an emulated type passes through float32. A
         source more precise than float32 reaches it rounded to odd, so the
         conversion rounds once. *)
      let converted =
        [
          rule
            (Upat.op ~dtype:dts ~src:[ Upat.var "x" ] ~name:"y" Op.Cast)
            (fun m ->
              let x = m "x" in
              if Dtype.equal (dtype x) Dtype.Float32 || is Op.Const x then None
              else
                let narrowed = Decomp_dtype.narrow x Dtype.Float32 in
                Some (cast narrowed (dtype (m "y"))));
          rule
            (Upat.op ~src:[ Upat.var ~dtype:dts "y" ] ~name:"x" Op.Cast)
            (fun m ->
              let x = m "x" in
              if Dtype.equal (dtype x) Dtype.Float32 then None
              else Some (cast (cast (m "y") Dtype.Float32) (dtype x)));
        ]
      in
      computed :: (if casting then converted else []))

(* bfloat16 is float32's top 16 bits, so a narrowing rounds the low 16 away, to
   nearest with ties to even. A carry past the fraction moves the exponent, as
   it must. A NaN sets its quiet bit first, since the bits that made it a NaN
   may be among those dropped. *)
let cast_float_to_bf16 x =
  let bits = bitcast x Dtype.Uint32 in
  let rounded =
    O.(
      where (x <> x)
        (bits lor int 0x400000)
        (bits + ((bits lsr int 16) land int 1) + int 0x7fff))
  in
  bitcast (cast O.(rounded lsr int 16) Dtype.Uint16) Dtype.Bfloat16

(* Conversions between float32 and bfloat16 on their bits, which need no
   compiler intrinsic. *)
let pm_manual_bf16_cast =
  Pattern_matcher.v (fun () ->
      [
        rule
          (Upat.op ~dtype:[ Dtype.Float32 ]
             ~src:[ Upat.var ~dtype:[ Dtype.Bfloat16 ] "x" ]
             Op.Cast)
          (fun m ->
            let bits = cast (bitcast (m "x") Dtype.Uint16) Dtype.Uint32 in
            Some (bitcast O.(bits lsl int 16) Dtype.Float32));
        rule
          (Upat.op ~dtype:[ Dtype.Bfloat16 ]
             ~src:[ Upat.var ~dtype:[ Dtype.Float32 ] "x" ]
             Op.Cast)
          (fun m -> Some (cast_float_to_bf16 (m "x")));
      ])

(* A bfloat16 held as an unsigned short writes a constant as its bits. *)
let pm_bf16_ushort_const =
  Pattern_matcher.fold (fun () ->
      [
        rule (cast_of ~dtype:[ Dtype.Bfloat16 ] c) (fun m ->
            let bits = Dtype.to_bits Dtype.Bfloat16 (cval (m "c")) in
            Some (Format.asprintf "%au" Bigint.pp_print bits));
      ])

(* Declared types *)

(* A node of a kernel's values. *)
let shaped_value u =
  match addrspace u with
  | (Some Dtype.Alu | None)
    when ((not (Dtype.equal (dtype u) Dtype.Void))
         && Option.is_some (shape_opt u))
         [@mutate off "the value nodes of a kernel are exactly its shaped ones"]
    ->
      true
  | _ -> false

(* The types a kernel's source writes, each with its lanes: its values', and the
   element of each parameter and buffer it declares, which it names whether or
   not it reads or writes them. *)
let uops_to_dtypes uops =
  dedup
    (List.filter_map
       (fun u ->
         if shaped_value u then Some (dtype u, max_numel u)
         else if is Op.Param u || is Op.Buffer u then Some (dtype u, 1)
         else None)
       uops)

(* Each tensor core operation's function once: its name, dimensions, input and
   output types, and the lanes of each operand. *)
let wmma_args uops =
  let args u =
    match arg u with
    | Wmma { dims; dtype_in; _ } when is Op.Wmma u ->
        let last x = List.hd (List.rev (max_shape x)) in
        Some (wmma_name u, dims, dtype_in, dtype u, List.map last (src u))
    | _ -> None
  in
  dedup (List.filter_map args uops)

(* Masks *)

(* A value, as opposed to memory or an address of it. *)
let is_value u =
  match addrspace u with
  | Some (Dtype.Global | Dtype.Local | Dtype.Reg) -> false
  | _ -> true

let is_mask u =
  Dtype.equal (dtype u) Dtype.Bool && max_numel u > 1 && is_value u

let mask_dtype = function
  | 1 -> Dtype.Int8
  | 2 -> Dtype.Int16
  | 4 -> Dtype.Int32
  | 8 -> Dtype.Int64
  | w -> invalid_arg (strf "no mask has lanes of %d bytes" w)

(* C computes a vector of booleans as a mask, each lane -1 or 0 as wide as the
   values it decides: a comparison or a conversion of numbers gives lanes of
   their width, logic and selections of masks the widest of their operands', and
   a stack of booleans lanes of one byte. [mask_widths uops] is each mask's lane
   width in bytes. *)
let mask_widths uops =
  let widths = Tbl.create 16 in
  let widest l =
    List.fold_left max 1 (List.filter_map (Tbl.find_opt widths) l)
  in
  let of_numbers u =
    match List.find_opt (fun s -> not (Dtype.is_bool (dtype s))) (src u) with
    | Some s -> Dtype.itemsize (dtype s)
    | None -> widest (src u)
  in
  List.iter
    (fun u ->
      if is_mask u then
        let w =
          match op u with
          | Op.Cmplt | Op.Cmpne | Op.Cmpeq | Op.Cast -> of_numbers u
          | _ -> widest (src u)
        in
        Tbl.replace widths u w)
    uops;
  widths

(* C-style languages *)

let unary f args dt =
  match args with
  | [ x ] -> f x dt
  | _ -> invalid_arg "a unary operation takes one operand"

let call name = unary (fun x _ -> strf "%s(%s)" name x)

let binary f args _ =
  match args with
  | [ a; b ] -> f a b
  | _ -> invalid_arg "a binary operation takes two operands"

let infix o = binary (fun a b -> strf "(%s%s%s)" a o b)

(* A minus sign before [x], spaced from the sign of a negative constant: [--] is
   the decrement operator. *)
let minus x = if String.starts_with ~prefix:"-" x then "- " ^ x else "-" ^ x

(* A multiply-add, rounded once: the function [name dt] of the three
   operands. *)
let fma name args dt =
  match args with
  | [ a; b; c ] -> strf "%s(%s,%s,%s)" (name dt) a b c
  | _ -> invalid_arg "a multiply-add takes three operands"

(* [double] for a double, [single] for a float. *)
let by_width ~double ~single dt =
  if Dtype.equal dt Dtype.Float64 then double else single

(* [override table l] is [table] with the operations of [l] replaced, and those
   it lacks appended, as a Python dict is updated *)
let override table l =
  List.map
    (fun (o, f) -> (o, Option.value (List.assoc_opt o l) ~default:f))
    table
  @ List.filter (fun (o, _) -> not (List.mem_assoc o table)) l

let code_for_op =
  Op.
    [
      (Sqrt, call "sqrt");
      (Recip, unary (fun x _ -> strf "(1/%s)" x));
      (Neg, unary (fun x _ -> strf "(%s)" (minus x)));
      (Exp2, call "exp2");
      (Log2, call "log2");
      (Sin, call "sin");
      (Trunc, call "trunc");
      (And, infix "&");
      (Xor, infix "^");
      (Or, infix "|");
      (Add, infix "+");
      (Sub, binary (fun a b -> strf "(%s%s)" a (minus b)));
      (Mul, infix "*");
      (Truncmod, infix "%");
      (Truncdiv, infix "/");
      (Cmpne, infix "!=");
      (Shr, infix ">>");
      (Shl, infix "<<");
      (Cmplt, infix "<");
      ( Where,
        fun args _ ->
          match args with
          | [ a; b; c ] -> strf "(%s?%s:%s)" a b c
          | _ -> invalid_arg "a selection takes three operands" );
      (Cmpeq, infix "==");
      (Mulacc, fma (fun _ -> "fma"));
    ]

let cstyle =
  {
    kernel_typedef = (fun _ -> "void");
    buffer_prefix = "";
    buffer_suffix = "";
    smem_prefix = "";
    smem_prefix_for_cast = true;
    var_prefix = "const ";
    barrier = "";
    code_for_workitem = [];
    extra_args = [];
    float4 = (fun _ -> invalid_arg "the language has no vector constructor");
    float4_style = ("(", ")");
    gep_arr_threshold = 4;
    type_map =
      Dtype.
        [
          (Void, "void");
          (Bool, "bool");
          (Int8, "signed char");
          (Uint8, "unsigned char");
          (Int16, "short");
          (Uint16, "unsigned short");
          (Int32, "int");
          (Uint32, "unsigned int");
          (Int64, "long");
          (Uint64, "unsigned long");
          (Float16, "half");
          (Bfloat16, "__bf16");
          (Float32, "float");
          (Float64, "double");
        ];
    infinity = "INFINITY";
    nan = "NAN";
    inline_prefix = "";
    noinline = "__attribute__((noinline))";
    suffix64 = "l";
    bitcast = strf "__builtin_bit_cast(%s, (%s)(%s))";
    promoted = Dtype.[ Int8; Int16 ];
    vector_names = [];
    byte_words = false;
    code_for_op;
    string_rewrite = base_rewrite;
  }

let param_name u =
  match arg u with
  | Param p ->
      let base =
        match p.name with
        | Some n -> String.map (function ':' -> '_' | c -> c) n
        | None -> strf "data%d" p.slot
      in
      base ^ "_" ^ String.concat "_" (List.map string_of_int (max_shape u))
  | _ -> invalid_arg "a parameter's name needs its ParamArg"

(* The kernel's function, its body the lines [kernel], after the lines [prefix]
   and a line break, which an empty [prefix] keeps. Its launch bounds are the
   threads of a workgroup. *)
let render_kernel ?prefix l ~name kernel bufs uops =
  let param (n, u) =
    let alu = addrspace u = Some Dtype.Alu in
    strf "%s%s%s%s %s" (volatile u)
      (if alu then l.var_prefix else "")
      (render_dtype l (dtype u) ~addrspace:(addrspace u))
      (if alu then "" else l.buffer_suffix)
      n
  in
  let local_bound u =
    match arg u with
    | String s when is Op.Special u && s.[0] = 'l' ->
        [ Dtype.Value.to_int (vmax (nth u 0)) ]
    | _ -> []
  in
  let launch_bounds = Helpers.prod (List.concat_map local_bound uops) in
  let params = List.map param bufs @ l.extra_args in
  let prg =
    strf "%s %s(%s) {\n%s\n}"
      (l.kernel_typedef launch_bounds)
      name
      (String.concat ", " params)
      (String.concat "\n" kernel)
  in
  match prefix with None -> prg | Some p -> String.concat "\n" p ^ "\n" ^ prg

let closes = Op.Set.of_list [ Op.Endif; Op.End; Op.Backedge ]
let opens = Op.Set.of_list [ Op.If; Op.Range ]
let held = Op.Set.of_list [ Op.Buffer; Op.Binary ]

type shape = Plain | Opens | Closes | Held

(* One line of a program's body: its text, how it nests, the node it renders and
   the operations it computes, those written into it included. *)
type line = { text : string; shape : shape; node : t; ops : int }

(* A line as the cut of a long kernel reads it, with the value it declares with
   its name and type, and the values of other statements it reads (among the
   nodes it reads, through those written into it). Only a kernel that is cut
   needs them, so they are found from its lines then. *)
type statement = {
  text : string;
  shape : shape;
  declares : (t * string * string) option;
  reads : t list;
  ops : int;
}

let texts = List.map (fun (s : line) -> s.text)
let undeclared = Op.Set.of_list [ Op.Range; Op.Buffer; Op.Binary ]

(* A call of code in the target's language, which is an expression. *)
let code_call u =
  is Op.Call u
  && match arg (nth u 0) with Native (Format _) -> true | _ -> false

(* Clang and Metal reject a statement nested more than 256 brackets deep. A
   value read once is written into its reader, so a chain of them nests without
   bound: a value whose expression nests past [max_nesting] is declared instead.
   The rest of the 256 holds its reader's brackets, a narrowing cast and the
   braces of the loops around it. *)
let max_nesting = 64

(* A value read once is written into its reader, so a chain of them, such as a
   sum of many loads, is one expression that each step copies and scans, and the
   chain costs the square of its length: a value whose expression is longer than
   [max_inlined] characters is declared instead, which bounds each step's cost.
   4096 leaves whole the expressions of the kernels the tests render; 1024 would
   declare values in matmuls and attentions on the host and in fp8 conversions
   on HIP. *)
let max_inlined = 4096

(* The deepest nesting of brackets, ( [ and {, in [s]. *)
let nesting s =
  let depth = ref 0 and deepest = ref 0 in
  for i = 0 to String.length s - 1 do
    match String.unsafe_get s i with
    | '(' | '[' | '{' ->
        incr depth;
        if !depth > !deepest then deepest := !depth
    | ')' | ']' | '}' -> decr depth
    | _ -> ()
  done;
  !deepest

(* A value's name: a special's own, a range's from its axis, or its kind's
   prefix numbered among the declared values of that kind. *)
type name = Own of string | Numbered of string

let value_name u =
  match (op u, arg u) with
  | Op.Special, String s -> Own s
  | Op.Special, _ -> invalid_arg "a SPECIAL without its name"
  | Op.Range, _ -> Own (Axis_type.letter (axis_type u) ^ "idx" ^ range_str u)
  | Op.Wmma, _ -> Numbered "wmma"
  | Op.Buffer, _ -> Numbered "buf"
  | Op.Index, _ -> Numbered "bidx"
  | Op.Load, _ -> Numbered "val"
  | (Op.Cast | Op.Bitcast | Op.Stack), _ -> Numbered "cast"
  | _ -> Numbered "alu"

(* [u] and the values LLVM may fold a conversion of [u] into one of: through a
   negation, a lane of a vector, or the lanes a vector is built from. *)
let rec seen_through u =
  u
  ::
  (match (op u, src u) with
  | Op.Neg, [ x ] -> seen_through x
  | Op.Index, x :: _ when addrspace x = Some Dtype.Alu -> seen_through x
  | Op.Stack, lanes -> List.concat_map seen_through lanes
  | _ -> [])

(* The float types each float that a conversion to a float reads converts to,
   [seen_through] it. *)
let converted_floats uops =
  let converted = Tbl.create 16 in
  let add u =
    let mark v =
      let dts = Option.value (Tbl.find_opt converted v) ~default:[] in
      Tbl.replace converted v (dtype u :: dts)
    in
    List.iter mark (seen_through (nth u 0))
  in
  List.iter
    (fun u ->
      if
        is Op.Cast u
        && Dtype.is_float (dtype u)
        && Dtype.is_float (dtype (nth u 0))
      then add u)
    uops;
  converted

let render_uops l uops =
  let r = Tbl.create 256 and child_count = Tbl.create 256 in
  let user = Tbl.create 256 in
  let masks = mask_widths uops in
  let converted = converted_floats uops in
  let ctx = { lang = l; r; narrowed = Tbl.create 16; masks; converted } in
  let children u = Option.value (Tbl.find_opt child_count u) ~default:0 in
  List.iter
    (fun u ->
      List.iter
        (fun v ->
          Tbl.replace child_count v (children v + 1);
          Tbl.replace user v u)
        (src u))
    uops;
  (* C computes an operation on narrow scalars in a wider type, which only an
     assignment narrows back: an inlined operation that is not stored is cast to
     its type, so that each operation rounds or wraps as the kernel says *)
  let narrowed u =
    Op.Set.mem (op u) Op.Set.alu
    && Dtype.mem (dtype u) l.promoted
    && max_numel u = 1
    &&
    match Tbl.find_opt user u with
    | Some s -> not (is Op.Store s && nth s 1 == u)
    | None -> true
  in
  let bufs = ref []
  and kernel = ref []
  and depth = ref 1
  and name = ref "test" in
  (* The operations each value written into its reader computes, those written
     into it included; an [After], which reads as its source, computes none. *)
  let inlined_ops = Tbl.create 256 in
  let add_ops a v =
    if Tbl.mem inlined_ops v then a + Tbl.find inlined_ops v else a
  in
  let ops_of u = List.fold_left add_ops 1 (src u) in
  let reads_of u =
    let seen = Tbl.create 8 and found = ref [] in
    let rec walk v =
      if Tbl.mem inlined_ops v then
        if is Op.After v then walk (nth v 0) else List.iter walk (src v)
      else if not (Tbl.mem seen v) then begin
        Tbl.replace seen v ();
        found := v :: !found
      end
    in
    List.iter walk (src u);
    !found
  in
  (* A value's declared type; a mask's is integers of its lanes' width. *)
  let ty u =
    match Tbl.find_opt ctx.masks u with
    | Some w -> render_dtype l (mask_dtype w) ~sz:(max_numel u)
    | None -> render_type l u
  in
  let declares_of u =
    let typed t = Some (u, ctx.%{u}, t) in
    match op u with
    | Op.Buffer -> typed (render_dtype l (dtype u) ^ "*")
    | Op.Binary -> typed "const unsigned char*"
    | _ when Dtype.equal (dtype u) Dtype.Void -> None
    | Op.Range -> typed (render_scalar l (dtype u))
    | _ -> typed (ty u)
  in
  let statement_of ({ text; shape; node; ops } : line) =
    { text; shape; declares = declares_of node; reads = reads_of node; ops }
  in
  let shape_of o =
    if Op.Set.mem o opens then Opens
    else if Op.Set.mem o closes then Closes
    else if Op.Set.mem o held then Held
    else Plain
  in
  let counts = Hashtbl.create 8 in
  let count p = Option.value (Hashtbl.find_opt counts p) ~default:0 in
  let failed u =
    let srcs =
      List.map
        (fun x -> Format.asprintf "(%a, %a)" Op.pp (op x) Dtype.pp (dtype x))
        (src u)
    in
    invalid_arg
      (Format.asprintf "failed to render %a %a [%s] %a" Op.pp (op u) Dtype.pp
         (dtype u) (String.concat ", " srcs) pp_arg (arg u))
  in
  (* Whether [u], whose text is [line], is written into its reader. An operation
     read once is while its text is short and shallow ([max_inlined],
     [max_nesting]). A call of code written into its reader is at any length, as
     its call asks ({!Ops.call}). An address (an index, a shrink, a buffer
     passed by address, a pointer cast) is written at any length: each wraps
     what it reads in a bracket, but for a vector's lane, which no lane reads,
     so a chain of them is bounded by the brackets a statement holds. A
     conversion of a vector is declared. *)
  let inlined u line =
    let read_once () =
      children u = 1
      && (not (Setting.value Setting.expand_ssa))
      && String.length line <= max_inlined
      && nesting line <= max_nesting
    in
    match op u with
    | Op.Index | Op.Shrink | Op.Refparam -> true
    | Op.Call -> (
        match arg u with Call { inline = true; _ } -> code_call u | _ -> false)
    | Op.Load -> addrspace (nth u 0) = Some Dtype.Reg && children u = 1
    | Op.Cast when max_numel u > 1 -> false
    | Op.Cast when is Op.Const (nth u 0) -> true
    | Op.Cast | Op.Bitcast -> is_ptr (addrspace u) || read_once ()
    | Op.Stack -> read_once ()
    | o -> Op.Set.mem o alu_but_where && read_once ()
  in
  let visit u =
    match op u with
    | Op.Noop | Op.Const | Op.Native -> ()
    | Op.Stack when src u = [] -> ()
    | Op.After when Dtype.equal (dtype u) Dtype.Void -> ()
    | Op.After ->
        Tbl.replace r u ctx.%{nth u 0};
        Tbl.replace inlined_ops u 0
    | Op.Sink -> (
        match arg u with Kernel k -> name := function_name k | _ -> ())
    | Op.Param ->
        let n = param_name u in
        Tbl.replace r u n;
        bufs := (n, u) :: !bufs
    | o ->
        let n = value_name u in
        Tbl.replace r u
          (match n with
          | Own s -> s
          | Numbered p -> p ^ string_of_int (count p));
        let line =
          match Pattern_matcher.rewrite l.string_rewrite ctx u with
          | Some line -> line
          | None -> failed u
        in
        if Op.Set.mem o closes then decr depth;
        if inlined u line then begin
          Tbl.replace inlined_ops u (ops_of u);
          if narrowed u then begin
            Tbl.replace ctx.narrowed u ();
            Tbl.replace r u (strf "(%s)" (render_cast ctx u line))
          end
          else Tbl.replace r u line
        end
        else begin
          let declared =
            (not (Op.Set.mem o undeclared))
            && not (Dtype.equal (dtype u) Dtype.Void)
          in
          let line =
            if declared then
              strf "%s %s = %s%s" (ty u) ctx.%{u} line
                (if Op.equal o Op.Special then "" else ";")
            else if Op.equal o Op.Cast then
              (* a discarded value renders as a bare statement *)
              line ^ ";"
            else line
          in
          let indent s = String.make (2 * !depth) ' ' ^ s in
          let text =
            String.concat "\n"
              (List.map indent (String.split_on_char '\n' line))
          in
          let s : line =
            { text; shape = shape_of o; node = u; ops = ops_of u }
          in
          kernel := s :: !kernel;
          (* an inlined value's name is never written: only a declared one takes
             a number *)
          match n with
          | Numbered p -> Hashtbl.replace counts p (count p + 1)
          | Own _ -> ()
        end;
        if Op.Set.mem o opens then incr depth
  in
  List.iter visit uops;
  (!name, List.rev !kernel, List.rev !bufs, statement_of)

(* The external functions and the call bodies the instructions [uops] call, in
   the order a toposort of the program meets their calls, bodies included. *)
let callees uops =
  let callee u =
    if (not (is Op.Call u)) || code_call u then None
    else
      let c = nth u 0 in
      if is Op.Native c || is Op.Linear c then Some c else None
  in
  List.filter_map callee (toposort ~calls:Enter (sink uops))
  |> List.fold_left (fun a c -> if List.memq c a then a else c :: a) []
  |> List.rev

(* The instructions of the program [uops] and of the bodies among its
   [callees]. *)
let reached callees uops =
  List.concat_map (fun c -> if is Op.Linear c then src c else []) callees @ uops

(* The bodies that a call compiled on its own calls ({!Ops.call_info}): a
   compiler keeps them out of line, so that it compiles each once however many
   calls it has. *)
let outlined uops =
  let rec scan found u =
    if not (is Op.Call u && is Op.Linear (nth u 0)) then found
    else
      let body = nth u 0 in
      let found =
        match arg u with
        | Call { precompile = true; _ } when not (List.memq body found) ->
            body :: found
        | _ -> found
      in
      List.fold_left scan found (src body)
  in
  List.fold_left scan [] uops

(* A program rendered: its parts, a declaration of each external function it
   calls, which it links against, and a definition of each call body, after the
   bodies it calls; its kernel's name, lines and parameters; the statement each
   line is to the cut of a long kernel; and the instructions of its kernel and
   bodies. *)
type program = {
  parts : string list;
  name : string;
  kernel : line list;
  statement : line -> statement;
  bufs : (string * t) list;
  uops : t list;
}

let program l uops =
  let callees = callees uops in
  let outlined = outlined uops in
  let declare callee =
    match arg callee with
    | Native (Symbol code) -> strf "extern void %s();" code
    | _ ->
        let _, lines, bufs, _ = render_uops l (src callee) in
        let params =
          List.map (fun (n, p) -> strf "%s %s" (param_type l p) n) bufs
        in
        let qualifiers =
          if List.memq callee outlined then
            strf "static %s %s" l.inline_prefix l.noinline
          else strf "static inline %s" l.inline_prefix
        in
        strf "%s void %s(%s) {\n%s\n}" qualifiers (body_name callee)
          (String.concat ", " params)
          (String.concat "\n" (texts lines))
  in
  let name, kernel, bufs, statement = render_uops l uops in
  {
    parts = List.map declare callees;
    name;
    kernel;
    statement;
    bufs;
    uops = reached callees uops;
  }

let prefix = function [] -> None | p -> Some p

let render render_kernel l uops =
  let { parts; name; kernel; bufs; uops; _ } = program l uops in
  render_kernel ?prefix:(prefix parts) l ~name (texts kernel) bufs uops

(* Long kernels

   A compiler's passes grow faster than the function they read: Clang takes
   308 s for a kernel of 80 000 statements, in EarlyCSE and in the register
   allocator as much as anywhere, and no flag changes that. A long host kernel
   is written as functions of at most [piece] operations, which its body calls
   in order, so each stays short. Operations are counted with those written
   into their reader, since a chain of values read once is one statement.
   Statements keep their order, but for the buffers a kernel declares, which
   move to its start, so the kernel computes the same bits. A statement of
   more operations than a function holds is a function of its own.

   A value read outside the function that declares it lives in a frame on the
   kernel's stack, written where it is declared and read where a function first
   uses it, since a value read early would be live across the function. The
   frame holds one array per C type, and a slot is reused once the last reader
   of its value has run, so that it is as large as the values alive at one
   time. *)

(* The operations each function holds, and those past which a kernel is cut. A
   kernel of fewer takes Clang seconds. *)
let piece_ops = 2000
let long_ops = 20_000

type item = One of statement | Block of statement * item list * statement

type piece =
  | Chunk of int * item list
  | Nest of int * statement * piece list * int * statement

let rec weight = function
  | One s -> s.ops
  | Block (o, body, c) ->
      List.fold_left (fun a i -> a + weight i) (o.ops + c.ops) body

let tree statements =
  let rec items acc = function
    | [] -> (List.rev acc, [])
    | { shape = Closes; _ } :: _ as rest -> (List.rev acc, rest)
    | ({ shape = Opens; _ } as o) :: rest -> (
        match items [] rest with
        | body, c :: rest -> items (Block (o, body, c) :: acc) rest
        | _, [] -> invalid_arg "a block that does not close")
    | s :: rest -> items (One s :: acc) rest
  in
  fst (items [] statements)

(* [items] cut into pieces of at most [budget] operations, in program order. A
   block past the budget stays in the kernel's body, and its statements are
   cut. Each piece and each end of a block takes a number in program order,
   from 1: 0 is the kernel's start. *)
let pieces budget items =
  let event = ref 0 in
  let next () =
    incr event;
    !event
  in
  let rec cut items =
    let flush run acc =
      if run = [] then acc else Chunk (next (), List.rev run) :: acc
    in
    let rec go run size acc = function
      | [] -> List.rev (flush run acc)
      | (Block (o, body, c) as b) :: rest when weight b > budget ->
          let acc = flush run acc in
          let first = next () in
          let inner = cut body in
          let last = next () in
          go [] 0 (Nest (first, o, inner, last, c) :: acc) rest
      | item :: rest ->
          let w = weight item in
          if size > 0 && size + w > budget then
            go [ item ] w (flush run acc) rest
          else go (item :: run) (size + w) acc rest
    in
    go [] 0 [] items
  in
  cut items

let rec iter_item f = function
  | One s -> f s
  | Block (o, body, c) ->
      f o;
      List.iter (iter_item f) body;
      f c

(* Calls [chunk event items] and [ends event s] for each end of a block left in
   the kernel's body, in program order. *)
let rec iter_piece ~chunk ~ends = function
  | Chunk (e, items) -> chunk e items
  | Nest (first, o, inner, last, c) ->
      ends first o;
      List.iter (iter_piece ~chunk ~ends) inner;
      ends last c

(* Each declared value's name, type and the event that declares it, [bufs] and
   the held statements at 0, and the events that read it. *)
let declared_and_read bufs held cut =
  let known = Tbl.create 1024 and read_at = Tbl.create 1024 in
  let declare e s =
    Option.iter (fun (u, n, t) -> Tbl.replace known u (n, t, e)) s.declares
  in
  List.iter (fun (n, (u, t)) -> Tbl.replace known u (n, t, 0)) bufs;
  List.iter (declare 0) held;
  let each f =
    List.iter
      (iter_piece ~chunk:(fun e -> List.iter (iter_item (f e))) ~ends:f)
      cut
  in
  let read e s =
    List.iter
      (fun u ->
        if Tbl.mem known u then
          let at = Option.value (Tbl.find_opt read_at u) ~default:[] in
          if not (List.mem e at) then Tbl.replace read_at u (e :: at))
      s.reads
  in
  each declare;
  each read;
  (known, read_at)

(* The nests of [cut], as the events of their ends. *)
let rec nests_of acc = function
  | Chunk _ -> acc
  | Nest (first, _, inner, last, _) ->
      List.fold_left nests_of ((first, last) :: acc) inner

(* The event after which a value declared at [declared] and read at the events
   [at] is dead. A value read in a nest it was declared outside lives to the
   nest's end: its next trip reads it again. *)
let last_read nests declared at =
  let reader e =
    List.fold_left
      (fun acc (first, last) ->
        if first < e && e <= last && not (first <= declared && declared <= last)
        then max acc last
        else acc)
      e nests
  in
  List.fold_left (fun a e -> max a (reader e)) declared at

(* Slots by the event their value was last read at, then by number. *)
module Slots = Set.Make (struct
  type t = int * int

  let compare (e0, s0) (e1, s1) =
    match Int.compare e0 e1 with 0 -> Int.compare s0 s1 | c -> c
end)

(* The frame's slot of each of [values], from a linear scan of them by the
   event that declares them: within one type, a slot whose value was last read
   before an event is free at it. Returns each value's slot, and each type's
   number and count of slots. *)
let slots nests known read_at values =
  let lifetime u =
    let n, t, d = Tbl.find known u in
    ((d, last_read nests d (Tbl.find read_at u), n), u, t)
  in
  (* The order is the program's, and names break ties, so that the source does
     not depend on the order in which nodes were built. *)
  let by_start (k0, _, _) (k1, _, _) = Stdlib.compare k0 k1 in
  let slot_of = Tbl.create 1024 and types = Hashtbl.create 8 in
  let type_of t =
    match Hashtbl.find_opt types t with
    | Some entry -> entry
    | None ->
        let entry =
          (Hashtbl.length types, ref 0, ref Slots.empty, ref Slots.empty)
        in
        Hashtbl.replace types t entry;
        entry
  in
  (* Each slot is busy or free, with the event its last value was last read at:
     a value takes the free slot whose value died first, then the least. *)
  let place ((d, ended, _), u, t) =
    let id, count, busy, free = type_of t in
    let rec release () =
      match Slots.min_elt_opt !busy with
      | Some ((e, _) as x) when e < d ->
          busy := Slots.remove x !busy;
          free := Slots.add x !free;
          release ()
      | _ -> ()
    in
    release ();
    let slot =
      match Slots.min_elt_opt !free with
      | Some ((_, s) as x) ->
          free := Slots.remove x !free;
          s
      | None ->
          incr count;
          !count - 1
    in
    busy := Slots.add (ended, slot) !busy;
    Tbl.replace slot_of u (strf "s%d[%d]" id slot)
  in
  List.iter place (List.sort by_start (List.map lifetime values));
  (slot_of, types)

(* The functions of [cut] and the kernel's body that calls them. *)
let write_cut ~attrs ~name bufs held cut (known, read_at) =
  let in_piece = Hashtbl.create 64 in
  List.iter
    (iter_piece
       ~chunk:(fun e _ -> Hashtbl.replace in_piece e ())
       ~ends:(fun _ _ -> ()))
    cut;
  let crossing =
    Tbl.fold
      (fun u (_, _, d) acc ->
        match Tbl.find_opt read_at u with
        | Some at when List.exists (( <> ) d) at -> u :: acc
        | _ -> acc)
      known []
  in
  let nests = List.fold_left nests_of [] cut in
  let slot_of, types = slots nests known read_at crossing in
  let slot u = Tbl.find slot_of u and frame u = Tbl.mem slot_of u in
  let name_of u = match Tbl.find known u with n, _, _ -> n in
  let type_of u = match Tbl.find known u with _, t, _ -> t in
  let event u = match Tbl.find known u with _, _, e -> e in
  let reads s = List.filter (Tbl.mem known) s.reads in
  let frame_type = name ^ "_frame" and piece_name e = strf "%s_%d" name e in
  let frame_def =
    Hashtbl.fold
      (fun t (id, count, _, _) acc -> (id, t, !count) :: acc)
      types []
    |> List.sort Stdlib.compare
    |> List.map (fun (id, t, count) -> strf "  %s s%d[%d];" t id count)
    |> String.concat "\n"
    |> strf "struct %s {\n%s\n};" frame_type
  in
  (* A piece reads a value from the frame before the item that first uses it,
     and writes one that crosses where it is declared. *)
  let piece e items =
    let loaded = Tbl.create 16 and body = Buffer.create 4096 in
    let line text =
      Buffer.add_string body text;
      Buffer.add_char body '\n'
    in
    let load s =
      List.iter
        (fun u ->
          if event u <> e && not (Tbl.mem loaded u) then begin
            Tbl.replace loaded u ();
            line (strf "  %s %s = f->%s;" (type_of u) (name_of u) (slot u))
          end)
        (reads s)
    in
    let emit s =
      line s.text;
      match s.declares with
      | Some (u, n, _) when frame u -> line (strf "  f->%s = %s;" (slot u) n)
      | _ -> ()
    in
    List.iter
      (fun i ->
        iter_item load i;
        iter_item emit i)
      items;
    strf "static __attribute__((noinline)) %s %s(struct %s* f) {\n%s}" attrs
      (piece_name e) frame_type (Buffer.contents body)
  in
  (* The kernel's body: the frame, the held statements, the blocks too long for
     a piece, which read the values of pieces into variables it declares, and a
     call of each piece. *)
  let statement text =
    { text; shape = Plain; declares = None; reads = []; ops = 1 }
  in
  let parts = ref [] and locals = Tbl.create 16 and body = ref [] in
  let add s = body := s :: !body in
  let store u =
    if frame u then
      add (statement (strf "  f.%s = %s;" (slot u) (name_of u)))
  in
  let declared s = Option.iter (fun (u, _, _) -> store u) s.declares in
  let load s =
    List.iter
      (fun u ->
        if Hashtbl.mem in_piece (event u) then begin
          Tbl.replace locals u ();
          add (statement (strf "  %s = f.%s;" (name_of u) (slot u)))
        end)
      (reads s)
  in
  let rec write = function
    | Chunk (e, items) ->
        parts := piece e items :: !parts;
        add (statement (strf "  %s(&f);" (piece_name e)))
    | Nest (_, o, inner, _, c) ->
        load o;
        add o;
        declared o;
        List.iter write inner;
        load c;
        add c
  in
  add (statement (strf "  struct %s f;" frame_type));
  List.iter (fun (_, (u, _)) -> store u) bufs;
  List.iter
    (fun s ->
      add s;
      declared s)
    held;
  let start = !body in
  body := [];
  List.iter write cut;
  let declarations =
    Tbl.fold (fun u () acc -> (name_of u, type_of u) :: acc) locals []
    |> List.sort Stdlib.compare
    |> List.map (fun (n, t) -> statement (strf "  %s %s;" t n))
  in
  (frame_def :: List.rev !parts, List.rev start @ declarations @ List.rev !body)

(* [lines] as several functions of at most [piece] operations past [long], or
   whole: the program's parts that define them, and the kernel's body's texts.
   [bufs] are the kernel's parameters with their nodes and C types, and
   [statement] makes a line's statement. *)
let cut_kernel ~piece ~long ~attrs ~name ~statement bufs lines =
  let count a (s : line) = if s.shape = Held then a else a + s.ops in
  if List.fold_left count 0 lines <= long then ([], texts lines)
  else
    let held, rest =
      List.partition (fun s -> s.shape = Held) (List.map statement lines)
    in
    let cut = pieces piece (tree rest) in
    let parts, body =
      write_cut ~attrs ~name bufs held cut (declared_and_read bufs held cut)
    in
    (parts, List.map (fun s -> s.text) body)

(* Clang *)

(* Clang computes on ext_vector_type values. A scalar operand of an infix
   operation is splat to every lane; a selection, a builtin or a conversion
   takes vectors, and masks as wide as the values they decide. A C cast between
   vectors reinterprets their bits: conversions are
   [__builtin_convertvector]. *)

let vector u = max_numel u > 1 && is_value u
let vector_type ctx dt n = render_dtype ctx.lang dt ~sz:n

(* [x] as [n] lanes of [dt]: a scalar is splat. *)
let splatted ctx x dt n =
  if max_numel x > 1 then ctx.%{x}
  else strf "((%s)(%s))" (vector_type ctx dt n) ctx.%{x}

let bool_literal x =
  match (op x, src x) with
  | Op.Cast, [ c ] when is Op.Const c -> Some (Dtype.Value.to_bool (cval c))
  | Op.Const, _ -> Some (Dtype.Value.to_bool (cval x))
  | _ -> None

(* The boolean [x] as a mask of lanes of [w] bytes: a scalar is the lane every
   lane of the vector it meets copies. *)
let as_mask ctx x w n =
  if max_numel x = 1 then
    match bool_literal x with
    | Some b -> if b then "-1" else "0"
    | None ->
        strf "(-(%s)(%s))" (render_scalar ctx.lang (mask_dtype w)) ctx.%{x}
  else if Tbl.find ctx.masks x = w then ctx.%{x}
  else
    strf "__builtin_convertvector(%s, %s)" ctx.%{x}
      (vector_type ctx (mask_dtype w) n)

let vector_mask ctx x w n =
  if max_numel x > 1 then as_mask ctx x w n
  else strf "((%s)(%s))" (vector_type ctx (mask_dtype w) n) (as_mask ctx x w n)

(* C gives a comparison of one-byte lanes as plain chars, which a target may
   make unsigned: the mask is read as signed chars, so that it widens to -1. *)
let byte_mask ctx x s =
  if is_mask x && Tbl.find ctx.masks x = 1 then
    strf "((%s)(%s))" (vector_type ctx Dtype.Int8 (max_numel x)) s
  else s

let mask_logic op a b =
  match op with
  | Op.And | Op.Mul -> Some (strf "(%s&%s)" a b)
  | Op.Or | Op.Max | Op.Add -> Some (strf "(%s|%s)" a b)
  | Op.Xor | Op.Cmpne -> Some (strf "(%s^%s)" a b)
  | Op.Cmpeq -> Some (strf "(~(%s^%s))" a b)
  | Op.Cmplt -> Some (strf "((~%s)&%s)" a b)
  | _ -> None

(* The most lanes a vector operation computes at once: Clang's time on a
   vector it puts together from loaded rows grows much faster than its lanes
   past 64, and vectors of 64 run as fast as wider ones. *)
let clang_lanes = 64

let clang_vectors =
  let r = rule_ctx in
  let vec ?(op = Op.Set.elementwise) () = Upat.v ~op ~name:"x" () in
  let boolean ops =
    Upat.v ~op:(Op.Set.of_list ops) ~name:"x"
      ~src:[ Upat.var ~dtype:[ Dtype.Bool ] "a"; Upat.var "b" ]
      ()
  in
  Pattern_matcher.fold (fun () ->
      [
        (* C moves a vector of 3 lanes as 4: an accumulator that 3 lanes end
           (Coalesce.memory_coalescing) has a fourth, which nothing reads *)
        r (Upat.op ~name:"x" Op.Buffer) (fun ctx m ->
            let x = m "x" in
            if max_numel x land 3 = 3 then Some (render_buffer ~spare:1 ctx x)
            else None);
        (* a lane of a mask is a boolean *)
        r
          (Upat.op ~name:"x" ~src:[ Upat.var "buf"; Upat.var "idx" ] Op.Index)
          (fun ctx m ->
            if not (is_mask (m "buf")) then None
            else
              Some (strf "((_Bool)(%s))" (render_index ctx (m "buf") (m "idx"))));
        (* logic and comparisons of masks *)
        r
          (boolean Op.[ And; Or; Xor; Max; Add; Mul; Cmpne; Cmpeq; Cmplt ])
          (fun ctx m ->
            let x = m "x" in
            if not (vector (m "a") || vector (m "b")) then None
            else
              let n = max_numel x in
              let w =
                List.fold_left max 1
                  (List.filter_map (Tbl.find_opt ctx.masks) (src x))
              in
              let a = as_mask ctx (m "a") w n and b = as_mask ctx (m "b") w n in
              match mask_logic (op x) a b with
              | Some s -> Some s
              | None ->
                  invalid_arg
                    (strf "no rendering of %s of masks" (Op.name (op x))));
        (* a comparison of numbers *)
        r (Upat.v ~op:Op.Set.comparison ~name:"x" ()) (fun ctx m ->
            let x = m "x" in
            if
              (not (vector x))
              || Dtype.is_bool (dtype (nth x 0))
              || Tbl.find ctx.masks x <> 1
            then None
            else
              Option.map
                (fun f ->
                  byte_mask ctx x
                    (f (List.map (fun u -> ctx.%{u}) (src x)) (dtype x)))
                (List.assoc_opt (op x) ctx.lang.code_for_op));
        (* a selection reads its condition at its arms' width *)
        r
          (Upat.op ~name:"x"
             ~src:[ Upat.var "c"; Upat.var "a"; Upat.var "b" ]
             Op.Where)
          (fun ctx m ->
            let x = m "x" and c = m "c" and a = m "a" and b = m "b" in
            if not (vector x) then None
            else
              let n = max_numel x in
              let w =
                match Tbl.find_opt ctx.masks x with
                | Some w -> w
                | None -> Dtype.itemsize (dtype x)
              in
              let arm u =
                if is_mask x then vector_mask ctx u w n
                else splatted ctx u (dtype x) n
              in
              if max_numel c = 1 then
                Some (strf "(%s?%s:%s)" ctx.%{c} (arm a) (arm b))
              else
                let a =
                  if vector a || vector b then
                    if is_mask x then as_mask ctx a w n else ctx.%{a}
                  else arm a
                in
                let b = if is_mask x then as_mask ctx b w n else ctx.%{b} in
                Some (strf "(%s?%s:%s)" (as_mask ctx c w n) a b));
        (* A cast between vectors reinterprets their bits, as a bitcast does,
           and Clang compiles it as one instruction: a long chain of
           [__builtin_bit_cast]s, each a copy through memory, takes its
           scalar replacement of aggregates a time that grows faster than
           the chain. *)
        r (Upat.op ~name:"x" Op.Bitcast) (fun ctx m ->
            let x = m "x" in
            let s = nth x 0 in
            if not (vector x && vector s) then None
            else
              Some
                (strf "((%s)((%s)(%s)))" (render_type ctx.lang x)
                   (render_type ctx.lang s) ctx.%{s}));
        (* conversions *)
        r
          (vec ~op:(Op.Set.of_list [ Op.Cast ]) ())
          (fun ctx m ->
            let x = m "x" in
            let s = nth x 0 in
            if not (vector x) then None
            else if Dtype.is_bool (dtype x) then
              Some (byte_mask ctx x (strf "(%s!=0)" ctx.%{s}))
            else
              let s =
                if Dtype.is_bool (dtype s) then strf "(%s&1)" ctx.%{s}
                else ctx.%{s}
              in
              Some
                (strf "__builtin_convertvector(%s, %s)" s
                   (vector_type ctx (dtype x) (max_numel x))));
        (* builtins take vectors *)
        r
          (vec ~op:(Op.Set.of_list Op.[ Sqrt; Trunc; Mulacc ]) ())
          (fun ctx m ->
            let x = m "x" in
            if not (vector x) then None
            else
              let name =
                match op x with
                | Op.Sqrt -> "sqrt"
                | Op.Trunc -> "trunc"
                | _ -> "fma"
              in
              let args =
                List.map
                  (fun u -> splatted ctx u (dtype x) (max_numel x))
                  (src x)
              in
              Some
                (strf "__builtin_elementwise_%s(%s)" name
                   (String.concat ", " args)));
        (* A stack of lanes of one or two vectors of one type is one
           [__builtin_shufflevector], which reaches LLVM as one shuffle: put
           together lane by lane, LLVM folds a shuffle of shuffles back into a
           gather from every vector they read, which a target builds a lane
           at a time. *)
        r (Upat.op ~name:"x" Op.Stack) (fun ctx m ->
            let x = m "x" in
            let lane y =
              match (op y, src y) with
              | Op.Index, [ v; i ] when is_value v && max_numel v > 1 -> (
                  match (op i, src i) with
                  | Op.Cast, [ c ] when is Op.Const c ->
                      Some (v, Dtype.Value.to_int (cval c))
                  | _ -> None)
              | _ -> None
            in
            let lanes = List.map lane (src x) in
            if Dtype.is_bool (dtype x) || List.exists Option.is_none lanes then
              None
            else
              let lanes = List.map Option.get lanes in
              let a = fst (List.hd lanes) in
              let b =
                Option.value ~default:a
                  (List.find_map
                     (fun (v, _) -> if v == a then None else Some v)
                     lanes)
              in
              let n = max_numel a in
              let at (v, i) =
                if v == a then Some i else if v == b then Some (n + i) else None
              in
              let picks = List.map at lanes in
              if
                List.exists Option.is_none picks
                || max_numel b <> n
                || not (Dtype.equal (dtype a) (dtype b))
              then None
              else
                (* its result is a GCC vector, cast back to the lanes' type *)
                Some
                  (strf "((%s)__builtin_shufflevector(%s, %s, %s))"
                     (render_type ctx.lang x) ctx.%{a} ctx.%{b}
                     (String.concat ", "
                        (List.map (fun i -> string_of_int (Option.get i)) picks))));
        (* a stack of booleans is a mask of one-byte lanes *)
        r (Upat.op ~name:"x" Op.Stack) (fun ctx m ->
            let x = m "x" in
            if not (is_mask x) then None
            else
              Some
                (strf "(-(%s){%s})"
                   (vector_type ctx Dtype.Int8 (max_numel x))
                   (String.concat "," (List.map (fun y -> ctx.%{y}) (src x)))));
      ])

let clang_lang =
  let builtin name x dt =
    if Dtype.equal dt Dtype.Float64 then strf "__builtin_%s(%s)" name x
    else strf "__builtin_%sf(%s)" name x
  in
  let dropped = Op.[ Exp2; Sin; Log2; Recip ] in
  {
    cstyle with
    float4 = (fun t -> "(" ^ t ^ ")");
    float4_style = ("{", "}");
    gep_arr_threshold = 0;
    infinity = "__builtin_inff()";
    nan = "__builtin_nanf(\"\")";
    barrier = "__atomic_thread_fence(__ATOMIC_SEQ_CST);";
    buffer_suffix = " restrict";
    type_map =
      (Dtype.Bool, "_Bool") :: (Dtype.Float16, "__fp16") :: cstyle.type_map;
    (* __fp16 is a storage format: its operations compute in float *)
    promoted = Dtype.Float16 :: cstyle.promoted;
    code_for_op =
      override
        (List.filter (fun (o, _) -> not (List.mem o dropped)) code_for_op)
        Op.
          [
            (Sqrt, unary (builtin "sqrt"));
            (Trunc, unary (builtin "trunc"));
            (Fdiv, infix "/");
            ( Mulacc,
              fma (by_width ~double:"__builtin_fma" ~single:"__builtin_fmaf") );
          ];
    string_rewrite = Pattern_matcher.append clang_vectors base_rewrite;
  }

(* Backends lower a select of a value and a float constant by their comparison
   to an instruction or a call that may not return what the select does. At a
   zero, it may return the zero of the value's sign where the select returns the
   constant's: [(v < 0.0f) ? v : 0.0f] is -0.0 at v = -0.0. clang's AArch64
   backend makes it fminnm or fmaxnm, in clang 19, Homebrew clang 22.1.7 and
   Apple clang 17, and its RISC-V backend fmin or fmax, in clang 19; its x86
   backend, for a half, calls fminf or fmaxf, whose zero at a tie is the C
   library's. A maximum against a zero, rendered as such a select, meets it too,
   and an add of +0.0 after it is then folded away. At any other constant only
   AArch64's instructions differ: fminnm and fmaxnm, IEEE 754-2008's minNum and
   maxNum, return a quiet NaN for a signalling one, where the select returns the
   constant, since a comparison with a NaN is false: [(v < 80.0f) ? v : 80.0f]
   is a NaN at a signalling v, in Apple clang 17, where Homebrew clang 23.1.5
   keeps the select. x86's minss and maxss return their second operand, and
   RISC-V's fmin and fmax the number, beside any NaN, as the select does. The
   lowering needs the select's operands to be the comparison's: a constant of
   the types [dts] that a comparison reads, every one where [hidden] is
   [Constants] and its zeros where it is [Zeros], is rendered as a value the
   backend cannot see through, an empty asm statement over a register of class
   [reg] holding it, a narrow float held in a float. A vector of constants,
   which Apple clang 17 lowers so to fminnm.4s, is built from its lanes, each
   hidden so: one register of class [w] holds no vector of 32 bytes. A select of
   a constant by any other condition, [c ? v : 0.0f], stays one the backend
   makes a mask of.

   The backend forms the minimum only against an operand it knows to be a
   constant: Apple clang 17 keeps the comparison and select of [x < y ? x : y]
   for a parameter [y], [(float)i] and [(float)i + 80.0f]. A float constant
   reaches the renderer in one of two forms: a cast of a literal ({!Ops.const}),
   or a stack of them. {!Uop_weak.pm_cast_const} casts every literal still bare
   before linearizing, and {!Spec.program} rejects a bare literal outside a
   cast, so hiding those two forms hides every constant a comparison reads. A
   rule keyed on the select, one whose arm is its comparison's operand, would
   hide less, but would have to follow which arms, predicates and casts LLVM's
   matcher reads, which change between Clang releases.

   LLVM's InstCombine, on every target, also reads as a minimum or maximum a
   select whose arm converts its compared value, or whose compared value
   converts its arm, as rune's are: it compares a half in float32 and selects
   between the halves, or selects in float32 and narrows. It moves the
   conversion outside the select and rebuilds the comparison to pick the zero at
   a tie, [ogt] as [oge], which holds only without signed zeros, and a kernel
   declares none: in clang 19, [(0.0f < (float)h) ? 0.0f : (float)h] becomes [(h
   >= 0) ? 0 : h], widened, +0.0 at h = -0.0. Where nothing else reads the
   comparison, InstCombine narrows it first and finds nothing to move; where a
   second select, a store or a product reads it, it does not, scalars and
   vectors alike. NVVM and AMDGPU's Clang do the same. So given [~converted:fs],
   a zero is hidden from every comparison whose other operand converts between
   types of [fs], whatever selects read it. *)
type hidden = Zeros | Constants

let float_constant hidden dts u =
  is Op.Cast u
  && Dtype.mem (dtype u) dts
  &&
  match src u with
  | [ c ] when is Op.Const c -> (
      match (value c, hidden) with
      | `Float _, Constants -> true
      | `Float v, Zeros -> v = 0.
      | _ -> false)
  | _ -> false

(* A vector of constants. A comparison reads a splat as its scalar
   ([pm_vector_constants]). *)
let constant_lanes u =
  is Op.Stack u
  && List.for_all (fun c -> is Op.Cast c && is Op.Const (nth c 0)) (src u)

let opaque ctx ~reg u =
  let wide = Dtype.equal (dtype u) Dtype.Float64 in
  let v =
    strf "({%s z = %s; __asm__(\"\" : \"+%s\"(z)); z;})"
      (if wide then "double" else "float")
      ctx.%{u} reg
  in
  if wide || Dtype.equal (dtype u) Dtype.Float32 then v
  else strf "(%s)" (render_cast ctx u v)

(* Whether [v], of a type of [fs] and not a constant, is converted from or to
   another type of [fs], [seen_through] it, [converted] being
   {!converted_floats}. *)
let converts fs converted v =
  let constant u =
    (is Op.Cast u && is Op.Const (nth u 0)) || constant_lanes u
  in
  let converted_at u =
    let to_fs = Option.value (Tbl.find_opt converted u) ~default:[] in
    (is Op.Cast u && (not (constant u)) && Dtype.mem (dtype (nth u 0)) fs)
    || List.exists (fun dt -> Dtype.mem dt fs) to_fs
  in
  Dtype.mem (dtype v) fs
  && (not (constant v))
  && List.exists converted_at (seen_through v)

(* Whether the comparison [x] reads a float that converts between types of [fs],
   and so has its zeros hidden by [opaque_constants ~converted:fs]. *)
let converted_operand fs converted x =
  Op.Set.mem (op x) Op.Set.comparison
  && List.exists (converts fs converted) (src x)

(* Whether [opaque_constants ~converted:fs hidden dts] hides the constant [u]
   that the comparison [x] reads. *)
let hidden_constant ~converted:fs hidden dts converted x u =
  float_constant hidden dts u
  || (converted_operand fs converted x && float_constant Zeros fs u)

(* Whether [opaque_constants ~converted:fs hidden dts] hides a constant the
   comparison [x] reads, alone or as a lane. *)
let hides_constant ~converted:fs hidden dts converted x =
  let hidden = hidden_constant ~converted:fs hidden dts converted x in
  Op.Set.mem (op x) Op.Set.comparison
  && List.exists
       (fun u -> hidden u || (constant_lanes u && List.exists hidden (src u)))
       (src x)

(* The floats whose conversions LLVM may read through: x86 and CUDA convert a
   bfloat16, and CUDA a half, to float32 by its bits or an inline [cvt], and
   then to float64 by [fpext]. *)
let llvm_floats = Dtype.[ Float16; Bfloat16; Float32; Float64 ]

(* [hide] renders a constant as a value the backend cannot see through. *)
let opaque_constants ~hide ?(converted = []) hidden dts =
  Pattern_matcher.fold (fun () ->
      [
        rule_ctx
          (Upat.v ~op:Op.Set.comparison ~name:"x" ())
          (fun ctx m ->
            let x = m "x" in
            let hidden =
              hidden_constant ~converted hidden dts ctx.converted x
            in
            let lane u = if hidden u then hide ctx u else ctx.%{u} in
            let vector u = constant_lanes u && List.exists hidden (src u) in
            let operand u =
              if not (vector u) then lane u
              else
                let first, last = ctx.lang.float4_style in
                ctx.lang.float4 (render_type ctx.lang u)
                ^ first
                ^ String.concat "," (List.map lane (src u))
                ^ last
            in
            let hides u = hidden u || vector u in
            if not (List.exists hides (src x)) then None
            else
              Option.map
                (fun f -> f (List.map operand (src x)) (dtype x))
                (List.assoc_opt (op x) ctx.lang.code_for_op));
      ])

(* Clang holds a [__fp16] as a storage format: C computes a selection between
   two of them, [c ? a : b], in float, and narrowing the result back quiets a
   signalling NaN, as x86's vcvtph2ps does, wherever LLVM's folds leave that
   round trip. A backend without bfloat16 registers may move a [__bf16]
   through float32 too: riscv64's, in clang 19, narrows a selected one with
   [__truncsfbf2]. A selection moves its value: a scalar one of the 16-bit
   floats [dts], and the merge of a gated load with its alternative, choose
   between the values' bits. Vectors are not promoted. *)

(* [bit_select l dt c a b] is [c ? a : b], of the 16-bit float [dt], chosen
   between the arms' bits. *)
let bit_select l dt c a b =
  let t = render_scalar l dt and u = render_scalar l Dtype.Uint16 in
  let bits v = l.bitcast u t v in
  l.bitcast t u (strf "(%s?%s:%s)" c (bits a) (bits b))

let bit_where dts l =
  let where = List.assoc Op.Where l.code_for_op in
  ( Op.Where,
    fun args dt ->
      match args with
      | [ c; a; b ] when Dtype.mem dt dts -> bit_select l dt c a b
      | _ -> where args dt )

let bit_loads dts =
  Pattern_matcher.fold (fun () ->
      [
        rule_ctx
          (Upat.op ~dtype:dts ~name:"x"
             ~src:[ Upat.var "bidx"; Upat.var "var"; Upat.var "gate" ]
             Op.Load)
          (fun ctx m ->
            let x = m "x" in
            if max_numel x > 1 then None
            else
              Some
                (bit_select ctx.lang (dtype x) ctx.%{m "gate"}
                   (render_access ctx (m "bidx"))
                   ctx.%{m "var"}));
      ])

(* LLVM legalizes a double to half cast on CPUs without native support (such as
   x86 without AVX512-FP16) into a compiler-rt libcall, so the cast goes through
   a float32, which the double reaches rounded to odd: the half is then the
   double rounded once.

   A 64-bit integer cast to float32 goes through a double rounded to odd too.
   LLVM IR's [sitofp] and [uitofp] round once: "If the value cannot be
   exactly represented, it is rounded using the default rounding mode" (LLVM
   Language Reference, 'sitofp .. to' Instruction, Semantics), which is to
   nearest. The AArch64 backends of Apple clang 17 and of LLVM 18 and 19
   miscompile the packed conversion that LLVM's vectorizers make of the
   scalar casts: doubles rounded to nearest ([ucvtf.2d]), then narrowed
   ([fcvtn]), two roundings, which take 2^53 + 2^29 + 1 to 2^53, where one
   takes it to 2^53 + 2^30. Whether a loop is packed is the compiler's
   choice, so every such cast is rewritten whose bounds pass 2^53. Within
   2^53, as a 32-bit integer always is, the double is exact, so even that
   lowering rounds once. *)
let clang_extra_matcher =
  Pattern_matcher.concat
    [
      pm_narrow_uint;
      pm_wrap_signed;
      pm_defined_div_shift;
      Pattern_matcher.v
        (fun () -> [
          rule
            (Upat.cast (Upat.var ~dtype:[ Dtype.Float64 ] "x") Dtype.Float16)
            (fun m ->
              Some
                (cast (Decomp_dtype.narrow (m "x") Dtype.Float32) Dtype.Float16));
          rule
            (Upat.cast
               (Upat.var ~dtype:Dtype.[ Int64; Uint64 ] "x")
               Dtype.Float32)
            (fun m ->
              let x = m "x" in
              if Decomp_dtype.exact x Dtype.Float64 then None
              else
                Some
                  (cast (Decomp_dtype.narrow x Dtype.Float64) Dtype.Float32));
        ]);
      create_non_native_float_pats [ Dtype.Bfloat16 ];
      pm_manual_bf16_cast;
    ]

(* A vector on the CPU device is aligned to its element, so that it may be
   loaded from any element of a buffer; elsewhere to its size rounded down to a
   power of two, as Clang aligns it by default. *)
let clang_vector_prefix ~cpu l (dt, count) =
  let rec pow2_floor n p = if 2 * p > n then p else pow2_floor n (2 * p) in
  let alignment =
    if cpu then Dtype.itemsize dt
    else if Dtype.is_bool dt then 1
    else pow2_floor (Dtype.itemsize dt * count) 1
  in
  let vec = render_dtype l dt ~sz:count ~addrspace:(Some Dtype.Reg) in
  strf "typedef %s %s __attribute__((aligned(%d),ext_vector_type(%d)));"
    (render_scalar l dt) vec alignment count

(* A Clang before 18 has no [__builtin_elementwise_sqrt], and before 17 no
   [__builtin_elementwise_fma]. There the preprocessor names in their place
   overloads for the vector types the kernel computes them on, [roots] and
   [fmas], which compute each lane with the scalar builtin: a square root rounds
   once in each type, and a half's of its float exactly as a half's own does; a
   multiply-add of halves, which the renderer writes only where the processor
   computes halves (arm64 with fp16), is [__builtin_fmaf16]. An overload returns
   its lanes as one vector, which Clang's vectorizers may pack again. *)
let lane_builtins l ~roots ~fmas =
  let polyfill o name params types =
    let scalar dt =
      match (o, dt) with
      | Op.Sqrt, Dtype.Float64 -> "__builtin_sqrt"
      | Op.Sqrt, _ -> "__builtin_sqrtf"
      | _, Dtype.Float64 -> "__builtin_fma"
      | _, Dtype.Float16 -> "__builtin_fmaf16"
      | _ -> "__builtin_fmaf"
    in
    (* In one buffer: an overload of 16 multiply-adds names 48 lanes. *)
    let overload (dt, n) =
      let vec = render_dtype l dt ~sz:n ~addrspace:(Some Dtype.Reg) in
      let b = Buffer.create 256 in
      let add = Buffer.add_string b in
      add "static inline __attribute__((overloadable, always_inline)) ";
      add vec;
      add " tolk_lanes_";
      add name;
      add "(";
      List.iteri
        (fun j p ->
          if j > 0 then add ", ";
          add vec;
          add " ";
          add p)
        params;
      add ") { return (";
      add vec;
      add "){";
      for i = 0 to n - 1 do
        if i > 0 then add ", ";
        add (scalar dt);
        add "(";
        List.iteri
          (fun j p ->
            if j > 0 then add ", ";
            add p;
            add "[";
            add (Int.to_string i);
            add "]")
          params;
        add ")"
      done;
      add "}; }";
      Buffer.contents b
    in
    if types = [] then []
    else
      strf "#if !__has_builtin(__builtin_elementwise_%s)" name
      :: strf "#define __builtin_elementwise_%s tolk_lanes_%s" name name
      :: List.map overload types
      @ [ "#endif" ]
  in
  polyfill Op.Sqrt "sqrt" [ "a" ] roots
  @ polyfill Op.Mulacc "fma" [ "a"; "b"; "c" ] fmas

(* Whether [types] holds [n] lanes of [dt]. *)
let rec holds dt n = function
  | [] -> false
  | (d, k) :: rest -> (k = n && Dtype.equal d dt) || holds dt n rest

let clang_kernel ~cpu ?prefix l ~name kernel bufs uops =
  let masks = mask_widths uops in
  (* The vector types of the kernel's square roots and multiply-adds, each once,
     newest first. *)
  let roots = ref [] and fmas = ref [] in
  let note types u n =
    let dt = dtype u in
    if not (holds dt n !types) then types := (dt, n) :: !types
  in
  (* A selection on vectors reads its condition as a mask of its arms' width. *)
  let types u =
    if not (shaped_value u) then []
    else
      let n = max_numel u in
      if n > 1 then
        if is Op.Sqrt u then note roots u n
        else if is Op.Mulacc u then note fmas u n;
      match Tbl.find_opt masks u with
      | Some w -> [ (mask_dtype w, n) ]
      | None when is Op.Where u && max_numel (nth u 0) > 1 ->
          [ (dtype u, n); (mask_dtype (Dtype.itemsize (dtype u)), n) ]
      | None -> [ (dtype u, n) ]
  in
  let vectors =
    List.filter
      (fun (_, count) -> count > 1)
      (dedup (List.concat_map types uops))
  in
  let builtins =
    if !roots = [] && !fmas = [] then []
    else lane_builtins l ~roots:(List.rev !roots) ~fmas:(List.rev !fmas)
  in
  let defines =
    String.concat "\n" (List.map (clang_vector_prefix ~cpu l) vectors @ builtins)
  in
  defines ^ "\n" ^ render_kernel ?prefix l ~name kernel bufs uops ^ "\n"

(* A program for the host, its kernel cut into functions of [piece] operations
   past [long]. *)
let render_host ~piece ~long l uops =
  let { parts; name; kernel; statement; bufs; uops } = program l uops in
  let params = List.map (fun (n, u) -> (n, (u, param_type l u))) bufs in
  let pieces, kernel =
    cut_kernel ~piece ~long ~attrs:(l.kernel_typedef 0) ~name ~statement params
      kernel
  in
  clang_kernel ~cpu:true
    ?prefix:(prefix (parts @ pieces))
    l ~name kernel bufs uops

let clang_cut ~piece ~long (target : Helpers.Target.t) =
  let arch = target.arch in
  let cpu = Cpu_arch.of_string arch in
  let x86 = cpu.machine = "x86_64" and arm64 = cpu.machine = "arm64" in
  let native dt =
    ((not (Dtype.equal dt Dtype.Bfloat16)) || x86 || arm64)
    && not (Dtype.mem dt Dtype.fp8s)
  in
  (* LLVM's x86 backend has no bfloat16 instructions short of AVX512-BF16, and
     legalises a bfloat16 value it only moves (a selection, a merge of a gated
     load with its alternative, a bitcast of stacked lanes) through float32:
     it aborts on a selection between vectors and calls compiler-rt's
     [__truncsfbf2], which no library of the process defines. LLVM 18's arm64
     backend, on every processor, selects no negation or absolute value of a
     bfloat16, scalar or of lanes, which LLVM folds from a flip or a clear of
     its sign bit, and cannot split a bitcast of stacked bfloat16 lanes. Every
     bfloat16 operation computes in float32 here, so on x86 and arm64 a bfloat16
     is held as its bits, an [unsigned short], as OpenCL holds it, and LLVM
     never sees a bfloat16.

     A processor with AVX-512 that prefers 256-bit vectors, as Intel's do,
     makes 512-bit types illegal, so LLVM splits the kernel's wider vectors.
     LLVM 18 crashes splitting a negation, an absolute value or a copysign of
     more than 16 halves. A kernel is marked as one that uses 512-bit vectors,
     [min_vector_width(512)], which makes those types legal where the
     processor has them; code that uses none is unchanged.

     A float constant hidden from the backend, any on arm64 and a zero
     elsewhere, is held in a register of the target's float class: [w] on arm64,
     [x] on x86 and [f] on riscv64. x86, arm64 and riscv64 compare a bfloat16 in
     float32. A selection of a half, and of a bfloat16 where it is a [__bf16],
     chooses between bits. *)
  (* A half multiply-add, scalar or of lanes, is LLVM's fma of halves, IEEE
     754's fusedMultiplyAdd, which rounds once. With fp16, arm64's half
     arithmetic (FEAT_FP16), halves are legal and it is one fmadd or fmla;
     without, LLVM computes it in a wider type, and code generation rewrites
     it instead. *)
  let fp16 = arm64 && Cpu_arch.has_feature cpu "fp16" in
  let once dt =
    Dtype.mem dt Dtype.[ Float32; Float64 ]
    || (Dtype.equal dt Dtype.Float16 && fp16)
  in
  let lang =
    if arm64 then
      {
        clang_lang with
        type_map = (Dtype.Bfloat16, "unsigned short") :: clang_lang.type_map;
        string_rewrite =
          Pattern_matcher.concat
            [
              opaque_constants ~hide:(opaque ~reg:"w") Constants
                Dtype.[ Float16; Float32; Float64 ];
              pm_bf16_ushort_const;
              clang_lang.string_rewrite;
            ];
      }
    else if x86 then
      {
        clang_lang with
        kernel_typedef =
          (fun _ -> "__attribute__((min_vector_width(512))) void");
        type_map = (Dtype.Bfloat16, "unsigned short") :: clang_lang.type_map;
        string_rewrite =
          Pattern_matcher.concat
            [
              opaque_constants ~hide:(opaque ~reg:"x") ~converted:llvm_floats
                Zeros [ Dtype.Float16 ];
              pm_bf16_ushort_const;
              clang_lang.string_rewrite;
            ];
      }
    else
      {
        clang_lang with
        string_rewrite =
          Pattern_matcher.append
            (opaque_constants ~hide:(opaque ~reg:"f") Zeros
               Dtype.[ Float16; Float32; Float64 ])
            clang_lang.string_rewrite;
      }
  in
  (* On x86_64 Windows the object calls by Windows' convention, where a [long]
     has 32 bits ({!Compiler_cpu.clang}): a 64-bit integer is a [long long],
     and the kernel is called by System V's, as rig calls. *)
  let lang =
    if not (Cpu_arch.win64 cpu) then lang
    else
      {
        lang with
        kernel_typedef =
          (fun n -> "__attribute__((sysv_abi)) " ^ lang.kernel_typedef n);
        type_map =
          Dtype.(Int64, "long long")
          :: (Dtype.Uint64, "unsigned long long")
          :: lang.type_map;
        suffix64 = "ll";
      }
  in
  let lang =
    if not fp16 then lang
    else
      let name dt =
        if Dtype.equal dt Dtype.Float16 then "__builtin_fmaf16"
        else by_width ~double:"__builtin_fma" ~single:"__builtin_fmaf" dt
      in
      {
        lang with
        code_for_op = override lang.code_for_op [ (Op.Mulacc, fma name) ];
      }
  in
  let held =
    if arm64 || x86 then [ Dtype.Float16 ] else Dtype.[ Float16; Bfloat16 ]
  in
  let lang =
    {
      lang with
      code_for_op = override lang.code_for_op [ bit_where held lang ];
      string_rewrite =
        Pattern_matcher.append (bit_loads held) lang.string_rewrite;
    }
  in
  Renderer.v ~name:"ClangRenderer" ?registers:(Cpu_arch.registers cpu)
    (* A quarter of the stack is left to the frames that call the kernel. *)
    ~private_max:(Renderer.host_stack * 3 / 4)
    ~vector_lanes:clang_lanes ~has_local:false
    ~local_threads_max:1
    ~simd_threads:1 ~global_max:[ 1; 0; 0 ] ~extra_matcher:clang_extra_matcher
    ~packed_args:true ~code_for_op:lang.code_for_op ~native ~fma:once
    ~render:
      (if target.device = "CPU" then render_host ~piece ~long lang
       else render (clang_kernel ~cpu:false) lang)
    ~compiler:(Compiler_cpu.clang arch) target

let clang = clang_cut ~piece:piece_ops ~long:long_ops
let clang_in_pieces ~piece = clang_cut ~piece ~long:0

(* Metal *)

(* The field [x], [y] or [z] of [base] for the axis ['0'] to ['2']. *)
let axis_field base c = strf "%s.%c" base "xyz".[Char.code c - Char.code '0']

(* Metal can turn [s < 1 ? s : 1] for a square [s] into saturation, which gives
   zero at a NaN where the comparison selects one. Metal has no inline asm. A
   volatile read keeps the comparison's operand opaque at its type. *)
let metal_opaque ctx u =
  strf "({volatile %s z = %s; z;})" (render_scalar ctx.lang (dtype u)) ctx.%{u}

(* A bitcast of a value is [as_type] of its scalar types; one of an address is
   the base rule's cast. *)
let metal_bitcast =
  Pattern_matcher.fold (fun () ->
      [
        rule_ctx (Upat.op ~name:"x" Op.Bitcast) (fun ctx m ->
            let x = m "x" and l = ctx.lang in
            let s = nth x 0 in
            if is_ptr (addrspace x) then None
            else
              Some
                (l.bitcast
                   (render_scalar l (dtype x))
                   (render_scalar l (dtype s))
                   ctx.%{s}));
      ])

let metal_lang =
  {
    cstyle with
    kernel_typedef = (fun _ -> "kernel void");
    buffer_prefix = "device ";
    smem_prefix = "threadgroup __attribute__((aligned(16))) ";
    barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);";
    float4 = Fun.id;
    code_for_workitem = [ ('g', axis_field "gid"); ('l', axis_field "lid") ];
    extra_args =
      [
        "uint3 gid [[threadgroup_position_in_grid]]";
        "uint3 lid [[thread_position_in_threadgroup]]";
      ];
    type_map =
      (Dtype.Uint32, "uint") :: (Dtype.Bfloat16, "bfloat") :: cstyle.type_map;
    bitcast = strf "as_type<%s>((%s)(%s))";
    (* Metal names a vector after its element's one-word name. *)
    vector_names =
      Dtype.
        [
          (Int8, "char"); (Uint8, "uchar"); (Uint16, "ushort"); (Uint64, "ulong");
        ];
    code_for_op = override code_for_op [ (Op.Sin, call "precise::sin") ];
    string_rewrite =
      Pattern_matcher.concat
        [
          opaque_constants ~hide:metal_opaque Constants
            Dtype.[ Float16; Bfloat16; Float32 ];
          metal_bitcast;
          base_rewrite;
        ];
  }

(* The operations Metal has no bfloat16 form of compute in float32 and convert
   back explicitly, since a float does not convert to a bfloat implicitly. *)
let metal_extra_matcher =
  let in_float32 =
    Pattern_matcher.v (fun () ->
        [
          rule
            (Upat.v
               ~op:(Op.Set.of_list Op.[ Sqrt; Exp2; Log2; Sin; Trunc ])
               ~dtype:[ Dtype.Bfloat16 ] ~name:"x" ())
            (fun m ->
              let x = m "x" in
              let wide = List.map (fun v -> cast v Dtype.Float32) (src x) in
              Some (cast (Ops.v ~src:wide ~arg:(arg x) (op x)) Dtype.Bfloat16));
        ])
  in
  Pattern_matcher.concat
    [
      pm_narrow_uint;
      pm_wrap_signed;
      pm_defined_div_shift;
      in_float32;
      pm_manual_bf16_cast;
    ]

(* Apple7's compiler service fails on a product of bfloat16 matrices with an
   operand it knows, such as literal zeros. A product into float32 multiplies
   them as float matrices: bfloat16 has float32's exponents, so the product of
   two bfloat16 values is exact in float32 while it stays in float32's normal
   range, and the sums are float32's, as before. A product into bfloat16 stays
   one of bfloat16 matrices, whose sums widening would round elsewhere; its
   helper is never inlined, so the compiler does not see the operand. *)
let metal_wmma l (name, _, dtype_in, dtype_out, _) =
  let vec dt = render_dtype l dt ~sz:2 ~addrspace:(Some Dtype.Reg) in
  let out = vec dtype_out and in_ = vec dtype_in in
  let bf16 = Dtype.equal dtype_in Dtype.Bfloat16 in
  let widened = bf16 && Dtype.equal dtype_out Dtype.Float32 in
  let matrix = if widened then dtype_out else dtype_in in
  let opaque =
    if bf16 && not widened then "__attribute__((noinline)) " else ""
  in
  let read v i =
    if widened then strf "%s(%s[%d])" (render_scalar l matrix) v i
    else strf "%s[%d]" v i
  in
  let elements i =
    strf
      "  mat_a.thread_elements()[%d] = %s; mat_b.thread_elements()[%d] = %s; \
       mat_c.thread_elements()[%d] = c[%d];"
      i (read "a" i) i (read "b" i) i i
  in
  String.concat "\n"
    [
      strf "%s%s __%s(%s a, %s b, %s c){" opaque out name in_ in_ out;
      strf "  simdgroup_%s8x8 mat_a, mat_b; simdgroup_%s8x8 mat_c;"
        (render_scalar l matrix)
        (render_scalar l dtype_out);
      elements 0;
      elements 1;
      "  simdgroup_multiply_accumulate(mat_c, mat_a, mat_b, mat_c);";
      strf
        "  return %s(mat_c.thread_elements()[0], mat_c.thread_elements()[1]);"
        out;
      "}";
    ]

let metal_kernel ?(prefix = []) l ~name kernel bufs uops =
  let defines =
    [ "#include <metal_stdlib>"; "using namespace metal;" ]
    @ List.map (metal_wmma l) (wmma_args uops)
  in
  (* Its own definitions first, then the functions it calls. *)
  render_kernel l ~prefix:(defines @ prefix) ~name kernel bufs uops

let metal_with compiler (target : Helpers.Target.t) =
  let arch = target.arch in
  let family =
    if not (String.starts_with ~prefix:"Apple" arch) then None
    else
      match number_from 5 arch with
      | Some _ as family -> family
      | None -> invalid_arg (strf "%S is not an Apple GPU family" arch)
  in
  let from f = match family with Some n -> n >= f | None -> false in
  let native dt =
    ((not (Dtype.equal dt Dtype.Bfloat16)) || from 6)
    && not (Dtype.mem dt (Dtype.Float64 :: Dtype.fp8s))
  in
  (* fma of halves is "Correctly rounded" from Apple GPU family 4, fast math off
     (MSL 4.1, Table 8.3; Compiler_metal); bfloat's table has no fma. *)
  let fma dt =
    Dtype.equal dt Dtype.Float32 || (Dtype.equal dt Dtype.Float16 && from 4)
  in
  (* Fitted on an M1 Max (Apple7, 32 GPU cores): a float32 product of 1024
     squared ran 1.18x faster keeping 32768 threads after its core's splits than
     16384, and a half vector times 16384 by 8192 1.74x faster streaming with
     16384 threads than 32768. *)
  let core_threads = 32768 and stream_threads = 16384 in
  (* A launch selects a member of a power-of-two count of workgroups, laid at a
     multiple of it, by an equality on the workgroup index, which Metal's front
     end threads into a switch after each call: 874 switches of 23,261 cases at
     878 one-workgroup members, none for members of 3, 5, 6 or 12 workgroups.
     Under macOS 26.3 the time Metal then takes to build the pipeline, a member,
     is least at 40 members (4.6-5.3 ms, 0.2 s in all) and grows past them:
     5.9-7.0 ms at 48, 7.5-10.3 at 64, 23-36 at 96 and 48-117 at 128, for one
     and two workgroups a member, three cold builds each at load 4-6. 128
     members of 4 or 8 workgroups took 6.2-6.4 s, of 3 or 6 workgroups 0.2 s,
     and 878 one-workgroup members did not build in 4 minutes. *)
  let launch_members = 40 in
  (* A threadgroup holds at most 1024 threads from Apple GPU family 4 and 512 on
     Apple2 and Apple3 ("Maximum threads per threadgroup", Metal's feature set
     tables). A GPU of no Apple family (Mac2), which the tables no longer list,
     keeps the 1024 every Metal renderer held. *)
  let local_threads_max =
    match family with Some f when f < 4 -> 512 | _ -> 1024
  in
  Renderer.v ~name:"MetalRenderer" ~launch_members ~launch_locals:false
    ~local_threads_max ~core_threads ~stream_threads
    ~tensor_cores:(if from 7 then Tc.metal else [])
    ~extra_matcher:metal_extra_matcher ~packed_args:true
    ~code_for_op:metal_lang.code_for_op ~native ~fma
    ~render:(render metal_kernel metal_lang)
    ~compiler:(compiler ()) target

let metal target = metal_with Compiler_metal.compiler target

(* CUDA *)

(* The names of a vector's lanes, as its struct's fields and its constructor's
   parameters. *)
let lane_names =
  List.init 16 (fun i -> String.make 1 "xyzwabcdefghijkl".[i])
  @ List.init 16 (fun i -> strf "v%d" (i + 16))

(* An e5m2 conversion, a constant's or a cast's, past the greatest finite value
   57344 is an infinity: cuda_fp8.hpp's __NV_NOSAT conversion gives one from
   61440, the tie to even past it, where __nv_fp8_e5m2's constructor saturates
   (__NV_SATFINITE). A double converts once; every other source is exact in
   float32 below 61440. e4m3, which has no infinity, saturates, as its
   constructor does. *)
let cuda_e5m2 ctx from v =
  ctx.lang.bitcast "__nv_fp8_e5m2" "unsigned char"
    (strf "__nv_cvt_%s_to_fp8(%s, __NV_NOSAT, __NV_E5M2)" from v)

let cuda_fp8_rewrite =
  Pattern_matcher.fold (fun () ->
      [
        rule_ctx (cast_of ~dtype:[ Dtype.Fp8e5m2 ] c) (fun ctx m ->
            Option.map (cuda_e5m2 ctx "float") (f32_literal ctx.lang (m "c")));
        rule_ctx (Upat.op ~dtype:[ Dtype.Fp8e5m2 ] ~name:"x" Op.Cast)
          (fun ctx m ->
            let s = nth (m "x") 0 in
            if is Op.Const s then None
            else
              match dtype s with
              | Dtype.Float64 -> Some (cuda_e5m2 ctx "double" ctx.%{s})
              | Dtype.Float32 -> Some (cuda_e5m2 ctx "float" ctx.%{s})
              | _ -> Some (cuda_e5m2 ctx "float" (strf "(float)(%s)" ctx.%{s})));
      ])

(* NVRTC has no statement expressions: CUDA hides a constant behind a call of
   [tg_opaque], which {!cuda_kernel} defines where a comparison needs it. *)
let cuda_opaque ctx u =
  let wide = Dtype.mem (dtype u) Dtype.[ Float32; Float64 ] in
  if wide then strf "tg_opaque(%s)" ctx.%{u}
  else strf "(%s)" (render_cast ctx u (strf "tg_opaque((float)(%s))" ctx.%{u}))

(* NVVM lowers a select of a float32 or float64 and a zero, by their comparison,
   to PTX's [min] or [max], which order [-0.] below [+0.]: NVRTC 13.4 makes [(v
   < 0.0f) ? v : 0.0f] [min.f32], [-0.] at [v = -0.] where the select gives
   [+0.], and [(-0.0f < v) ? v : -0.0f] [max.f32], [+0.] at [v = +0.]. So CUDA
   hides every zero of those types a comparison reads, as arm64 does its
   constants. Every other constant is safe: [min] and [max] return the number
   beside a NaN, which is the constant the select picks. A half or a bfloat16 is
   a struct of cuda_fp16.h or cuda_bf16.h, selected as its bits, which LLVM does
   not read as a minimum. *)
let cuda_zeros = Dtype.[ Float32; Float64 ]

let cuda_opaque_defines =
  [
    "__device__ __forceinline__ float tg_opaque(float z) { asm(\"\" : \
     \"+f\"(z)); return z; }";
    "__device__ __forceinline__ double tg_opaque(double z) { asm(\"\" : \
     \"+d\"(z)); return z; }";
  ]

let cuda_lang =
  let half dt = Dtype.equal dt Dtype.Float16 || Dtype.equal dt Dtype.Bfloat16 in
  let h name =
    unary (fun x dt -> strf "%s%s(%s)" (if half dt then "h" else "") name x)
  in
  {
    cstyle with
    kernel_typedef = strf "extern \"C\" __global__ void __launch_bounds__(%d)";
    smem_prefix = "__shared__ __align__(16) ";
    inline_prefix = "__device__";
    noinline = "__noinline__";
    smem_prefix_for_cast = false;
    barrier = "__syncthreads();";
    float4 = (fun t -> "make_" ^ t);
    gep_arr_threshold = 8;
    code_for_workitem =
      [ ('g', axis_field "blockIdx"); ('l', axis_field "threadIdx") ];
    code_for_op =
      override code_for_op
        Op.
          [
            (Trunc, h "trunc");
            (Sin, h "sin");
            (Log2, h "log2");
            (Exp2, h "exp2");
            (Sqrt, h "sqrt");
            ( Recip,
              unary (fun x dt ->
                  if half dt then strf "hrcp(%s)" x else strf "(1/%s)" x) );
            ( Mulacc,
              fma (fun dt ->
                  if half dt then "__hfma"
                  else by_width ~double:"__fma_rn" ~single:"__fmaf_rn" dt) );
          ];
    type_map =
      (Dtype.Uint32, "uint")
      :: (Dtype.Bfloat16, "nv_bfloat16")
      :: (Dtype.Fp8e4m3, "__nv_fp8_e4m3")
      :: (Dtype.Fp8e5m2, "__nv_fp8_e5m2")
      :: cstyle.type_map;
    bitcast = strf "tg_bitcast<%s>((%s)(%s))";
    byte_words = true;
    string_rewrite =
      Pattern_matcher.concat
        [
          opaque_constants ~hide:cuda_opaque ~converted:llvm_floats Zeros
            cuda_zeros;
          cuda_fp8_rewrite;
          base_rewrite;
        ];
  }

(* Asynchronous copies

   A store into shared memory of a load from global memory of 8 or 16 bytes is
   PTX's [cp.async], which copies without the thread waiting for it; a gated
   load ignores its source where its gate fails and copies zeros (PTX ISA
   §9.7.10.28.3.1, [ignore-src]). A thread waits only for its own copies, so
   every barrier of a kernel holding one first waits for all of them
   ([cp.async.wait_all]), then for the workgroup (CUDA C++ Programming Guide
   §4.12.1: "if you use LDGSTS to prefetch some data that will be shared with
   other threads, a __syncthreads() is necessary after synchronizing with the
   LDGSTS completion mechanism"). *)

(* Whether [u] is [+0], or a vector of them: the zero bits a copy that ignores
   its source writes. *)
let is_zero u =
  let zero c =
    (is Op.Const c || (is Op.Cast c && is Op.Const (nth c 0)))
    &&
    match value c with
    | `Int z -> Bigint.(equal z zero)
    | `Float f -> f = 0. && not (Float.sign_bit f)
    | _ -> false
  in
  zero u || (is Op.Stack u && List.for_all zero (src u))

(* The bytes [u] copies asynchronously, if it is such a store: of a whole load,
   ungated or gated with a zero alternative. *)
let async_bytes u =
  match (op u, src u) with
  | Op.Store, [ bidx; var ]
    when addrspace bidx = Some Dtype.Local && is Op.Load var ->
      let from = nth var 0 in
      let bytes = max_numel bidx * Dtype.itemsize (dtype bidx) in
      let zero_or_ungated =
        match src var with
        | [ _ ] -> true
        | [ _; alt; _ ] -> is_zero alt
        | _ -> false
      in
      if
        addrspace from = Some Dtype.Global
        && max_numel from = max_numel bidx
        && List.mem bytes [ 8; 16 ]
        && zero_or_ungated
      then Some bytes
      else None
  | _ -> None

(* The copy of [bytes]: [.cg] caches a 16-byte copy in L2 alone; an 8-byte copy
   has only [.ca], which caches in L1 too (PTX ISA §9.7.10.28.3.1: "cp-size can
   only be 4, 8 and 16", [.cg] takes 16). A store of 4 bytes, one value, stays a
   store: a shared-memory reduction stores so, and its kernels keep their
   form. *)
let cp_async_name = function 16 -> "tg_cp_async" | n -> strf "tg_cp_async%d" n

let cp_async bytes =
  strf
    "__device__ __forceinline__ void %s(void *d, const void *s, int ignore) { \
     asm volatile(\"{ .reg .pred p; setp.ne.b32 p, %%2, 0; \
     cp.async.%s.shared.global [%%0], [%%1], %d, p; }\" :: \
     \"r\"((unsigned)__cvta_generic_to_shared(d)), \"l\"(s), \"r\"(ignore) : \
     \"memory\"); }"
    (cp_async_name bytes)
    (if bytes = 16 then "cg" else "ca")
    bytes

let async_rewrite =
  Pattern_matcher.fold (fun () ->
      [
        rule_ctx
          (Upat.op ~name:"x" ~src:[ Upat.var "bidx"; Upat.var "var" ] Op.Store)
          (fun ctx m ->
            let var = m "var" in
            match async_bytes (m "x") with
            | None -> None
            | Some bytes ->
                let ignore_src =
                  match src var with
                  | [ _; _; gate ] -> strf "!(%s)" ctx.%{gate}
                  | _ -> "0"
                in
                Some
                  (strf "%s(%s, %s, %s);" (cp_async_name bytes)
                     (render_ptr ctx (m "bidx"))
                     (render_ptr ctx (nth var 0))
                     ignore_src));
      ])

let cuda_async_lang =
  {
    cuda_lang with
    barrier =
      "asm volatile(\"cp.async.wait_all;\" ::: \"memory\"); __syncthreads();";
    string_rewrite =
      Pattern_matcher.append async_rewrite cuda_lang.string_rewrite;
  }

(* Below sm_90, cuda_bf16.hpp's __int2bfloat16_rn, which nv_bfloat16's
   constructor from an int calls, as it does for a bool or a char, converts
   three times to float, rounded up, down and towards zero, then compares and
   selects, to round once; from sm_90 it is one cvt.rn.bf16.s32. An integer
   within 2^24 is exact in float32, so one conversion to float32, which bfloat16
   then rounds, rounds the same. A wider integer stays CUDA's: its conversions
   round to odd, in fewer operations than a rounding to odd after one conversion
   takes ({!Decomp_dtype.narrow}). *)
let pm_int_to_bf16 =
  Pattern_matcher.v (fun () ->
      [
        rule
          (Upat.op ~dtype:[ Dtype.Bfloat16 ]
             ~src:[ Upat.var ~dtype:(Dtype.Bool :: Dtype.ints) "x" ]
             ~name:"y" Op.Cast)
          (fun m ->
            let x = m "x" in
            if is Op.Const x || not (Decomp_dtype.exact x Dtype.Float32) then
              None
            else Some (cast (cast x Dtype.Float32) (dtype (m "y"))));
      ])

(* A conversion between 8-bit floats goes through float32. *)
let pm_fp8_to_fp8 =
  Pattern_matcher.v (fun () ->
      [
        rule
          (Upat.op ~dtype:Dtype.fp8s
             ~src:[ Upat.var ~dtype:Dtype.fp8s "x" ]
             ~name:"y" Op.Cast)
          (fun m ->
            let x = m "x" and y = m "y" in
            if Dtype.equal (dtype x) (dtype y) then None
            else Some (cast (cast x Dtype.Float32) (dtype y)));
      ])

let cuda_extra_matcher ver =
  Pattern_matcher.concat
    ([
       pm_narrow_uint;
       pm_wrap_signed;
       pm_defined_div_shift;
       create_non_native_float_pats ~casting:false Dtype.fp8s;
       pm_fp8_to_fp8;
     ]
    @ if ver < 90 then [ pm_int_to_bf16 ] else [])

let cuda_vector_prefix l (dt, count) =
  let vec = render_dtype l dt ~sz:count ~addrspace:(Some Dtype.Reg)
  and scal = render_scalar l dt in
  let names = List.take count lane_names in
  let elems = String.concat ", " names in
  let params = String.concat ", " (List.map (fun x -> scal ^ " " ^ x) names) in
  strf
    "struct __align__(%d) %s { %s %s; }; __device__ %s make_%s(%s) { %s \
     r={%s}; return r; }"
    (Dtype.itemsize dt * count)
    vec scal elems vec vec params vec elems

let cuda_wmma l (name, (n, m, k), dtype_in, dtype_out, upcast_sizes) =
  let dt_map_in = function
    | Dtype.Float32 -> "tf32"
    | Dtype.Float16 -> "f16"
    | Dtype.Bfloat16 -> "bf16"
    | Dtype.Fp8e4m3 -> "e4m3"
    | Dtype.Fp8e5m2 -> "e5m2"
    | dt -> invalid_arg (Format.asprintf "no tensor core takes %a" Dtype.pp dt)
  in
  let dt_map_out = function
    | Dtype.Float32 -> "f32"
    | Dtype.Float16 -> "f16"
    | dt -> invalid_arg (Format.asprintf "no tensor core gives %a" Dtype.pp dt)
  in
  let sa, sb, sc =
    match upcast_sizes with
    | [ a; b; c ] -> (a, b, c)
    | _ -> invalid_arg "a WMMA takes three operands"
  in
  let vec dt size = render_dtype l dt ~sz:size ~addrspace:(Some Dtype.Reg) in
  let ta = vec dtype_in sa and tb = vec dtype_in sb and tc = vec dtype_out sc in
  (* A CUDA register holds 4 bytes. *)
  let regs dt size = size * Dtype.itemsize dt / 4 in
  let na = regs dtype_in sa
  and nb = regs dtype_in sb
  and nc = regs dtype_out sc in
  let operands from len =
    String.concat ", " (List.init len (fun i -> strf "%%%d" (from + i)))
  in
  let constraints kind name len =
    String.concat ", "
      (List.init len (fun i -> strf "\"%s\"(%s_pk[%d])" kind name i))
  in
  let dt_in = dt_map_in dtype_in and dt_out = dt_map_out dtype_out in
  (* mma.sync writes its sum over its addend: its operands are {c}, {a}, {b},
     {c}. *)
  String.concat "\n"
    [
      strf "__device__ %s __%s(%s a, %s b, %s c){" tc name ta tb tc;
      "  int *a_pk = (int *)(&a), *b_pk = (int *)(&b), *c_pk = (int *)(&c);";
      strf "  asm(\"mma.sync.aligned.m%dn%dk%d.row.col.%s.%s.%s.%s\"" m n k
        dt_out dt_in dt_in dt_out;
      strf "      \"{%s}, {%s},\"" (operands 0 nc) (operands nc na);
      strf "      \"{%s}, {%s};\"" (operands (nc + na) nb) (operands 0 nc);
      strf "    : %s" (constraints "+r" "c" nc);
      strf "    : %s, %s);" (constraints "r" "a" na) (constraints "r" "b" nb);
      "  return c;";
      "}";
    ]

let cuda_kernel ?(copies = []) ?(prefix = []) l ~name kernel bufs uops =
  let used = uops_to_dtypes uops in
  let uses p = List.exists (fun (dt, _) -> p dt) used in
  let is_fp8 dt = Dtype.mem dt Dtype.fp8s in
  (* The vectors CUDA's headers do not define: of halves and bfloat16 values, of
     8-bit floats, and of unsigned bytes or shorts under the names written here
     ([unsigned_short4]), as which a GPU that emulates a 16- or 8-bit float
     moves its lanes. A vector that is an integer word is the word. *)
  let undefined (dt, n) =
    (not (word l dt n))
    &&
    match dt with
    | Dtype.Float16 | Dtype.Bfloat16 -> n = 4 || n = 8
    | dt ->
        (is_fp8 dt || Dtype.mem dt Dtype.[ Uint8; Uint16 ])
        && List.mem n [ 2; 4; 8; 16 ]
  in
  let hides_zeros =
    let converted = converted_floats uops in
    List.exists
      (hides_constant ~converted:llvm_floats Zeros cuda_zeros converted)
      uops
  in
  let defines =
    List.concat
      [
        [
          "typedef unsigned int uint;";
          "#define INFINITY (__int_as_float(0x7f800000))";
          "#define NAN (__int_as_float(0x7fffffff))";
          "template <class T, class F> __device__ __forceinline__ T \
           tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; \
           }";
        ];
        (if hides_zeros then cuda_opaque_defines else []);
        (if uses is_fp8 then [ "#include <cuda_fp8.h>" ] else []);
        (if uses (Dtype.equal Dtype.Float16) then [ "#include <cuda_fp16.h>" ]
         else []);
        (if uses (Dtype.equal Dtype.Bfloat16) then [ "#include <cuda_bf16.h>" ]
         else []);
        (* cuda_bf16.h defines the 2-lane vector [nv_bfloat162] and names its
           constructor [make_bfloat162]. *)
        (if List.mem (Dtype.Bfloat16, 2) used then
           [ "#define make_nv_bfloat162 make_bfloat162" ]
         else []);
        List.map cp_async copies;
        List.map (cuda_vector_prefix l) (List.filter undefined used);
        List.map (cuda_wmma l) (wmma_args uops);
      ]
  in
  (* Its own definitions first, then the functions it calls. *)
  render_kernel l ~prefix:(defines @ prefix) ~name kernel bufs uops

(* sm_89's facts are an RTX 5000 Ada's: its 100 SMs, and a copy's least trip
   from memory, 0.32 us, times one SM's peak fill, 44 GB/s, which is 14080 bytes
   (a microbenchmark of one-stage cp.async copies of 16 bytes on a small grid,
   and of one workgroup's copies a trip; DRAM 533 GB/s). Sustaining 90% of a
   peak takes "about 1.3x" the bytes in flight of minimum latency times peak
   throughput (Volkov, "Understanding Latency Hiding on GPUs",
   UCB/EECS-2016-143, Sec. 6, printed p. 84): 18304. Other parts are unmeasured
   and keep 0. *)
let sm89_units = 100
let sm89_in_flight = 18304

(* sm_89's L2 is that of the part its facts were measured on, fudge's RTX 5000
   Ada: 64 MiB, its CUDA's cudaDevAttrL2CacheSize. Other sm_89 parts hold other
   caches and take the same programs ({!Renderer.t.l2}). *)
let sm89_l2 = 64 * 1024 * 1024

(* The registers the heuristic lets a thread's values hold
   ({!Renderer.t.thread_registers}): a thread holds at most 255 32-bit registers
   on every compute capability ("Maximum number of 32-bit registers per thread",
   the CUDA guide's technical specifications), and past it ptxas spills.
   Measured on sm_89, every kernel ptxas compiled without spilling counted at
   most 261, every spilling one 416 or more (D503). *)
let cuda_thread_registers = 255

let cuda_renderer ~sync compiler (target : Helpers.Target.t) =
  let arch = target.arch in
  let tensor_cores = Tc.cuda arch in
  let ver =
    match number_from 3 arch with
    | Some v -> v
    | None -> invalid_arg (strf "%S has no compute capability" arch)
  in
  let native dt =
    ((not (Dtype.equal dt Dtype.Float16)) || ver >= 53)
    && ((not (Dtype.equal dt Dtype.Bfloat16)) || ver >= 80)
    && ((not (Dtype.mem dt Dtype.fp8_ocp)) || ver >= 89)
    && not (Dtype.mem dt Dtype.fp8_fnuz)
  in
  (* __hfma "Performs half fused multiply-add in round-to-nearest-even mode ...
     rounding the result once", and likewise of nv_bfloat16 (cuda_fp16.h,
     cuda_bf16.h, CUDA 13.4), where the capability has the type. *)
  let fma dt =
    Dtype.mem dt Dtype.[ Float32; Float64 ]
    || (Dtype.equal dt Dtype.Float16 && ver >= 53)
    || (Dtype.equal dt Dtype.Bfloat16 && ver >= 80)
  in
  let compiler = compiler () in
  (* cp.async "Requires sm_80 or higher" (PTX ISA §9.7.10.28.3.1). A kernel that
     copies asynchronously renders its barriers to wait for the copies. *)
  let async_copy = ver >= 80 && not sync in
  let render_cuda uops =
    (* The program's choices read the bodies it calls too, whose loads and
       copies it renders. *)
    let all = reached (callees uops) uops in
    (* The sizes of its asynchronous copies, widest first. *)
    let copies =
      if not async_copy then []
      else
        List.filter
          (fun n -> List.exists (fun u -> async_bytes u = Some n) all)
          [ 16; 8 ]
    in
    let l = if copies <> [] then cuda_async_lang else cuda_lang in
    render (cuda_kernel ~copies) l uops
  in
  let name = if sync then "CUDARenderer without cp.async" else "CUDARenderer" in
  let units, in_flight, l2 =
    if ver = 89 then (sm89_units, sm89_in_flight, sm89_l2) else (0, 0, 0)
  in
  (* A launch of 64 members runs fastest, and NVRTC's time a member, least at 16
     to 32, grows steeply past 64. On fudge with CUDA 13, 256 alike pieces run
     in 40, 31, 25-26, 27 and 33 us at caps of 16, 32, 64, 128 and 256 members,
     and NVRTC takes 1.8, 1.8-1.9, 2.0, 3.3 and 6.8-7.0 ms a member of their
     launch's program (tolk's bench rows [launch/cuda/compile-256] and
     [launch/cuda/alike-64]). *)
  let launch_members = 64 in
  (* NVRTC compiles without --ftz, and PTX's float multiplies keep subnormals
     ("By default, subnormal numbers are supported", PTX ISA §9.7.4.4, of half
     precision and bfloat16 too). On an RTX 5000 Ada, gpt-oss-20b's MXFP4 gate
     and up product at 512 tokens took 831 us with its codes decoded through the
     subnormal [2^-127], 888 with a select that avoids it. *)
  let full_rate_subnormals = true in
  (* A block holds at most 1024 threads ("Maximum number of threads per block",
     the CUDA guide's compute capabilities). *)
  let local_threads_max = 1024 in
  Renderer.v ~name ~half8:true ~byte_words:cuda_lang.byte_words
    ~thread_registers:cuda_thread_registers ~full_rate_subnormals
    ~launch_members ~launch_args:512
    ~global_max:[ 2147483647; 65535; 65535 ]
    ~local_max:[ 1024; 1024; 64 ] ~local_threads_max ~shared_max:49152
    ~async_copy ~tensor_cores ~units ~in_flight ~l2
    ~extra_matcher:(cuda_extra_matcher ver) ~code_for_op:cuda_lang.code_for_op
    ~native ~fma ~render:render_cuda ~compiler target

(* A cubin on every device: the disk cache keeps the GPU's code, which the
   driver loads as it is, where it would translate PTX at each load and keep its
   work only in a cache of its own. NVRTC is given the device's architecture
   either way, and refuses one it does not know in either form. *)
let nvrtc (target : Helpers.Target.t) () =
  Compiler_cuda.nvrtc ~ptx:false
    ~cache_key:(String.lowercase_ascii target.device)
    target.arch

let cuda target = cuda_renderer ~sync:false (nvrtc target) target

(* HIP *)

(* An 8-bit float's format among a conversion's or a product's: 0 for e4m3, 1
   for e5m2. *)
let fp8_index = function
  | Dtype.Fp8e4m3 | Dtype.Fp8e4m3fnuz -> 0
  | Dtype.Fp8e5m2 | Dtype.Fp8e5m2fnuz -> 1
  | dt -> invalid_arg (Format.asprintf "%a is not an 8-bit float" Dtype.pp dt)

(* The name of an 8-bit float's format in AMD's builtins. *)
let fp8_kind dt = if fp8_index dt = 0 then "fp8" else "bf8"

(* The 8-bit floats the GPU [arch] has. *)
let amd_fp8s = function
  | "gfx942" -> Dtype.fp8_fnuz
  | "gfx950" | "gfx1200" | "gfx1201" -> Dtype.fp8_ocp
  | _ -> []

(* The device library's [op] of a float's width. *)
let ocml op =
  unary (fun x dt ->
      let bits =
        match dt with Dtype.Float16 -> 16 | Dtype.Float64 -> 64 | _ -> 32
      in
      strf "__ocml_%s_f%d(%s)" op bits x)

(* The device library's functions of a float, each with the attribute a kernel
   declares it with. *)
let ocml_functions =
  Op.
    [
      (Exp2, ("exp2", "pure"));
      (Log2, ("log2", "pure"));
      (Sqrt, ("sqrt", "const"));
      (Sin, ("sin", ""));
      (Trunc, ("trunc", ""));
    ]

let is_cdna arch = List.mem arch [ "gfx942"; "gfx950" ]

(* A product of CDNA's tensor cores is a call of an MFMA builtin, whose
   modifiers after its operands are 0; the scaled one, of K = 128, first takes
   the 8-bit format of its operands, once for each. *)
let cdna_rewrite =
  Pattern_matcher.fold (fun () ->
      [
        rule_ctx (Upat.op ~name:"x" Op.Wmma) (fun ctx m ->
            let x = m "x" in
            let a = nth x 0 in
            let modifiers =
              match arg x with
              | Wmma { dims = _, _, 128; _ } ->
                  let i = fp8_index (dtype a) in
                  strf "%d, %d, 0, 0, 0, 0" i i
              | _ -> "0, 0, 0"
            in
            Some
              (strf "__%s(%s, %s, %s, %s)" (wmma_name x) ctx.%{a}
                 ctx.%{nth x 1}
                 ctx.%{nth x 2}
                 modifiers));
      ])

(* The conversions of a GPU with 8-bit floats: to one through the function
   {!f32_to_fp8} defines, from one through the builtin. *)
let fp8_rewrite =
  let to_fp8 x v = strf "f32_to_fp8(%s, %d)" v (fp8_index (dtype x)) in
  Pattern_matcher.fold (fun () ->
      [
        rule_ctx (cast_of ~dtype:Dtype.fp8s ~name:"x" c) (fun ctx m ->
            Option.map (to_fp8 (m "x")) (f32_literal ctx.lang (m "c")));
        rule_ctx
          (Upat.op ~dtype:Dtype.fp8s
             ~src:[ Upat.v ~dtype:[ Dtype.Float32 ] () ]
             ~name:"x" Op.Cast)
          (fun ctx m ->
            let x = m "x" in
            Some (to_fp8 x ctx.%{nth x 0}));
        rule_ctx
          (Upat.op ~dtype:[ Dtype.Float32 ]
             ~src:[ Upat.var ~dtype:Dtype.fp8s "y" ]
             ~name:"x" Op.Cast)
          (fun ctx m ->
            Some
              (strf "__builtin_amdgcn_cvt_f32_%s((unsigned int)%s, 0)"
                 (fp8_kind (dtype (m "y")))
                 ctx.%{nth (m "x") 0}));
      ])

(* A load marked nontemporal bypasses the caches; only global loads are. *)
let nontemporal_rewrite =
  Pattern_matcher.fold (fun () ->
      [
        rule_ctx
          (Upat.op ~arg:(String "nontemporal") ~src:[ Upat.var "bidx" ] Op.Load)
          (fun ctx m ->
            Some
              (strf "__builtin_nontemporal_load(%s)"
                 (render_ptr ctx (m "bidx"))));
      ])

let hip_lang arch =
  (* Clang for gfx1201 lowers a select of a value and a zero, by their
     comparison, to [v_min_num] or [v_max_num] at every float type, which RDNA4
     defines as IEEE 754-2019's minimumNumber and maximumNumber, [-0.] below
     [+0.]: HIP hides every zero a comparison reads ({!cuda_zeros}). *)
  let zeros = opaque_constants ~hide:(opaque ~reg:"v") Zeros llvm_floats in
  let string_rewrite =
    Pattern_matcher.concat
      ([ zeros; nontemporal_rewrite ]
      @ (if amd_fp8s arch = [] then [] else [ fp8_rewrite ])
      @ (if is_cdna arch then [ cdna_rewrite ] else [])
      @ [ base_rewrite ])
  in
  {
    cstyle with
    (* https://clang.llvm.org/docs/AttributeReference.html#amdgpu-flat-work-group-size *)
    kernel_typedef =
      strf
        "extern \"C\" __attribute__((global)) void \
         __attribute__((amdgpu_flat_work_group_size(1, %d)))";
    code_for_workitem =
      [
        ('g', strf "__ockl_get_group_id(%c)");
        ('l', strf "__ockl_get_local_id(%c)");
      ];
    code_for_op =
      override code_for_op
        (List.map (fun (o, (n, _)) -> (o, ocml n)) ocml_functions
        @ [
            ( Op.Mulacc,
              fma (fun dt ->
                  if Dtype.equal dt Dtype.Float16 then "__builtin_fmaf16"
                  else
                    by_width ~double:"__builtin_fma" ~single:"__builtin_fmaf" dt)
            );
          ]);
    smem_prefix = "__attribute__((shared, aligned(16)))";
    smem_prefix_for_cast = false;
    inline_prefix = "__attribute__((device))";
    barrier =
      "__builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");"
      ^ "__builtin_amdgcn_s_barrier();"
      ^ "__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");";
    float4 = (fun t -> "make_" ^ t);
    type_map =
      List.map (fun d -> (d, "hip_" ^ fp8_kind d)) Dtype.fp8s @ cstyle.type_map;
    string_rewrite;
  }

(* C reads [g ? p[i] : alt] in a branch, since [p[i]] may not be readable where
   [g] fails. On AMD that branch also holds the load's first use, a conversion
   or the copy of a scalar load into a vector register, so the wave waits for
   the load before the branch ends: the n gated loads of a loop's trip make n
   trips to memory one after another. Such a load, of one scalar from global or
   workgroup memory that is not volatile and holds n >= 1 elements, reads
   instead at [clamp i 0 (n - 1)], ungated, and the gate selects between its
   value and [alt], so the trip's loads issue together. Where [g] holds, [i] is
   in bounds and the clamp leaves it; where [g] fails, the clamp keeps the read
   inside the buffer, which a kernel's parameters and workgroup memory hold
   whole. A buffer of symbolic size keeps its branch: its n is not known.

   The rule applies where [i] is the same for every thread of the workgroup
   ([Uniform.varying]): it depends on workgroup ids, loop variables, kernel
   variables, constants and loads of memory no thread of the launch writes, at
   such addresses, as a key length or a page table entry. The clamp keeps the
   address the workgroup's under a gate each thread holds, which [g ? i : 0]
   would not. A load at an address of a thread's id keeps its branch: ungated,
   such loads also issue together, but each holds its address and its value in
   vector registers until used. In gpt-oss's expert matmul on gfx1201, whose 32
   gated bfloat16 loads at token ids already used all 255 vector registers, the
   gated loads spilled 75 times and took 8.7 ms, and read ungated they spilled
   103 times and took 10.7 ms.

   [i] must also read a serial loop's variable. Read ungated, a load outside any
   loop issues at the kernel's start and its value holds a register until its
   use: in float32 attention under gpt-oss's mask on gfx1201, ungating 64 such
   loads of the mask raised the kernel's vector registers from 73 to 148 and its
   time from 50.8 to 66.6 us. Within a loop, a trip's loads issuing together is
   the gain, and a load that reads no loop variable could be hoisted out of the
   loop with the same cost.

   The rule applies on gfx12, the family the R9700 times. On gfx1100 the float32
   attention kernel spilled 160 scalar registers to vector lanes where it
   spilled 146, which costs vector instructions in the loop, and no RDNA3 or
   CDNA device has timed it.

   A vector load keeps its branch: a clamped index can start a vector the buffer
   does not hold whole, or off the alignment of its vectors. A volatile buffer
   keeps its branch too, so it is read only where its kernel reads it. tolk has
   no atomic load.

   Where [g] fails, the clamped read may race with another thread's write to
   that element. C leaves such a race undefined; the compiler is LLVM, where a
   racing load yields an undefined value and has no other effect, and the
   selection drops that value. *)
let pm_select_gated_loads =
  let serial r =
    is Op.Range r && List.mem (axis_type r) Axis_type.[ Weak; Loop ]
  in
  (* [i] clamped to [0, n - 1], or [i] where its bounds already lie there. *)
  let clamped i n =
    let last = n - 1 in
    if Dtype.Value.(vmin i >= of_int 0 && vmax i <= of_int last) then i
    else
      let int k = const_like i (`Int (Bigint.of_int k)) in
      maximum (minimum i (int last)) (int 0)
  in
  (* [g ? p[i] : alt] as [g ? p[clamp i] : alt] with the load ungated, if it
     takes the rule. *)
  let ungate varying l =
    match src l with
    | [ bidx; alt; gate ] when is Op.Index bidx && max_numel l = 1 -> (
        let buf = buf_uop bidx in
        let memory = List.mem (addrspace buf) [ Some Global; Some Local ] in
        match (arg buf, src bidx, numel buf) with
        | Param p, [ b; i ], Int n
          when memory && (not p.volatile) && n >= 1
               && (not (varying i))
               && List.exists serial (toposort ~calls:Skip i) ->
            let bidx = replace bidx ~src:[ b; clamped i n ] in
            Some (l, where gate (replace l ~src:[ bidx ]) alt)
        | _ -> None)
    | _ -> None
  in
  let gated u = is Op.Load u && List.length (src u) = 3 in
  Pattern_matcher.v (fun () ->
      [
        rule (Upat.op ~name:"k" Op.Sink) (fun m ->
            let k = m "k" in
            let nodes = toposort ~calls:Skip k in
            (* Most kernels hold no gated load and skip the uniformity
               analysis. *)
            if not (List.exists gated nodes) then None
            else
              let varying = Uniform.varying k in
              let ungated u = if gated u then ungate varying u else None in
              match List.filter_map ungated nodes with
              | [] -> None
              | subs -> Some (substitute ~calls:Skip ~pass:Once k subs));
      ])

(* LLVM folds a float32 converted exactly from an integer and narrowed to
   bfloat16 into one conversion from the integer, through whatever float
   operations lie between them, and narrows a [zext] of an [i1], and an [or] or
   [and] of such [zext]s, to the [i1]. AMD's backend selects no conversion to
   bfloat16 from an [i1], and the compiler aborts. A conversion to or from
   bfloat16 is written on its bits, which leaves LLVM none to fold. *)
let hip_extra_matcher arch =
  Pattern_matcher.concat
    ([
       pm_narrow_uint;
       pm_wrap_signed;
       pm_defined_div_shift;
       create_non_native_float_pats (Dtype.Bfloat16 :: Dtype.fp8s);
       pm_manual_bf16_cast;
     ]
    @ (if String.starts_with ~prefix:"gfx12" arch then [ pm_select_gated_loads ]
       else [])
    @
    if amd_fp8s arch = [] then []
    else
      [ Tc.pm_wmma_fp8 (if is_cdna arch then Dtype.Uint64 else Dtype.Uint32) ])

let hip_vector_prefix l (dt, count) =
  let vec = render_dtype l dt ~sz:count ~addrspace:(Some Dtype.Reg)
  and scal = render_scalar l dt in
  let names = List.take count lane_names in
  let elems = String.concat ", " names in
  let params = String.concat ", " (List.map (fun x -> scal ^ " " ^ x) names) in
  strf
    "typedef %s %s __attribute__((ext_vector_type(%d)));\n\
     static inline __attribute__((device)) %s make_%s(%s) { return { %s }; }"
    scal vec count vec vec params elems

(* The suffix of each type in a tensor core builtin's name, which {!hip_wmma}
   changes at CDNA's sizes. *)
let wmma_types arch =
  let fp8 d =
    let k = fp8_kind d in
    (if is_cdna arch then "_" else "") ^ k ^ "_" ^ k
  in
  Dtype.[ (Bfloat16, "bf16"); (Float32, "f32"); (Float16, "f16") ]
  @ List.map (fun d -> (d, fp8 d)) Dtype.fp8s

(* The builtin of a product of tensor cores, under its name. A CDNA product
   renames its input types in [types] for the products after it too, as each of
   its sizes names them. *)
let hip_wmma arch ~rdna4 types (name, (n, m, k), dtype_in, dtype_out, _) =
  let tm dt =
    match List.assoc_opt dt !types with
    | Some s -> s
    | None ->
        invalid_arg (Format.asprintf "no tensor core takes %a" Dtype.pp dt)
  in
  if is_cdna arch then (
    (match (n, m, k) with
    | 16, 16, 16 -> types := (Dtype.Bfloat16, "bf16_1k") :: !types
    | 16, 16, 32 ->
        types := (Dtype.Bfloat16, "_bf16") :: (Dtype.Float16, "_f16") :: !types
    | 16, 16, 128 ->
        types :=
          (Dtype.Fp8e4m3, "_f8f6f4") :: (Dtype.Fp8e5m2, "_f8f6f4") :: !types
    | _ -> ());
    strf "#define __%s __builtin_amdgcn_mfma_%sf32_%dx%dx%d%s" name
      (if k = 128 then "scale_" else "")
      n m k (tm dtype_in))
  else if Dtype.equal dtype_out Dtype.Int32 then
    (* RDNA 4 takes 8 int8 values per lane in 2 registers, RDNA 3 16 in 4. *)
    let regs = if rdna4 then 2 else 4 in
    String.concat "\n"
      [
        strf "typedef int wmma_int%d __attribute__((ext_vector_type(%d)));" regs
          regs;
        strf
          "static inline __attribute__((device)) int8 __%s(signed_char%d a, \
           signed_char%d b, int8 c) {"
          name (regs * 4) (regs * 4);
        strf
          "  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32%s(true, \
           __builtin_bit_cast(wmma_int%d, a),"
          (if rdna4 then "_gfx12" else "")
          regs;
        strf "    true, __builtin_bit_cast(wmma_int%d, b), c, false);" regs;
        "}";
      ]
  else if rdna4 then
    strf "#define __%s __builtin_amdgcn_wmma_%s_16x16x16_%s_w32_gfx12" name
      (tm dtype_out) (tm dtype_in)
  else if Dtype.equal dtype_out Dtype.Float32 then
    strf "#define __%s __builtin_amdgcn_wmma_f32_16x16x16_%s_w32" name
      (if Dtype.equal dtype_in Dtype.Float16 then "f16" else "bf16")
  else
    (* RDNA 3's product into halves holds its sum's 8 halves at the even lanes
       of 16, the low half of each register. *)
    String.concat "\n"
      [
        strf
          "static inline __attribute__((device)) half8 __%s(half16 a, half16 \
           b, half8 c) {"
          name;
        "  half16 c_frag = {}; half8 d; for (int n = 0; n < 8; n++) { \
         c_frag[n*2] = c[n]; }";
        "  c_frag = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a, b, c_frag, \
         false);";
        "  for (int n = 0; n < 8; n++) { d[n] = c_frag[n*2]; } return d;";
        "}";
      ]

(* [f32_to_fp8], which converts a float32 to the 8-bit float of [arch] whose
   {!fp8_index} it is given. The hardware sees a value it rounds without
   overflow, an infinity of a format that has one, or a NaN. The fnuz formats
   saturate a finite value, and the converter makes an infinity their NaN. On an
   OCP GPU, e4m3, which has no infinity, saturates every value but NaN, an
   infinity included, and e5m2 gives the infinity of its sign from 61440, the
   tie to even past its greatest finite value, 57344. *)
let f32_to_fp8 arch =
  let fp8_max =
    match amd_fp8s arch with
    | dt :: _ -> Format.asprintf "%a" Dtype.pp_const (Dtype.max dt)
    | [] -> invalid_arg (strf "%S has no 8-bit float" arch)
  in
  let clamp =
    if amd_fp8s arch = Dtype.fp8_fnuz then
      strf
        "  v = \
         (((*(unsigned*)&v)&0x7F800000)!=0x7F800000)?__builtin_amdgcn_fmed3f(v,is_bf8?57344.0f:%sf,is_bf8?-57344.0f:-%sf) \
         : v;"
        fp8_max fp8_max
    else
      strf
        "  v = v!=v ? v : \
         is_bf8?(__builtin_fabsf(v)>=61440.0f?__builtin_copysignf(__builtin_inff(),v):__builtin_amdgcn_fmed3f(v,57344.0f,-57344.0f)) \
         : __builtin_amdgcn_fmed3f(v,%sf,-%sf);"
        fp8_max fp8_max
  in
  String.concat "\n"
    [
      "static inline __attribute__((device)) unsigned char f32_to_fp8(float v, \
       int is_bf8) {";
      clamp;
      "  return (unsigned \
       char)(is_bf8?__builtin_amdgcn_cvt_pk_bf8_f32(v,v,0,false):__builtin_amdgcn_cvt_pk_fp8_f32(v,v,0,false));";
      "}";
    ]

let hip_kernel arch ~rdna4 ?(prefix = []) l ~name kernel bufs uops =
  let used = uops_to_dtypes uops in
  let uses p = List.exists (fun (dt, _) -> p dt) used in
  let is_fp8 dt = Dtype.mem dt Dtype.fp8s in
  (* A conversion of an infinite or NaN constant, which may read [INFINITY] or
     [NAN]. *)
  let non_finite u =
    is Op.Cast u
    && is Op.Const (nth u 0)
    &&
    match cval (nth u 0) with
    | `Float v -> not (Float.is_finite v)
    | _ -> false
  in
  (* A conversion {!fp8_rewrite} may write as a call of [f32_to_fp8]. *)
  let to_fp8 u =
    is Op.Cast u
    && is_fp8 (dtype u)
    && (Dtype.equal (dtype (nth u 0)) Dtype.Float32 || is Op.Const (nth u 0))
  in
  let specials = List.exists (is Op.Special) uops in
  let ockl =
    if not specials then []
    else
      List.map
        (fun n -> (strf "__ockl_get_%s" n, "unsigned int", "size_t", "const"))
        [ "local_id"; "group_id"; "local_size" ]
  in
  let ocml_function (o, dt) =
    match List.assoc_opt o ocml_functions with
    | Some (n, attr) when Dtype.mem dt Dtype.[ Float16; Float32; Float64 ] ->
        Some
          ( strf "__ocml_%s_f%d" n (Dtype.bitsize dt),
            render_dtype l dt,
            render_dtype l dt,
            attr )
    | _ -> None
  in
  let declared =
    List.filter_map ocml_function
      (dedup (List.map (fun u -> (op u, dtype u)) uops))
  in
  let declare (meth, dti, dto, attr) =
    strf "extern \"C\" __attribute__((device%s)) %s %s(%s);"
      (if attr = "" then "" else ", " ^ attr)
      dto meth dti
  in
  let types = ref (wmma_types arch) in
  let defines =
    List.concat
      [
        (if List.exists non_finite uops then
           [
             "#define INFINITY (__builtin_inff())";
             "#define NAN (__builtin_nanf(\"\"))";
           ]
         else []);
        (if specials then [ "typedef long unsigned int size_t;" ] else []);
        (if uses (Dtype.equal Dtype.Float16) then [ "#define half _Float16" ]
         else []);
        (if uses is_fp8 then
           [
             "typedef unsigned char hip_bf8;"; "typedef unsigned char hip_fp8;";
           ]
         else []);
        (if List.exists to_fp8 uops then [ f32_to_fp8 arch ] else []);
        List.map declare (ockl @ declared);
        List.map (hip_vector_prefix l)
          (List.filter (fun (_, count) -> count > 1) used);
        List.map (hip_wmma arch ~rdna4 types) (wmma_args uops);
      ]
  in
  (* Its own definitions first, then the functions it calls. *)
  render_kernel l ~prefix:(defines @ prefix) ~name kernel bufs uops

let hip_with compiler (target : Helpers.Target.t) =
  let arch = target.arch in
  let tensor_cores = Tc.amd arch and lang = hip_lang arch in
  let rdna4 = List.equal Tc.equal tensor_cores Tc.amd_rdna4 in
  let native dt =
    (not (Dtype.mem dt Dtype.fp8s)) || Dtype.mem dt (amd_fp8s arch)
  in
  (* __builtin_fmaf16 is LLVM's fma of halves, V_FMA_F16 on every GPU here: "D =
     S0 * S1 + S2", fused (RDNA4 ISA). *)
  let fma dt = Dtype.mem dt Dtype.[ Float16; Float32; Float64 ] in
  (* A wave holds 64 threads on gfx9 and 32 from gfx10, which HIP compiles for
     by default ("AMD devices return 64 for gfx9 and 32 for gfx10 and above",
     HIP's [warpSize]). *)
  let simd_threads =
    if String.starts_with ~prefix:"gfx9" arch then 64 else 32
  in
  (* A workgroup holds at most 1024 threads ("Maximum number of threads per
     block", HIP's hardware features). *)
  let local_threads_max = 1024 in
  (* Only gfx12 needs the launch's limit, though gfx11 reports the same. *)
  let global_max = [ 2147483647; 65535; 65535 ] in
  Renderer.v ~name:"HIPRenderer" ~half8:true ~shared_max:65536
    ~local_threads_max ~simd_threads ~global_max
    ~global_prod_max:[ 0xFFFFFFFF; 0xFFFFFFFF; 0xFFFFFFFF ]
    ~tensor_cores ~extra_matcher:(hip_extra_matcher arch)
    ~code_for_op:lang.code_for_op ~native ~fma
    ~render:(render (hip_kernel arch ~rdna4) lang)
    ~compiler:(compiler arch) target

let hip target = hip_with Compiler_amd.hip target

(* Renderers for tests *)

(* A compiler that returns the source it is given. *)
let source = Renderer.Compiler.v Fun.id
let cuda_sync target = cuda_renderer ~sync:true (fun () -> source) target

let without_compiler (target : Helpers.Target.t) =
  match target.renderer with
  | "CLANG" -> Renderer.with_compiler source (clang target)
  | "METAL" -> metal_with (fun () -> source) target
  | "CUDA" -> cuda_renderer ~sync:false (fun () -> source) target
  | "HIP" -> hip_with (fun _ -> source) target
  | r -> invalid_arg (strf "no renderer named %s" r)
