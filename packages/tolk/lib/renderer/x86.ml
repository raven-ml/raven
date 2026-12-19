(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf
let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

(* Instructions

   https://www.felixcloutier.com/x86/ has a page for each, in this notation. *)

type place = Reg | Rm | Vvvv | Low | Is4 | Rax
type size = Whole | Short | Arith | Count

type operand =
  | R of int * place
  | V of int * place
  | M of int
  | Imm of int * size
  | Target

type prefix =
  | Legacy of int
  | Vex of { pp : int; map : int; w : bool; l : bool }

type row = {
  name : string;
  mnemonic : string;
  operands : operand list;
  tied : bool;
  prefix : prefix;
  opcode : int;
  digit : int;
}

let kind_name = function
  | R (w, _) -> strf "r%d" w
  | V (128, _) -> "xmm"
  | V _ -> "ymm"
  | M 0 -> "m"
  | M w -> strf "m%d" w
  | Imm (w, _) -> strf "imm%d" w
  | Target -> "rel32"

let row ~tied ~digit prefix mnemonic opcode operands =
  let name =
    match operands with
    | [] -> mnemonic
    | _ -> mnemonic ^ " " ^ String.concat ", " (List.map kind_name operands)
  in
  { name; mnemonic; operands; tied; prefix; opcode; digit }

(* An instruction without VEX, on operands of its first operand's width. *)
let legacy ?(tied = false) ?(digit = 0) mnemonic opcode operands =
  let size = match operands with (R (w, _) | M w) :: _ -> w | _ -> 32 in
  row ~tied ~digit (Legacy size) mnemonic opcode operands

(* VEX's [pp], the prefix it stands for, and its [mmmmm], the opcode's map. *)
let np = 0
let p66 = 1
let pf3 = 2
let pf2 = 3
let m0f = 1
let m0f38 = 2
let m0f3a = 3

(* [w] tells instructions on vectors apart; general registers set it by their
   width. *)
let vex ?(tied = false) ?(digit = 0) ?(pp = p66) ?(map = m0f) ?(w = false)
    mnemonic opcode operands =
  let w =
    w || List.exists (function R (64, _) -> true | _ -> false) operands
  in
  let l = List.exists (function V (256, _) -> true | _ -> false) operands in
  row ~tied ~digit (Vex { pp; map; w; l }) mnemonic opcode operands

(* A family is the rows of one instruction, each under what tells it apart: a
   width in bits, a condition. A key it lacks has no instruction here. *)
let family keys row = List.map (fun k -> (k, row k)) keys
let pairs xs ys = List.concat_map (fun x -> List.map (fun y -> (x, y)) ys) xs
let words = [ 32; 64 ]
let widths = [ 8; 16; 32; 64 ]
let vectors = [ 128; 256 ]

(* General registers. Operands of 8 bits have the opcode before the one of the
   other widths. *)

let sized w opcode = if w = 8 then opcode - 1 else opcode
let imm w size = Imm (min w 32, size)
let mov = family words (fun w -> legacy "mov" 0x89 [ R (w, Rm); R (w, Reg) ])
let load = family words (fun w -> legacy "mov" 0x8b [ R (w, Reg); M w ])

let store =
  family widths (fun w -> legacy "mov" (sized w 0x89) [ M w; R (w, Reg) ])

let store_imm =
  family widths (fun w -> legacy "mov" (sized w 0xc7) [ M w; imm w Whole ])

let mov_imm32 = legacy "mov" 0xb8 [ R (32, Low); Imm (32, Whole) ]
let mov_imm64 = legacy "mov" 0xc7 [ R (64, Rm); Imm (32, Whole) ]
let movabs = legacy "movabs" 0xb8 [ R (64, Low); Imm (64, Whole) ]
let lea = legacy "lea" 0x8d [ R (64, Reg); M 0 ]

let movzx =
  family [ 8; 16 ] (fun w ->
      legacy "movzx" (sized w 0x0fb7) [ R (32, Reg); R (w, Rm) ])

let load_zx =
  family [ 8; 16 ] (fun w ->
      legacy "movzx" (sized w 0x0fb7) [ R (32, Reg); M w ])

(* By the width written, then the one read. *)
let movsx =
  family
    (pairs words [ 8; 16 ])
    (fun (d, w) -> legacy "movsx" (sized w 0x0fbf) [ R (d, Reg); R (w, Rm) ])

let movsxd = legacy "movsxd" 0x63 [ R (64, Reg); R (32, Rm) ]

(* The operations of arithmetic are one instruction, told by a digit. *)
let arith ?(tied = true) ?(widths = words) mnemonic digit =
  family widths (fun w ->
      let opcode = sized w ((digit lsl 3) lor 1) in
      legacy ~tied mnemonic opcode [ R (w, Rm); R (w, Reg) ])

let arith_imm ?(tied = true) ?(widths = words) mnemonic digit =
  family widths (fun w ->
      legacy ~tied ~digit mnemonic (sized w 0x81) [ R (w, Rm); imm w Arith ])

let add = arith "add" 0
let add_imm = arith_imm "add" 0
let or_ = arith "or" 1
let or_imm = arith_imm "or" 1
let and_ = arith "and" 4
let and_imm = arith_imm "and" 4
let sub = arith "sub" 5
let sub_imm = arith_imm "sub" 5
let xor = arith "xor" 6
let xor_imm = arith_imm "xor" 6
let cmp = arith ~tied:false ~widths "cmp" 7
let cmp_imm = arith_imm ~tied:false ~widths "cmp" 7

let imul =
  family words (fun w ->
      legacy ~tied:true "imul" 0x0faf [ R (w, Reg); R (w, Rm) ])

let imul_imm =
  family words (fun w ->
      legacy "imul" 0x69 [ R (w, Reg); R (w, Rm); Imm (32, Short) ])

let neg =
  family words (fun w -> legacy ~tied:true ~digit:3 "neg" 0xf7 [ R (w, Rm) ])

(* The dividend is in rdx and rax. The quotient replaces rax and the remainder
   rdx, where the divisor cannot stand. *)
let divide mnemonic digit =
  family words (fun w ->
      legacy ~tied:true ~digit mnemonic 0xf7 [ R (w, Rax); R (w, Rm) ])

let div = divide "div" 6
let idiv = divide "idiv" 7

let shift_imm widths mnemonic digit =
  family widths (fun w ->
      legacy ~tied:true ~digit mnemonic (sized w 0xc1)
        [ R (w, Rm); Imm (8, Count) ])

let shl_imm = shift_imm words "shl" 4
let shr_imm = shift_imm widths "shr" 5
let sar_imm = shift_imm widths "sar" 7

let shift mnemonic pp =
  family words (fun w ->
      vex ~pp ~map:m0f38 mnemonic 0xf7 [ R (w, Reg); R (w, Rm); R (w, Vvvv) ])

let shlx = shift "shlx" p66
let sarx = shift "sarx" pf3
let shrx = shift "shrx" pf2

(* A condition on the flags of a compare: less unsigned, equal, different, less
   signed, and not less signed. *)
type condition = B | E | Ne | L | Ge

let condition = function
  | B -> ("b", 0x2)
  | E -> ("e", 0x4)
  | Ne -> ("ne", 0x5)
  | L -> ("l", 0xc)
  | Ge -> ("ge", 0xd)

let set =
  family [ B; E; Ne; L ] (fun c ->
      let name, code = condition c in
      legacy ("set" ^ name) (0x0f90 + code) [ R (8, Rm) ])

let cmov =
  family
    (pairs [ B; E; Ne; L ] words)
    (fun (c, w) ->
      let name, code = condition c in
      legacy ~tied:true ("cmov" ^ name) (0x0f40 + code)
        [ R (w, Reg); R (w, Rm) ])

let jump =
  family [ B; E; Ne; L; Ge ] (fun c ->
      let name, code = condition c in
      legacy ("j" ^ name) (0x0f80 + code) [ Target ])

let jmp = legacy "jmp" 0xe9 [ Target ]
let ret = legacy "ret" 0xc3 []
let vzeroupper = vex ~pp:np "vzeroupper" 0x77 []

(* Vector registers, by the bits an instruction moves or computes. *)

let rm v = [ V (v, Reg); V (v, Rm) ]
let rvm v = [ V (v, Reg); V (v, Vvvv); V (v, Rm) ]
let imm8 = Imm (8, Whole)

(* Moves of one element of 32 or 64 bits, or of a vector. *)
let moves = [ 32; 64; 128; 256 ]

let move bits =
  match bits with
  | 32 -> ("vmovss", pf3)
  | 64 -> ("vmovsd", pf2)
  | _ -> ("vmovups", np)

let vload =
  family moves (fun bits ->
      let mnemonic, pp = move bits in
      vex ~pp mnemonic 0x10 [ V (max bits 128, Reg); M bits ])

let vstore =
  family moves (fun bits ->
      let mnemonic, pp = move bits in
      vex ~pp mnemonic 0x11 [ M bits; V (max bits 128, Reg) ])

let vmov = vex ~pp:np "vmovups" 0x10 (rm 256)
let gpr_move w = if w = 32 then "vmovd" else "vmovq"

let vmov_of_gpr =
  family words (fun w -> vex (gpr_move w) 0x6e [ V (128, Reg); R (w, Rm) ])

let gpr_of_vmov =
  family words (fun w -> vex (gpr_move w) 0x7e [ R (w, Rm); V (128, Reg) ])

(* Floats, by the bits of an element and those computed: [(32, 32)] is one
   float32 and [(32, 256)] eight of them. *)

let float_types = pairs [ 32 ] [ 32; 128; 256 ] @ pairs [ 64 ] [ 64; 128; 256 ]
let scalar (elt, bits) = elt = bits
let width (_, bits) = max bits 128

let typed mnemonic ((elt, _) as t) =
  let lanes = if scalar t then "s" else "p" in
  let elt = if elt = 32 then "s" else "d" in
  mnemonic ^ lanes ^ elt

let float_pp = function 32, 32 -> pf3 | 64, 64 -> pf2 | 32, _ -> np | _ -> p66

let floats mnemonic opcode =
  family float_types (fun t ->
      vex ~pp:(float_pp t) (typed mnemonic t) opcode (rvm (width t)))

(* [vmin d, a, b] is [a < b ? a : b] and [vmax d, a, b] is [b < a ? a : b], so
   on a NaN, and on zeros of two signs, both give [b]. *)
let vadd = floats "vadd" 0x58
let vmul = floats "vmul" 0x59
let vsub = floats "vsub" 0x5c
let vmin = floats "vmin" 0x5d
let vdiv = floats "vdiv" 0x5e
let vmax = floats "vmax" 0x5f

(* On one element these take the rest of the register from a second operand. *)
let unary t = if scalar t then rvm 128 else rm (width t)

let vsqrt =
  family float_types (fun t ->
      vex ~pp:(float_pp t) (typed "vsqrt" t) 0x51 (unary t))

let vround =
  family float_types (fun ((elt, _) as t) ->
      let opcode = if elt = 32 then 0x08 else 0x09 in
      let opcode = if scalar t then opcode + 2 else opcode in
      vex ~map:m0f3a (typed "vround" t) opcode (unary t @ [ imm8 ]))

let vcmp =
  family float_types (fun t ->
      vex ~pp:(float_pp t) (typed "vcmp" t) 0xc2 (rvm (width t) @ [ imm8 ]))

let fma mnemonic opcode =
  family float_types (fun ((elt, _) as t) ->
      let opcode = if scalar t then opcode + 1 else opcode in
      vex ~tied:true ~map:m0f38 ~w:(elt = 64) (typed mnemonic t) opcode
        (rvm (width t)))

(* [d, a, b]: [d = a * d + b], and [d = a * b + d]. *)
let vfmadd213 = fma "vfmadd213" 0xa8
let vfmadd231 = fma "vfmadd231" 0xb8

(* Conversions. Those between a general register and a float take the float's
   width, then the register's. *)

let vcvtss2sd = vex ~pp:pf3 "vcvtss2sd" 0x5a (rvm 128)
let vcvtsd2ss = vex ~pp:pf2 "vcvtsd2ss" 0x5a (rvm 128)
let widen v = [ V (v, Reg); V (128, Rm) ]
let narrow v = [ V (128, Reg); V (v, Rm) ]
let vcvtps2pd = family vectors (fun v -> vex ~pp:np "vcvtps2pd" 0x5a (widen v))
let vcvtpd2ps = family vectors (fun v -> vex "vcvtpd2ps" 0x5a (narrow v))

let vcvtph2ps =
  family vectors (fun v -> vex ~map:m0f38 "vcvtph2ps" 0x13 (widen v))

let vcvtps2ph =
  family vectors (fun v ->
      vex ~map:m0f3a "vcvtps2ph" 0x1d [ V (128, Rm); V (v, Reg); imm8 ])

let vcvtdq2ps = family vectors (fun v -> vex ~pp:np "vcvtdq2ps" 0x5b (rm v))
let vcvtdq2pd = family vectors (fun v -> vex ~pp:pf3 "vcvtdq2pd" 0xe6 (widen v))
let vcvttps2dq = family vectors (fun v -> vex ~pp:pf3 "vcvttps2dq" 0x5b (rm v))
let vcvttpd2dq = family vectors (fun v -> vex "vcvttpd2dq" 0xe6 (narrow v))

let vcvtsi2 =
  family (pairs words words) (fun (elt, w) ->
      let t = (elt, elt) in
      vex ~pp:(float_pp t) (typed "vcvtsi2" t) 0x2a
        [ V (128, Reg); V (128, Vvvv); R (w, Rm) ])

let vcvtt2si =
  family (pairs words words) (fun (elt, w) ->
      let t = (elt, elt) in
      vex ~pp:(float_pp t)
        (typed "vcvtt" t ^ "2si")
        0x2c
        [ R (w, Reg); V (128, Rm) ])

(* Integers, by the bits of an element and those of the vector. *)

let letter = function 8 -> "b" | 16 -> "w" | 32 -> "d" | _ -> "q"
let on_vectors row = family vectors (fun v -> row (rvm v))

(* A family with an opcode for each width of elements. *)
let by_element opcodes row =
  let of_element (elt, opcode) =
    family (pairs [ elt ] vectors) (fun (_, v) -> row elt opcode v)
  in
  List.concat_map of_element opcodes

let ints ?map mnemonic opcodes =
  by_element opcodes (fun elt opcode v ->
      vex ?map (mnemonic ^ letter elt) opcode (rvm v))

let vpadd = ints "vpadd" [ (8, 0xfc); (16, 0xfd); (32, 0xfe); (64, 0xd4) ]
let vpsub = ints "vpsub" [ (8, 0xf8); (16, 0xf9); (32, 0xfa); (64, 0xfb) ]
let vpmullw = on_vectors (vex "vpmullw" 0xd5)
let vpmulld = on_vectors (vex ~map:m0f38 "vpmulld" 0x40)
let vpmuludq = on_vectors (vex "vpmuludq" 0xf4)

(* The compares of 64-bit integers came later, in another map. *)
let vpcmpeq =
  ints "vpcmpeq" [ (8, 0x74); (16, 0x75); (32, 0x76) ]
  @ ints ~map:m0f38 "vpcmpeq" [ (64, 0x29) ]

let vpcmpgt =
  ints "vpcmpgt" [ (8, 0x64); (16, 0x65); (32, 0x66) ]
  @ ints ~map:m0f38 "vpcmpgt" [ (64, 0x37) ]

let vpand = on_vectors (vex "vpand" 0xdb)
let vpor = on_vectors (vex "vpor" 0xeb)
let vpxor = on_vectors (vex "vpxor" 0xef)

let vshift_imm mnemonic digit opcodes =
  by_element opcodes (fun elt opcode v ->
      vex ~digit (mnemonic ^ letter elt) opcode [ V (v, Vvvv); V (v, Rm); imm8 ])

(* Elements of 64 bits have no arithmetic shift. *)
let vpsrl_imm = vshift_imm "vpsrl" 2 [ (16, 0x71); (32, 0x72); (64, 0x73) ]
let vpsra_imm = vshift_imm "vpsra" 4 [ (16, 0x71); (32, 0x72) ]
let vpsll_imm = vshift_imm "vpsll" 6 [ (16, 0x71); (32, 0x72); (64, 0x73) ]

(* By a count for each element. *)
let vshift mnemonic opcode elts =
  family (pairs elts vectors) (fun (elt, v) ->
      vex ~map:m0f38 ~w:(elt = 64) (mnemonic ^ letter elt) opcode (rvm v))

let vpsrlv = vshift "vpsrlv" 0x45 [ 32; 64 ]
let vpsrav = vshift "vpsrav" 0x46 [ 32 ]
let vpsllv = vshift "vpsllv" 0x47 [ 32; 64 ]

(* [d, a, b, m] is [b] where [m]'s sign is set and [a] elsewhere, by 32 bits or
   by bytes. *)
let blend mnemonic opcode =
  family vectors (fun v ->
      vex ~map:m0f3a mnemonic opcode (rvm v @ [ V (v, Is4) ]))

let vblendvps = blend "vblendvps" 0x4a
let vpblendvb = blend "vpblendvb" 0x4c

(* Extensions, by the widths of the elements read and written. *)
let extend mnemonic opcode =
  let elts = [ (8, 16); (8, 32); (8, 64); (16, 32); (16, 64); (32, 64) ] in
  by_element
    (List.mapi (fun i elt -> (elt, opcode + i)) elts)
    (fun (elt, elt') opcode v ->
      vex ~map:m0f38 (mnemonic ^ letter elt ^ letter elt') opcode (widen v))

let vpmovsx = extend "vpmovsx" 0x20
let vpmovzx = extend "vpmovzx" 0x30

(* Narrowing, with saturation, of two vectors into one. *)
let vpacksswb = on_vectors (vex "vpacksswb" 0x63)
let vpackuswb = on_vectors (vex "vpackuswb" 0x67)
let vpackssdw = on_vectors (vex "vpackssdw" 0x6b)
let vpackusdw = on_vectors (vex ~map:m0f38 "vpackusdw" 0x2b)

(* Lanes *)

let broadcast src =
  by_element
    [ (8, 0x78); (16, 0x79); (32, 0x58); (64, 0x59) ]
    (fun elt opcode v ->
      vex ~map:m0f38 ("vpbroadcast" ^ letter elt) opcode [ V (v, Reg); src elt ])

let vpbroadcast = broadcast (fun _ -> V (128, Rm))
let load_broadcast = broadcast (fun elt -> M elt)
let gpr_of elt place = R (max elt 32, place)

(* Words have instructions of their own, in the first map. *)
let vpextr =
  family widths (fun elt ->
      let mnemonic = "vpextr" ^ letter elt in
      if elt = 16 then vex mnemonic 0xc5 [ gpr_of elt Reg; V (128, Rm); imm8 ]
      else
        let opcode = if elt = 8 then 0x14 else 0x16 in
        vex ~map:m0f3a mnemonic opcode [ gpr_of elt Rm; V (128, Reg); imm8 ])

let vpinsr =
  family widths (fun elt ->
      let map = if elt = 16 then m0f else m0f3a in
      let opcode = match elt with 8 -> 0x20 | 16 -> 0xc4 | _ -> 0x22 in
      vex ~map
        ("vpinsr" ^ letter elt)
        opcode
        [ V (128, Reg); V (128, Vvvv); gpr_of elt Rm; imm8 ])

let vinsertps = vex ~map:m0f3a "vinsertps" 0x21 (rvm 128 @ [ imm8 ])
let vpsrldq = vex ~digit:3 "vpsrldq" 0x73 [ V (128, Vvvv); V (128, Rm); imm8 ]

let vextracti128 =
  vex ~map:m0f3a "vextracti128" 0x39 [ V (128, Rm); V (256, Reg); imm8 ]

let vinserti128 =
  vex ~map:m0f3a "vinserti128" 0x38
    [ V (256, Reg); V (256, Vvvv); V (128, Rm); imm8 ]

(* The instructions below, but vpermq, act on each 16 bytes apart. *)
let unpack mnemonic opcodes =
  let pair = function 8 -> "bw" | 16 -> "wd" | 32 -> "dq" | _ -> "qdq" in
  by_element opcodes (fun elt opcode v ->
      vex (mnemonic ^ pair elt) opcode (rvm v))

let vpunpckl =
  unpack "vpunpckl" [ (8, 0x60); (16, 0x61); (32, 0x62); (64, 0x6c) ]

let vpunpckh =
  unpack "vpunpckh" [ (8, 0x68); (16, 0x69); (32, 0x6a); (64, 0x6d) ]

let vpshufd = family vectors (fun v -> vex "vpshufd" 0x70 (rm v @ [ imm8 ]))

let vshufps =
  family vectors (fun v -> vex ~pp:np "vshufps" 0xc6 (rvm v @ [ imm8 ]))

let vpermq = vex ~map:m0f3a ~w:true "vpermq" 0x00 (rm 256 @ [ imm8 ])

(* Sums of products of neighbours, into 32 bits: four of unsigned by signed
   bytes, two of signed words. The mnemonics name EVEX's without [{vex}]. *)
let vpdpbusd = on_vectors (vex ~tied:true ~map:m0f38 "{vex} vpdpbusd" 0x50)
let vpdpwssd = on_vectors (vex ~tied:true ~map:m0f38 "{vex} vpdpwssd" 0x52)

let rows =
  let all families = List.concat_map (List.map snd) families in
  List.concat
    [
      all [ mov; load; store; store_imm; movzx; load_zx ];
      [ mov_imm32; mov_imm64; movabs; lea; movsxd ];
      all [ movsx ];
      all [ add; or_; and_; sub; xor; cmp ];
      all [ add_imm; or_imm; and_imm; sub_imm; xor_imm; cmp_imm ];
      all [ imul; imul_imm; neg; div; idiv ];
      all [ shl_imm; shr_imm; sar_imm; shlx; sarx; shrx ];
      all [ set; jump ];
      all [ cmov ];
      [ jmp; ret; vzeroupper ];
      all [ vload; vstore; vmov_of_gpr; gpr_of_vmov ];
      [ vmov ];
      all [ vadd; vsub; vmul; vdiv; vmin; vmax; vsqrt; vround; vcmp ];
      all [ vfmadd213; vfmadd231; vcvtsi2; vcvtt2si ];
      [ vcvtss2sd; vcvtsd2ss ];
      all [ vcvtps2pd; vcvtpd2ps; vcvtph2ps; vcvtps2ph ];
      all [ vcvtdq2ps; vcvtdq2pd; vcvttps2dq; vcvttpd2dq ];
      all [ vpadd; vpsub; vpcmpeq; vpcmpgt ];
      all [ vpmullw; vpmulld; vpmuludq; vpand; vpor; vpxor ];
      all [ vpsll_imm; vpsrl_imm; vpsra_imm; vpsllv; vpsrlv; vpsrav ];
      all [ vblendvps; vpblendvb ];
      all [ vpmovsx; vpmovzx ];
      all [ vpacksswb; vpackuswb; vpackssdw; vpackusdw ];
      all [ vpbroadcast; load_broadcast; vpunpckl; vpunpckh ];
      all [ vpextr; vpinsr; vpshufd; vshufps; vpdpbusd; vpdpwssd ];
      [ vinsertps; vpsrldq; vextracti128; vinserti128; vpermq ];
    ]

(* Listings *)

type address = { base : int; index : (int * int) option; disp : int }

type arg =
  | Register of int
  | Memory of address
  | Immediate of int64
  | Label of int

type line = Ins of row * arg list | Mark of int

let refuse row why = invalid_argf "%s: %s" row.name why
let refuse_kind row = refuse row "an argument is not of its operand's kind"

let check_arity row args =
  if List.compare_lengths row.operands args <> 0 then
    refuse row (strf "%d arguments" (List.length args))

(* Registers: the sixteen general ones, then the sixteen vector ones. *)

let file = 16 (* registers *)
let rsp = 4
let rbp = 5

let general row n =
  if 0 <= n && n < file then n
  else refuse row (strf "%d is no general register" n)

(* The number of [arg], the register [operand] takes, in its file. *)
let register row operand arg =
  match (operand, arg) with
  | R _, Register n -> general row n
  | V _, Register n when file <= n && n < 2 * file -> n - file
  | _ -> refuse_kind row

(* Instruction encoding *)

(* [v] as the signed integer of its low [bits]. *)
let immediate row bits v =
  if bits = 64 then v
  else
    (* An immediate of 32 bits is extended to the 64 of its instruction. *)
    let extended = bits = 32 && row.prefix = Legacy 64 in
    let least = Int64.(neg (shift_left 1L (bits - 1))) in
    let beyond = Int64.shift_left 1L (if extended then bits - 1 else bits) in
    if Int64.compare v least < 0 || Int64.compare v beyond >= 0 then
      refuse row (strf "%Ld does not fit %d bits" v bits);
    Int64.(shift_right (shift_left v (64 - bits)) (64 - bits))

let fits_byte v = -128 <= v && v <= 127
let is_int32 v = -0x8000_0000 <= v && v <= 0x7fff_ffff
let bit b = if b then 1 else 0

(* What ModRM's [rm] names. *)
type rm = Nothing | Direct of int | Address of address

let add_last b bits v =
  match bits with
  | 0 -> ()
  | 8 -> Buffer.add_int8 b (Int64.to_int v)
  | 16 -> Buffer.add_int16_le b (Int64.to_int v)
  | 32 -> Buffer.add_int32_le b (Int64.to_int32 v)
  | _ -> Buffer.add_int64_le b v

(* ModRM, and the SIB byte and displacement of an address. *)
let add_modrm b row reg rm =
  let modrm mode rm =
    Buffer.add_uint8 b ((mode lsl 6) lor ((reg land 7) lsl 3) lor (rm land 7))
  in
  match rm with
  | Nothing -> ()
  | Direct n -> modrm 0b11 n
  | Address { base; index; disp } -> (
      if not (is_int32 disp) then
        refuse row (strf "a displacement of %d does not fit 32 bits" disp);
      (* A base of rbp's low bits has no form without a displacement. *)
      let mode =
        if disp = 0 && base land 7 <> rbp then 0b00
        else if fits_byte disp then 0b01
        else 0b10
      in
      let sib scale index =
        modrm mode rsp;
        Buffer.add_uint8 b
          ((scale lsl 6) lor ((index land 7) lsl 3) lor (base land 7))
      in
      (match index with
      | None -> if base land 7 = rsp then sib 0 rsp else modrm mode base
      | Some (4, _) -> refuse row "rsp is no index"
      | Some (index, scale) ->
          let scale =
            match scale with
            | 1 -> 0
            | 2 -> 1
            | 4 -> 2
            | 8 -> 3
            | _ -> refuse row (strf "%d is no scale" scale)
          in
          sib scale index);
      match mode with
      | 0b00 -> ()
      | 0b01 -> Buffer.add_int8 b disp
      | _ -> Buffer.add_int32_le b (Int32.of_int disp))

(* Where the arguments of an instruction stand in its bytes. *)
type fields = {
  opcode : int;
  reg : int;
  rm : rm;
  vvvv : int;
  low : int; (* The register in the opcode. *)
  low_byte : bool; (* Whether one is the low byte of rsp, rbp, rsi or rdi. *)
  size : size;
  bits : int; (* The width of [last]. *)
  last : int64; (* What follows the address. *)
  target : int option; (* The label whose distance [last] stands for. *)
}

let place row f operand arg =
  match (operand, arg) with
  | M _, Memory a ->
      ignore (general row a.base);
      Option.iter (fun (i, _) -> ignore (general row i)) a.index;
      { f with rm = Address a }
  | Imm (bits, size), Immediate v ->
      { f with size; bits; last = immediate row bits v }
  | Target, Label l -> { f with bits = 32; target = Some l }
  | (R (w, place) | V (w, place)), _ -> (
      let n = register row operand arg in
      let f = if w = 8 && n >= rsp then { f with low_byte = true } else f in
      match place with
      | Reg -> { f with reg = n }
      | Rm -> { f with rm = Direct n }
      | Vvvv -> { f with vvvv = n }
      | Low -> { f with low = n }
      | Is4 -> { f with bits = 8; last = Int64.of_int (n lsl 4) }
      | Rax when n = 0 -> f
      | Rax -> refuse row "its first operand is rax")
  | (M _ | Imm _ | Target), _ -> refuse_kind row

(* The form an assembler gives an immediate, the shortest. *)
let shorten row f =
  let one_byte = f.bits > 8 && fits_byte (Int64.to_int f.last) in
  match (f.size, f.rm) with
  | (Short | Arith), _ when one_byte ->
      { f with opcode = f.opcode lor 2; bits = 8 }
  | Arith, Direct 0 ->
      let opcode = (row.digit lsl 3) lor 4 lor (f.opcode land 1) in
      { f with opcode; rm = Nothing }
  | Count, _ when Int64.equal f.last 1L ->
      { f with opcode = f.opcode lor 0x10; bits = 0 }
  | _ -> f

(* What stands before the opcode, with the fourth bits of the registers. *)
let add_prefix b prefix f =
  let r = f.reg lsr 3 in
  let x, b' =
    match f.rm with
    | Nothing -> (0, f.low lsr 3)
    | Direct n -> (0, n lsr 3)
    | Address { base; index = None; _ } -> (0, base lsr 3)
    | Address { base; index = Some (i, _); _ } -> (i lsr 3, base lsr 3)
  in
  match prefix with
  | Legacy size ->
      if size = 16 then Buffer.add_uint8 b 0x66;
      let rex = (bit (size = 64) lsl 3) lor (r lsl 2) lor (x lsl 1) lor b' in
      if rex <> 0 || f.low_byte then Buffer.add_uint8 b (0x40 lor rex)
  | Vex { pp; map; w; l } ->
      (* Registers stand inverted. *)
      let last = ((f.vvvv lxor 15) lsl 3) lor (bit l lsl 2) lor pp in
      let r = (r lxor 1) lsl 7 in
      if map = m0f && (not w) && x = 0 && b' = 0 then begin
        Buffer.add_uint8 b 0xc5;
        Buffer.add_uint8 b (r lor last)
      end
      else begin
        Buffer.add_uint8 b 0xc4;
        Buffer.add_uint8 b
          (r lor ((x lxor 1) lsl 6) lor ((b' lxor 1) lsl 5) lor map);
        Buffer.add_uint8 b ((bit w lsl 7) lor last)
      end

(* Adds an instruction, and gives the label it jumps to. *)
let encode b row args =
  check_arity row args;
  let unplaced =
    {
      opcode = row.opcode;
      reg = row.digit;
      rm = Nothing;
      vvvv = 0;
      low = 0;
      low_byte = false;
      size = Whole;
      bits = 0;
      last = 0L;
      target = None;
    }
  in
  let f =
    shorten row (List.fold_left2 (place row) unplaced row.operands args)
  in
  add_prefix b row.prefix f;
  if f.opcode > 0xff then Buffer.add_uint8 b (f.opcode lsr 8);
  Buffer.add_uint8 b (f.opcode land 0xff lor (f.low land 7));
  add_modrm b row f.reg f.rm;
  add_last b f.bits f.last;
  f.target

let assemble lines =
  let b = Buffer.create 4096 in
  let labels = Hashtbl.create 16 in
  let jumps = ref [] in
  let line = function
    | Mark l ->
        if Hashtbl.mem labels l then invalid_argf "label %d is placed twice" l;
        Hashtbl.add labels l (Buffer.length b)
    | Ins (row, args) ->
        let jump l = jumps := (Buffer.length b, l) :: !jumps in
        Option.iter jump (encode b row args)
  in
  List.iter line lines;
  (* A jump's distance, from its end, is its last four bytes. *)
  let code = Buffer.to_bytes b in
  let patch (after, l) =
    match Hashtbl.find_opt labels l with
    | None -> invalid_argf "label %d is not placed" l
    | Some target ->
        Bytes.set_int32_le code (after - 4) (Int32.of_int (target - after))
  in
  List.iter patch !jumps;
  Bytes.unsafe_to_string code

(* Printing *)

let gpr_names = [| "ax"; "cx"; "dx"; "bx"; "sp"; "bp"; "si"; "di" |]

let gpr_name w n =
  if n >= 8 then
    let suffix = match w with 8 -> "b" | 16 -> "w" | 32 -> "d" | _ -> "" in
    "r" ^ string_of_int n ^ suffix
  else
    let name = gpr_names.(n) in
    match w with
    | 8 when n < rsp -> String.sub name 0 1 ^ "l"
    | 8 -> name ^ "l"
    | 16 -> name
    | 32 -> "e" ^ name
    | _ -> "r" ^ name

let memory_size = function
  | 0 -> ""
  | 8 -> "byte ptr "
  | 16 -> "word ptr "
  | 32 -> "dword ptr "
  | 64 -> "qword ptr "
  | 128 -> "xmmword ptr "
  | _ -> "ymmword ptr "

let add_address b row { base; index; disp } =
  let add = Buffer.add_string b in
  let name n = gpr_name 64 (general row n) in
  add "[";
  add (name base);
  Option.iter
    (fun (index, scale) ->
      add " + ";
      if scale <> 1 then add (string_of_int scale ^ "*");
      add (name index))
    index;
  if disp <> 0 then begin
    add (if disp < 0 then " - " else " + ");
    add (string_of_int (abs disp))
  end;
  add "]"

let label_name l = ".L" ^ string_of_int l

let add_arg b row operand arg =
  let add = Buffer.add_string b in
  match (operand, arg) with
  | R (w, _), _ -> add (gpr_name w (register row operand arg))
  | V (w, _), _ ->
      add (if w = 128 then "xmm" else "ymm");
      add (string_of_int (register row operand arg))
  | M w, Memory a ->
      add (memory_size w);
      add_address b row a
  | Imm _, Immediate v -> add (Int64.to_string v)
  | Target, Label l -> add (label_name l)
  | (M _ | Imm _ | Target), _ -> refuse_kind row

let margin = String.make 8 ' '

let add_line b = function
  | Mark l ->
      Buffer.add_string b (label_name l);
      Buffer.add_string b ":\n"
  | Ins (row, args) ->
      check_arity row args;
      Buffer.add_string b margin;
      Buffer.add_string b row.mnemonic;
      let column = String.length row.mnemonic in
      List.iteri
        (fun i (operand, arg) ->
          (* Operands start at a column of their own after short mnemonics. *)
          if i > 0 then Buffer.add_string b ", "
          else Buffer.add_string b (String.make (max 1 (8 - column)) ' ');
          add_arg b row operand arg)
        (List.combine row.operands args);
      Buffer.add_char b '\n'

let print lines =
  let b = Buffer.create 4096 in
  List.iter (add_line b) lines;
  Buffer.contents b
