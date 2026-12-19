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

type source = { bits : int; commutes : bool }

type row = {
  name : string;
  mnemonic : string;
  operands : operand list;
  tied : bool;
  prefix : prefix;
  opcode : int;
  digit : int;
  reads : source option;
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
  { name; mnemonic; operands; tied; prefix; opcode; digit; reads = None }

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

(* [row], whose register in ModRM's [rm] may be [bits] of memory instead. *)
let reading ?(commutes = false) bits row =
  { row with reads = Some { bits; commutes } }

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

let shift_imm mnemonic digit =
  family words (fun w ->
      legacy ~tied:true ~digit mnemonic 0xc1 [ R (w, Rm); Imm (8, Count) ])

let shl_imm = shift_imm "shl" 4
let shr_imm = shift_imm "shr" 5
let sar_imm = shift_imm "sar" 7

let shift mnemonic pp =
  family words (fun w ->
      vex ~pp ~map:m0f38 mnemonic 0xf7 [ R (w, Reg); R (w, Rm); R (w, Vvvv) ])

let shlx = shift "shlx" p66
let sarx = shift "sarx" pf3
let shrx = shift "shrx" pf2

(* A rotation right. *)
let rorx =
  family words (fun w ->
      vex ~pp:pf2 ~map:m0f3a "rorx" 0xf0
        [ R (w, Reg); R (w, Rm); Imm (8, Whole) ])

(* A condition on the flags of a compare: less unsigned, equal, different, less
   signed, and the two not less. *)
type condition = B | E | Ne | L | Ae | Ge

let opposite = function
  | B -> Ae
  | Ae -> B
  | E -> Ne
  | Ne -> E
  | L -> Ge
  | Ge -> L

let condition = function
  | B -> ("b", 0x2)
  | Ae -> ("ae", 0x3)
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
    (pairs [ B; Ae; E; Ne; L; Ge ] words)
    (fun (c, w) ->
      let name, code = condition c in
      legacy ~tied:true ("cmov" ^ name) (0x0f40 + code)
        [ R (w, Reg); R (w, Rm) ])

let jump =
  family [ B; E; Ne; L; Ge ] (fun c ->
      let name, code = condition c in
      legacy ("j" ^ name) (0x0f80 + code) [ Target ])

(* The function called may write rax, where its address is. *)
let call = row ~tied:true ~digit:2 (Legacy 32) "call" 0xff [ R (64, Rm) ]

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

let floats ?commutes mnemonic opcode =
  family float_types (fun t ->
      vex ~pp:(float_pp t) (typed mnemonic t) opcode (rvm (width t))
      |> reading ?commutes (snd t))

let vadd = floats ~commutes:true "vadd" 0x58
let vmul = floats ~commutes:true "vmul" 0x59
let vsub = floats "vsub" 0x5c
let vdiv = floats "vdiv" 0x5e

(* [d, a, b] is [a] where it is below [b], or above it, and [b] elsewhere, on a
   NaN and on two zeros too. *)
let vmin = floats "vmin" 0x5d
let vmax = floats "vmax" 0x5f

(* On one element these take the rest of the register from a second operand. *)
let unary t = if scalar t then rvm 128 else rm (width t)

let vsqrt =
  family float_types (fun t ->
      vex ~pp:(float_pp t) (typed "vsqrt" t) 0x51 (unary t) |> reading (snd t))

let vround =
  family float_types (fun ((elt, _) as t) ->
      let opcode = if elt = 32 then 0x08 else 0x09 in
      let opcode = if scalar t then opcode + 2 else opcode in
      vex ~map:m0f3a (typed "vround" t) opcode (unary t @ [ imm8 ])
      |> reading (snd t))

let vcmp =
  family float_types (fun t ->
      vex ~pp:(float_pp t) (typed "vcmp" t) 0xc2 (rvm (width t) @ [ imm8 ])
      |> reading (snd t))

let fused ?commutes mnemonic opcode =
  family float_types (fun ((elt, _) as t) ->
      let opcode = if scalar t then opcode + 1 else opcode in
      vex ~tied:true ~map:m0f38 ~w:(elt = 64) (typed mnemonic t) opcode
        (rvm (width t))
      |> reading ?commutes (snd t))

(* [d, a, b]: [d = a * b + d], and [d = a * d + b]. *)
let vfmadd231 = fused ~commutes:true "vfmadd231" 0xb8
let vfmadd213 = fused "vfmadd213" 0xa8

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
  family words (fun elt ->
      let t = (elt, elt) in
      vex ~pp:(float_pp t) (typed "vcvtsi2" t) 0x2a
        [ V (128, Reg); V (128, Vvvv); R (64, Rm) ])

let vcvtt2si =
  family (pairs words words) (fun (elt, w) ->
      let t = (elt, elt) in
      vex ~pp:(float_pp t)
        (typed "vcvtt" t ^ "2si")
        0x2c
        [ R (w, Reg); V (128, Rm) ])

(* Integers, by the bits of an element and those of the vector. *)

let letter = function 8 -> "b" | 16 -> "w" | 32 -> "d" | _ -> "q"

let on_vectors ?commutes row =
  family vectors (fun v -> reading ?commutes v (row (rvm v)))

(* A family with an opcode for each width of elements. *)
let by_element opcodes row =
  let of_element (elt, opcode) =
    family (pairs [ elt ] vectors) (fun (_, v) -> row elt opcode v)
  in
  List.concat_map of_element opcodes

let ints ?commutes ?map mnemonic opcodes =
  by_element opcodes (fun elt opcode v ->
      reading ?commutes v (vex ?map (mnemonic ^ letter elt) opcode (rvm v)))

let vpadd =
  ints ~commutes:true "vpadd" [ (8, 0xfc); (16, 0xfd); (32, 0xfe); (64, 0xd4) ]

let vpsub = ints "vpsub" [ (8, 0xf8); (16, 0xf9); (32, 0xfa); (64, 0xfb) ]
let vpmullw = on_vectors ~commutes:true (vex "vpmullw" 0xd5)
let vpmulld = on_vectors ~commutes:true (vex ~map:m0f38 "vpmulld" 0x40)

(* [d, a, b]: in each 64 bits, the product of the low 32 of [a] and [b]. *)
let vpmuludq = on_vectors ~commutes:true (vex "vpmuludq" 0xf4)

(* The compares of 64-bit integers came later, in another map. *)
let vpcmpeq =
  ints ~commutes:true "vpcmpeq" [ (8, 0x74); (16, 0x75); (32, 0x76) ]
  @ ints ~commutes:true ~map:m0f38 "vpcmpeq" [ (64, 0x29) ]

let vpcmpgt =
  ints "vpcmpgt" [ (8, 0x64); (16, 0x65); (32, 0x66) ]
  @ ints ~map:m0f38 "vpcmpgt" [ (64, 0x37) ]

let vpand = on_vectors ~commutes:true (vex "vpand" 0xdb)

(* [d, a, b]: the bits of [b] that [a] lacks. *)
let vpandn = on_vectors (vex "vpandn" 0xdf)
let vpor = on_vectors ~commutes:true (vex "vpor" 0xeb)
let vpxor = on_vectors ~commutes:true (vex "vpxor" 0xef)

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
      vex ~map:m0f38 ~w:(elt = 64) (mnemonic ^ letter elt) opcode (rvm v)
      |> reading v)

let vpsrlv = vshift "vpsrlv" 0x45 [ 32; 64 ]
let vpsrav = vshift "vpsrav" 0x46 [ 32 ]
let vpsllv = vshift "vpsllv" 0x47 [ 32; 64 ]

(* [d, a, b, m] is [b] where [m]'s sign is set and [a] elsewhere, by 32 bits or
   by bytes. *)
let blend mnemonic opcode =
  family vectors (fun v ->
      reading v (vex ~map:m0f3a mnemonic opcode (rvm v @ [ V (v, Is4) ])))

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

(* Lanes *)

(* [d, a, b]: each byte of [d] is the byte of the same 16 of [a] whose place is
   the byte of [b]. *)
let vpshufb = on_vectors (vex ~map:m0f38 "vpshufb" 0x00)

let broadcast src elt opcode v =
  vex ~map:m0f38 ("vpbroadcast" ^ letter elt) opcode [ V (v, Reg); src ]

let vpbroadcast =
  by_element
    [ (8, 0x78); (16, 0x79); (32, 0x58); (64, 0x59) ]
    (broadcast (V (128, Rm)))

(* Into a whole register, by the bits of an element. *)
let load_broadcast =
  let row (elt, opcode) = (elt, broadcast (M elt) elt opcode 256) in
  List.map row [ (16, 0x79); (32, 0x58); (64, 0x59) ]

(* Words have an instruction of their own, in the first map. *)
let vpextr =
  family widths (fun elt ->
      let mnemonic = "vpextr" ^ letter elt and w = max elt 32 in
      if elt = 16 then vex mnemonic 0xc5 [ R (w, Reg); V (128, Rm); imm8 ]
      else
        let opcode = if elt = 8 then 0x14 else 0x16 in
        vex ~map:m0f3a mnemonic opcode [ R (w, Rm); V (128, Reg); imm8 ])

(* An element from memory, beside those of a register. *)
let vpinsr =
  let row elt = [ V (128, Reg); V (128, Vvvv); M elt; imm8 ] in
  [
    (8, vex ~map:m0f3a "vpinsrb" 0x20 (row 8)); (16, vex "vpinsrw" 0xc4 (row 16));
  ]

let vpsrldq = vex ~digit:3 "vpsrldq" 0x73 [ V (128, Vvvv); V (128, Rm); imm8 ]

let vextracti128 =
  vex ~map:m0f3a "vextracti128" 0x39 [ V (128, Rm); V (256, Reg); imm8 ]

let vinserti128 =
  vex ~map:m0f3a "vinserti128" 0x38
    [ V (256, Reg); V (256, Vvvv); V (128, Rm); imm8 ]

(* The instructions below act on each 16 bytes apart. *)
let unpack mnemonic opcodes =
  let pair = function 8 -> "bw" | 16 -> "wd" | 32 -> "dq" | _ -> "qdq" in
  by_element opcodes (fun elt opcode v ->
      reading v (vex (mnemonic ^ pair elt) opcode (rvm v)))

let vpunpckl =
  unpack "vpunpckl" [ (8, 0x60); (16, 0x61); (32, 0x62); (64, 0x6c) ]

let vpunpckh =
  unpack "vpunpckh" [ (8, 0x68); (16, 0x69); (32, 0x6a); (64, 0x6d) ]

let vpshufd =
  family vectors (fun v -> reading v (vex "vpshufd" 0x70 (rm v @ [ imm8 ])))

let vshufps =
  family vectors (fun v ->
      reading v (vex ~pp:np "vshufps" 0xc6 (rvm v @ [ imm8 ])))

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
      all [ shl_imm; shr_imm; sar_imm; shlx; sarx; shrx; rorx ];
      all [ set; jump ];
      all [ cmov ];
      [ call; ret; vzeroupper ];
      all [ vload; vstore; vmov_of_gpr; gpr_of_vmov ];
      [ vmov ];
      all [ vadd; vsub; vmul; vdiv; vmin; vmax ];
      all [ vsqrt; vround; vcmp; vfmadd231; vfmadd213 ];
      all [ vcvtsi2 ];
      all [ vcvtt2si ];
      [ vcvtss2sd; vcvtsd2ss ];
      all [ vcvtps2pd; vcvtpd2ps; vcvtph2ps; vcvtps2ph ];
      all [ vcvtdq2ps; vcvtdq2pd; vcvttps2dq; vcvttpd2dq ];
      all [ vpadd; vpsub; vpcmpeq; vpcmpgt ];
      all [ vpmullw; vpmulld; vpmuludq; vpand; vpandn; vpor; vpxor ];
      all [ vpsll_imm; vpsrl_imm; vpsra_imm; vpsllv; vpsrlv; vpsrav ];
      all [ vblendvps; vpblendvb ];
      all [ vpmovsx; vpmovzx ];
      all [ vpbroadcast; vpunpckl; vpunpckh ];
      List.map snd load_broadcast;
      all [ vpextr; vpshufb; vpshufd; vshufps ];
      all [ vpinsr ];
      [ vpsrldq; vextracti128; vinserti128 ];
    ]

let is_replaced = function R (_, Rm) | V (_, Rm) -> true | _ -> false

let on_memory row =
  let on_bits { bits; _ } =
    let operand o = if is_replaced o then M bits else o in
    let operands = List.map operand row.operands in
    { row with name = row.name ^ " m"; operands; reads = None }
  in
  Option.map on_bits row.reads

(* Listings *)

type address = { base : int; index : (int * int) option; disp : int }

type arg =
  | Register of int
  | Memory of address
  | Immediate of int64
  | Label of int

type line = Ins of row * arg list | Mark of int | Data of string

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
type rm = Nothing | Direct of int | Address of address | Relative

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
  | Relative -> modrm 0b00 rbp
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
  target : int option; (* The label whose distance [last] is. *)
}

let place row f operand arg =
  match (operand, arg) with
  | M _, Memory a ->
      ignore (general row a.base);
      Option.iter (fun (i, _) -> ignore (general row i)) a.index;
      { f with rm = Address a }
  | M 0, Label l -> { f with rm = Relative; bits = 32; target = Some l }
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
    | Nothing | Relative -> (0, f.low lsr 3)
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

(* Adds an instruction, and gives the label whose distance it ends with. *)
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
  let distances = ref [] in
  let line = function
    | Mark l ->
        if Hashtbl.mem labels l then invalid_argf "label %d is placed twice" l;
        Hashtbl.add labels l (Buffer.length b)
    | Ins (row, args) ->
        let distance l = distances := (Buffer.length b, l) :: !distances in
        Option.iter distance (encode b row args)
    | Data bytes -> Buffer.add_string b bytes
  in
  List.iter line lines;
  (* A distance, from the instruction's end, is its last four bytes. *)
  let code = Buffer.to_bytes b in
  let patch (after, l) =
    match Hashtbl.find_opt labels l with
    | None -> invalid_argf "label %d is not placed" l
    | Some target ->
        Bytes.set_int32_le code (after - 4) (Int32.of_int (target - after))
  in
  List.iter patch !distances;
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
  | M 0, Label l -> add (strf "[rip + %s]" (label_name l))
  | (M _ | Imm _ | Target), _ -> refuse_kind row

let margin = String.make 8 ' '

(* [bytes], 16 a line. *)
let rec add_data b bytes =
  let n = String.length bytes in
  let first = min 16 n in
  let byte c = string_of_int (Char.code c) in
  let line = String.to_seq (String.sub bytes 0 first) |> List.of_seq in
  Buffer.add_string b margin;
  Buffer.add_string b (".byte   " ^ String.concat ", " (List.map byte line));
  Buffer.add_char b '\n';
  if n > first then add_data b (String.sub bytes first (n - first))

let add_line b = function
  | Mark l ->
      Buffer.add_string b (label_name l);
      Buffer.add_string b ":\n"
  | Data bytes -> add_data b bytes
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

(* Registers

   An integer or a boolean alone is in a general register, whose bits above the
   value's own are unspecified; a boolean's own are a byte, 0 or 1. Any other
   value is in a vector register, from its first element on, the rest
   unspecified. Lanes of booleans are masks there: all ones or all zeros, as
   wide as what they were computed from ([mask_width]). A reader of another
   width converts them ([mask]). *)

let rax = 0
let rcx = 1
let rdx = 2
let rdi = 7
let rsi = 6

(* [caller] may be written by a kernel, and [callee] only if it restores them.
   The registers division is fixed to go last. *)
let callee = [ 3; 5; 12; 13; 14; 15 ]
let caller = [ 8; 9; 10; 11; rsi; rdi; rcx ]
let general_file = List.map Isa.reg (caller @ callee @ [ rdx; rax ])
let vector_file = List.init file (fun n -> Isa.reg (file + n))
let number r = (Ops.param_arg_of r).slot
let stack_pointer = Isa.reg rsp
let vector_bytes = 32
let is = Ops.is
let nth = Ops.nth
let dtype = Ops.dtype
let lanes = Shape.max_numel
let bits dt = 8 * Dtype.itemsize dt
let word dt = max 32 (bits dt)
let vector_bits b = if b <= 128 then 128 else 8 * vector_bytes
let signed dt = Dtype.mem dt Dtype.sints
let uint_of w = List.find (fun dt -> bits dt = w) Dtype.uints
let sint_of w = List.find (fun dt -> bits dt = w) Dtype.sints

(* The files values are computed in *)

let is_bool u = Dtype.is_bool (dtype u)

(* The type a comparison reads its operands at. *)
let compared u =
  let x = nth u 0 in
  dtype (if Ops.is_literal x then nth u 1 else x)

let compares u = Op.Set.mem (Ops.op u) Op.Set.comparison

(* A comparison of floats gives a mask, and one of integers sets flags. *)
let gives_mask u = compares u && Dtype.is_float (compared u)
let is_register at = Option.is_some (Isa.register_of at)

(* The operations through which what a value is made of is looked for. Each node
   of a kernel is asked, so without a bound a chain would take the square of its
   length. *)
let followed = 16

(* Whether the integer or boolean [u], alone, is computed in a vector register:
   a comparison of floats, a float's bits, and what is made of them, so that a
   value does not cross to a general register and back. An operand read from a
   general register keeps it there. Only the first operand that is no constant
   is followed, through [left] operations at most: past them the value crosses,
   which costs little beside what they compute. *)
let rec from_floats ?(left = followed) u =
  let first srcs =
    let is_held x =
      is Op.Load x && is_register (nth x 0) && not (Dtype.is_float (dtype x))
    in
    match List.filter (Fun.negate Ops.is_literal) srcs with
    | x :: rest ->
        (not (List.exists is_held rest)) && from_floats ~left:(left - 1) x
    | [] -> false
  in
  left > 0
  && lanes u = 1
  && (is_bool u || bits (dtype u) >= 32)
  &&
  match Ops.op u with
  | Op.Bitcast -> Dtype.is_float (dtype (nth u 0))
  | Op.After -> first [ nth u 0 ]
  | Op.And | Op.Or | Op.Xor -> first (Ops.src u)
  | (Op.Add | Op.Sub | Op.Shl) when not (is_bool u) -> first (Ops.src u)
  (* AVX2 has no arithmetic shift of 64 bits. *)
  | Op.Shr when not (dtype u = Int64) -> first [ nth u 0 ]
  | Op.Where when List.for_all Ops.is_literal (List.tl (Ops.src u)) ->
      first [ nth u 0 ]
  | Op.Where -> first (List.tl (Ops.src u))
  | _ when compares u -> gives_mask u || first (Ops.src u)
  | _ -> false

(* Whether [u] is computed in a vector register. *)
let in_vector u = lanes u > 1 || Dtype.is_float (dtype u) || from_floats u

(* The constant each lane of [x] is, if it is one. *)
let uniform x =
  match Ops.src x with
  | s :: rest when is Op.Stack x && List.for_all (( == ) s) rest -> s
  | _ -> x

(* [lane_of u] is the vector and the place the scalar [u] is a lane of, if it is
   a lane at a constant place. *)
let lane_of u =
  match (Ops.op u, Ops.src u) with
  | Op.Index, [ v; k ] when lanes v > 1 && Ops.is_literal k ->
      Some (v, Dtype.Value.to_int (Ops.vmax k))
  | _ -> None

(* The greatest power of two below [n]. *)
let below n =
  let rec go p = if 2 * p < n then go (2 * p) else p in
  go 1

(* The bits of what the booleans [u] are compared from, or of memory's, if their
   masks have a width of their own: those of the first vector they are computed
   from, looked for through [left] operations. *)
let rec compared_width ?(left = followed) u =
  let from = function
    | Some x when left > 0 -> compared_width ~left:(left - 1) x
    | _ -> None
  in
  match Ops.op u with
  | Op.Load -> if is_register (nth u 0) then None else Some 8
  | _ when compares u && not (is_bool (nth u 0)) -> Some (bits (compared u))
  | Op.Cast -> Some (bits (dtype (nth u 0)))
  | Op.Stack -> from (Option.map fst (List.find_map lane_of (Ops.src u)))
  | _ ->
      let is_whole x = lanes x = lanes u && in_vector x in
      from (List.find_opt is_whole (Ops.src u))

(* The bits of each lane of the masks that the booleans [u] are computed as:
   those they are compared from, or the most at which [u], and each vector that
   a stack takes lanes of, fits a register. *)
let mask_width u =
  let fitting n = 8 * vector_bytes / below ((2 * n) - 1) in
  let vectors =
    if is Op.Stack u then List.filter_map lane_of (Ops.src u) else []
  in
  let width = Option.value (compared_width u) ~default:32 in
  let narrowest w (v, _) = min w (fitting (lanes v)) in
  List.fold_left narrowest (min width (fitting (lanes u))) vectors

(* Legalization *)

let rule = Ops.Pattern_matcher.rule

(* Whether the integer [x] has no bits but its low [w]. *)
let fits w x =
  let z v = Dtype.Value.to_z v in
  Bigint.leq Bigint.zero (z (Ops.vmin x))
  && Bigint.lt (z (Ops.vmax x)) (Bigint.shift_left Bigint.one w)

(* Conversions x86-64 has no instruction for, in steps it has one for, each of
   them exact but the last. *)
let steps =
  let narrow = List.filter (fun dt -> bits dt < 32) Dtype.ints in
  let floats = Dtype.[ Float32; Float64 ] in
  let through dt u x = Some (Ops.cast (Ops.cast x dt) (dtype u)) in
  let cast into from_ step =
    rule
      (Ops.Upat.op ~dtype:into ~name:"u"
         ~src:[ Ops.Upat.var ~dtype:from_ "x" ]
         Op.Cast)
      (fun m ->
        let x = m "x" in
        if Ops.is_literal x then None else step (m "u") x)
  in
  (* Halving keeps the bit lost, so the sum rounds once. *)
  let from_uint64 u x =
    let signed x = Ops.cast (Ops.cast x Int64) (dtype u) in
    let open Ops.O in
    let half = signed ((x lsr int 1) lor (x land int 1)) in
    Some (Ops.where (Ops.cast x Int64 < int 0) (half + half) (signed x))
  in
  let to_uint64 u x =
    let signed x = Ops.cast (Ops.cast x Int64) (dtype u) in
    let edge = Shape.const_like x (`Float 0x1p63) in
    let top = Ops.cconst Uint64 (`Int (Bigint.shift_left Bigint.one 63)) in
    let open Ops.O in
    Some (Ops.where (x < edge) (signed x) (signed (x - edge) lxor top))
  in
  (* An integer of 32 bits has an instruction, and one of 52 is the low bits of
     a float64 of [0x1p52] and more. *)
  let by_range u x =
    let bounds = [ Ops.vmin x; Ops.vmax x ] in
    let in_int32 v =
      Dtype.Value.(Dtype.min Int32 <= v && v <= Dtype.max Int32)
    in
    if List.for_all in_int32 bounds then through Dtype.Int32 u x
    else if lanes x > 1 && fits 52 x then
      let implied = `Int (Bigint.shift_left (Bigint.of_int 0x433) 52) in
      let x = Ops.cast x Uint64 in
      let x = Ops.alu x Op.Or [ Shape.const_like x implied ] in
      let x = Ops.bitcast x Float64 in
      Some (Ops.cast Ops.O.(x - Shape.const_like x (`Float 0x1p52)) (dtype u))
    else None
  in
  [
    cast floats Dtype.[ Uint32; Int64; Uint64 ] by_range;
    cast floats narrow (through Dtype.Int32);
    cast floats [ Dtype.Uint32 ] (through Dtype.Int64);
    cast floats [ Dtype.Uint64 ] from_uint64;
    cast narrow floats (through Dtype.Int32);
    cast [ Dtype.Uint32 ] floats (through Dtype.Int64);
    cast [ Dtype.Uint64 ] floats to_uint64;
  ]

(* The sign of a float alone, so that a NaN keeps its bits. *)
let negate_bits u =
  let dt = dtype u in
  let w = bits dt in
  let sign =
    Ops.cconst (uint_of w) (`Int (Bigint.shift_left Bigint.one (w - 1)))
  in
  Ops.bitcast Ops.O.(Ops.bitcast (nth u 0) (uint_of w) lxor sign) dt

(* The operation [u] on integers in the type's own width or the least from which
   on x86-64 computes it: no instruction multiplies or shifts lanes of 8 bits,
   or shifts lanes of 16 by a count each, and a division and a right shift read
   the upper bits of a general register. *)
let widened u =
  let dt = dtype u and one = lanes u = 1 in
  let least =
    match Ops.op u with
    | Op.Truncdiv -> 32
    | Op.Shr when one -> 32
    | (Op.Shl | Op.Shr) when not one ->
        if Ops.is_literal (uniform (nth u 1)) then 16 else 32
    | Op.Mul when not one -> 16
    | _ -> 8
  in
  if bits dt >= least then None
  else
    let wider = (if signed dt then sint_of else uint_of) least in
    let count k = Ops.cast k Dtype.Uint32 in
    let src =
      match (Ops.op u, Ops.src u) with
      | (Op.Shl | Op.Shr), [ x; k ] -> [ Ops.cast x wider; count k ]
      | _, xs -> List.map (fun x -> Ops.cast x wider) xs
    in
    Some (Ops.cast (Ops.replace u ~src) dt)

(* Operations on integers that take several instructions. *)
let in_steps u =
  match (Ops.op u, Ops.src u) with
  | Op.Truncmod, [ x; y ] -> Some Ops.O.(x - (Ops.alu x Op.Truncdiv [ y ] * y))
  | Op.Mulacc, [ x; y; z ] -> Some Ops.O.((x * y) + z)
  | _ -> None

(* An operation in as many lanes as one register holds of the widest type it
   reads or returns, booleans being masks as wide as what they compare. One of a
   weak type waits for its reader's, at which its constants are read. *)
let in_registers u =
  let bytes x =
    if Shape.weak x then 0
    else if is_bool x then Option.value (compared_width x) ~default:8 / 8
    else Dtype.itemsize (dtype x)
  in
  let widest =
    List.fold_left (fun w x -> max w (bytes x)) (bytes u) (Ops.src u)
  in
  let n = lanes u in
  if
    n = 1 || Shape.weak u
    || n * widest <= vector_bytes
    || Lanes.is_shape_changing_bitcast u
  then None
  else Some (Vectors.split_lanes (vector_bytes / widest) u (Ops.src u) n)

let extra_matcher =
  let narrow_floats = Dtype.[ Float16; Bfloat16 ] in
  let on ?dtype op f =
    rule (Ops.Upat.v ?dtype ~op ~name:"u" ()) (fun m -> f (m "u"))
  in
  Ops.Pattern_matcher.concat
    [
      Ops.Pattern_matcher.v (fun () ->
          on ~dtype:narrow_floats (Op.Set.of_list [ Op.Neg ]) (fun u ->
              Some (negate_bits u))
          :: on ~dtype:Dtype.ints Op.Set.alu in_steps
          :: on ~dtype:Dtype.ints Op.Set.alu widened
          :: steps);
      Cstyle.pm_defined_div_shift;
      Cstyle.create_non_native_float_pats narrow_floats;
      Cstyle.pm_manual_bf16_cast;
      Ops.Pattern_matcher.v (fun () ->
          [
            on Op.Set.elementwise in_registers;
            rule
              (Ops.Upat.op Op.Index
                 ~src:[ Ops.Upat.op ~name:"lanes" Op.Stack; Ops.Upat.var "k" ])
              (fun m ->
                let k = m "k" in
                if not (Ops.is_literal k) then None
                else Some (nth (m "lanes") (Dtype.Value.to_int (Ops.vmax k))));
          ]);
    ]

(* Selected instructions *)

let ins ?regs dt row srcs =
  Ops.ins ~dtype:dt ?regs (List.hd srcs) row.name (List.tl srcs)

let of_width key family = List.assoc key family
let imm64 v = Ops.cconst Int64 (`Int (Bigint.of_int64 v))
let imm n = imm64 (Int64.of_int n)

(* The bits of the constant [u], extended by their sign. *)
let literal u =
  if not (Ops.is_literal u) then None
  else
    match Ops.value u with
    | `Invalid -> None
    | #Dtype.value as v ->
        let w = bits (dtype u) in
        let z = Dtype.to_bits (dtype u) v in
        let least = Bigint.shift_left Bigint.one (w - 1) in
        let z =
          if Bigint.lt z least then z
          else Bigint.sub z (Bigint.shift_left least 1)
        in
        Some (Bigint.to_int64 z)

let fits_int32 v = Int64.equal v (Int64.of_int32 (Int64.to_int32 v))

(* The constant [u] where an instruction takes it as an immediate. *)
let immediate_of u =
  match literal u with Some v when fits_int32 v -> Some (imm64 v) | _ -> None

(* [x] in a general register: put there if it is a constant or computed in a
   vector one. *)
let rec general x =
  match literal x with
  | Some v when bits (dtype x) <= 32 || Int64.(equal v (logand v 0xffffffffL))
    ->
      ins (dtype x) mov_imm32 [ imm64 v ]
  | Some v ->
      let row = if fits_int32 v then mov_imm64 else movabs in
      ins (dtype x) row [ imm64 v ]
  | None when is Op.After x && Ops.is_literal (Ops.without_after x) ->
      Ops.after (general (nth x 0)) (List.tl (Ops.src x))
  | None when from_floats x && is_bool x ->
      let mask = ins Dtype.Bool (of_width 32 gpr_of_vmov) [ x ] in
      ins Dtype.Bool (of_width 32 and_imm) [ mask; imm 1 ]
  | None when from_floats x ->
      ins (dtype x) (of_width (bits (dtype x)) gpr_of_vmov) [ x ]
  | None -> x

(* Memory *)

(* The address [base + scale * index + disp]. *)
type memory = { base : Ops.t; index : Ops.t option; scale : int; disp : int64 }

let zero = imm 0

(* What an address without an index has in its place. *)
let none = zero

(* The operands an instruction takes the address [m] as. *)
let operands m =
  let index = Option.value m.index ~default:none in
  [ m.base; index; imm m.scale; imm64 m.disp ]

(* The terms of an index, a constant apart, and what it is ordered after. *)
let rec terms i =
  match (Ops.op i, Ops.src i) with
  | Op.After, x :: deps ->
      let i, c, deps' = terms x in
      (i, c, deps @ deps')
  | _ when Ops.is_literal i -> (None, literal i, [])
  | Op.Add, [ x; c ] when Ops.is_literal c && signed (dtype i) ->
      (Some x, literal c, [])
  | _ -> (Some i, None, [])

let after x = function [] -> x | deps -> Ops.after x deps

let rec address at =
  match Ops.op at with
  | Op.Bitcast -> address (nth at 0)
  | Op.After ->
      let m = address (nth at 0) in
      { m with base = after m.base (List.tl (Ops.src at)) }
  | Op.Index | Op.Shrink ->
      let scale = Dtype.itemsize (dtype at) in
      let i, c, deps = terms (nth at 1) in
      let disp = Int64.(mul (Option.value c ~default:0L) (of_int scale)) in
      let base = after (pointer (nth at 0)) deps in
      let index i = general (Ops.cast i Dtype.Int64) in
      if fits_int32 disp then { base; index = Option.map index i; scale; disp }
      else
        let i = Ops.without_after (nth at 1) in
        { base; index = Some (index i); scale; disp = 0L }
  | _ -> { base = at; index = None; scale = 1; disp = 0L }

(* The address [at] in one register. *)
and pointer at =
  match address at with
  | { base; index = None; disp = 0L; _ } -> base
  | m -> ins Dtype.Uint64 lea (operands m)

(* [m] past [bytes]. *)
let advance m bytes = { m with disp = Int64.(add m.disp (of_int bytes)) }

let in_memory u =
  match Ops.addrspace u with Some (Global | Local) -> true | _ -> false

(* Lanes *)

(* The vector whose first [w] bits are [low]'s and whose next are [high]'s. *)
let join dt w low high =
  if w = 128 then ins dt vinserti128 [ low; high; imm 1 ]
  else ins dt (of_width (w, 128) vpunpckl) [ low; high ]

(* [x] from its bit [at] on, which is in the half of the register its [bits] end
   in. *)
let past dt at x =
  let x = if at >= 128 then ins dt vextracti128 [ x; imm 1 ] else x in
  if at mod 128 = 0 then x else ins dt vpsrldq [ x; imm (at mod 128 / 8) ]

(* [x], of [w] bits in a general register, in a vector one. *)
let moved dt w x = ins dt (of_width (max 32 w) vmov_of_gpr) [ x ]

(* [x], of [w] bits first in a vector register, in each of [n] lanes. *)
let repeat dt w n x =
  if n = 1 then x
  else ins dt (of_width (w, vector_bits (n * w)) vpbroadcast) [ x ]

(* The bits [v], of [w], in each of [n] lanes. *)
let constant dt w n v =
  let int = Ops.cconst (sint_of (max 32 w)) (`Int (Bigint.of_int64 v)) in
  let x = moved dt w (general int) in
  (* Moving zero clears the whole register. *)
  if Int64.equal v 0L then x else repeat dt w n x

(* Memory of vectors. A length that no one move has is loaded and stored as the
   greatest one below it and the rest. *)

let rec load_vector dt b at =
  match b with
  | 8 | 16 -> moved dt b (ins dt (of_width b load_zx) (operands at))
  | 32 | 64 | 128 | 256 -> ins dt (of_width b vload) (operands at)
  | _ ->
      let first = below b in
      join dt first (load_vector dt first at)
        (load_vector dt (b - first) (advance at (first / 8)))

(* Whether [x] is a float loaded alone from memory, which fills every lane of
   its register: its load costs no more so, and serves the lanes that read
   it. *)
let fills_lanes x =
  is Op.Load x
  && lanes x = 1
  && Dtype.is_float (dtype x)
  && not (is_register (nth x 0))

(* [x] in a vector register: its lanes, or itself in each of [n]. *)
let rec vector n x =
  let dt = dtype x in
  let w = bits dt in
  if lanes x > 1 then x
  else
    match literal x with
    | Some v -> constant dt w n v
    | None when is Op.After x && Ops.is_literal (Ops.without_after x) ->
        Ops.after (vector n (nth x 0)) (List.tl (Ops.src x))
    | None when fills_lanes x -> x
    | None when in_vector x -> repeat dt w n x
    | None -> repeat dt w n (moved dt w x)

(* Where a lane of a vector to make comes from: the lane [k] of a vector in a
   register, an element loaded alone, or a constant's bits. *)
type lane = Lane of Ops.t * int | Loaded of Ops.t | Bits of int64

let same l l' =
  match (l, l') with
  | Lane (v, k), Lane (v', k') -> v == v' && k = k'
  | Loaded x, Loaded x' -> x == x'
  | Bits a, Bits b -> Int64.equal a b
  | _ -> false

(* The lanes of [w] bits as half as many of twice the width, where they go by
   pairs. *)
let rec paired w = function
  | [] -> Some []
  | a :: b :: rest ->
      let pair =
        match (a, b) with
        | Lane (v, k), Lane (v', k') when v == v' && k mod 2 = 0 && k' = k + 1
          ->
            Some (Lane (v, k / 2))
        | Bits a, Bits b ->
            let low = Int64.(logand a (sub (shift_left 1L w) 1L)) in
            Some (Bits Int64.(logor (shift_left b w) low))
        | _ -> None
      in
      Option.bind pair (fun p ->
          Option.map (fun rest -> p :: rest) (paired w rest))
  | [ _ ] -> None

(* The first lane's vector and place, if the others follow it in the same 16
   bytes or from its start. *)
let run w lanes =
  match lanes with
  | Lane (v, k) :: _ ->
      let follows i l = same l (Lane (v, k + i)) in
      let n = List.length lanes and half = 128 / w in
      let within = k = 0 || (k mod half) + n <= half in
      if within && List.for_all Fun.id (List.mapi follows lanes) then Some (v, k)
      else None
  | _ -> None

(* The place in four of each of four lanes, the first's lowest. *)
let picks lanes =
  imm (List.fold_right (fun k places -> (places lsl 2) lor k) lanes 0)

(* Whether [x] is loaded from memory as the lanes that a vector holds. Memory
   holds booleans otherwise. *)
let is_loaded x =
  is Op.Load x && (not (is_bool x)) && not (is_register (nth x 0))

(* The addresses that [parts] of [w] bits are each the whole of, if every one
   is, they differ, and each may be loaded [anew]. *)
let loaded_apart ~anew w parts =
  let address = function
    | (Loaded x | Lane (x, 0)) when is_loaded x && lanes x * bits (dtype x) = w
      ->
        Some (nth x 0)
    | _ -> None
  in
  let found = Ops.dedup_nodes (List.filter_map address parts) in
  let is_whole = List.compare_lengths found parts = 0 in
  if is_whole && List.for_all anew found then found else []

(* [gather dt w lanes] is the vector of [lanes], of [w] bits each: what one
   instruction gives, or else the first half and the rest, each gathered,
   joined. [anew] is whether an address may be loaded from again: elements of 8
   or 16 bits are then each loaded into their place. *)
let rec gather ?(anew = Fun.const false) dt w lanes =
  let n = List.length lanes in
  if n * w > 8 * vector_bytes then
    invalid_argf "X86 holds no vector of %d bits" (n * w);
  let alike = List.for_all (same (List.hd lanes)) lanes in
  let gather = gather ~anew in
  let apart =
    if 1 < n && n <= 8 && List.mem_assoc w vpinsr then
      loaded_apart ~anew w lanes
    else []
  in
  match lanes with
  | Bits v :: _ when alike -> constant dt w n v
  | Loaded x :: _ when alike -> vector n x
  | Lane (x, _) :: _ when alike && fills_lanes x -> x
  | Lane (v, k) :: _ when alike && w = 32 && n = 8 && k mod 4 > 0 ->
      (* Its 16 bytes in both halves, which the vector's other lanes share. *)
      let half = past dt (k / 4 * 128) v in
      let place = k mod 4 in
      let places = picks [ place; place; place; place ] in
      ins dt (of_width 256 vpshufd) [ join dt 128 half half; places ]
  | (Lane (_, k) as first) :: _ :: _
    when alike && (k = 0 || w < 32 || n * w > 128) ->
      repeat dt w n (gather dt w [ first ])
  | first :: _ when apart <> [] ->
      let insert (i, v) at =
        let at = operands (address at) in
        (i + 1, ins dt (of_width w vpinsr) ((v :: at) @ [ imm i ]))
      in
      let first = gather dt w [ first ] in
      snd (List.fold_left insert (1, first) (List.tl apart))
  | _ -> (
      match (run w lanes, if w < 64 then paired w lanes else None) with
      | Some (v, k), _ -> past dt (k * w) v
      | None, Some pairs -> gather dt (2 * w) pairs
      | None, None -> (
          match shuffled dt w lanes with
          | Some u -> u
          | None ->
              let first = below n in
              join dt (first * w)
                (gather dt w (List.take first lanes))
                (gather dt w (List.drop first lanes))))

(* The vector of [lanes] where one instruction gives it from one or two vectors.
   Those on 32 bytes act on each 16 alike. *)
and shuffled dt w lanes =
  let half = 128 / w in
  let low = List.take half lanes and high = List.drop half lanes in
  let lane = function
    | Bits _ | Loaded _ -> None
    | Lane (v, k) when high = [] && k >= half -> Some (past dt 128 v, k - half)
    | Lane (v, k) -> Some (v, k)
  in
  let all ls =
    let found = List.filter_map lane ls in
    if List.compare_lengths found ls = 0 then Some found else None
  in
  match (all low, all high) with
  | Some low, Some [] -> shuffle dt w 128 low
  | Some low, Some high ->
      let above (v, k) (v', k') = v == v' && k' = k + half in
      let alike =
        List.for_all (fun (_, k) -> k < half) low
        && List.for_all2 above (List.take (List.length high) low) high
      in
      if alike then shuffle dt w 256 low else None
  | _ -> None

(* The vector of [bits] bits in which every 16 bytes pick [lanes] from their own
   16 bytes of the sources. *)
and shuffle dt w bits lanes =
  let half = 128 / w in
  let vectors = Ops.dedup_nodes (List.map fst lanes) in
  (* The lanes as halves of 64 bits, or themselves. *)
  let words =
    if w = 32 then List.map snd lanes
    else List.concat_map (fun (_, k) -> [ 2 * k; (2 * k) + 1 ]) lanes
  in
  let apply key family srcs = Some (ins dt (of_width key family) srcs) in
  match vectors with
  | [ a ] when w >= 32 -> apply bits vpshufd [ a; picks words ]
  | [ a ] ->
      let place (_, k) = List.init (w / 8) (fun i -> (k * w / 8) + i) in
      let byte p = Bits (Int64.of_int p) in
      let places = gather dt 8 (List.map byte (List.concat_map place lanes)) in
      let places = if bits = 128 then places else join dt 128 places places in
      apply bits vpshufb [ a; places ]
  | [ a; b ] ->
      let from i (v, _) = v == if i mod 2 = 0 then a else b in
      let interleaved first =
        let at i (v, k) = from i (v, k) && k = first + (i / 2) in
        List.for_all Fun.id (List.mapi at lanes)
      in
      let by_halves =
        let at i (v, _) = v == if 2 * i < half then a else b in
        w >= 32
        && List.length lanes = half
        && List.for_all Fun.id (List.mapi at lanes)
      in
      let alternate = List.for_all Fun.id (List.mapi from lanes) in
      if interleaved 0 then apply (w, bits) vpunpckl [ a; b ]
      else if interleaved (half / 2) then apply (w, bits) vpunpckh [ a; b ]
      else if by_halves then apply bits vshufps [ a; b; picks words ]
      else if alternate && bits = 128 then
        let of_ x =
          let here = List.filter (fun (v, _) -> v == x) lanes in
          gather dt w (List.map (fun (v, k) -> Lane (v, k)) here)
        in
        apply (w, bits) vpunpckl [ of_ a; of_ b ]
      else None
  | _ -> None

let rec store_vector b at x =
  match b with
  | 8 | 16 ->
      let x = ins (dtype x) (of_width 32 gpr_of_vmov) [ x ] in
      [ ins Dtype.Void (of_width b store) (operands at @ [ x ]) ]
  | 32 | 64 | 128 | 256 ->
      [ ins Dtype.Void (of_width b vstore) (operands at @ [ x ]) ]
  | _ ->
      let first = below b in
      store_vector first at x
      @ store_vector (b - first)
          (advance at (first / 8))
          (past (dtype x) first x)

(* Booleans as masks *)

(* Masks of [n] lanes of [w] bits as masks of [w'], which are repeats or parts
   of them. *)
let resized n w w' x =
  if w' > w then
    ins Dtype.Bool (of_width ((w, w'), vector_bits (n * w')) vpmovsx) [ x ]
  else if w' = w || n = 1 then x
  else gather Dtype.Bool w' (List.init n (fun i -> Lane (x, i * (w / w'))))

(* The comparisons of floats, by the names the manual gives their immediates:
   [=], [<] and [<=] are false on a NaN and [<>] is true. *)
let eq_oq = 0
let lt_os = 1
let le_os = 2
let neq_uq = 4

(* The comparison [u] of floats, or [predicate] of what it compares, in [n]
   lanes. *)
let float_mask ?predicate n u =
  let w = bits (compared u) in
  let row = of_width (w, if n = 1 then w else vector_bits (n * w)) vcmp in
  let own =
    match Ops.op u with Op.Cmpeq -> eq_oq | Op.Cmplt -> lt_os | _ -> neq_uq
  in
  let predicate = Option.value predicate ~default:own in
  let operand k = vector n (nth u k) in
  ins Dtype.Bool row [ operand 0; operand 1; imm predicate ]

(* The booleans [u] as masks of [w] bits in [n] lanes. *)
let rec mask n w u =
  if lanes u > 1 then resized n (mask_width u) w u
  else
    match literal u with
    | Some v -> constant Dtype.Bool w n (Int64.neg v)
    | None ->
        let one =
          if from_floats u then resized 1 (mask_width u) w u
          else if
            compares u && (not (is_bool (nth u 0))) && bits (compared u) >= 32
          then resized 1 (mask_width u) w (compared_lanes u)
          else
            let x = ins Dtype.Bool (of_width 8 movzx) [ u ] in
            let w = max 32 w in
            moved Dtype.Bool w (ins Dtype.Bool (of_width w neg) [ x ])
        in
        repeat Dtype.Bool w n one

(* [x] in [n] lanes of [w] bits, masks if it is boolean. *)
and held n w x = if is_bool x then mask n w x else vector n x

(* The comparison [u], as masks as wide as what it compares. *)
and compared_lanes u =
  let n = lanes u and w = mask_width u in
  let b = vector_bits (n * w) in
  let logic family x y = ins Dtype.Bool (of_width b family) [ x; y ] in
  let integers family x y = ins Dtype.Bool (of_width (w, b) family) [ x; y ] in
  let constant = constant Dtype.Bool w n in
  let value k = held n w (nth u k) in
  match Ops.op u with
  | _ when gives_mask u -> float_mask n u
  | Op.Cmpeq -> integers vpcmpeq (value 0) (value 1)
  | Op.Cmpne when Dtype.is_bool (compared u) -> logic vpxor (value 0) (value 1)
  | Op.Cmpne ->
      let equal = integers vpcmpeq (value 0) (value 1) in
      logic vpxor equal (constant Int64.minus_one)
  | _ when signed (compared u) -> integers vpcmpgt (value 1) (value 0)
  | _ ->
      (* Unsigned integers compare as the signed ones of the other top bit. *)
      let top = constant (Int64.shift_left 1L (w - 1)) in
      let value k = logic vpxor (value k) top in
      integers vpcmpgt (value 1) (value 0)

(* The bits that the constant [x] has in each of its lanes. *)
let lane_bits x =
  let extended v = if is_bool x then Int64.neg v else v in
  Option.map extended (literal (uniform x))

(* Where [c] holds, [a], and [b] elsewhere, in [n] lanes of [w] bits. *)
let choice dt w n c a b =
  let b' = vector_bits (n * w) in
  let key = (w, if n = 1 then w else b') in
  let held = held n w and on family srcs = ins dt (of_width b' family) srcs in
  let is x y = uniform x == uniform y in
  let compares_them =
    Ops.op c = Op.Cmplt && Dtype.is_float dt && List.mem_assoc key vmin
  in
  if compares_them && is (nth c 0) a && is (nth c 1) b then
    ins dt (of_width key vmin) [ held a; held b ]
  else if compares_them && is (nth c 1) a && is (nth c 0) b then
    ins dt (of_width key vmax) [ held a; held b ]
  else
    let mask = mask n w c in
    match (lane_bits a, lane_bits b) with
    | _, Some 0L -> on vpand [ mask; held a ]
    | Some 0L, _ -> on vpandn [ mask; held b ]
    | Some -1L, _ -> on vpor [ mask; held b ]
    | _ -> on (if w < 32 then vpblendvb else vblendvps) [ held b; held a; mask ]

(* Arithmetic *)

(* Immediates that choose how an instruction rounds: towards zero without
   raising that it did, and to the nearest, ties to even, whatever MXCSR
   says. *)
let truncate = 0b1011
let nearest_even = 0

(* [u]'s operation with a constant second operand as an immediate where it fits
   one. *)
let arithmetic dt family family_imm a b =
  let w = word dt in
  match immediate_of b with
  | Some b -> ins dt (of_width w family_imm) [ general a; b ]
  | None -> ins dt (of_width w family) [ general a; general b ]

(* The compare whose flags say whether the boolean [c] holds, and their
   condition. *)
let flags c =
  let compare w a b =
    let row, b =
      match immediate_of b with
      | Some b -> (of_width w cmp_imm, b)
      | None -> (of_width w cmp, general b)
    in
    ins Dtype.Void row [ general a; b ]
  in
  if from_floats c then
    let w = mask_width c in
    let mask = ins (uint_of w) (of_width w gpr_of_vmov) [ c ] in
    (compare w mask zero, Ne)
  else if compares c then
    let dt = compared c in
    let condition =
      match Ops.op c with
      | Op.Cmplt -> if signed dt then L else B
      | Op.Cmpeq -> E
      | _ -> Ne
    in
    (compare (bits dt) (nth c 0) (nth c 1), condition)
  else (compare 8 c zero, Ne)

(* Where [c] holds, [a], and [b] elsewhere, in general registers of [w] bits. It
   is written over [b], or over [a] if only [b] is the same on every trip of a
   loop: the next trip reads it again. *)
let select_general dt w c a b =
  let compare, condition = flags c in
  let is_fixed x = Ops.Nodes.cardinal (Ops.ranges x) = 0 in
  if is_fixed b && not (is_fixed a) then
    let condition = opposite condition in
    ins dt (of_width (condition, w) cmov) [ general a; general b; compare ]
  else ins dt (of_width (condition, w) cmov) [ general b; general a; compare ]

(* Division takes its dividend in rdx and rax, and leaves the quotient in rax
   and the remainder in rdx. *)
let quotient u =
  let dt = dtype u and w = word (dtype u) in
  let fixed n = Isa.one_of [ Isa.reg n ] in
  let others =
    List.filter (fun r -> not (List.mem (number r) [ rax; rdx ])) general_file
  in
  let low = Isa.copy ~reg:(fixed rax) (general (nth u 0)) in
  let by = Isa.copy ~reg:(Isa.one_of others) (general (nth u 1)) in
  let high, row =
    if signed dt then
      ( ins ~regs:[ fixed rdx ] dt (of_width w sar_imm) [ low; imm (w - 1) ],
        of_width w idiv )
    else (ins ~regs:[ fixed rdx ] dt mov_imm32 [ zero ], of_width w div)
  in
  Isa.copy (ins ~regs:[ fixed rax; fixed rdx ] dt row [ low; by; high ])

(* The value and the count of the rotation right that the sum [u] is, if it is
   one: the bits shifted out at one end come in at the other. *)
let rotation u =
  let w = bits (dtype u) in
  let shifted o x =
    match Ops.src x with
    | [ v; k ] when is o x -> Option.map (fun k -> (v, k)) (literal k)
    | _ -> None
  in
  let rotated left right =
    match (shifted Op.Shl left, shifted Op.Shr right) with
    | Some (v, k), Some (v', k')
      when v == v'
           && w = word (dtype u)
           && (not (signed (dtype u)))
           && Int64.(add k k' = of_int w) ->
        Some (v, k')
    | _ -> None
  in
  let a = nth u 0 and b = nth u 1 in
  match rotated a b with None -> rotated b a | found -> found

let on_general u =
  let dt = dtype u in
  let w = word dt in
  let a () = nth u 0 and b () = nth u 1 in
  let arithmetic family family_imm =
    Some (arithmetic dt family family_imm (a ()) (b ()))
  in
  let shift family_imm family =
    match literal (b ()) with
    | Some _ ->
        Some
          (ins dt (of_width w family_imm)
             [ general (a ()); Option.get (immediate_of (b ())) ])
    | None ->
        Some (ins dt (of_width w family) [ general (a ()); general (b ()) ])
  in
  let rotated_or family family_imm =
    match rotation u with
    | Some (x, k) -> Some (ins dt (of_width w rorx) [ general x; imm64 k ])
    | None -> arithmetic family family_imm
  in
  match Ops.op u with
  | Op.Add -> rotated_or add add_imm
  | Op.Sub -> arithmetic sub sub_imm
  | Op.Mul -> arithmetic imul imul_imm
  | Op.And -> arithmetic and_ and_imm
  | Op.Or -> rotated_or or_ or_imm
  | Op.Xor -> arithmetic xor xor_imm
  | Op.Neg -> Some (ins dt (of_width w neg) [ general (a ()) ])
  | Op.Shl -> shift shl_imm shlx
  | Op.Shr when bits dt = w ->
      if signed dt then shift sar_imm sarx else shift shr_imm shrx
  | Op.Truncdiv when bits dt = w -> Some (quotient u)
  | Op.Where -> Some (select_general dt w (a ()) (b ()) (nth u 2))
  | o when Op.Set.mem o Op.Set.comparison ->
      let compare, condition = flags u in
      Some (ins dt (of_width condition set) [ compare ])
  | _ -> None

(* The products of [n] lanes of 64 bits, from those of their halves: the product
   of the high ones is beyond the result. *)
let products dt n x y =
  let on family srcs = ins dt (of_width (vector_bits (n * 64)) family) srcs in
  let wide family srcs =
    ins dt (of_width (64, vector_bits (n * 64)) family) srcs
  in
  let a = vector n x and b = vector n y in
  let high v = wide vpsrl_imm [ v; imm 32 ] in
  let crossed x a b = if fits 32 x then [] else [ on vpmuludq [ high a; b ] ] in
  let low = on vpmuludq [ a; b ] in
  match crossed x a b @ crossed y b a with
  | [] -> low
  | c :: rest ->
      let sum = List.fold_left (fun s c -> wide vpadd [ s; c ]) c rest in
      wide vpadd [ low; wide vpsll_imm [ sum; imm 32 ] ]

(* The booleans that [u] is the opposite of, if it is one's: equal to
   [false]. *)
let denied u =
  let is_false x = Option.equal Int64.equal (literal (uniform x)) (Some 0L) in
  match Ops.src u with
  | [ x; y ] when is Op.Cmpeq u && is_bool x && is_false y -> Some x
  | _ -> None

(* Whether the booleans [a] and [b] are that one float is below another and that
   the two are equal: a kernel has no comparison for either. *)
let or_equal a b =
  let holds x o y = is o x && Ops.op y = Op.Cmpeq in
  (holds a Op.Cmplt b || holds b Op.Cmplt a)
  && gives_mask a
  && List.for_all2 ( == ) (Ops.src a) (Ops.src b)

(* [u], a float or lanes, where an instruction computes all of it. A load may be
   made anew from an address that [is_settled], which the kernel stores at no
   more. *)
let on_vector ~is_settled u =
  let dt = dtype u and n = lanes u in
  let w = if is_bool u then mask_width u else bits dt in
  let b = vector_bits (n * w) in
  let key = (w, if n = 1 && Dtype.is_float dt then w else b) in
  let value k = held n w (nth u k) in
  let row key family srcs =
    Option.map (fun row -> ins dt row srcs) (List.assoc_opt key family)
  in
  let floats floats ints =
    row key (if Dtype.is_float dt then floats else ints) [ value 0; value 1 ]
  in
  (* On one float, the rest of the register comes from a second operand. *)
  let unary family srcs =
    row key family ((if n = 1 then [ value 0 ] else []) @ (value 0 :: srcs))
  in
  let shift family_imm family =
    match literal (uniform (nth u 1)) with
    | Some c -> row key family_imm [ value 0; imm64 c ]
    | None ->
        let count = nth u 1 in
        let count =
          if bits (dtype count) = w then count else Ops.cast count (uint_of w)
        in
        row key family [ value 0; vector n count ]
  in
  match Ops.op u with
  | Op.Add -> floats vadd vpadd
  | Op.Sub -> floats vsub vpsub
  | Op.Mul when w = 64 && not (Dtype.is_float dt) ->
      Some (products dt n (nth u 0) (nth u 1))
  | Op.Mul when w = 16 -> row b vpmullw [ value 0; value 1 ]
  | Op.Mul -> floats vmul (if w = 32 then [ (key, of_width b vpmulld) ] else [])
  | Op.Fdiv -> floats vdiv []
  | Op.And -> (
      match (denied (nth u 0), denied (nth u 1)) with
      | Some a, _ -> row b vpandn [ held n w a; value 1 ]
      | None, Some a -> row b vpandn [ held n w a; value 0 ]
      | None, None -> row b vpand [ value 0; value 1 ])
  | Op.Or when or_equal (nth u 0) (nth u 1) ->
      Some (float_mask ~predicate:le_os n (nth u 0))
  | Op.Or -> row b vpor [ value 0; value 1 ]
  | Op.Xor -> row b vpxor [ value 0; value 1 ]
  | Op.Neg when Dtype.is_float dt ->
      let sign = constant dt w n (Int64.shift_left 1L (w - 1)) in
      row b vpxor [ value 0; sign ]
  | Op.Neg -> row key vpsub [ constant dt w n 0L; value 0 ]
  | Op.Shl -> shift vpsll_imm vpsllv
  | Op.Shr when signed dt -> shift vpsra_imm vpsrav
  | Op.Shr -> shift vpsrl_imm vpsrlv
  | Op.Sqrt -> unary vsqrt []
  | Op.Trunc -> unary vround [ imm truncate ]
  (* A constant is read by others, and is not written over. *)
  | Op.Mulacc when Ops.is_literal (uniform (nth u 2)) ->
      let first = if Ops.is_literal (uniform (nth u 0)) then 1 else 0 in
      row key vfmadd213 [ value first; value (1 - first); value 2 ]
  | Op.Mulacc -> row key vfmadd231 [ value 2; value 0; value 1 ]
  | Op.Where ->
      let w = if n = 1 then max 32 w else w in
      Some (choice dt w n (nth u 0) (nth u 1) (nth u 2))
  | Op.Stack ->
      let lane x =
        match (literal x, lane_of x) with
        | Some v, _ -> Bits (if is_bool x then Int64.neg v else v)
        | None, Some (v, k) -> Lane (held (lanes v) w v, k)
        | None, None when is_loaded x && List.mem_assoc w vpinsr -> Loaded x
        | None, None -> Lane (held 1 w x, 0)
      in
      let x = uniform u in
      if x != u && Option.is_none (lane_of x) then Some (held n w x)
      else Some (gather ~anew:is_settled dt w (List.map lane (Ops.src u)))
  | _ -> None

(* Conversions *)

(* Whether the instruction that computes the integer [x] of 32 bits clears the
   bits above it, as each that writes 32 bits of a register does. *)
let fills_register x =
  match Ops.op x with
  | Op.Range -> true
  | Op.Load -> not (is_register (nth x 0))
  | o -> Op.Set.mem o Op.Set.alu

let converted u =
  let x = nth u 0 and n = lanes u in
  let dt = dtype u and dx = dtype x in
  let w = bits dt and wx = bits dx in
  let b = vector_bits (n * w) and bx = vector_bits (n * wx) in
  let is_float = Dtype.is_float in
  let row key family srcs =
    Option.map (fun row -> ins dt row srcs) (List.assoc_opt key family)
  in
  match (dx, dt) with
  | _, Bool -> Some (Ops.alu x Op.Cmpne [ Ops.cconst dx (`Int Bigint.zero) ])
  | Bool, _ when in_vector u ->
      let one = Option.get (literal (Ops.cconst dt (`Int Bigint.one))) in
      row b vpand [ mask n w x; constant dt w n one ]
  | Bool, _ when from_floats x -> Some (general x)
  | Bool, _ -> row 8 movzx [ general x ]
  | _ when is_float dx && is_float dt -> (
      let x = vector n x in
      match (wx, w) with
      | 32, 64 when n = 1 -> Some (ins dt vcvtss2sd [ x; x ])
      | 64, 32 when n = 1 -> Some (ins dt vcvtsd2ss [ x; x ])
      | 32, 64 -> row b vcvtps2pd [ x ]
      | 64, 32 -> row bx vcvtpd2ps [ x ]
      | 16, 32 when dx = Float16 -> row b vcvtph2ps [ x ]
      | 32, 16 when dt = Float16 -> row bx vcvtps2ph [ x; imm nearest_even ]
      | _ -> None)
  | Int32, Float32 -> row b vcvtdq2ps [ vector n x ]
  | Int32, Float64 -> row b vcvtdq2pd [ vector n x ]
  | Int64, (Float32 | Float64) when n = 1 ->
      row w vcvtsi2 [ constant dt w 1 0L; general x ]
  | (Float32 | Float64), (Int32 | Int64) when n = 1 ->
      row (wx, w) vcvtt2si [ vector n x ]
  | Float32, Int32 -> row bx vcvttps2dq [ x ]
  | Float64, Int32 -> row bx vcvttpd2dq [ x ]
  | _ when is_float dx || is_float dt -> None
  | _ when n > 1 && w <= wx ->
      Some
        (if w = wx then x
         else gather dt w (List.init n (fun i -> Lane (x, i * (wx / w)))))
  | _ when n > 1 ->
      row ((wx, w), b) (if signed dx then vpmovsx else vpmovzx) [ x ]
  | _ when w <= wx -> Some (general x)
  | _
    when wx = 32 && fills_register x
         && (Dtype.is_unsigned dx || Dtype.Value.(of_int 0 <= Ops.vmin x)) ->
      Some (general x)
  | _ when wx = 32 ->
      Some
        (ins dt (if signed dx then movsxd else of_width 32 mov) [ general x ])
  | _ when signed dx -> row (word dt, wx) movsx [ general x ]
  | _ -> row wx movzx [ general x ]

(* A value of the same bits, which stays where it is unless one type is a
   float's and the other an integer's. *)
let reinterpreted u =
  let x = nth u 0 and dt = dtype u in
  let w = max 32 (lanes x * bits (dtype x)) in
  match (in_vector x, in_vector u) with
  | true, true -> vector 1 x
  | false, false -> general x
  | false, true -> moved dt w (general x)
  | true, false -> ins dt (of_width w gpr_of_vmov) [ vector 1 x ]

(* Nodes *)

let lane k x =
  if lanes x = 1 then x else if is Op.Stack x then nth x k else Lanes.at x [ k ]

(* The lane [k] of the vector [v], alone. *)
let extracted dt k v =
  let w = if Dtype.is_bool dt then mask_width v else bits dt in
  if Dtype.is_float dt then past dt (k * w) v
  else
    let half = 128 / w in
    let v = if k >= half then past dt 128 v else v and k = k mod half in
    let x =
      if k = 0 && w >= 32 then ins dt (of_width w gpr_of_vmov) [ v ]
      else ins dt (of_width w vpextr) [ v; imm k ]
    in
    if Dtype.is_bool dt then ins dt (of_width 32 and_imm) [ x; imm 1 ] else x

let indexed u =
  let v = nth u 0 and k = nth u 1 in
  if lanes v = 1 then v
  else if Ops.is_literal k then
    extracted (dtype u) (Dtype.Value.to_int (Ops.vmax k)) v
  else
    (* a place known as the kernel runs *)
    let at i = Shape.const_like k (`Int (Bigint.of_int i)) in
    let pick rest i = Ops.where (Ops.eq k (at i)) (lane i v) rest in
    List.fold_left pick (lane 0 v) (List.init (lanes v - 1) succ)

let loaded u =
  let at = nth u 0 and dt = dtype u and n = lanes u in
  let whole () = load_vector dt (n * bits dt) (address at) in
  match Isa.register_of at with
  | Some buf -> Isa.copy buf
  | None when n > 1 && Dtype.is_bool dt ->
      (* Memory holds bytes of 0 and 1, whose opposites are masks. *)
      let negated = of_width (8, vector_bits (8 * n)) vpsub in
      ins dt negated [ constant dt 8 n 0L; whole () ]
  | None when fills_lanes u ->
      ins dt (of_width (bits dt) load_broadcast) (operands (address at))
  | None when in_vector u -> whole ()
  | None ->
      let family = if bits dt < 32 then load_zx else load in
      ins dt (of_width (bits dt) family) (operands (address at))

let stored u =
  let at = nth u 0 and x = nth u 1 in
  let dt = dtype x and n = lanes at in
  let w = bits dt in
  let masks = n > 1 && Dtype.is_bool dt in
  match (Isa.register_of at, immediate_of x) with
  | Some buf, _ ->
      let x, file =
        if masks then (mask n (mask_width (Ops.load at [])) x, vector_file)
        else if n > 1 || Dtype.is_float dt then (vector n x, vector_file)
        else (general x, general_file)
      in
      let reg = Isa.vreg (number (Ops.without_after buf)) (dtype buf) file in
      Ops.group [ Isa.copy ~reg (Ops.after x [ buf ]) ]
  | None, Some v when n = 1 ->
      ins Dtype.Void (of_width w store_imm) (operands (address at) @ [ v ])
  | None, _ when n = 1 && not (Dtype.is_float dt) ->
      let x = general x in
      ins Dtype.Void (of_width w store) (operands (address at) @ [ x ])
  | None, _ ->
      let x =
        if not masks then vector n x
        else
          let ones = constant dt 8 n 1L in
          ins dt (of_width (vector_bits (8 * n)) vpand) [ mask n 8 x; ones ]
      in
      Ops.group (store_vector (n * w) (address at) x)

let refuse_node u =
  invalid_argf "X86 has no instruction for %s of %s"
    (Op.name (Ops.op u))
    (Format.asprintf "%a" Dtype.pp (dtype u))

(* [u] by the rows, or else lane by lane: a conversion, a comparison of lanes, a
   float or other lanes, or an integer or a boolean alone. *)
let computed ~is_settled u =
  let n = lanes u in
  let selected =
    match Ops.op u with
    | Op.Cast -> converted u
    | _ when in_vector u && compares u -> Some (compared_lanes u)
    | _ when in_vector u -> on_vector ~is_settled u
    | _ -> on_general u
  in
  match selected with
  | Some _ -> selected
  | None when n > 1 ->
      let at k = Ops.replace u ~src:(List.map (lane k) (Ops.src u)) in
      Some (Shape.stack (List.init n at))
  | None -> refuse_node u

let by_name =
  let table = Hashtbl.create 512 in
  let add row = Hashtbl.replace table row.name row in
  List.iter add rows;
  List.iter add (List.filter_map on_memory rows);
  table

let is_instruction u =
  match Isa.code u with
  | Some name -> Hashtbl.mem by_name name || Isa.is_copy u || Isa.is_label u
  | None -> false

(* The registers of a function's arguments (System V). A kernel is entered with
   three: its arguments' address, and the first trip and the end of those it
   runs. *)
let arguments = [ rdi; rsi; rdx; rcx; 8; 9 ]

(* The call [u] of a function at an address, which returns nothing: it may write
   each register that a kernel may. *)
let called u =
  let fixed n = Isa.one_of [ Isa.reg n ] in
  let held n x =
    let x = if in_memory x then pointer x else Ops.cast x Dtype.Int64 in
    Isa.copy ~reg:(fixed n) (general x)
  in
  let is_held x = in_memory x || is_bool x || Dtype.is_int (dtype x) in
  match (Ops.arg (Ops.body u), Ops.src_without_body u) with
  | Native { code = Address; _ }, f :: args
    when dtype u = Dtype.Void
         && List.for_all is_held args
         && List.compare_lengths args arguments <= 0 ->
      let places = List.take (List.length args) arguments in
      let written = (rax :: rdx :: caller) @ List.map number vector_file in
      let regs = List.map fixed written in
      let srcs = held rax f :: List.map2 held places args in
      Ops.group [ ins ~regs Dtype.Int64 call srcs ]
  | _ -> refuse_node u

let select ~is_settled u =
  match (Ops.op u, Ops.src u) with
  | _ when Ops.is_literal u -> None
  | Op.Param, _ -> Some (Isa.copy (Isa.reg (List.nth arguments (number u))))
  | Op.Refparam, [ _; p ] -> Some p
  | Op.Load, _ -> Some (loaded u)
  | Op.Store, _ -> Some (stored u)
  | Op.Where, [ c; a; b ] when in_memory a || in_memory b ->
      Some (select_general Dtype.Uint64 64 c (pointer a) (pointer b))
  | Op.Index, [ v; _ ] when not (in_memory v || is_register v) ->
      Some (indexed u)
  | Op.Stack, [ x ] -> Some x
  | Op.Stack, _ :: _ -> computed ~is_settled u
  | Op.Bitcast, [ x ] when not (in_memory x || is_register x) ->
      Some (reinterpreted u)
  | Op.Backedge, [ body; loop; again ] when is_bool again ->
      (* The node stays, by which a list keeps its loops apart. *)
      let compare, condition = flags again in
      let back = ins Dtype.Void (of_width condition jump) in
      Some (Ops.replace u ~src:[ body; loop; back [ loop; compare ] ])
  | Op.Range, [ n ] when dtype u <> Dtype.Void ->
      let is_moved =
        match literal n with
        | Some v -> not (fits_int32 v)
        | None -> from_floats n
      in
      if is_moved then Some (Ops.replace u ~src:[ general n ]) else None
  (* A workgroup of the host is one thread, which waits for no other. *)
  | Op.Barrier, effects -> Some (Ops.group effects)
  | (Op.If | Op.Endif | Op.Special), _ -> refuse_node u
  | Op.Call, _ when not (is_instruction u) -> Some (called u)
  | o, _ when Op.Set.mem o Op.Set.elementwise && o <> Op.Bitcast ->
      computed ~is_settled u
  | _ -> None

(* Each store and call of [sink] that may write what a settled address [at]
   reaches comes before it, so what is there changes no more. *)
let isel_matcher sink =
  let writers = lazy (Uniform.writers (Ops.toposort ~calls:Skip sink)) in
  let is_settled at =
    let reached = Uniform.storages at in
    let comes_before w = Ops.Nodes.mem w (Ops.backward_slice ~calls:Skip at) in
    let is_written_before b =
      List.for_all comes_before (Ops.Tbl.listed (Lazy.force writers) b)
    in
    reached <> [] && List.for_all is_written_before reached
  in
  Ops.Pattern_matcher.v (fun () ->
      [
        rule (Ops.Upat.v ~op:Op.Set.all ~name:"u" ()) (fun m ->
            select ~is_settled (m "u"));
      ])

(* Lists *)

let row_of u =
  match Isa.code u with
  | None -> None
  | Some name -> (
      match Hashtbl.find_opt by_name name with
      | Some row -> Some row
      | None when Isa.is_copy u || Isa.is_label u -> None
      | None -> invalid_argf "no row is named %s" name)

(* The registers the value of [u] may take. *)
let rec file_of u =
  match (Ops.op u, row_of u) with
  | Op.After, _ -> file_of (nth u 0)
  | _, Some { operands = V _ :: _; _ } -> vector_file
  | _, Some _ -> general_file
  | Op.Buffer, None when number u >= file || in_vector u -> vector_file
  | Op.Call, None -> file_of (List.hd (Ops.src_without_body u))
  | _ -> general_file

(* A loop counts from zero, which is set before its label, and is tested at its
   end: it jumps back while its count is below its bound. Where it may run no
   trip it is tested before its label too. [trips] is the node the label is of,
   as the range's own is that of the exit. The compare is signed: the part of a
   kernel with no trip to run counts to zero or below. *)
let below_bound count n =
  let w = bits (dtype count) in
  match literal (Ops.without_after n) with
  | Some n -> ins Dtype.Void (of_width w cmp_imm) [ count; imm64 n ]
  | None -> ins Dtype.Void (of_width w cmp) [ count; n ]

let trips u = Ops.v Op.Noop ~src:[ u ]

let start_loop (ctx : Isa.linear_ctx) u =
  let dt = dtype u in
  if dt = Dtype.Void then (u, [ u; Isa.label u ])
  else
    let reg = Isa.vreg (ctx.vregs ()) dt general_file in
    let count = ins ~regs:[ reg ] dt mov_imm32 [ zero ] in
    let test =
      match literal (Ops.without_after (nth u 0)) with
      | Some n when Int64.compare n 0L > 0 -> []
      | _ ->
          let flags = below_bound count (nth u 0) in
          [ flags; ins Dtype.Void (of_width Ge jump) [ u; flags ] ]
    in
    let trips = trips u in
    (Ops.after count [ u ], (count :: u :: test) @ [ trips; Isa.label trips ])

let end_loop u =
  let count = nth u 1 in
  let regs = Isa.regs (nth count 0) and range = nth count 1 in
  let dt = dtype count in
  let next = ins ~regs dt (of_width (word dt) add_imm) [ count; imm 1 ] in
  let flags = below_bound next (nth range 0) in
  let u = Ops.replace u ~src:[ nth u 0; range; trips range; flags ] in
  (u, [ next; flags; u ])

(* The place of [bytes] more in the frame, on a multiple of a vector register's
   where they fill one. *)
let reserve (ctx : Isa.linear_ctx) bytes =
  let at =
    Helpers.round_up ctx.stack_size
      (if bytes < vector_bytes then 8 else vector_bytes)
  in
  ctx.stack_size <- at + bytes;
  at

let in_frame at =
  operands
    { base = stack_pointer; index = None; scale = 1; disp = Int64.of_int at }

let pointer_to (ctx : Isa.linear_ctx) at =
  let reg = Isa.vreg (ctx.vregs ()) Dtype.Uint64 general_file in
  ins ~regs:[ reg ] Dtype.Uint64 lea at

let stack_buffer ctx u =
  let at = reserve ctx (lanes u * Dtype.itemsize (dtype u)) in
  let pointer = pointer_to ctx (in_frame at) in
  (pointer, [ pointer ])

let before_allocation ctx u =
  match row_of u with
  (* The node that reads a compare or a jump back puts it in the list. *)
  | Some { mnemonic = "cmp"; _ } | Some { operands = [ Target ]; _ } ->
      Some (u, [])
  | Some _ -> Some (Isa.with_registers ctx file_of u)
  | None when Isa.is_copy u -> Some (Isa.with_registers ctx file_of u)
  | None -> (
      match Ops.op u with
      | Op.Buffer when not (is_register u) -> Some (stack_buffer ctx u)
      | Op.Binary ->
          let pointer = pointer_to ctx [ u ] in
          Some (pointer, [ u; pointer ])
      | Op.Range -> Some (start_loop ctx u)
      | Op.End when is Op.After (nth u 1) -> Some (end_loop u)
      | Op.Backedge -> Some (Isa.with_registers ctx file_of (nth u 2))
      | _ -> None)

let is_two_address u =
  match row_of u with Some row -> row.tied | None -> false

let is_vector r = number r >= file

let move u r =
  let row = if is_vector r then vmov else of_width 64 mov in
  ins ~regs:[ r ] (dtype u) row [ u ]

let after_allocation _ u =
  let operands () = Ops.src_without_body u in
  match Ops.op u with
  | Op.End ->
      let back = ins Dtype.Void (of_width L jump) [ nth u 2; nth u 3 ] in
      Some (u, [ back; Isa.label (nth u 1) ])
  | Op.Call when Isa.is_copy u ->
      let x = List.hd (operands ()) and r = Isa.rdef u in
      let moved = move x r in
      Some (moved, if Isa.rdef x == r then [] else [ moved ])
  | Op.Call when is_two_address u -> (
      let r = Isa.rdef u in
      match operands () with
      | x :: rest when Isa.rdef x != r ->
          let over = Ops.cast r (dtype x) in
          let u' = Ops.replace u ~src:(Ops.body u :: over :: rest) in
          Some (u', [ move x r; u' ])
      | _ -> None)
  | _ -> None

(* The frame

   The stack pointer moves down once, to a multiple of a vector register's
   bytes, as a call needs, and the frame holds what it was. *)

let assign_spill_slot ctx r =
  reserve ctx (if is_vector r then vector_bytes else 8)

let spill at r =
  let row =
    if is_vector r then of_width (8 * vector_bytes) vstore
    else of_width 64 store
  in
  ins Dtype.Void row (in_frame at @ [ r ])

(* A row's operands start with the register it defines, which its sources leave
   out unless it is tied. *)
let from_slot u k =
  match row_of u with
  | Some ({ reads = Some { commutes; _ }; _ } as row) ->
      let defined = if Isa.regs u = [] || row.tied then 0 else 1 in
      let m = Option.get (List.find_index is_replaced row.operands) - defined in
      if k = m || (commutes && k = m - 1) then
        let others =
          List.filteri (fun i _ -> i <> k) (Ops.src_without_body u)
        in
        let srcs at = List.take m others @ in_frame at @ List.drop m others in
        let form = Option.get (on_memory row) in
        Some (fun at -> ins ~regs:(Isa.regs u) (dtype u) form (srcs at))
      else None
  | _ -> None

let fill at r =
  let row =
    if is_vector r then of_width (8 * vector_bytes) vload else of_width 64 load
  in
  ins ~regs:[ r ] (dtype r) row (in_frame at)

let framed (ctx : Isa.linear_ctx) lines =
  let written = Ops.dedup_nodes (List.concat_map Isa.regs lines) in
  let written = List.filter (is Op.Buffer) written in
  let saved = List.filter (fun r -> List.mem (number r) callee) written in
  let saves = List.map (fun r -> (assign_spill_slot ctx r, r)) saved in
  let each f = List.map (fun (at, r) -> f at r) saves in
  let dt = Dtype.Uint64 in
  let leave =
    let ret = ins Dtype.Void ret [ stack_pointer ] in
    if List.exists is_vector written then
      [ ins Dtype.Void vzeroupper [ stack_pointer ]; ret ]
    else [ ret ]
  in
  let calls u =
    match row_of u with Some { mnemonic = "call"; _ } -> true | _ -> false
  in
  if ctx.stack_size = 0 && not (List.exists calls lines) then lines @ leave
  else
    let entered = Isa.reg rax in
    let at = assign_spill_slot ctx entered in
    let down row n =
      ins ~regs:[ stack_pointer ] dt (of_width 64 row) [ stack_pointer; imm n ]
    in
    List.concat
      [
        [
          move stack_pointer entered;
          down sub_imm ctx.stack_size;
          down and_imm (-vector_bytes);
          spill at entered;
        ];
        each spill;
        lines;
        each fill;
        [ fill at stack_pointer ];
        leave;
      ]

let each f =
  Ops.Pattern_matcher.fold (fun () ->
      [
        Ops.Pattern_matcher.rule_ctx (Ops.Upat.v ~op:Op.Set.all ~name:"u" ())
          (fun ctx m -> f ctx (m "u"));
      ])

(* The listing *)

let listing lines =
  let labels = Ops.Tbl.create 16 in
  let label u =
    match Ops.Tbl.find_opt labels u with
    | Some l -> l
    | None ->
        let l = Ops.Tbl.length labels in
        Ops.Tbl.replace labels u l;
        l
  in
  let register u = Register (number (Isa.rdef u)) in
  let integer u = Option.get (literal u) in
  (* A row leaves out what its instruction only waits for: the flags, and
     rdx. *)
  let rec arguments operands srcs =
    match (operands, srcs) with
    | [], _ -> []
    | [ M 0 ], [ table ] -> [ Label (label table) ]
    | M _ :: operands, base :: index :: scale :: disp :: srcs ->
        let index =
          if index == none then None
          else Some (number (Isa.rdef index), Int64.to_int (integer scale))
        in
        let base = number (Isa.rdef base) in
        Memory { base; index; disp = Int64.to_int (integer disp) }
        :: arguments operands srcs
    | Imm _ :: operands, u :: srcs ->
        Immediate (integer u) :: arguments operands srcs
    | Target :: operands, u :: srcs ->
        Label (label u) :: arguments operands srcs
    | (R _ | V _) :: operands, u :: srcs ->
        register u :: arguments operands srcs
    | _, [] -> invalid_arg "an instruction lacks an operand"
    | M _ :: _, _ -> invalid_arg "an address is four operands"
  in
  let line u =
    match row_of u with
    | None when Isa.is_label u ->
        Some (Mark (label (List.hd (Ops.src_without_body u))))
    | None -> None
    | Some row ->
        let srcs = Ops.src_without_body u in
        let srcs =
          if Isa.regs u = [] then srcs
          else if row.tied then u :: List.tl srcs
          else u :: srcs
        in
        Some (Ins (row, arguments row.operands srcs))
  in
  (* A table stands after the code. *)
  let table u =
    match Ops.arg u with
    | Bytes bytes when is Op.Binary u -> [ Mark (label u); Data bytes ]
    | _ -> []
  in
  List.filter_map line lines @ List.concat_map table lines

(* The renderer *)

let em_x86_64 = 62 (* ELF's number of the machine *)

let isa =
  {
    Isa.pre_isel_matcher = Isa.pre_isel_matcher;
    isel_matcher;
    pre_regalloc_matcher = each before_allocation;
    is_two_address;
    assign_spill_slot;
    spill;
    fill;
    from_slot;
    insert_linearized = framed;
    post_regalloc_matcher = each after_allocation;
    asm =
      (fun _ lines ->
        assemble (listing (Ops.src lines))
        |> Rig_elf.of_code ~machine:em_x86_64 ~symbol:Compiled_text.symbol);
  }

(* What a kernel's instructions follow, in place of a compiler's name. Its
   encoder is in the digest of this library. *)
let compiler =
  Renderer.Compiler.v
    ~cachekey:(fun () -> "x86-64 instructions")
    (fun _ -> invalid_arg "X86 compiles no source")

(* The features that the rows need are x86-64-v3's. *)
let check_target arch =
  let cpu = Cpu_arch.of_string arch in
  let lacks f = String.starts_with ~prefix:"-" f in
  if
    cpu.machine <> "x86_64"
    || (not (List.mem cpu.cpu [ "x86-64-v3"; "x86-64-v4" ]))
    || List.exists lacks cpu.features
  then
    invalid_argf
      "kernels in x86-64 instructions need a processor of level x86-64-v3 or \
       above, with AVX2, FMA and BMI2, and this one is %s"
      arch;
  cpu

let operations =
  Op.
    [
      Add;
      Sub;
      Mul;
      Neg;
      Truncdiv;
      Truncmod;
      Fdiv;
      Sqrt;
      Trunc;
      And;
      Or;
      Xor;
      Shl;
      Shr;
      Cmplt;
      Cmpeq;
      Cmpne;
      Where;
      Mulacc;
    ]

let renderer (target : Helpers.Target.t) =
  let cpu = check_target target.arch in
  let native dt = not (Dtype.mem dt Dtype.fp8s) in
  let fma dt = Dtype.mem dt Dtype.[ Float32; Float64 ] in
  Renderer.v ~name:"X86" ?registers:(Cpu_arch.registers cpu)
    ~private_max:(Renderer.host_stack * 3 / 4)
    ~vector_lanes:max_int ~has_local:false ~local_threads_max:1 ~simd_threads:1
    ~global_max:[ 1; 0; 0 ] ~launch_members:1 ~packed_args:true ~extra_matcher
    ~code_for_op:(List.map (fun o -> (o, fun _ _ -> "")) operations)
    ~native ~fma ~compiler ~isa
    ~render:(fun lines -> print (listing lines))
    target
