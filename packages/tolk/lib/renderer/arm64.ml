(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Listing

let strf = Printf.sprintf

(* Instructions

   Arm's Architecture Reference Manual (DDI 0487, C6 and C7) has a page for
   each, with its word. *)

type index = Imm5 | Imm4 | Hlm

type immediate =
  | Uint of int * int
  | Arith
  | Logical of int
  | Halfword of int
  | Scale
  | Lsl of int
  | Shl of int
  | Shr of int
  | Byte
  | Cond
  | Cond_not

type distance = Imm26 | Imm19

type operand =
  | R of int * int
  | Sp of int
  | V of (int * int) * int
  | Lane of int * int * index
  | M of int
  | Imm of immediate
  | Target of distance

type row = (operand, int) Listing.row

let letter = function 8 -> "b" | 16 -> "h" | 32 -> "s" | 64 -> "d" | _ -> "q"

let kind_name = function
  | R (32, _) -> "w"
  | R _ | Sp _ -> "x"
  | V ((elt, bits), _) when elt = bits -> letter elt
  | V ((elt, bits), _) -> strf "v.%d%s" (bits / elt) (letter elt)
  | Lane (elt, _, _) -> strf "v.%s[]" (letter elt)
  | M _ -> "m"
  | Imm (Halfword _ | Scale) -> "lsl imm"
  | Imm (Cond | Cond_not) -> "cond"
  | Imm _ -> "imm"
  | Target _ -> "label"

let row ?tied mnemonic word operands =
  Listing.row ?tied ~kind:kind_name mnemonic operands word

(* Where registers stand in a word, from the bit named: the one written, those
   read, and the third one read. *)
let rd = 0
let rn = 5
let rm = 16
let ra = 10
let bit at is_set = if is_set then 1 lsl at else 0

(* The base-2 logarithm of [bits] over a byte's. *)
let log2_bytes = function 8 -> 0 | 16 -> 1 | 32 -> 2 | 64 -> 3 | _ -> 4
let size elt = log2_bytes elt lsl 22

(* General registers. Bit 31 tells 64 bits from 32. *)

let words = [ 32; 64 ]
let widths = [ 8; 16; 32; 64 ]
let sf w = bit 31 (w = 64)

let general ?tied ?(imm = []) mnemonic word places =
  family words (fun w ->
      let registers = List.map (fun at -> R (w, at)) places in
      row ?tied mnemonic (word lor sf w) (registers @ imm))

let mov = general "mov" 0x2a0003e0 [ rd; rm ]
let add = general "add" 0x0b000000 [ rd; rn; rm ]
let sub = general "sub" 0x4b000000 [ rd; rn; rm ]
let and_ = general "and" 0x0a000000 [ rd; rn; rm ]
let orr = general "orr" 0x2a000000 [ rd; rn; rm ]
let eor = general "eor" 0x4a000000 [ rd; rn; rm ]
let neg = general "neg" 0x4b0003e0 [ rd; rm ]
let cmp = general "cmp" 0x6b00001f [ rn; rm ]
let mul = general "mul" 0x1b007c00 [ rd; rn; rm ]

(* [d, a, b, c]: [d = c + a * b], and [d = c - a * b]. *)
let madd = general "madd" 0x1b000000 [ rd; rn; rm; ra ]
let msub = general "msub" 0x1b008000 [ rd; rn; rm; ra ]
let udiv = general "udiv" 0x1ac00800 [ rd; rn; rm ]
let sdiv = general "sdiv" 0x1ac00c00 [ rd; rn; rm ]

(* By a register's count modulo the width. *)
let lsl_ = general "lsl" 0x1ac02000 [ rd; rn; rm ]
let lsr_ = general "lsr" 0x1ac02400 [ rd; rn; rm ]
let asr_ = general "asr" 0x1ac02800 [ rd; rn; rm ]

(* A base and an index times a power of two, as an address is. *)
let add_scaled =
  row "add" 0x8b000000 [ R (64, rd); R (64, rn); R (64, rm); Imm Scale ]

(* Those of 64 bits alone compute with the stack pointer. *)
let add_sub_imm mnemonic word =
  family words (fun w ->
      let r at = if w = 64 then Sp at else R (w, at) in
      row mnemonic (word lor sf w) [ r rd; r rn; Imm Arith ])

let add_imm = add_sub_imm "add" 0x11000000
let sub_imm = add_sub_imm "sub" 0x51000000
let cmp_imm = general "cmp" 0x7100001f [ rn ] ~imm:[ Imm Arith ]

let logical mnemonic word =
  family words (fun w ->
      row mnemonic (word lor sf w) [ R (w, rd); R (w, rn); Imm (Logical w) ])

let and_imm = logical "and" 0x12000000
let orr_imm = logical "orr" 0x32000000
let eor_imm = logical "eor" 0x52000000

(* A constant, 16 bits at a time: the others are zeros, ones, or kept. *)
let wide ?tied mnemonic word =
  family words (fun w ->
      row ?tied mnemonic
        (word lor sf w)
        [ R (w, rd); Imm (Uint (16, 5)); Imm (Halfword w) ])

let movn = wide "movn" 0x12800000
let movz = wide "movz" 0x52800000
let movk = wide ~tied:true "movk" 0x72800000

(* Shifts by a constant and extensions are one instruction, which rotates by its
   [immr], at bit 16, and keeps the bits up to its [imms], at 10. *)
let bitfield w word = word lor sf w lor bit 22 (w = 64)
let imms n = n lsl 10

let lsl_imm =
  family words (fun w ->
      row "lsl" (bitfield w 0x53000000) [ R (w, rd); R (w, rn); Imm (Lsl w) ])

let shift_right mnemonic word =
  family words (fun w ->
      let count = Imm (Uint ((if w = 64 then 6 else 5), 16)) in
      row mnemonic
        (bitfield w word lor imms (w - 1))
        [ R (w, rd); R (w, rn); count ])

let lsr_imm = shift_right "lsr" 0x53000000
let asr_imm = shift_right "asr" 0x13000000

(* By the width written, then the one read. *)
let sxt =
  family
    (pairs words [ 8; 16 ] @ [ (64, 32) ])
    (fun (w, from) ->
      let mnemonic =
        match from with 8 -> "sxtb" | 16 -> "sxth" | _ -> "sxtw"
      in
      row mnemonic
        (bitfield w 0x13000000 lor imms (from - 1))
        [ R (w, rd); R (32, rn) ])

(* Conditions on the flags of a compare, each beside its inverse, one bit away:
   equal or not, unsigned not less or less, less or not of floats, signed not
   less or less. A NaN compares neither equal nor less by [mi], and less by
   [lt]. *)

let eq = 0
let ne = 1
let hs = 2
let lo = 3
let mi = 4
let pl = 5
let ge = 10
let lt = 11
let inverse c = c lxor 1

let conditions =
  [
    (eq, "eq");
    (ne, "ne");
    (hs, "hs");
    (lo, "lo");
    (mi, "mi");
    (pl, "pl");
    (ge, "ge");
    (lt, "lt");
  ]

(* [d, a, b, c] is [a] where [c] holds and [b] elsewhere. *)
let csel = general "csel" 0x1a800000 [ rd; rn; rm ] ~imm:[ Imm Cond ]

(* [cset] adds one to zero where the inverse of its condition fails. *)
let cset = row "cset" 0x1a9f07e0 [ R (32, rd); Imm Cond_not ]

let jump =
  family (List.map fst conditions) (fun c ->
      row ("b." ^ List.assoc c conditions) (0x54000000 lor c) [ Target Imm19 ])

let b = row "b" 0x14000000 [ Target Imm26 ]
let ret = row "ret" 0xd65f03c0 []

(* Loads and stores. Those of general registers narrower than 32 bits fill the
   rest with zeros. *)

(* The word of an access to an address without its offset. *)
let access bits ~vector ~load =
  let log2 = log2_bytes bits in
  0x38000000
  lor ((log2 land 3) lsl 30)
  lor bit 26 vector
  lor bit 23 (log2 = 4)
  lor bit 22 load

let general_access mnemonic ~load =
  family widths (fun bits ->
      let suffix = match bits with 8 -> "b" | 16 -> "h" | _ -> "" in
      row (mnemonic ^ suffix)
        (access bits ~vector:false ~load)
        [ R (max bits 32, rd); M bits ])

let ldr = general_access "ldr" ~load:true
let str = general_access "str" ~load:false

(* By the bits moved, the low ones of the register. A load zeroes the rest. *)
let vector_access mnemonic ~load =
  family (widths @ [ 128 ]) (fun bits ->
      row mnemonic
        (access bits ~vector:true ~load)
        [ V ((bits, bits), rd); M bits ])

let vldr = vector_access "ldr" ~load:true
let vstr = vector_access "str" ~load:false

(* Vector registers. An instruction's type is the bits of an element, then those
   computed: [(32, 32)] is one float32 and [(32, 128)] four of them. One that
   leaves part of the register zeroes it, but for [ins]. *)

let full elt = (elt, 128)
let vectors t places = List.map (fun at -> V (t, at)) places

(* Every one of the 16 bytes is one of eight bits. *)
let movi = row "movi" 0x4f00e400 [ V (full 8, rd); Imm Byte ]

(* Floats. Those of 16 bits are FEAT_FP16's, but for moves and conversions to
   other floats. *)

let floats = [ 16; 32; 64 ]
let float_types = List.concat_map (fun elt -> [ (elt, elt); full elt ]) floats

(* The type of a float outside vectors. *)
let ftype = function 16 -> 3 lsl 22 | 32 -> 0 | _ -> 1 lsl 22

(* The bits of a float, from a general register or to one. *)
let vmov_of_gpr =
  family words (fun w ->
      row "fmov" (0x1e270000 lor ftype w lor sf w) [ V ((w, w), rd); R (w, rn) ])

let gpr_of_vmov =
  family words (fun w ->
      row "fmov" (0x1e260000 lor ftype w lor sf w) [ R (w, rd); V ((w, w), rn) ])

let scalar ?(imm = []) mnemonic word places =
  family floats (fun elt ->
      row mnemonic (word lor ftype elt) (vectors (elt, elt) places @ imm))

(* The word on elements of [elt] bits of an instruction on vectors, from the one
   on four float32. Halves came later, elsewhere: bits 21, 15 and 14 of an
   instruction on two vectors are then zeros and 22 is one, and on one vector
   bits 22, 20 and 19 are ones. *)
let of_two elt word =
  match elt with
  | 16 -> word land lnot 0x20c000 lor 0x400000
  | 32 -> word
  | _ -> word lor 0x400000

let of_one elt word =
  match elt with 16 -> word lor 0x580000 | 32 -> word | _ -> word lor 0x400000

let on_floats of_elt places mnemonic one four =
  family float_types (fun ((elt, bits) as t) ->
      let word = if elt = bits then one lor ftype elt else of_elt elt four in
      row mnemonic word (vectors t places))

let binary = on_floats of_two [ rd; rn; rm ]
let unary = on_floats of_one [ rd; rn ]
let fadd = binary "fadd" 0x1e202800 0x4e20d400
let fsub = binary "fsub" 0x1e203800 0x4ea0d400
let fmul = binary "fmul" 0x1e200800 0x6e20dc00
let fdiv = binary "fdiv" 0x1e201800 0x6e20fc00

(* [fneg] and [fabs] change the sign's bit alone, a NaN's too. *)
let fneg = unary "fneg" 0x1e214000 0x6ea0f800
let fabs = unary "fabs" 0x1e20c000 0x4ea0f800
let fsqrt = unary "fsqrt" 0x1e21c000 0x6ea1f800

(* Rounds toward zero. *)
let frintz = unary "frintz" 0x1e25c000 0x4ea19800

(* [d, a, b, c]: [d = c + a * b], rounded once. *)
let fmadd = scalar "fmadd" 0x1f000000 [ rd; rn; rm; ra ]
let fcmp = scalar "fcmp" 0x1e202000 [ rn; rm ]
let fcsel = scalar "fcsel" 0x1e200c00 [ rd; rn; rm ] ~imm:[ Imm Cond ]

let on_vectors ?tied mnemonic word =
  family floats (fun elt ->
      row ?tied mnemonic (of_two elt word) (vectors (full elt) [ rd; rn; rm ]))

(* [d, a, b]: [d = d + a * b], rounded once. *)
let fmla = on_vectors ~tied:true "fmla" 0x4e20cc00

(* With every [b] one element of its register, of v0 to v15 for halves. *)
let fmla_lane =
  family floats (fun elt ->
      let size = if elt = 16 then 0 else size elt in
      row ~tied:true "fmla" (0x4f001000 lor size)
        (vectors (full elt) [ rd; rn ] @ [ Lane (elt, rm, Hlm) ]))

(* Masks, as wide as the elements compared. *)
let fcmeq = on_vectors "fcmeq" 0x4e20e400
let fcmgt = on_vectors "fcmgt" 0x6ea0e400

(* Conversions. Between floats, by the width read, then the one written. *)
let fcvt =
  family
    (List.filter (fun (a, b) -> a <> b) (pairs floats floats))
    (fun (from, elt) ->
      (* The type written stands seven bits below the one read. *)
      row "fcvt"
        (0x1e224000 lor ftype from lor (ftype elt lsr 7))
        [ V ((elt, elt), rd); V ((from, from), rn) ])

(* The vector of the low 64 bits, whose elements another holds at twice their
   width. *)
let half elt = (elt, 64)
let double elt = full (2 * elt)

(* Between the two, by the narrower width. *)
let fcvtl =
  family [ 16; 32 ] (fun elt ->
      row "fcvtl"
        (0x0e217800 lor bit 22 (elt = 32))
        [ V (double elt, rd); V (half elt, rn) ])

let fcvtn =
  family [ 16; 32 ] (fun elt ->
      row "fcvtn"
        (0x0e216800 lor bit 22 (elt = 32))
        [ V (half elt, rd); V (double elt, rn) ])

(* With a general register, by the float's width, then the register's. From a
   float they round toward zero, and give the nearest integer there is for one
   out of range and zero for a NaN. *)
let with_gpr operands mnemonic word =
  family (pairs floats words) (fun (elt, w) ->
      row mnemonic (word lor ftype elt lor sf w) (operands (elt, elt) w))

let of_int = with_gpr (fun t w -> [ V (t, rd); R (w, rn) ])
let to_int = with_gpr (fun t w -> [ R (w, rd); V (t, rn) ])
let scvtf = of_int "scvtf" 0x1e220000
let ucvtf = of_int "ucvtf" 0x1e230000
let fcvtzs = to_int "fcvtzs" 0x1e380000
let fcvtzu = to_int "fcvtzu" 0x1e390000

(* Of each element, to an integer of its width or from it. *)
let convert mnemonic word =
  family floats (fun elt ->
      row mnemonic (of_one elt word) (vectors (full elt) [ rd; rn ]))

let vscvtf = convert "scvtf" 0x4e21d800
let vucvtf = convert "ucvtf" 0x6e21d800
let vfcvtzs = convert "fcvtzs" 0x4ea1b800
let vfcvtzu = convert "fcvtzu" 0x6ea1b800

(* Integers, by the bits of an element. *)

let ints ?tied ?(elts = widths) ?(places = [ rd; rn; rm ]) mnemonic word =
  family elts (fun elt ->
      row ?tied mnemonic (word lor size elt) (vectors (full elt) places))

let narrow = [ 8; 16; 32 ]
let vadd = ints "add" 0x4e208400
let vsub = ints "sub" 0x6e208400
let vneg = ints "neg" 0x6e20b800 ~places:[ rd; rn ]
let vmul = ints "mul" 0x4e209c00 ~elts:narrow
let mla = ints "mla" 0x4e209400 ~elts:narrow ~tied:true
let cmeq = ints "cmeq" 0x6e208c00
let cmgt = ints "cmgt" 0x4e203400
let cmhi = ints "cmhi" 0x6e203400

(* To the left by the signed low byte of each element of a register, so to the
   right by a negative one. *)
let sshl = ints "sshl" 0x4e204400
let ushl = ints "ushl" 0x6e204400

(* The products, of 64 bits, of two 32-bit integers each. *)
let umull =
  row "umull" 0x2ea0c000 (V (full 64, rd) :: vectors (half 32) [ rn; rm ])

let bits ?tied mnemonic word =
  row ?tied mnemonic word (vectors (full 8) [ rd; rn; rm ])

let vand = bits "and" 0x4e201c00
let vorr = bits "orr" 0x4ea01c00
let veor = bits "eor" 0x6e201c00

(* [d, a, b] is [a]'s bits where [d]'s are ones and [b]'s elsewhere. *)
let bsl = bits ~tied:true "bsl" 0x6e601c00

let shift_imm mnemonic word count =
  family widths (fun elt ->
      row mnemonic word (vectors (full elt) [ rd; rn ] @ [ Imm (count elt) ]))

let shl = shift_imm "shl" 0x4f005400 (fun elt -> Shl elt)
let sshr = shift_imm "sshr" 0x4f000400 (fun elt -> Shr elt)
let ushr = shift_imm "ushr" 0x6f000400 (fun elt -> Shr elt)

(* The low half's elements at twice their width, by the width read: [uzp1]
   narrows. *)
let extend mnemonic word =
  family narrow (fun elt ->
      row mnemonic
        (word lor (elt lsl 16))
        [ V (double elt, rd); V (half elt, rn) ])

let sxtl = extend "sxtl" 0x0f00a400
let uxtl = extend "uxtl" 0x2f00a400

(* Sums of products of neighbours, into 32 bits: four of bytes, and eight of two
   rows by two. The first two are FEAT_DotProd's, the others FEAT_I8MM's, with
   unsigned by signed bytes in [usdot]. *)
let dot mnemonic word =
  row ~tied:true mnemonic word (V (full 32, rd) :: vectors (full 8) [ rn; rm ])

let sdot = dot "sdot" 0x4e809400
let udot = dot "udot" 0x6e809400
let usdot = dot "usdot" 0x4e809c00
let smmla = dot "smmla" 0x4e80a400

(* Lanes, by the bits of one. A general register holds it in 32 bits or 64. *)

let gpr_of elt at = R (max elt 32, at)

let dup_of_gpr =
  family widths (fun elt ->
      row "dup"
        (0x4e000c00 lor (elt lsl 13))
        [ V (full elt, rd); gpr_of elt rn ])

let dup =
  family widths (fun elt ->
      row "dup" 0x4e000400 [ V (full elt, rd); Lane (elt, rn, Imm5) ])

let ins_of_gpr =
  family widths (fun elt ->
      row ~tied:true "ins" 0x4e001c00 [ Lane (elt, rd, Imm5); gpr_of elt rn ])

let ins =
  family widths (fun elt ->
      row ~tied:true "ins" 0x6e000400
        [ Lane (elt, rd, Imm5); Lane (elt, rn, Imm4) ])

let umov =
  family widths (fun elt ->
      row "umov"
        (0x0e003c00 lor bit 30 (elt = 64))
        [ gpr_of elt rd; Lane (elt, rn, Imm5) ])

(* The 16 bytes of two registers on end from a byte of the first. *)
let ext =
  row "ext" 0x6e000000 (vectors (full 8) [ rd; rn; rm ] @ [ Imm (Uint (4, 11)) ])

(* The lanes of two registers in turn, from the low halves or the high ones; and
   the even lanes of two registers on end, or the odd ones. *)
let zip1 = ints "zip1" 0x4e003800
let zip2 = ints "zip2" 0x4e007800
let uzp1 = ints "uzp1" 0x4e001800
let uzp2 = ints "uzp2" 0x4e005800

(* Apple's matrix unit (AMX)

   No assembler names these, so the names are tolk's. Their words are those of
   github.com/corsix/amx: an operation's number, then a general register, whose
   64 bits hold the operand. *)

let amx_word op = 0x00201000 lor (op lsl 5)
let amx name op = row ("amx." ^ name) (amx_word op) [ R (64, rd) ]
let amx_ldx = amx "ldx" 0
let amx_ldy = amx "ldy" 1
let amx_ldz = amx "ldz" 4
let amx_stz = amx "stz" 5
let amx_fma32 = amx "fma32" 12

(* The two that start and end the unit's state have a number of their own in
   place of a register. Three [nop] go before each. *)
let nop = row "nop" 0xd503201f []
let amx_set = row "amx.set" (amx_word 17) []
let amx_clr = row "amx.clr" (amx_word 17 lor 1) []

let rows =
  let all families = List.concat_map (List.map snd) families in
  List.concat
    [
      all [ mov; movn; movz; movk ];
      all [ add; sub; and_; orr; eor; neg; cmp ];
      all [ add_imm; sub_imm; cmp_imm; and_imm; orr_imm; eor_imm ];
      all [ mul; madd; msub; udiv; sdiv ];
      all [ lsl_; lsr_; asr_; lsl_imm; lsr_imm; asr_imm ];
      all [ sxt ];
      all [ csel ];
      all [ jump ];
      [ add_scaled; cset; b; ret ];
      all [ ldr; str; vldr; vstr ];
      all [ vmov_of_gpr; gpr_of_vmov ];
      all [ fadd; fsub; fmul; fdiv; fneg; fabs; fsqrt; frintz ];
      all [ fmadd; fcmp; fcsel ];
      all [ fmla; fmla_lane; fcmeq; fcmgt ];
      all [ fcvt; scvtf; ucvtf; fcvtzs; fcvtzu ];
      all [ fcvtl; fcvtn; vscvtf; vucvtf; vfcvtzs; vfcvtzu ];
      all [ vadd; vsub; vneg; vmul; mla; cmeq; cmgt; cmhi ];
      all [ sshl; ushl; shl; sshr; ushr; sxtl; uxtl ];
      [ movi; umull; vand; vorr; veor; bsl; sdot; udot; usdot; smmla ];
      all [ dup_of_gpr; dup; ins_of_gpr; ins; umov ];
      all [ zip1; zip2; uzp1; uzp2 ];
      [ ext; amx_ldx; amx_ldy; amx_ldz; amx_stz; amx_fma32 ];
      [ nop; amx_set; amx_clr ];
    ]

(* Arguments *)

type offset = Disp of int | Index of int * int
type address = { base : int; offset : offset }

type arg =
  | Register of int
  | Element of int * int
  | Memory of address
  | Immediate of int64
  | Label of int

type line = (operand, int, arg) Listing.line

(* Registers: the 31 general ones, the stack pointer, then the 32 vector ones.
   An instruction's word has 31 for the stack pointer or for zero. *)

let file = 32 (* registers *)
let sp = 31

let general_register row n =
  if n = 18 then refuse row "x18 is the system's"
  else if 0 <= n && n < sp then n
  else refuse row (strf "%d is no general register" n)

let base row n = if n = sp then sp else general_register row n

let vector_register row n =
  if file <= n && n < 2 * file then n - file else refuse_kind row

(* Encoding *)

(* An immediate of a logical instruction is a run of ones in an element of 2, 4
   and up to 64 bits, rotated and repeated: its fields are the rotation to the
   right, the run's length less one and the element's size, in unary. *)
let logical_field w v =
  let low bits v = Int64.(logand v (shift_right_logical (-1L) (64 - bits))) in
  let v =
    if w = 64 then v else Int64.logor (low 32 v) (Int64.shift_left v 32)
  in
  let rotate n v =
    Int64.(logor (shift_right_logical v n) (shift_left v ((64 - n) land 63)))
  in
  let rec repeats size =
    let half = size / 2 in
    if half > 1 && Int64.equal (rotate half v) v then repeats half else size
  in
  let size = repeats 64 in
  let places = List.init size Fun.id in
  let is_one n = Int64.(equal (low 1 (rotate n v)) 1L) in
  let length = List.length (List.filter is_one places) in
  if length = 0 || length = size then None
  else
    let run = low length (-1L) in
    let starts_run n = Int64.equal (low size (rotate n v)) run in
    List.find_opt starts_run places
    |> Option.map (fun start ->
        let unary = lnot ((2 * size) - 1) land 63 in
        let immr = (size - start) land (size - 1) in
        bit 22 (size = 64) lor (immr lsl 16) lor imms (unary lor (length - 1)))

(* [v] where an instruction has it, if it has a place for it. *)
let immediate_field kind v =
  let n = Int64.to_int v in
  let only valid field = if valid then Some field else None in
  match kind with
  | Logical w ->
      let fits =
        w = 64
        || Int64.(equal (shift_right v 32) 0L)
        || Int64.(equal (shift_right v 31) (-1L))
      in
      if fits then logical_field w v else None
  | _ when not (Int64.equal (Int64.of_int n) v) -> None
  | Uint (bits, at) -> only (0 <= n && n < 1 lsl bits) (n lsl at)
  | Scale -> only (0 <= n && n < 64) (n lsl 10)
  | Arith when n > 0 && n land 0xfff = 0 ->
      only (n < 1 lsl 24) ((1 lsl 22) lor ((n lsr 12) lsl 10))
  | Arith -> only (0 <= n && n < 4096) (n lsl 10)
  | Halfword w -> only (0 <= n && n < w && n mod 16 = 0) ((n / 16) lsl 21)
  | Lsl w ->
      let immr = (w - n) land (w - 1) in
      only (0 <= n && n < w) ((immr lsl 16) lor imms (w - 1 - n))
  | Shl elt -> only (0 <= n && n < elt) ((elt + n) lsl 16)
  | Shr elt -> only (0 < n && n <= elt) (((2 * elt) - n) lsl 16)
  | Byte -> only (0 <= n && n < 256) (((n lsr 5) lsl 16) lor ((n land 31) lsl 5))
  | Cond -> only (List.mem_assoc n conditions) (n lsl 12)
  | Cond_not -> only (List.mem_assoc n conditions) (inverse n lsl 12)

(* An access has three forms: a displacement counted in elements, one in bytes
   that goes below the base, and an index. *)
let address_field row bits { base = b; offset } =
  let bytes = bits / 8 in
  let offset =
    match offset with
    | Disp d when 0 <= d && d mod bytes = 0 && d / bytes < 4096 ->
        (1 lsl 24) lor ((d / bytes) lsl 10)
    | Disp d when -256 <= d && d < 256 -> (d land 511) lsl 12
    | Disp d -> refuse row (strf "a displacement of %d has no form" d)
    | Index (_, scale) when scale <> 1 && scale <> bytes ->
        refuse row (strf "%d is no scale" scale)
    | Index (n, scale) ->
        0x00206800 lor bit 12 (scale <> 1) lor (general_register row n lsl rm)
  in
  offset lor (base row b lsl rn)

let lane_field row elt at index n i =
  if i < 0 || i >= 128 / elt then refuse row (strf "%d is no lane" i);
  let bytes = elt / 8 in
  let field =
    match index with
    | Imm5 -> ((2 * i) + 1) * (bytes lsl 16)
    | Imm4 -> i * (bytes lsl 11)
    | Hlm ->
        if elt = 16 && n >= 16 then
          refuse row "its lane is of one of the first 16 registers";
        (* Three bits: one at 11, then two at 20. *)
        let i = i * bytes / 2 in
        ((i lsr 2) lsl 11) lor ((i land 3) lsl 20)
  in
  field lor (n lsl at)

(* Where the argument of an operand stands. [distance l] is that of the label
   [l], in instructions. *)
let field row ~distance operand arg =
  match (operand, arg) with
  | R (_, at), Register n -> general_register row n lsl at
  | Sp at, Register n -> base row n lsl at
  | V (_, at), Register n -> vector_register row n lsl at
  | Lane (elt, at, index), Element (n, i) ->
      lane_field row elt at index (vector_register row n) i
  | M bits, Memory a -> address_field row bits a
  | Imm kind, Immediate v -> (
      match immediate_field kind v with
      | Some field -> field
      | None -> refuse row (strf "%Ld has no encoding" v))
  | Target width, Label l ->
      let bits, at = match width with Imm26 -> (26, 0) | Imm19 -> (19, 5) in
      let d = distance l in
      if d < -(1 lsl (bits - 1)) || d >= 1 lsl (bits - 1) then
        refuse row (strf "label %d is too far" l);
      (d land ((1 lsl bits) - 1)) lsl at
  | (R _ | Sp _ | V _ | Lane _ | M _ | Imm _ | Target _), _ -> refuse_kind row

(* A conditional jump reaches 2^18 instructions, and [b] 2^25. In a listing of
   2^18 lines, [b.lt .L0] becomes [b.ge .L7], [b .L0] and the mark of [.L7], a
   label no line names. *)
let reach_labels lines =
  if List.compare_length_with lines (1 lsl 18) < 0 then lines
  else
    let label = function
      | Mark l | Ins (_, [ Label l ]) -> l
      | Ins _ | Data _ -> 0
    in
    let last =
      List.fold_left (fun last line -> max last (label line)) 0 lines
    in
    let reach i = function
      | Ins (({ operands = [ Target Imm19 ]; _ } as row), ([ Label _ ] as far))
        ->
          let over = last + 1 + i and condition = row.code land 15 in
          [
            Ins (List.assoc (inverse condition) jump, [ Label over ]);
            Ins (b, far);
            Mark over;
          ]
      | line -> [ line ]
    in
    List.concat (List.mapi reach lines)

let assemble lines =
  let lines = reach_labels lines in
  let labels = labels () in
  let place_labels at = function
    | Mark l ->
        place labels l at;
        at
    | Ins _ -> at + 4
    | Data bytes -> at + String.length bytes
  in
  let size = List.fold_left place_labels 0 lines in
  let code = Buffer.create size in
  let add (row : row) args =
    let distance l = (find labels l - Buffer.length code) asr 2 in
    let place word operand arg = word lor field row ~distance operand arg in
    let word = fold_args place row.code row args in
    Buffer.add_int32_le code (Int32.of_int word)
  in
  let line = function
    | Mark _ -> ()
    | Ins (row, args) -> add row args
    | Data bytes -> Buffer.add_string code bytes
  in
  List.iter line lines;
  Buffer.contents code

(* Printing *)

let register_name row n = "x" ^ string_of_int (general_register row n)
let base_name row n = if n = sp then "sp" else register_name row n

let add_address b row { base; offset } =
  let add = Buffer.add_string b in
  add "[";
  add (base_name row base);
  (match offset with
  | Disp 0 -> ()
  | Disp d ->
      add ", #";
      add (string_of_int d)
  | Index (n, scale) ->
      add ", ";
      add (register_name row n);
      if scale <> 1 then begin
        add ", lsl #";
        add (string_of_int (log2_bytes (8 * scale)))
      end);
  add "]"

let add_arg b (row : row) operand arg =
  let add = Buffer.add_string b in
  let numbered prefix n =
    add prefix;
    add (string_of_int n)
  in
  match (operand, arg) with
  | R (w, _), Register n ->
      numbered (if w = 64 then "x" else "w") (general_register row n)
  | Sp _, Register n -> add (base_name row n)
  | V ((elt, bits), _), Register n when elt = bits ->
      numbered (letter elt) (vector_register row n)
  | V ((elt, bits), _), Register n ->
      numbered "v" (vector_register row n);
      numbered "." (bits / elt);
      add (letter elt)
  | Lane (elt, _, _), Element (n, i) ->
      numbered "v" (vector_register row n);
      add ".";
      add (letter elt);
      numbered "[" i;
      add "]"
  | M _, Memory a -> add_address b row a
  | Imm ((Cond | Cond_not) as kind), Immediate v ->
      if Option.is_none (immediate_field kind v) then
        refuse row (strf "%Ld is no condition" v);
      add (List.assoc (Int64.to_int v) conditions)
  | Imm kind, Immediate v ->
      (match kind with Halfword _ | Scale -> add "lsl #" | _ -> add "#");
      add (Int64.to_string v)
  | Target _, Label l -> add (label_name l)
  | (R _ | Sp _ | V _ | Lane _ | M _ | Imm _ | Target _), _ -> refuse_kind row

let print lines = Listing.print add_arg (reach_labels lines)
