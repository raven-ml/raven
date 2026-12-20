(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Listing

let strf = Printf.sprintf
let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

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

type distance = Imm26 | Imm19 | Imm21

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

type offset = Disp of int | Index of int * int
type address = { base : int; offset : offset }

type arg =
  | Register of int
  | Element of int * int
  | Memory of address
  | Immediate of int64
  | Label of int

type line = (operand, int, arg) Listing.line

module type S = sig
  val rows : row list
  val assemble : line list -> string
  val print : line list -> string
  val renderer : Helpers.Target.t -> Renderer.t
end

(* The rows and the rules that select them, with the encoder and the printer
   that read them. They are made when a kernel first asks for them: made as the
   program starts, they would stay in the heap that every major collection
   walks, in programs that write no kernel with them. *)
module Make () : S = struct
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

  let on_registers ?tied ?(imm = []) mnemonic word places =
    family words (fun w ->
        let registers = List.map (fun at -> R (w, at)) places in
        row ?tied mnemonic (word lor sf w) (registers @ imm))

  let mov = on_registers "mov" 0x2a0003e0 [ rd; rm ]
  let add = on_registers "add" 0x0b000000 [ rd; rn; rm ]
  let sub = on_registers "sub" 0x4b000000 [ rd; rn; rm ]
  let and_ = on_registers "and" 0x0a000000 [ rd; rn; rm ]
  let orr = on_registers "orr" 0x2a000000 [ rd; rn; rm ]
  let eor = on_registers "eor" 0x4a000000 [ rd; rn; rm ]
  let neg = on_registers "neg" 0x4b0003e0 [ rd; rm ]
  let cmp = on_registers "cmp" 0x6b00001f [ rn; rm ]
  let mul = on_registers "mul" 0x1b007c00 [ rd; rn; rm ]

  (* [d, a, b, c]: [d = c + a * b], and [d = c - a * b]. *)
  let madd = on_registers "madd" 0x1b000000 [ rd; rn; rm; ra ]
  let msub = on_registers "msub" 0x1b008000 [ rd; rn; rm; ra ]
  let udiv = on_registers "udiv" 0x1ac00800 [ rd; rn; rm ]
  let sdiv = on_registers "sdiv" 0x1ac00c00 [ rd; rn; rm ]

  (* By a register's count modulo the width. *)
  let lsl_ = on_registers "lsl" 0x1ac02000 [ rd; rn; rm ]
  let lsr_ = on_registers "lsr" 0x1ac02400 [ rd; rn; rm ]
  let asr_ = on_registers "asr" 0x1ac02800 [ rd; rn; rm ]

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
  let cmp_imm = on_registers "cmp" 0x7100001f [ rn ] ~imm:[ Imm Arith ]

  let logical mnemonic word =
    family words (fun w ->
        row mnemonic (word lor sf w) [ R (w, rd); R (w, rn); Imm (Logical w) ])

  let and_imm = logical "and" 0x12000000
  let orr_imm = logical "orr" 0x32000000
  let eor_imm = logical "eor" 0x52000000

  (* A constant, 16 bits at a time: the others are zeros, ones, or kept. *)
  let halfword ?tied mnemonic word =
    family words (fun w ->
        row ?tied mnemonic
          (word lor sf w)
          [ R (w, rd); Imm (Uint (16, 5)); Imm (Halfword w) ])

  let movn = halfword "movn" 0x12800000
  let movz = halfword "movz" 0x52800000
  let movk = halfword ~tied:true "movk" 0x72800000

  (* Shifts by a constant and extensions are one instruction, which rotates by
     its [immr], at bit 16, and keeps the bits up to its [imms], at 10. *)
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

  (* Conditions on the flags of a compare, each beside its inverse, one bit
     away: equal or not, unsigned not less or less, less or not of floats,
     signed not less or less. A NaN compares neither equal nor less by [mi], and
     less by [lt]. *)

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
  let csel = on_registers "csel" 0x1a800000 [ rd; rn; rm ] ~imm:[ Imm Cond ]

  (* [cset] adds one to zero where the inverse of its condition fails. *)
  let cset = row "cset" 0x1a9f07e0 [ R (32, rd); Imm Cond_not ]

  let jump =
    family (List.map fst conditions) (fun c ->
        row ("b." ^ List.assoc c conditions) (0x54000000 lor c) [ Target Imm19 ])

  let b = row "b" 0x14000000 [ Target Imm26 ]

  (* The address of a label. *)
  let adr = row "adr" 0x10000000 [ R (64, rd); Target Imm21 ]

  (* The function called may write the register its address is in. *)
  let blr = row ~tied:true "blr" 0xd63f0000 [ R (64, rn) ]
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
    family [ 8; 16; 32; 64; 128 ] (fun bits ->
        row mnemonic
          (access bits ~vector:true ~load)
          [ V ((bits, bits), rd); M bits ])

  let vldr = vector_access "ldr" ~load:true
  let vstr = vector_access "str" ~load:false

  (* Vector registers. An instruction's type is the bits of an element, then
     those computed: [(32, 32)] is one float32 and [(32, 128)] four of them. One
     that leaves part of the register zeroes it, but for [ins_of_gpr] and
     [ins_of_lane]. *)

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
        row "fmov"
          (0x1e270000 lor ftype w lor sf w)
          [ V ((w, w), rd); R (w, rn) ])

  let gpr_of_vmov =
    family words (fun w ->
        row "fmov"
          (0x1e260000 lor ftype w lor sf w)
          [ R (w, rd); V ((w, w), rn) ])

  let scalar ?(imm = []) ?(elts = floats) mnemonic word places =
    family elts (fun elt ->
        row mnemonic (word lor ftype elt) (vectors (elt, elt) places @ imm))

  (* The word on elements of [elt] bits of an instruction on vectors, from the
     one on four float32. Halves came later, elsewhere: bits 21, 15 and 14 of an
     instruction on two vectors are then zeros and 22 is one, and on one vector
     bits 22, 20 and 19 are ones. *)
  let of_two elt word =
    match elt with
    | 16 -> word land lnot 0x20c000 lor 0x400000
    | 32 -> word
    | _ -> word lor 0x400000

  let of_one elt word =
    match elt with
    | 16 -> word lor 0x580000
    | 32 -> word
    | _ -> word lor 0x400000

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

  (* Changes the sign's bit alone, a NaN's too. *)
  let fneg = unary "fneg" 0x1e214000 0x6ea0f800
  let fsqrt = unary "fsqrt" 0x1e21c000 0x6ea1f800

  (* Rounds toward zero. *)
  let frintz = unary "frintz" 0x1e25c000 0x4ea19800

  (* [d, a, b, c]: [d = c + a * b], rounded once. *)
  let fmadd = scalar "fmadd" 0x1f000000 [ rd; rn; rm; ra ]
  let fcmp = scalar "fcmp" 0x1e202000 [ rn; rm ]

  let fcsel =
    scalar "fcsel" 0x1e200c00 [ rd; rn; rm ] ~imm:[ Imm Cond ] ~elts:words

  let on_vectors ?tied mnemonic word =
    family floats (fun elt ->
        row ?tied mnemonic (of_two elt word) (vectors (full elt) [ rd; rn; rm ]))

  (* [d, a, b]: [d = d + a * b], rounded once. *)
  let fmla = on_vectors ~tied:true "fmla" 0x4e20cc00

  (* With every [b] one element of its register, of v0 to v15 for halves. *)
  let by_element ?tied mnemonic word =
    family floats (fun elt ->
        let size = if elt = 16 then 0 else size elt in
        row ?tied mnemonic (word lor size)
          (vectors (full elt) [ rd; rn ] @ [ Lane (elt, rm, Hlm) ]))

  let fmla_lane = by_element ~tied:true "fmla" 0x4f001000
  let fmul_lane = by_element "fmul" 0x4f009000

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

  (* Between the two, by the narrower width. [fcvtl2] reads the high 64 bits. *)
  let fcvtl =
    family [ 16; 32 ] (fun elt ->
        row "fcvtl"
          (0x0e217800 lor bit 22 (elt = 32))
          [ V (double elt, rd); V (half elt, rn) ])

  let fcvtl2 =
    family [ 16; 32 ] (fun elt ->
        row "fcvtl2"
          (0x4e217800 lor bit 22 (elt = 32))
          [ V (double elt, rd); V (full elt, rn) ])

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

  (* Where two have a one in common. *)
  let cmtst = ints "cmtst" 0x4e208c00
  let cmgt = ints "cmgt" 0x4e203400
  let cmhi = ints "cmhi" 0x6e203400

  (* To the left by the signed low byte of each element of a register, so to the
     right by a negative one. *)
  let sshl = ints "sshl" 0x4e204400
  let ushl = ints "ushl" 0x6e204400

  (* The products, of 64 bits, of two 32-bit integers each. *)
  let umull =
    row "umull" 0x2ea0c000 (V (full 64, rd) :: vectors (half 32) [ rn; rm ])

  let bitwise ?tied mnemonic word =
    row ?tied mnemonic word (vectors (full 8) [ rd; rn; rm ])

  let vand = bitwise "and" 0x4e201c00
  let vorr = bitwise "orr" 0x4ea01c00
  let veor = bitwise "eor" 0x6e201c00

  (* [d, a, b] is [a]'s bits where [d]'s are ones and [b]'s elsewhere. *)
  let bsl = bitwise ~tied:true "bsl" 0x6e601c00

  let shift_imm mnemonic word count =
    family widths (fun elt ->
        row mnemonic word (vectors (full elt) [ rd; rn ] @ [ Imm (count elt) ]))

  let shl = shift_imm "shl" 0x4f005400 (fun elt -> Shl elt)
  let sshr = shift_imm "sshr" 0x4f000400 (fun elt -> Shr elt)
  let ushr = shift_imm "ushr" 0x6f000400 (fun elt -> Shr elt)

  (* The elements at twice their width, by the width read: those of the low
     half, then those of the high one. [uzp1] narrows. *)
  let extend mnemonic word =
    family narrow (fun elt ->
        row mnemonic
          (word lor (elt lsl 16))
          [ V (double elt, rd); V (half elt, rn) ])

  let extend_high mnemonic word =
    family narrow (fun elt ->
        row mnemonic
          (word lor (elt lsl 16))
          [ V (double elt, rd); V (full elt, rn) ])

  let sxtl = extend "sxtl" 0x0f00a400
  let uxtl = extend "uxtl" 0x2f00a400
  let sxtl2 = extend_high "sxtl2" 0x4f00a400
  let uxtl2 = extend_high "uxtl2" 0x6f00a400

  (* Sums of products of neighbours, into 32 bits: four of bytes, and eight of
     two rows by two. The first two are FEAT_DotProd's, the others FEAT_I8MM's,
     with unsigned by signed bytes in [usdot]. *)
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

  let ins_of_lane =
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
    row "ext" 0x6e000000
      (vectors (full 8) [ rd; rn; rm ] @ [ Imm (Uint (4, 11)) ])

  (* The lanes of two registers in turn, from the low halves or the high ones;
     and the even lanes of two registers on end, or the odd ones, which for
     lanes of 64 bits are the same. *)
  let zip1 = ints "zip1" 0x4e003800
  let zip2 = ints "zip2" 0x4e007800
  let uzp1 = ints "uzp1" 0x4e001800 ~elts:narrow
  let uzp2 = ints "uzp2" 0x4e005800 ~elts:narrow

  (* Apple's matrix unit (AMX)

     No assembler names these, so the names are tolk's. Their words are those of
     github.com/corsix/amx: an operation's number, then a general register,
     whose 64 bits hold the operand. *)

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
        [ add_scaled; adr; cset; b; blr; ret ];
        all [ ldr; str; vldr; vstr ];
        all [ vmov_of_gpr; gpr_of_vmov ];
        all [ fadd; fsub; fmul; fdiv; fneg; fsqrt; frintz ];
        all [ fmadd; fcmp; fcsel ];
        all [ fmla; fmla_lane; fmul_lane; fcmeq; fcmgt ];
        all [ fcvt; scvtf; ucvtf; fcvtzs; fcvtzu ];
        all [ fcvtl; fcvtl2; fcvtn; vscvtf; vucvtf; vfcvtzs; vfcvtzu ];
        all [ vadd; vsub; vneg; vmul; mla; cmeq; cmtst; cmgt; cmhi ];
        all [ sshl; ushl; shl; sshr; ushr; sxtl; sxtl2; uxtl; uxtl2 ];
        [ movi; umull; vand; vorr; veor; bsl; sdot; udot; usdot; smmla ];
        all [ dup_of_gpr; dup; ins_of_gpr; ins_of_lane; umov ];
        all [ zip1; zip2; uzp1; uzp2 ];
        [ ext; amx_ldx; amx_ldy; amx_ldz; amx_stz; amx_fma32 ];
        [ nop; amx_set; amx_clr ];
      ]

  (* Arguments *)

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

  (* An immediate of a logical instruction is a run of ones in an element of 2,
     4 and up to 64 bits, rotated and repeated: its fields are the rotation to
     the right, the run's length less one and the element's size, in unary. *)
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
    | Byte ->
        only (0 <= n && n < 256) (((n lsr 5) lsl 16) lor ((n land 31) lsl 5))
    | Cond -> only (List.mem_assoc n conditions) (n lsl 12)
    | Cond_not -> only (List.mem_assoc n conditions) (inverse n lsl 12)

  (* A displacement of an access of [bits] has two forms: one counted in
     elements, and one in bytes that goes below the base. *)
  let displacement_field bits d =
    let bytes = bits / 8 in
    if 0 <= d && d mod bytes = 0 && d / bytes < 4096 then
      Some ((1 lsl 24) lor ((d / bytes) lsl 10))
    else if -256 <= d && d < 256 then Some ((d land 511) lsl 12)
    else None

  let address_field row bits { base = b; offset } =
    let offset =
      match offset with
      | Disp d -> (
          match displacement_field bits d with
          | Some field -> field
          | None -> refuse row (strf "a displacement of %d has no form" d))
      | Index (_, scale) when scale <> 1 && scale <> bits / 8 ->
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
     [l], in bytes. *)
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
    | Target kind, Label l -> (
        let bytes = distance l in
        let within bits d =
          if d < -(1 lsl (bits - 1)) || d >= 1 lsl (bits - 1) then
            refuse row (strf "label %d is too far" l);
          d land ((1 lsl bits) - 1)
        in
        match kind with
        | Imm26 -> within 26 (bytes asr 2)
        | Imm19 -> within 19 (bytes asr 2) lsl 5
        | Imm21 ->
            (* Its two low bits are apart, at 29. *)
            let d = within 21 bytes in
            ((d land 3) lsl 29) lor ((d lsr 2) lsl 5))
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
      let distance l = find labels l - Buffer.length code in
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

  (* Registers

     An integer or a boolean alone is in a general register. The bits above the
     value's own are unspecified, but for a boolean, which is 0 or 1 in the
     whole register. Any other value is in a vector register, from its first
     element on, the rest unspecified. Lanes of booleans are masks there, as
     wide as what they were computed from ([mask_width]). A reader of another
     width converts them ([mask]). *)

  open Selection

  let is = Ops.is
  let nth = Ops.nth
  let dtype = Ops.dtype
  let word dt = max 32 (bits dt)

  (* A kernel may write the others without restoring them. x29 and x30 are the
     caller's frame, which a debugger walks, and the return address. *)
  let callee = List.init 10 (( + ) 19) @ List.init 8 (fun n -> file + 8 + n)

  (* The registers of the arguments and those to restore go last. *)
  let general_file =
    List.map Isa.reg
      (List.init 15 (( + ) 3) @ [ 0; 1; 2 ] @ List.init 10 (( + ) 19))

  (* Lanes of halves are of the first sixteen. *)
  let low_vectors = List.init 16 (fun n -> Isa.reg (file + n))

  let vector_file =
    let first, saved = (List.take 8 low_vectors, List.drop 8 low_vectors) in
    first @ List.init 16 (fun n -> Isa.reg (file + 16 + n)) @ saved

  let number r = (Ops.param_arg_of r).slot
  let stack_pointer = Isa.reg sp
  let vector_bits = 128

  (* Whether [u] is computed in a vector register. *)
  let in_vector u = lanes u > 1 || Dtype.is_float (dtype u)
  let mask_width = Selection.mask_width ~in_vector vector_bits

  (* Legalization *)

  let rule = Ops.Pattern_matcher.rule

  (* Conversions of lanes that have no instruction, in steps that have one: each
     changes the width or the kind. All are exact but the last. *)
  let steps u x =
    let dt = dtype u and dx = dtype x in
    let w = bits dt and wx = bits dx in
    let float_of w =
      List.find (fun dt -> bits dt = w) Dtype.[ Float16; Float32; Float64 ]
    in
    let int_of w = if signed dx then sint_of w else uint_of w in
    let through dt' = Some (Ops.cast (Ops.cast x dt') dt) in
    let in_int32 v =
      Dtype.Value.(Dtype.min Int32 <= v && v <= Dtype.max Int32)
    in
    match (Dtype.is_float dx, Dtype.is_float dt) with
    | _ when lanes u = 1 || is_bool x || is_bool u || Ops.is_literal x -> None
    | true, true when w = 4 * wx -> through Float32
    | true, false when w > wx -> through (float_of w)
    | true, false when w < wx -> through (sint_of wx)
    | false, true when w > wx -> through (int_of w)
    (* An integer that float32 rounds is past the halves. One to a bfloat16 is
       left to the conversion that rounds once. *)
    | false, true when wx = 32 && w = 16 && dt <> Bfloat16 -> through Float32
    | false, true when wx = 64 && w < 64 ->
        if List.for_all in_int32 [ Ops.vmin x; Ops.vmax x ] then through Int32
        else None
    | _ -> None

  (* Lanes of 64 bits have no multiply-add, and a remainder is what a multiple
     of the divisor leaves. *)
  let composed u =
    match (Ops.op u, Ops.src u) with
    | Op.Truncmod, [ x; y ] ->
        Some Ops.O.(x - (Ops.alu x Op.Truncdiv [ y ] * y))
    | Op.Mulacc, [ x; y; z ] when lanes u > 1 && bits (dtype u) = 64 ->
        Some Ops.O.((x * y) + z)
    | _ -> None

  let extra_matcher ~fp16 =
    let emulated =
      Dtype.(if fp16 then [ Bfloat16 ] else [ Float16; Bfloat16 ])
    in
    let on ?dtype op f =
      rule (Ops.Upat.v ?dtype ~op ~name:"u" ()) (fun m -> f (m "u"))
    in
    Ops.Pattern_matcher.concat
      [
        Ops.Pattern_matcher.v (fun () ->
            [
              on ~dtype:emulated (Op.Set.of_list [ Op.Neg ]) (fun u ->
                  Some (negate_bits u));
              on ~dtype:Dtype.ints Op.Set.alu composed;
              on (Op.Set.of_list [ Op.Cast ]) (fun u -> steps u (nth u 0));
            ]);
        Cstyle.pm_defined_shift;
        Cstyle.create_non_native_float_pats emulated;
        Cstyle.pm_manual_bf16_cast;
        Ops.Pattern_matcher.v (fun () ->
            [
              on Op.Set.elementwise
                (in_registers ~in_vector ~joins_masks:true vector_bits);
            ]);
        pm_stacked_lanes;
      ]

  (* Selected instructions *)

  let ins = Lines.ins
  let of_width = Lines.of_width
  let holds kind v = Option.is_some (immediate_field kind v)

  (* The constant [v] in a general register of [w] bits, 16 at a time: over
     zeros, or over ones where they leave fewer to write. Constants of one width
     have one type, so that equal ones are one value. *)
  let constant_in_general w v =
    let parts =
      List.init (w / 16) (fun i ->
          let at = 16 * i in
          (at, Int64.(to_int (logand (shift_right_logical v at) 0xffffL))))
    in
    let others filler = List.filter (fun (_, part) -> part <> filler) parts in
    let write family srcs = ins (uint_of w) (of_width w family) srcs in
    let over family filler =
      let start (at, part) = write family [ imm (part lxor filler); imm at ] in
      let keep x (at, part) = write movk [ x; imm part; imm at ] in
      match others filler with
      | [] -> start (0, filler)
      | first :: rest -> List.fold_left keep (start first) rest
    in
    if List.compare_lengths (others 0xffff) (others 0) < 0 then over movn 0xffff
    else over movz 0

  (* [x] in a general register: put there if it is a constant. *)
  let rec general x =
    match literal x with
    | Some v -> constant_in_general (word (dtype x)) v
    | None when is Op.After x && Ops.is_literal (Ops.without_after x) ->
        Ops.after (general (nth x 0)) (List.tl (Ops.src x))
    | None -> x

  (* The integer [x] with the bits above its own as its value has them, where an
     instruction reads them. *)
  let wide x =
    let dt = dtype x in
    if in_vector x || is_bool x || bits dt >= 32 then x
    else
      let dt' = if signed dt then Dtype.Int32 else Uint32 in
      if Ops.is_literal x then Ops.cconst dt' (Ops.value x) else Ops.cast x dt'

  (* [a + v]. *)
  let plus dt a v =
    let w = word dt in
    if holds Arith v then ins dt (of_width w add_imm) [ a; imm64 v ]
    else if holds Arith (Int64.neg v) then
      ins dt (of_width w sub_imm) [ a; imm64 (Int64.neg v) ]
    else ins dt (of_width w add) [ a; constant_in_general w v ]

  (* Memory *)

  (* [base + scale * index], in one register. *)
  let scaled base scale index =
    let index = general (Ops.cast index Dtype.Int64) in
    ins Dtype.Uint64 add_scaled [ base; index; imm (log2_bytes (8 * scale)) ]

  let rec address at =
    match Ops.op at with
    | Op.Bitcast -> address (nth at 0)
    | Op.After ->
        let m = address (nth at 0) in
        { m with base = ordered m.base (List.tl (Ops.src at)) }
    | Op.Index | Op.Shrink ->
        let scale = Dtype.itemsize (dtype at) in
        let index, c, deps = terms (nth at 1) in
        let base = ordered (pointer (nth at 0)) deps in
        { base; index; scale; disp = Int64.(mul c (of_int scale)) }
    | _ -> { base = at; index = None; scale = 1; disp = 0L }

  (* The address [at] in one register. *)
  and pointer at =
    let { base; index; scale; disp } = address at in
    let base = Option.fold index ~none:base ~some:(scaled base scale) in
    if Int64.equal disp 0L then base else plus Dtype.Uint64 base disp

  (* The operands an access of [b] bits takes the address [m] as: a base and a
     displacement, which is a constant, or an index in a register and its scale.
     Accesses at several displacements share the register of base and index, and
     beyond a displacement's reach that of the multiple of 4096 below. *)
  let rec operands b m =
    match m with
    | { base; index = Some i; scale; disp = 0L } when scale = 1 || 8 * scale = b
      ->
        [ base; general (Ops.cast i Dtype.Int64); imm scale ]
    | { index = Some i; _ } ->
        operands b { m with base = scaled m.base m.scale i; index = None }
    | { base; disp; _ }
      when Option.is_some (displacement_field b (Int64.to_int disp)) ->
        [ base; imm64 disp ]
    | { base; disp; _ } ->
        let low = Int64.logand disp 4095L in
        let high = Int64.sub disp low in
        if Int64.equal high 0L then [ plus Dtype.Uint64 base low; imm 0 ]
        else
          operands b { m with base = plus Dtype.Uint64 base high; disp = low }

  (* Lanes *)

  (* The vector whose first [w] bits are [low]'s and whose next are [high]'s. *)
  let join dt w low high = ins dt (of_width w zip1) [ low; high ]

  (* [x], of [w] bits in a general register, in a vector one. *)
  let moved dt w x = ins dt (of_width (max 32 w) vmov_of_gpr) [ x ]

  (* The bits [v], of [w], in each of [n] lanes. *)
  let constant w n v =
    let dt = uint_of w in
    let byte = Int64.(to_int (logand v 0xffL)) in
    let is_byte i =
      Int64.(to_int (logand (shift_right v (8 * i)) 0xffL)) = byte
    in
    if List.for_all is_byte (List.init (w / 8) Fun.id) then
      ins Dtype.Uint8 movi [ imm byte ]
    else
      let x = constant_in_general (max 32 w) v in
      if n = 1 then moved dt w x else ins dt (of_width w dup_of_gpr) [ x ]

  (* The [b] bits at the address [at]. *)
  let load_vector ?regs dt =
    let load b at = ins ?regs dt (of_width b vldr) (operands b at) in
    load_parts ~load ~join:(join dt)

  let store_vector =
    let store b at x = ins Dtype.Void (of_width b vstr) (x :: operands b at) in
    let drop w x = ins (dtype x) ext [ x; x; imm (w / 8) ] in
    store_parts ~store ~drop

  (* [x] in a vector register: its lanes, or itself in each of [n]. *)
  let rec vector n x =
    let dt = dtype x in
    let w = bits dt in
    let repeated v k = ins dt (of_width w dup) [ v; imm k ] in
    match (literal x, lane_of x) with
    | _ when lanes x > 1 -> x
    | Some v, _ -> constant w n v
    | None, _ when is Op.After x && Ops.is_literal (Ops.without_after x) ->
        Ops.after (vector n (nth x 0)) (List.tl (Ops.src x))
    | None, _ when n = 1 -> if in_vector x then x else moved dt w x
    | None, Some (v, k) when not (is_bool x) -> repeated v k
    | None, _ when in_vector x -> repeated x 0
    | None, _ -> ins dt (of_width w dup_of_gpr) [ x ]

  (* The vector of [lanes] where one instruction gives it from one or two
     vectors. *)
  let shuffled dt w lanes =
    let whole = vector_bits / w in
    let of_two a b =
      let is_at place i l =
        let first, k = place i in
        same l (Lane ((if first then a else b), k))
      in
      let are place = List.for_all Fun.id (List.mapi (is_at place) lanes) in
      let in_turn from i = (i mod 2 = 0, from + (i / 2)) in
      let on_end k = (k < whole, k mod whole) in
      let every_other from i = on_end ((2 * i) + from) in
      let on family = Some (ins dt (of_width w family) [ a; b ]) in
      let from = match lanes with Lane (_, k) :: _ -> k | _ -> 0 in
      if are (fun i -> on_end (from + i)) then
        Some (ins dt ext [ a; b; imm (from * w / 8) ])
      else if are (in_turn 0) then on zip1
      else if are (in_turn (whole / 2)) then on zip2
      else if are (every_other 0) then on uzp1
      else if are (every_other 1) then on uzp2
      else None
    in
    let vectors =
      List.map (function Lane (v, _) -> Some v | _ -> None) lanes
    in
    if List.mem None vectors then None
    else
      match Ops.dedup_nodes (List.filter_map Fun.id vectors) with
      | [ a ] -> of_two a a
      | [ a; b ] -> of_two a b
      | _ -> None

  (* Whether [l] is the lane of [v] at the place [i], and how many of [lanes]
     are at their own. *)
  let is_in_place v i l = same l (Lane (v, i))

  let in_place v lanes =
    List.length (List.filter Fun.id (List.mapi (is_in_place v) lanes))

  (* The lane twice as wide that [l] is the low half of. *)
  let at_even_place = function
    | Lane (v, k) when k mod 2 = 0 -> Some (Lane (v, k / 2))
    | _ -> None

  (* [gather dt w lanes] is the vector of [lanes], of [w] bits each: what one
     instruction gives, or that of lanes twice as wide, or else made of vectors
     that are gathered each ([narrowed], [halved]), or lane by lane
     ([written_over]). *)
  let rec gather dt w lanes =
    let n = List.length lanes in
    if n * w > vector_bits then
      invalid_argf "ARM64 holds no vector of %d bits" (n * w);
    let alike = List.for_all (same (List.hd lanes)) lanes in
    match lanes with
    | Bits v :: _ when alike -> constant w n v
    | Scalar x :: _ when alike ->
        if n = 1 then moved dt w x else ins dt (of_width w dup_of_gpr) [ x ]
    | Lane (v, _) :: _ when in_place v lanes = n -> v
    | Lane (v, k) :: _ when alike -> ins dt (of_width w dup) [ v; imm k ]
    | _ -> (
        let pairs = if w < 64 then paired w lanes else None in
        let shuffled =
          if Option.is_none pairs then shuffled dt w lanes else None
        in
        match (pairs, shuffled) with
        | Some pairs, _ -> gather dt (2 * w) pairs
        | None, Some u -> u
        | None, None -> apart dt w lanes)

  (* [lanes] that no one instruction gives. Writing one over another vector
     takes an instruction, so most are to be in their places there, or they are
     few. *)
  and apart dt w lanes =
    let n = List.length lanes in
    let more (best, most) = function
      | Lane (v, _) when in_place v lanes > most -> (Some v, in_place v lanes)
      | _ -> (best, most)
    in
    let best, most = List.fold_left more (None, 0) lanes in
    if n < 4 || 2 * most >= n then written_over best dt w lanes
    else
      let wider = if w < 64 then List.filter_map at_even_place lanes else [] in
      if List.compare_lengths wider lanes = 0 then narrowed dt w wider
      else halved dt w lanes

  (* The low halves of the lanes [wider], of [2 * w] bits: those of two
     registers are narrowed into one at once. *)
  and narrowed dt w wider =
    let held = vector_bits / (2 * w) in
    let low = gather dt (2 * w) (List.take held wider) in
    let high =
      match List.drop held wider with
      | [] -> low
      | rest -> gather dt (2 * w) rest
    in
    ins dt (of_width w uzp1) [ low; high ]

  (* The first lanes and the rest, joined. *)
  and halved dt w lanes =
    let first = below (List.length lanes) in
    let low = gather dt w (List.take first lanes) in
    join dt (first * w) low (gather dt w (List.drop first lanes))

  (* The vector [over], or that of the first lane alone, with each lane that is
     not in its place there written over it. *)
  and written_over over dt w lanes =
    let over, is_there =
      match over with
      | Some v -> (v, is_in_place v)
      | None -> (gather dt w [ List.hd lanes ], fun i _ -> i = 0)
    in
    let write (i, x) l =
      let on family srcs = ins dt (of_width w family) (x :: imm i :: srcs) in
      let x =
        match l with
        | _ when is_there i l -> x
        | Lane (v, k) -> on ins_of_lane [ v; imm k ]
        | Scalar y -> on ins_of_gpr [ y ]
        | Bits v -> on ins_of_gpr [ constant_in_general (max 32 w) v ]
      in
      (i + 1, x)
    in
    snd (List.fold_left write (0, over) lanes)

  (* What to widen for the lanes of [x] at [w] bits each: the vector and the
     place of the first, which [x] is the lanes of from a multiple of a
     register's, or [x] itself. *)
  let part w x =
    let place_after v k i l =
      match lane_of l with
      | Some (v', k') -> v' == v && k' = k + i
      | None -> false
    in
    match Ops.src x with
    | first :: _ when is Op.Stack x -> (
        match lane_of first with
        | Some (v, k)
          when k mod (vector_bits / w) = 0
               && List.for_all Fun.id (List.mapi (place_after v k) (Ops.src x))
          ->
            (v, k)
        | _ -> (x, 0))
    | _ -> (x, 0)

  (* The lanes of [w] bits of the vector [x] from the place [at] on at twice
     their width, as many as a register holds, by the two rows for its
     halves. *)
  let widened dt (low, high) w (x, at) =
    let half = 64 / w in
    let family = if at < half then low else high in
    (ins dt (of_width w family) [ x ], at mod half)

  (* Lanes of integers, or masks, of [w] bits as lanes of [w'], a step for each
     doubling: those of [x] from the place [at] on. *)
  let rec resized dt ~signed w w' (x, at) =
    if w < w' then
      let rows = if signed then (sxtl, sxtl2) else (uxtl, uxtl2) in
      resized dt ~signed (2 * w) w' (widened dt rows w (x, at))
    else if w > w' then
      let narrower = ins dt (of_width (w / 2) uzp1) [ x; x ] in
      resized dt ~signed (w / 2) w' (narrower, at)
    else x

  (* Booleans as masks *)

  (* The booleans [u] as masks of [w] bits in [n] lanes. *)
  let mask n w u =
    if lanes u > 1 then
      let from = mask_width u in
      let ((v, _) as part) = part w u in
      let is_wider = from < w && mask_width v = from in
      resized Dtype.Bool ~signed:true from w (if is_wider then part else (u, 0))
    else
      match literal u with
      | Some v -> constant w n (Int64.neg v)
      | None ->
          let x = ins Dtype.Bool (of_width (max 32 w) neg) [ u ] in
          ins Dtype.Bool (of_width w dup_of_gpr) [ x ]

  (* [x] in [n] lanes of [w] bits, masks if it is boolean. *)
  let held n w x = if is_bool x then mask n w x else vector n x

  (* The comparison [u] of lanes, as masks as wide as what it compares. *)
  let compared_lanes u =
    let n = lanes u and w = mask_width u in
    let is_float = Dtype.is_float (compared u) in
    let value k = held n w (nth u k) in
    let compare floats ints a b =
      ins Dtype.Bool (of_width w (if is_float then floats else ints)) [ a; b ]
    in
    let xor a b = ins Dtype.Bool veor [ a; b ] in
    match Ops.op u with
    | Op.Cmpeq -> compare fcmeq cmeq (value 0) (value 1)
    | Op.Cmpne when Dtype.is_bool (compared u) -> xor (value 0) (value 1)
    | Op.Cmpne when literal (uniform (nth u 1)) = Some 0L && not is_float ->
        ins Dtype.Bool (of_width w cmtst) [ value 0; value 0 ]
    | Op.Cmpne ->
        let equal = compare fcmeq cmeq (value 0) (value 1) in
        xor equal (constant w n (-1L))
    | _ ->
        let is_signed = signed (compared u) in
        compare fcmgt (if is_signed then cmgt else cmhi) (value 1) (value 0)

  (* Arithmetic *)

  (* The compare whose flags say whether the boolean [c] holds, and their
     condition. *)
  let flags c =
    let compare a b =
      let dt = dtype a in
      let row, operands =
        match literal b with
        | _ when Dtype.is_float dt ->
            (of_width (bits dt) fcmp, [ vector 1 a; vector 1 b ])
        | Some v when holds Arith v ->
            (of_width (word dt) cmp_imm, [ general a; imm64 v ])
        | _ -> (of_width (word dt) cmp, [ general a; general b ])
      in
      ins Dtype.Void row operands
    in
    if not (compares c) then (compare c (imm 0), ne)
    else
      let dt = compared c in
      let condition =
        match Ops.op c with
        | Op.Cmplt ->
            if Dtype.is_float dt then mi else if signed dt then lt else lo
        | Op.Cmpeq -> eq
        | _ -> ne
      in
      (compare (wide (nth c 0)) (wide (nth c 1)), condition)

  (* Where [c] holds, [a], and [b] elsewhere, in general registers of [w]
     bits. *)
  let select_general dt w c a b =
    let compare, condition = flags c in
    ins dt (of_width w csel) [ general a; general b; imm condition; compare ]

  (* The operation [u] on integers or booleans alone. *)
  let on_general u =
    let dt = dtype u in
    let w = word dt in
    let a () = nth u 0 and b () = nth u 1 in
    let on ?(a = a ()) ?(b = b ()) family =
      Some (ins dt (of_width w family) [ general a; general b ])
    in
    let logical family_imm family =
      match literal (b ()) with
      | Some v when holds (Logical w) v ->
          Some (ins dt (of_width w family_imm) [ general (a ()); imm64 v ])
      | _ -> on family
    in
    let shift x family_imm family =
      match literal (b ()) with
      | Some _ -> Some (ins dt (of_width w family_imm) [ general x; b () ])
      | None -> on ~a:x family
    in
    (* A sum with a product, [family x y c] for [c + x * y] or [c - x * y]. *)
    let with_product family c product =
      let x = general (nth product 0) and y = general (nth product 1) in
      Some (ins dt (of_width w family) [ x; y; general c ])
    in
    match Ops.op u with
    | Op.Add when is Op.Mul (a ()) -> with_product madd (b ()) (a ())
    | Op.Add when is Op.Mul (b ()) -> with_product madd (a ()) (b ())
    | Op.Sub when is Op.Mul (b ()) -> with_product msub (a ()) (b ())
    | Op.Add | Op.Sub -> (
        let is_sum = Ops.op u = Op.Add in
        let signed v = if is_sum then v else Int64.neg v in
        match Option.map signed (literal (b ())) with
        | Some v when holds Arith v || holds Arith (Int64.neg v) ->
            Some (plus dt (general (a ())) v)
        | _ -> on (if is_sum then add else sub))
    | Op.Mul -> on mul
    | Op.Mulacc -> with_product madd (nth u 2) u
    | Op.And -> logical and_imm and_
    | Op.Or -> logical orr_imm orr
    | Op.Xor -> logical eor_imm eor
    | Op.Neg -> Some (ins dt (of_width w neg) [ general (a ()) ])
    | Op.Shl -> shift (a ()) lsl_imm lsl_
    | Op.Shr ->
        let x = wide (a ()) in
        if signed dt then shift x asr_imm asr_ else shift x lsr_imm lsr_
    | Op.Truncdiv ->
        on ~a:(wide (a ())) ~b:(wide (b ())) (if signed dt then sdiv else udiv)
    | Op.Where -> Some (select_general dt w (a ()) (b ()) (nth u 2))
    | _ when compares u ->
        let compare, condition = flags u in
        Some (ins dt cset [ imm condition; compare ])
    | _ -> None

  (* The products of two lanes of 64 bits, from those of their halves: the
     product of the high ones is beyond the result, and so is the upper half of
     the two others. *)
  let products dt x y =
    let on family srcs = ins dt (of_width 32 family) srcs in
    let a = vector 2 x and b = vector 2 y in
    let low v = on uzp1 [ v; v ] and high v = on uzp2 [ v; v ] in
    let has_high v = not (fits 32 v) in
    let crossed =
      match (has_high x, has_high y) with
      | false, false -> None
      | true, false -> Some (on vmul [ high a; low b ])
      | false, true -> Some (on vmul [ low a; high b ])
      | true, true -> Some (on mla [ on vmul [ high a; low b ]; low a; high b ])
    in
    let product = ins dt umull [ low a; low b ] in
    let add_crossed c =
      let c = on zip1 [ constant 64 2 0L; c ] in
      ins dt (of_width 64 vadd) [ product; c ]
    in
    Option.fold crossed ~none:product ~some:add_crossed

  (* The scalar that each lane of [x] is as the lane of a register a
     multiply-add takes, if it is one: of halves, one loaded alone, which is in
     the registers that have such lanes. *)
  let repeated_lane x =
    let s = uniform x in
    let is_loaded s = is Op.Load s && not (is_register (nth s 0)) in
    match lane_of s with
    | _ when lanes s > 1 || Ops.is_literal s -> None
    | Some lane -> if bits (dtype s) > 16 then Some lane else None
    | None -> if bits (dtype s) > 16 || is_loaded s then Some (s, 0) else None

  (* The vector and the place, counted in [w] bits, of what the lane [k] of [v]
     is the low bits of, as a narrowed integer is of a wider one. *)
  let rec low_bits w v k =
    let is_int x = Dtype.mem (dtype x) Dtype.ints in
    if
      is Op.Cast v && is_int v
      && is_int (nth v 0)
      && bits (dtype (nth v 0)) > bits (dtype v)
    then low_bits w (nth v 0) k
    else (v, k * bits (dtype v) / w)

  (* [u], a float or lanes, where instructions compute all of it. *)
  let on_vector u =
    let dt = dtype u and n = lanes u in
    let w = if is_bool u then mask_width u else bits dt in
    let is_float = Dtype.is_float dt in
    let value k = held n w (nth u k) in
    (* Families of floats have a row for one, and those of lanes are by the
       width of one. *)
    let floats family srcs =
      let key = (w, if n = 1 then w else vector_bits) in
      Option.map (fun row -> ins dt row srcs) (List.assoc_opt key family)
    in
    let on family srcs =
      Option.map (fun row -> ins dt row srcs) (List.assoc_opt w family)
    in
    let binary of_floats of_ints =
      let srcs = [ value 0; value 1 ] in
      if is_float then floats of_floats srcs else on of_ints srcs
    in
    let shift family_imm family ~by =
      match literal (uniform (nth u 1)) with
      | Some 0L -> Some (value 0)
      | Some c -> on family_imm [ value 0; imm64 c ]
      | None ->
          let count = Ops.cast (nth u 1) (uint_of w) in
          Option.bind (by (vector n count)) (fun k -> on family [ value 0; k ])
    in
    (* The product of the first two, after [srcs], by a lane where one repeats
       it. *)
    let product whole lane srcs =
      let by k (v, i) = on lane (srcs @ [ value k; v; imm i ]) in
      match (repeated_lane (nth u 0), repeated_lane (nth u 1)) with
      | Some l, _ -> by 1 l
      | None, Some l -> by 0 l
      | None, None -> whole (srcs @ [ value 0; value 1 ])
    in
    match Ops.op u with
    | Op.Add -> binary fadd vadd
    | Op.Sub -> binary fsub vsub
    | Op.Mul when w = 64 && not is_float ->
        Some (products dt (nth u 0) (nth u 1))
    | Op.Mul when is_float && n > 1 -> product (floats fmul) fmul_lane []
    | Op.Mul -> binary fmul vmul
    | Op.Fdiv -> floats fdiv [ value 0; value 1 ]
    | Op.And -> Some (ins dt vand [ value 0; value 1 ])
    | Op.Or -> Some (ins dt vorr [ value 0; value 1 ])
    | Op.Xor -> Some (ins dt veor [ value 0; value 1 ])
    | Op.Neg ->
        if is_float then floats fneg [ value 0 ] else on vneg [ value 0 ]
    | Op.Sqrt -> floats fsqrt [ value 0 ]
    | Op.Trunc -> floats frintz [ value 0 ]
    | Op.Shl -> shift shl ushl ~by:Option.some
    | Op.Shr ->
        let by count = on vneg [ count ] in
        if signed dt then shift sshr sshl ~by else shift ushr ushl ~by
    | Op.Mulacc when n = 1 -> on fmadd [ value 0; value 1; value 2 ]
    | Op.Mulacc when not is_float -> on mla [ value 2; value 0; value 1 ]
    | Op.Mulacc -> product (on fmla) fmla_lane [ value 2 ]
    | Op.Where when n = 1 ->
        let compare, condition = flags (nth u 0) in
        let row = of_width (word dt) fcsel in
        Some (ins dt row [ value 1; value 2; imm condition; compare ])
    | Op.Where -> (
        (* Lanes have no test for a difference. *)
        let c = nth u 0 in
        let differ = is Op.Cmpne c && not (is_bool (nth c 0)) in
        let c, a, b =
          if differ then (Ops.alu (nth c 0) Op.Cmpeq [ nth c 1 ], 2, 1)
          else (c, 1, 2)
        in
        let mask = mask n w c in
        match literal (uniform (nth u b)) with
        | Some 0L -> Some (ins dt vand [ mask; value a ])
        | _ -> Some (ins dt bsl [ mask; value a; value b ]))
    | Op.Stack ->
        let lane x =
          match (literal x, lane_of x) with
          | Some v, _ -> Bits (if is_bool x then Int64.neg v else v)
          | None, Some (v, k) when is_bool x ->
              (* The low bits of a wider mask are a mask. Narrower ones are made
                 as wide as the lanes first. *)
              let w' = max w (mask_width v) in
              Lane (mask (lanes v) w' v, k * w' / w)
          | None, Some (v, k) ->
              let v, k = low_bits w v k in
              Lane (v, k)
          | None, None when is_bool x ->
              Scalar (ins dt (of_width (max 32 w) neg) [ x ])
          | None, None -> if in_vector x then Lane (x, 0) else Scalar x
        in
        Some (gather dt w (List.map lane (Ops.src u)))
    | _ -> None

  (* Conversions *)

  let converted u =
    let x = nth u 0 and n = lanes u in
    let dt = dtype u and dx = dtype x in
    let w = bits dt and wx = bits dx in
    let row key family srcs =
      Option.map (fun row -> ins dt row srcs) (List.assoc_opt key family)
    in
    let through dt' = Some (Ops.cast (Ops.cast x dt') dt) in
    match (Dtype.is_float dx, Dtype.is_float dt) with
    | _ when is_bool u ->
        Some (Ops.alu x Op.Cmpne [ Ops.cconst dx (`Int Bigint.zero) ])
    | _ when is_bool x && n > 1 ->
        let one = Option.get (literal (Ops.cconst dt (`Int Bigint.one))) in
        Some (ins dt vand [ mask n w x; constant w n one ])
    | false, false when is_bool x -> Some (general x)
    | true, true when n = 1 -> row (wx, w) fcvt [ vector 1 x ]
    | true, true ->
        if w = 2 * wx then Some (fst (widened dt (fcvtl, fcvtl2) wx (part w x)))
        else if wx = 2 * w then row w fcvtn [ x ]
        else None
    | true, false when n = 1 ->
        if w < 32 then through Int32
        else row (wx, w) (if signed dt then fcvtzs else fcvtzu) [ vector 1 x ]
    | true, false when w = wx ->
        row w (if signed dt then vfcvtzs else vfcvtzu) [ x ]
    | false, true when n = 1 ->
        if wx < 32 then
          Some
            (Ops.cast (if is_bool x then Ops.cast x Dtype.Int32 else wide x) dt)
        else row (w, wx) (if signed dx then scvtf else ucvtf) [ general x ]
    | false, true when w = wx ->
        row w (if signed dx then vscvtf else vucvtf) [ x ]
    | true, false | false, true -> None
    | false, false when n > 1 ->
        let x = if wx < w then part w x else (x, 0) in
        Some (resized dt ~signed:(signed dx) wx w x)
    | false, false when w <= wx -> Some (general x)
    | false, false when wx = 32 ->
        let is_zero_above =
          fills_register x
          && (Dtype.is_unsigned dx || Dtype.Value.(of_int 0 <= Ops.vmin x))
        in
        if is_zero_above then Some (general x)
        else if signed dx then row (64, 32) sxt [ general x ]
        else row 32 mov [ general x ]
    | false, false when signed dx -> row (word dt, wx) sxt [ general x ]
    (* A load fills the rest of its register with zeros. *)
    | false, false when is Op.Load x && not (is_register (nth x 0)) -> Some x
    | false, false -> row 32 and_imm [ general x; imm ((1 lsl wx) - 1) ]

  (* A value of the same bits, which stays where it is unless one type is a
     float's, or lanes, and the other is in a general register. Booleans are not
     in registers as in memory. *)
  let reinterpreted u =
    let x = nth u 0 and dt = dtype u in
    let w = max 32 (lanes x * bits (dtype x)) in
    match (in_vector x, in_vector u) with
    | _ when is_bool x <> is_bool u -> Ops.cast x dt
    | true, true -> vector 1 x
    | false, false -> general x
    | false, true -> moved dt w (general x)
    | true, false -> ins dt (of_width w gpr_of_vmov) [ vector 1 x ]

  (* Nodes *)

  (* The lane [k] of the vector [v], alone. *)
  let extracted dt k v =
    if Dtype.is_bool dt then
      let x = ins dt (of_width (mask_width v) umov) [ v; imm k ] in
      ins dt (of_width 32 and_imm) [ x; imm 1 ]
    else if not (Dtype.is_float dt) then
      ins dt (of_width (bits dt) umov) [ v; imm k ]
    else if k = 0 then v
    else ins dt (of_width (bits dt) dup) [ v; imm k ]

  let indexed u =
    let v = nth u 0 and k = nth u 1 in
    if lanes v = 1 then v
    else
      match lane_of u with
      | Some (v, k) -> extracted (dtype u) k v
      | None -> Selection.indexed (fun i -> lane i v) (lanes v) k

  let loaded u =
    let at = nth u 0 and dt = dtype u and n = lanes u in
    let b = n * bits dt in
    match Isa.register_of at with
    | Some buf -> Isa.copy buf
    | None when n > 1 && Dtype.is_bool dt ->
        (* Memory holds bytes of 0 and 1, whose opposites are masks. *)
        ins dt (of_width 8 vneg) [ load_vector dt b (address at) ]
    | None when b = 16 && Dtype.is_float dt ->
        load_vector ~regs:[ Isa.one_of low_vectors ] dt b (address at)
    | None when in_vector u -> load_vector dt b (address at)
    | None -> ins dt (of_width b ldr) (operands b (address at))

  let stored u =
    let at = nth u 0 and x = nth u 1 in
    let dt = dtype x and n = lanes at in
    let w = bits dt in
    let masks = n > 1 && Dtype.is_bool dt in
    match Isa.register_of at with
    | Some buf ->
        let x, file =
          if masks then (mask n (mask_width (Ops.load at [])) x, vector_file)
          else if n > 1 || Dtype.is_float dt then (vector n x, vector_file)
          else (general x, general_file)
        in
        let reg = Isa.vreg (number (Ops.without_after buf)) (dtype buf) file in
        Ops.group [ Isa.copy ~reg (Ops.after x [ buf ]) ]
    | None when n = 1 && not (Dtype.is_float dt) ->
        ins Dtype.Void (of_width w str) (general x :: operands w (address at))
    | None ->
        let x =
          if masks then ins dt (of_width 8 ushr) [ mask n 8 x; imm 7 ]
          else vector n x
        in
        store_vector (n * w) (address at) x

  let refuse_node u =
    invalid_argf "ARM64 has no instruction for %s of %s"
      (Op.name (Ops.op u))
      (Format.asprintf "%a" Dtype.pp (dtype u))

  (* [u] by the rows, or else lane by lane. *)
  let computed u =
    let n = lanes u in
    let selected =
      match Ops.op u with
      | Op.Cast -> converted u
      | _ when n > 1 && compares u -> Some (compared_lanes u)
      | _ when in_vector u -> on_vector u
      | _ -> on_general u
    in
    match selected with
    | Some _ -> selected
    | None when n > 1 ->
        let at k = Ops.replace u ~src:(List.map (lane k) (Ops.src u)) in
        Some (Shape.stack (List.init n at))
    | None -> refuse_node u

  let by_name = Lines.by_name rows

  (* The registers of a function's arguments (AAPCS64). A kernel is entered with
     three: its arguments' address, and the first trip and the end of those it
     runs. *)
  let arguments = List.init 8 Fun.id

  (* The call [u] of a function at an address. It may write each general
     register that it need not restore, and of a vector register at least the
     upper half. *)
  let called u =
    let held x =
      general (if in_memory x then pointer x else Ops.cast x Dtype.Int64)
    in
    let address = 16 in
    let is_written n = n <> address && (n >= file || not (List.mem n callee)) in
    let written =
      List.filter is_written (List.map number (general_file @ vector_file))
    in
    match Lines.call blr ~address ~arguments ~written ~held u with
    | None -> refuse_node u
    | call -> call

  let select u =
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
    | Op.Stack, _ :: _ -> computed u
    | Op.Bitcast, [ x ] when not (in_memory x || is_register x) ->
        Some (reinterpreted u)
    | Op.Backedge, [ body; loop; again ] when is_bool again ->
        (* The node stays, by which a list keeps its loops apart. *)
        let compare, condition = flags again in
        let back = ins Dtype.Void (of_width condition jump) in
        Some (Ops.replace u ~src:[ body; loop; back [ loop; compare ] ])
    | Op.Range, [ n ] when dtype u <> Dtype.Void ->
        let bound = wide n in
        let is_imm =
          literal (Ops.without_after bound)
          |> Option.fold ~none:false ~some:(holds Arith)
        in
        let bound = if is_imm then bound else general bound in
        if bound == n then None else Some (Ops.replace u ~src:[ bound ])
    (* A workgroup of the host is one thread, which waits for no other. *)
    | Op.Barrier, effects -> Some (Ops.group effects)
    | (Op.If | Op.Endif | Op.Special), _ -> refuse_node u
    | Op.Call, _ when not (Lines.is_instruction by_name u) -> called u
    | o, _ when Op.Set.mem o Op.Set.elementwise && o <> Op.Bitcast -> computed u
    | _ -> None

  let isel_matcher =
    Ops.Pattern_matcher.v (fun () ->
        [
          rule (Ops.Upat.v ~op:Op.Set.all ~name:"u" ()) (fun m ->
              select (m "u"));
        ])

  (* Lists *)

  let row_of = Lines.row_of by_name
  let is_vector r = number r >= file

  (* The frame

     The stack pointer moves down once, by a multiple of 16 bytes as it must be.
     What is reserved first is highest, and a place in the frame is its distance
     below the top, negative, until the frame's size is known ([placed]): so the
     registers stored, which come last, are within the reach of a displacement
     under stack buffers of any size. Where they are too many, the return
     address is stored too, and its register reaches the others. A kernel that
     calls stores it as well. *)

  let link = Isa.reg 30

  let reserve (ctx : Isa.linear_ctx) bytes =
    let align = if bytes < vector_bits / 8 then 8 else vector_bits / 8 in
    ctx.stack_size <- Helpers.round_up (ctx.stack_size + bytes) align;
    ctx.stack_size

  let in_frame at = [ stack_pointer; imm (-at) ]
  let frame_size (ctx : Isa.linear_ctx) = Helpers.round_up ctx.stack_size 16

  let pointer_to (ctx : Isa.linear_ctx) row at =
    let reg = Isa.vreg (ctx.vregs ()) Dtype.Uint64 general_file in
    ins ~regs:[ reg ] Dtype.Uint64 row at

  let stack_buffer ctx u =
    let at = reserve ctx (lanes u * Dtype.itemsize (dtype u)) in
    pointer_to ctx (of_width 64 add_imm) (in_frame at)

  (* [r + n] into [r'], or [r - n], for an [n] of 24 bits: twelve at a time. *)
  let moved_by family n r r' =
    let step (x, steps) part =
      let x =
        ins ~regs:[ r' ] Dtype.Uint64 (of_width 64 family) [ x; imm part ]
      in
      (x, x :: steps)
    in
    let parts = List.filter (( <> ) 0) [ n land 0xfff000; n land 0xfff ] in
    let parts = if parts = [] && r != r' then [ 0 ] else parts in
    List.rev (snd (List.fold_left step (r, []) parts))

  (* The lines for [u] in a frame of [size] bytes: if its last two operands are
     a place there, its own with the displacement of that place. One out of a
     displacement's reach is reached from [link]. *)
  let placed size u =
    match List.rev (Ops.src_without_body u) with
    | at :: base :: stored
      when base == stack_pointer && Ops.is_literal at
           && Int64.compare (integer at) 0L < 0 -> (
        let at = size + Int64.to_int (integer at) in
        let from base at =
          Ops.replace u ~src:((Ops.body u :: stored) @ [ base; imm at ])
        in
        let is_memory = function M _ -> true | _ -> false in
        match List.find_opt is_memory (Option.get (row_of u)).operands with
        | Some (M b) when Option.is_none (displacement_field b at) ->
            moved_by add_imm (at land lnot 4095) stack_pointer link
            @ [ from link (at land 4095) ]
        | Some _ -> [ from stack_pointer at ]
        | None -> moved_by add_imm at stack_pointer (Isa.rdef u))
    | _ -> [ u ]

  let below count n =
    let w = word (dtype count) in
    match literal (Ops.without_after n) with
    | Some n -> ins Dtype.Void (of_width w cmp_imm) [ count; imm64 n ]
    | None -> ins Dtype.Void (of_width w cmp) [ count; n ]

  let move x r =
    let row, srcs =
      if is_vector r then (vorr, [ x; x ]) else (of_width 64 mov, [ x ])
    in
    ins ~regs:[ r ] (dtype x) row srcs

  let set : _ Lines.set =
    {
      row_of;
      general = general_file;
      vector = vector_file;
      is_vector = (function V _ | Lane _ -> true | _ -> false);
      holds_vector = (fun u -> is_vector u || in_vector u);
      is_read_in_place =
        (fun row ->
          match row.operands with
          | [ Target _ ] -> true
          | _ -> List.mem row.mnemonic [ "cmp"; "fcmp" ]);
      stack_buffer;
      table = (fun ctx table -> pointer_to ctx adr [ table ]);
      zero = (fun ~regs dt -> ins ~regs dt (of_width 32 movz) [ imm 0; imm 0 ]);
      next =
        (fun ~regs count ->
          let dt = dtype count in
          ins ~regs dt (of_width (word dt) add_imm) [ count; imm 1 ]);
      below;
      unless = of_width ge jump;
      back = of_width lt jump;
      move;
    }

  let assign_spill_slot ctx r = reserve ctx (if is_vector r then 16 else 8)

  let spill at r =
    let row = if is_vector r then of_width 128 vstr else of_width 64 str in
    ins Dtype.Void row (r :: in_frame at)

  let fill at r =
    let row = if is_vector r then of_width 128 vldr else of_width 64 ldr in
    ins ~regs:[ r ] (dtype r) row (in_frame at)

  let framed (ctx : Isa.linear_ctx) lines =
    let written = Ops.dedup_nodes (List.concat_map Isa.regs lines) in
    let is_saved r = is Op.Buffer r && List.mem (number r) callee in
    let saved = List.filter is_saved written in
    let save r = (assign_spill_slot ctx r, r) in
    let saves = List.map save saved in
    let is_far = Option.is_none (displacement_field 64 (frame_size ctx)) in
    let calls u =
      match row_of u with Some row -> row == blr | None -> false
    in
    let saves =
      if is_far || List.exists calls lines then saves @ [ save link ] else saves
    in
    let each f = List.map (fun (at, r) -> f at r) saves in
    let size = frame_size ctx in
    let move_stack family = moved_by family size stack_pointer stack_pointer in
    List.concat
      [
        move_stack sub_imm;
        List.concat_map (placed size) (each spill @ lines @ each fill);
        move_stack add_imm;
        [ ins Dtype.Void ret [ stack_pointer ] ];
      ]

  (* The listing *)

  (* The arguments of a row, which leaves out the flags its instruction only
     waits for. *)
  let rec arguments ~label operands srcs =
    let register u = number (Isa.rdef u) in
    let small u = Int64.to_int (integer u) in
    match (operands, srcs) with
    | [], _ -> []
    | M _ :: operands, base :: disp :: srcs when Ops.is_literal disp ->
        let offset = Disp (small disp) in
        Memory { base = register base; offset }
        :: arguments ~label operands srcs
    | M _ :: operands, base :: index :: scale :: srcs ->
        let offset = Index (register index, small scale) in
        Memory { base = register base; offset }
        :: arguments ~label operands srcs
    | Lane _ :: operands, v :: k :: srcs ->
        Element (register v, small k) :: arguments ~label operands srcs
    | Imm _ :: operands, u :: srcs ->
        Immediate (integer u) :: arguments ~label operands srcs
    | Target _ :: operands, u :: srcs ->
        Label (label u) :: arguments ~label operands srcs
    | (R _ | Sp _ | V _) :: operands, u :: srcs ->
        Register (register u) :: arguments ~label operands srcs
    | _ -> invalid_arg "an instruction lacks an operand"

  let listing = Lines.listing ~row_of ~arguments

  (* The renderer *)

  let em_aarch64 = 183 (* ELF's number of the machine *)

  let isa =
    {
      Isa.pre_isel_matcher = Isa.pre_isel_matcher;
      isel_matcher = Fun.const isel_matcher;
      reads_lanes = true;
      pre_regalloc_matcher = Lines.(each (before_allocation set));
      is_two_address = Lines.is_two_address set;
      assign_spill_slot;
      spill;
      fill;
      from_slot = (fun _ _ -> None);
      insert_linearized = framed;
      post_regalloc_matcher = Lines.(each (fun _ -> after_allocation set));
      asm =
        (fun _ lines ->
          assemble (listing (Ops.src lines))
          |> Rig_elf.of_code ~machine:em_aarch64 ~symbol:Compiled_text.symbol);
    }

  let renderer (target : Helpers.Target.t) =
    let cpu = Cpu_arch.of_string target.arch in
    if cpu.machine <> "arm64" then
      invalid_argf
        "kernels in arm64 instructions need an arm64 processor, and this one \
         is %s"
        target.arch;
    let fp16 = Cpu_arch.has_feature cpu "fp16" in
    let fma dt =
      Dtype.mem dt Dtype.[ Float32; Float64 ] || (fp16 && dt = Dtype.Float16)
    in
    Lines.renderer ~name:"ARM64" ~registers:(Cpu_arch.registers cpu)
      ~extra_matcher:(extra_matcher ~fp16) ~fma ~isa
      ~print:(fun lines -> print (listing lines))
      target
end

let made = Helpers.Memo.create ()
let set () = Helpers.Memo.get made () (fun () -> (module Make () : S))

let rows () =
  let (module Set) = set () in
  Set.rows

let assemble lines =
  let (module Set) = set () in
  Set.assemble lines

let print lines =
  let (module Set) = set () in
  Set.print lines

let renderer target =
  let (module Set) = set () in
  Set.renderer target
