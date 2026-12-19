(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Listing

let strf = Printf.sprintf

(* Instructions

   The RISC-V Instruction Set Manual, volume I, describes each. The words are
   those riscv-opcodes lists. *)

type access = Load | Store | Unit_stride
type immediate = Uint of int * int | Sint of int * int | Rounding | Vtype
type distance = Branch | Pcrel

type operand =
  | X of int
  | F of int
  | V of int
  | Apart of int
  | V0
  | M of access
  | Imm of immediate
  | Target of distance

type row = (operand, int) Listing.row

let kind_name = function
  | X _ -> "x"
  | F _ -> "f"
  | V _ | Apart _ -> "v"
  | V0 -> "v0"
  | M _ -> "m"
  | Imm Rounding -> "rm"
  | Imm Vtype -> "vtype"
  | Imm _ -> "imm"
  | Target _ -> "label"

type address = { base : int; disp : int }

type arg =
  | Register of int
  | Memory of address
  | Immediate of int64
  | Label of int

type line = (operand, int, arg) Listing.line

module type S = sig
  val rows : row list
  val assemble : line list -> string
  val print : line list -> string
end

(* The rows and the rules that select them, with the encoder and the printer
   that read them. They are made when a kernel first asks for them: made as the
   program starts, they would stay in the heap that every major collection
   walks, in programs that write no kernel with them. *)
module Make () : S = struct
  let row ?tied mnemonic word operands =
    Listing.row ?tied ~kind:kind_name mnemonic operands word

  (* Where registers stand in a word, from the bit named: the one written, and
     those read. *)
  let rd = 7
  let rs1 = 15
  let rs2 = 20
  let rs3 = 27

  (* The base-2 logarithm of [bits] over a byte's. *)
  let log2_bytes = function 8 -> 0 | 16 -> 1 | 32 -> 2 | _ -> 3

  (* General registers. An instruction on 32 bits reads the low ones and extends
     the sign of its result to 64. *)

  let words = [ 32; 64 ]

  let on_words mnemonic word operands =
    family words (fun w ->
        if w = 64 then row mnemonic word operands
        else row (mnemonic ^ "w") (word lor 8) operands)

  let registers = [ X rd; X rs1; X rs2 ]
  let with_constant = [ X rd; X rs1; Imm (Sint (12, 20)) ]
  let add = on_words "add" 0x00000033 registers
  let sub = on_words "sub" 0x40000033 registers
  let mul = on_words "mul" 0x02000033 registers

  (* Rounded toward zero. Division by zero gives a quotient of ones and the
     dividend as the remainder. *)
  let div = on_words "div" 0x02004033 registers
  let divu = on_words "divu" 0x02005033 registers
  let rem = on_words "rem" 0x02006033 registers
  let remu = on_words "remu" 0x02007033 registers

  (* By a register's count modulo the width. *)
  let sll = on_words "sll" 0x00001033 registers
  let srl = on_words "srl" 0x00005033 registers
  let sra = on_words "sra" 0x40005033 registers
  let and_ = row "and" 0x00007033 registers
  let or_ = row "or" 0x00006033 registers
  let xor = row "xor" 0x00004033 registers

  (* One where the first is less, signed or not, and zero elsewhere. *)
  let slt = row "slt" 0x00002033 registers
  let sltu = row "sltu" 0x00003033 registers
  let add_imm = on_words "addi" 0x00000013 with_constant
  let and_imm = row "andi" 0x00007013 with_constant
  let or_imm = row "ori" 0x00006013 with_constant
  let xor_imm = row "xori" 0x00004013 with_constant
  let slt_imm = row "slti" 0x00002013 with_constant

  (* The constant is extended by its sign, then compared as unsigned. *)
  let sltu_imm = row "sltiu" 0x00003013 with_constant

  let shift_imm mnemonic word =
    family words (fun w ->
        let count = Imm (Uint ((if w = 64 then 6 else 5), rs2)) in
        let operands = [ X rd; X rs1; count ] in
        if w = 64 then row (mnemonic ^ "i") word operands
        else row (mnemonic ^ "iw") (word lor 8) operands)

  let sll_imm = shift_imm "sll" 0x00001013
  let srl_imm = shift_imm "srl" 0x00005013
  let sra_imm = shift_imm "sra" 0x40005013

  (* The constant times 4096, as a signed integer of 32 bits. *)
  let lui = row "lui" 0x00000037 [ X rd; Imm (Uint (20, 12)) ]

  (* Zba. [d, a, b]: [d = a * 2 + b], and by 4 and by 8; and the low 32 bits of
     [a], unsigned, added to [b]. *)

  let shadd =
    family [ 2; 4; 8 ] (fun scale ->
        let log2 = log2_bytes (8 * scale) in
        row (strf "sh%dadd" log2) (0x20000033 lor (log2 lsl 13)) registers)

  let add_uw = row "add.uw" 0x0800003b registers

  (* Zbb. The first bits of a register, extended to all of them, by their
     count. *)

  let sext =
    family [ 8; 16 ] (fun from ->
        let mnemonic, word =
          if from = 8 then ("sext.b", 0x60401013) else ("sext.h", 0x60501013)
        in
        row mnemonic word [ X rd; X rs1 ])

  let zext_h = row "zext.h" 0x0800403b [ X rd; X rs1 ]
  let min_ = row "min" 0x0a004033 registers
  let minu = row "minu" 0x0a005033 registers
  let max_ = row "max" 0x0a006033 registers
  let maxu = row "maxu" 0x0a007033 registers

  (* Jumps where two registers compare so, each beside its inverse, one bit
     away: equal or not, signed less or not, unsigned less or not. *)

  let eq = 0
  let ne = 1
  let lt = 4
  let ge = 5
  let ltu = 6
  let geu = 7
  let inverse c = c lxor 1

  let conditions =
    [
      (eq, "eq"); (ne, "ne"); (lt, "lt"); (ge, "ge"); (ltu, "ltu"); (geu, "geu");
    ]

  let branch =
    family (List.map fst conditions) (fun c ->
        row
          ("b" ^ List.assoc c conditions)
          (0x00000063 lor (c lsl 12))
          [ X rs1; X rs2; Target Branch ])

  let ret = row "ret" 0x00008067 []

  (* Jumps to the address the register holds. *)
  let jr = row "jr" 0x00000067 [ X rs1 ]

  (* Calls the function at the address the register holds, with [ra] the one to
     return to. *)
  let jalr = row ~tied:true "jalr" 0x000000e7 [ X rs1 ]

  (* The address of a label, in two instructions: [auipc], then [addi]. *)
  let lla = row "lla" 0x00000017 [ X rd; Target Pcrel ]

  (* Loads and stores of general registers. A load extends what it reads by its
     sign, or by zeros. *)

  let widths = [ 8; 16; 32; 64 ]
  let letter = function 8 -> "b" | 16 -> "h" | 32 -> "w" | _ -> "d"

  let load =
    family widths (fun bits ->
        row
          ("l" ^ letter bits)
          (0x00000003 lor (log2_bytes bits lsl 12))
          [ X rd; M Load ])

  let loadu =
    family [ 8; 16 ] (fun bits ->
        row
          ("l" ^ letter bits ^ "u")
          (0x00004003 lor (log2_bytes bits lsl 12))
          [ X rd; M Load ])

  let store =
    family widths (fun bits ->
        row
          ("s" ^ letter bits)
          (0x00000023 lor (log2_bytes bits lsl 12))
          [ X rs2; M Store ])

  (* Floats. Those of 16 bits are Zfh's, but for loads, stores, moves and
     conversions to other floats, which are Zfhmin's. A float fills its register
     with ones above it, and one that has others there is read as the canonical
     NaN. An operation that gives a NaN gives that one. *)

  let floats = [ 16; 32; 64 ]
  let float_letter = function 16 -> "h" | 32 -> "s" | _ -> "d"
  let format = function 16 -> 2 lsl 25 | 32 -> 0 | _ -> 1 lsl 25

  (* An instruction that rounds names how: as the process is set to. *)
  let rounds = 7 lsl 12

  let on_floats mnemonic word places =
    family floats (fun elt ->
        row
          (strf "%s.%s" mnemonic (float_letter elt))
          (word lor format elt)
          (List.map (fun at -> F at) places))

  let fload =
    family floats (fun bits ->
        row
          ("fl" ^ letter bits)
          (0x00000007 lor (log2_bytes bits lsl 12))
          [ F rd; M Load ])

  let fstore =
    family floats (fun bits ->
        row
          ("fs" ^ letter bits)
          (0x00000027 lor (log2_bytes bits lsl 12))
          [ F rs2; M Store ])

  let fadd = on_floats "fadd" (0x00000053 lor rounds) [ rd; rs1; rs2 ]
  let fsub = on_floats "fsub" (0x08000053 lor rounds) [ rd; rs1; rs2 ]
  let fmul = on_floats "fmul" (0x10000053 lor rounds) [ rd; rs1; rs2 ]
  let fdiv = on_floats "fdiv" (0x18000053 lor rounds) [ rd; rs1; rs2 ]
  let fsqrt = on_floats "fsqrt" (0x58000053 lor rounds) [ rd; rs1 ]

  (* [d, a, b, c]: [d = a * b + c], rounded once. *)
  let fmadd = on_floats "fmadd" (0x00000043 lor rounds) [ rd; rs1; rs2; rs3 ]

  (* [a] with the sign of [b], or the opposite one. Of one register twice, the
     first copies it whole and the second changes the sign's bit alone, a NaN's
     too. *)
  let fsgnj = row "fsgnj.d" 0x22000053 [ F rd; F rs1; F rs2 ]
  let fsgnjn = on_floats "fsgnjn" 0x20001053 [ rd; rs1; rs2 ]

  (* One where the two compare so, and zero elsewhere, as on a NaN. *)
  let fcompare mnemonic word =
    family floats (fun elt ->
        row
          (strf "%s.%s" mnemonic (float_letter elt))
          (word lor format elt)
          [ X rd; F rs1; F rs2 ])

  let feq = fcompare "feq" 0xa0002053
  let flt = fcompare "flt" 0xa0001053

  (* The bits of a float, from a general register or to one, which the sign
     fills. *)
  let fmv_letter = function 64 -> "d" | 32 -> "w" | _ -> "h"

  let fmv_of_x =
    family floats (fun elt ->
        row
          (strf "fmv.%s.x" (fmv_letter elt))
          (0xf0000053 lor format elt)
          [ F rd; X rs1 ])

  let x_of_fmv =
    family floats (fun elt ->
        row
          (strf "fmv.x.%s" (fmv_letter elt))
          (0xe0000053 lor format elt)
          [ X rd; F rs1 ])

  (* Between floats, by the width read, then the one written. One that widens
     rounds nothing. *)
  let fcvt =
    family
      (List.filter (fun (a, b) -> a <> b) (pairs floats floats))
      (fun (from, elt) ->
        let source = match from with 16 -> 2 | 32 -> 0 | _ -> 1 in
        row
          (strf "fcvt.%s.%s" (float_letter elt) (float_letter from))
          (0x40000053 lor format elt lor (source lsl rs2)
          lor if elt < from then rounds else 0)
          [ F rd; F rs1 ])

  (* With a general register, by the float's width, then the integer's. A float
     out of the integer's range gives its nearest bound, and a NaN the greatest
     one. *)

  let int_letter ~signed w =
    (if w = 32 then "w" else "l") ^ if signed then "" else "u"

  let int_number ~signed w =
    (if w = 32 then 0 else 2) lor if signed then 0 else 1

  let to_int ~signed =
    family (pairs floats words) (fun (elt, w) ->
        row
          (strf "fcvt.%s.%s" (int_letter ~signed w) (float_letter elt))
          (0xc0000053 lor format elt lor (int_number ~signed w lsl rs2))
          [ X rd; F rs1; Imm Rounding ])

  let of_int ~signed =
    family (pairs floats words) (fun (elt, w) ->
        row
          (strf "fcvt.%s.%s" (float_letter elt) (int_letter ~signed w))
          (0xd0000053 lor format elt
          lor (int_number ~signed w lsl rs2)
          lor if elt = 64 && w = 32 then 0 else rounds)
          [ F rd; X rs1 ])

  let to_sint = to_int ~signed:true
  let to_uint = to_int ~signed:false
  let of_sint = of_int ~signed:true
  let of_uint = of_int ~signed:false

  (* Vector registers (V)

     An instruction works on the lanes [vsetvli] or [vsetivli] named last, of
     the width they named, in one register or a part of it. Floats of 16 bits
     there are Zvfh's, but for conversions to and from 32, which are
     Zvfhmin's. *)

  (* The lanes are the first operand, or the constant, and fewer where the
     processor's registers hold fewer. *)
  let vsetvli = row "vsetvli" 0x00007057 [ X rd; X rs1; Imm Vtype ]

  let vsetivli =
    row "vsetivli" 0xc0007057 [ X rd; Imm (Uint (5, rs1)); Imm Vtype ]

  (* By the width of an element in memory. The register holds as many as there
     are lanes. *)
  let vector_access mnemonic word operand =
    family widths (fun elt ->
        let width = if elt = 8 then 0 else 4 + log2_bytes elt in
        row
          (strf "%s%d.v" mnemonic elt)
          (word lor (width lsl 12))
          [ operand; M Unit_stride ])

  let vle = vector_access "vle" 0x02000007 (V rd)
  let vse = vector_access "vse" 0x02000027 (V rd)

  (* What an instruction takes beside its first vector: a vector, or for each
     lane a general register, a float or a constant from -16 to 15. Its mnemonic
     ends by it. *)

  type source = Vv | Vx | Vf | Vi

  let suffix = function Vv -> ".vv" | Vx -> ".vx" | Vf -> ".vf" | Vi -> ".vi"

  let source ?(constant = Sint (5, rs1)) = function
    | Vv -> V rs1
    | Vx -> X rs1
    | Vf -> F rs1
    | Vi -> Imm constant

  (* The kinds of instructions, by what they take, with the numbers the manual
     gives them: [ivv] is its OPIVV. Those of [i] are on integers, of [m] on
     masks and products, and of [f] on floats. *)

  let ivv = (Vv, 0)
  let fvv = (Vv, 1)
  let mvv = (Vv, 2)
  let ivi = (Vi, 3)
  let ivx = (Vx, 4)
  let fvf = (Vf, 5)
  let mvx = (Vx, 6)

  (* The word of a vector instruction: its number among those of its kind. *)
  let op number (_, kind) = 0x02000057 lor (number lsl 26) lor (kind lsl 12)

  (* The rows of an instruction, by what they take. *)
  let of_kinds kinds row =
    List.map (fun ((s, _) as kind) -> (s, row s kind)) kinds

  let lanes ?constant kinds mnemonic number =
    of_kinds kinds (fun s kind ->
        row
          (mnemonic ^ suffix s)
          (op number kind)
          [ V rd; V rs2; source ?constant s ])

  let vadd = lanes [ ivv; ivx; ivi ] "vadd" 0x00
  let vsub = lanes [ ivv; ivx ] "vsub" 0x02

  (* What is taken less the vector. *)
  let vrsub = lanes [ ivx; ivi ] "vrsub" 0x03
  let vminu = lanes [ ivv; ivx ] "vminu" 0x04
  let vmin = lanes [ ivv; ivx ] "vmin" 0x05
  let vmaxu = lanes [ ivv; ivx ] "vmaxu" 0x06
  let vmax = lanes [ ivv; ivx ] "vmax" 0x07
  let vand = lanes [ ivv; ivx; ivi ] "vand" 0x09
  let vor = lanes [ ivv; ivx; ivi ] "vor" 0x0a
  let vxor = lanes [ ivv; ivx; ivi ] "vxor" 0x0b

  (* By a count modulo the width. *)
  let shifts = lanes ~constant:(Uint (5, rs1)) [ ivv; ivx; ivi ]
  let vsll = shifts "vsll" 0x25
  let vsrl = shifts "vsrl" 0x28
  let vsra = shifts "vsra" 0x29
  let vmul = lanes [ mvv; mvx ] "vmul" 0x25

  (* As [div] and [rem]. *)
  let vdivu = lanes [ mvv; mvx ] "vdivu" 0x20
  let vdiv = lanes [ mvv; mvx ] "vdiv" 0x21
  let vremu = lanes [ mvv; mvx ] "vremu" 0x22
  let vrem = lanes [ mvv; mvx ] "vrem" 0x23

  (* [d, a, b]: [d = d + a * b], where [a] may be one number for all lanes, and
     that of floats is rounded once. *)
  let multiply_add kinds mnemonic number =
    of_kinds kinds (fun s kind ->
        row ~tied:true
          (mnemonic ^ suffix s)
          (op number kind)
          [ V rd; source s; V rs2 ])

  let vmacc = multiply_add [ mvv; mvx ] "vmacc" 0x2d
  let vfmacc = multiply_add [ fvv; fvf ] "vfmacc" 0x2c
  let vfadd = lanes [ fvv; fvf ] "vfadd" 0x00
  let vfsub = lanes [ fvv; fvf ] "vfsub" 0x02
  let vfrsub = lanes [ fvf ] "vfrsub" 0x27
  let vfmul = lanes [ fvv; fvf ] "vfmul" 0x24
  let vfdiv = lanes [ fvv; fvf ] "vfdiv" 0x20
  let vfrdiv = lanes [ fvf ] "vfrdiv" 0x21

  (* As [fsgnjn]. *)
  let vfsgnjn = lanes [ fvv ] "vfsgnjn" 0x09
  let vfsqrt = row "vfsqrt.v" (op 0x13 fvv) [ V rd; V rs2 ]

  (* Masks: a bit for each lane, from the register's first, whatever the width
     of what was compared. *)

  let vmseq = lanes [ ivv; ivx; ivi ] "vmseq" 0x18
  let vmsne = lanes [ ivv; ivx; ivi ] "vmsne" 0x19
  let vmsltu = lanes [ ivv; ivx ] "vmsltu" 0x1a
  let vmslt = lanes [ ivv; ivx ] "vmslt" 0x1b
  let vmsgtu = lanes [ ivx ] "vmsgtu" 0x1e
  let vmsgt = lanes [ ivx ] "vmsgt" 0x1f

  (* A NaN is unequal to every number, and neither less nor greater. *)
  let vmfeq = lanes [ fvv; fvf ] "vmfeq" 0x18
  let vmfne = lanes [ fvv; fvf ] "vmfne" 0x1c
  let vmflt = lanes [ fvv; fvf ] "vmflt" 0x1b
  let vmfgt = lanes [ fvf ] "vmfgt" 0x1d

  let on_masks mnemonic number =
    row (mnemonic ^ ".mm") (op number mvv) [ V rd; V rs2; V rs1 ]

  let vmand = on_masks "vmand" 0x19
  let vmor = on_masks "vmor" 0x1a
  let vmxor = on_masks "vmxor" 0x1b
  let vmxnor = on_masks "vmxnor" 0x1f

  (* [d, a, b, v0] is [b] where the mask [v0] has a one and [a] elsewhere. *)
  let vmerge =
    let masked = lnot (1 lsl 25) in
    of_kinds [ ivv; ivx; ivi; fvf ] (fun s kind ->
        row
          ((if s = Vf then "vfmerge" else "vmerge") ^ suffix s ^ "m")
          (op 0x17 kind land masked)
          [ V rd; V rs2; source s; V0 ])

  (* Conversions. The lanes named are those of the narrower width, which take
     half of a register at most, or the wider ones would fill two; but [vext]'s
     are those written. They round as the process is set to, or toward zero for
     an integer, and bound what is out of its range as [to_sint] and
     [to_uint]. *)

  (* The width written beside the one read. *)
  type change = Same | Wider | Narrower

  let conversion ?(changes = [ Same; Wider; Narrower ]) name number =
    family changes (fun change ->
        let mnemonic, number, d =
          match change with
          | Same -> (strf "vfcvt.%s.v" name, number, V rd)
          | Wider -> (strf "vfwcvt.%s.v" name, number lor 8, Apart rd)
          | Narrower -> (strf "vfncvt.%s.w" name, number lor 16, V rd)
        in
        row mnemonic (op 0x12 fvv lor (number lsl rs1)) [ d; V rs2 ])

  let vfcvt = conversion "f.f" 4 ~changes:[ Wider; Narrower ]
  let vof_uint = conversion "f.xu" 2
  let vof_sint = conversion "f.x" 3
  let vto_uint = conversion "rtz.xu.f" 6
  let vto_sint = conversion "rtz.x.f" 7

  (* From integers of a half, a quarter or an eighth of the width. *)
  let vext ~signed =
    family [ 2; 4; 8 ] (fun part ->
        let number = 8 - (2 * log2_bytes (8 * part)) in
        let mnemonic = if signed then "vsext" else "vzext" in
        row
          (strf "%s.vf%d" mnemonic part)
          (op 0x12 mvv lor ((number lor Bool.to_int signed) lsl rs1))
          [ Apart rd; V rs2 ])

  let vsext = vext ~signed:true
  let vzext = vext ~signed:false

  (* Integers of twice the width shifted to the right, so narrowed by a count of
     zero. *)
  let vnsrl = row "vnsrl.wi" (op 0x2c ivi) [ V rd; V rs2; Imm (Uint (5, rs1)) ]

  (* Lanes *)

  (* A whole register, whatever the lanes named. *)
  let vmv_whole = row "vmv1r.v" (op 0x27 ivi) [ V rd; V rs2 ]

  (* One number for each lane. *)
  let splat =
    of_kinds [ ivx; ivi; fvf ] (fun s kind ->
        let mnemonic =
          match s with
          | Vf -> "vfmv.v.f"
          | Vi -> "vmv.v.i"
          | Vx | Vv -> "vmv.v.x"
        in
        row mnemonic (op 0x17 kind) [ V rd; source s ])

  (* The first lane, which the sign fills a general register with. *)
  let x_of_lane = row "vmv.x.s" (op 0x10 mvv) [ X rd; V rs2 ]
  let f_of_lane = row "vfmv.f.s" (op 0x10 fvv) [ F rd; V rs2 ]
  let numbered = Uint (5, rs1)

  (* To the first lanes, those from that number on; and from the first lanes to
     those, over what the register written held there. A lane read past those
     named follows the processor: it is what the register read holds there, and
     zero past that register's end. *)
  let vslidedown = lanes ~constant:numbered [ ivx; ivi ] "vslidedown" 0x0f

  let vslideup =
    of_kinds [ ivx; ivi ] (fun s kind ->
        row ~tied:true
          ("vslideup" ^ suffix s)
          (op 0x0e kind)
          [ Apart rd; V rs2; source ~constant:numbered s ])

  (* Every lane moves one down, and what is taken becomes the last. *)
  let slide1down =
    of_kinds [ mvx; fvf ] (fun s kind ->
        let mnemonic = if s = Vf then "vfslide1down" else "vslide1down" in
        row (mnemonic ^ suffix s) (op 0x0f kind) [ V rd; V rs2; source s ])

  (* The lanes of the first vector whose numbers the second one has, or one of
     them in every lane. One past those named is as [vslidedown]'s. *)
  let vrgather =
    of_kinds [ ivv; ivx; ivi ] (fun s kind ->
        row
          ("vrgather" ^ suffix s)
          (op 0x0c kind)
          [ Apart rd; V rs2; source ~constant:numbered s ])

  let rows =
    let all families = List.concat_map (List.map snd) families in
    List.concat
      [
        all [ add; sub; mul; div; divu; rem; remu; sll; srl; sra ];
        [ and_; or_; xor; slt; sltu; lui ];
        all [ add_imm; sll_imm; srl_imm; sra_imm ];
        [ and_imm; or_imm; xor_imm; slt_imm; sltu_imm ];
        all [ shadd; sext ];
        [ add_uw; zext_h; min_; minu; max_; maxu ];
        all [ load; loadu; store; fload; fstore ];
        all [ fadd; fsub; fmul; fdiv; fsqrt; fmadd; fsgnjn; feq; flt ];
        [ fsgnj ];
        all [ fmv_of_x; x_of_fmv ];
        all [ fcvt; to_sint; to_uint; of_sint; of_uint ];
        all [ branch ];
        [ jr; jalr; ret; lla; vsetvli; vsetivli ];
        all [ vle; vse ];
        all [ vadd; vsub; vrsub; vminu; vmin; vmaxu; vmax; vand; vor; vxor ];
        all [ vsll; vsrl; vsra; vmul; vdivu; vdiv; vremu; vrem; vmacc ];
        all [ vfadd; vfsub; vfrsub; vfmul; vfdiv; vfrdiv; vfsgnjn; vfmacc ];
        [ vfsqrt ];
        all [ vmseq; vmsne; vmsltu; vmslt; vmsgtu; vmsgt ];
        all [ vmfeq; vmfne; vmflt; vmfgt ];
        [ vmand; vmor; vmxor; vmxnor ];
        all [ vmerge; splat; vslidedown; vslideup; slide1down; vrgather ];
        all [ vfcvt; vof_uint; vof_sint; vto_uint; vto_sint ];
        all [ vsext; vzext ];
        [ vnsrl; vmv_whole; x_of_lane; f_of_lane ];
      ]

  (* Arguments *)

  (* Registers: the 32 general ones, the 32 of floats, then the 32 vector
     ones. *)

  let file = 32 (* registers *)
  let mask = 2 * file (* v0 *)

  let general_names =
    [|
      "zero"; "ra"; "sp"; "gp"; "tp"; "t0"; "t1"; "t2"; "s0"; "s1"; "a0"; "a1";
      "a2"; "a3"; "a4"; "a5"; "a6"; "a7"; "s2"; "s3"; "s4"; "s5"; "s6"; "s7";
      "s8"; "s9"; "s10"; "s11"; "t3"; "t4"; "t5"; "t6";
    |]
  [@@ocamlformat "disable"]

  let float_names =
    [|
      "ft0"; "ft1"; "ft2"; "ft3"; "ft4"; "ft5"; "ft6"; "ft7"; "fs0"; "fs1";
      "fa0"; "fa1"; "fa2"; "fa3"; "fa4"; "fa5"; "fa6"; "fa7"; "fs2"; "fs3";
      "fs4"; "fs5"; "fs6"; "fs7"; "fs8"; "fs9"; "fs10"; "fs11"; "ft8"; "ft9";
      "ft10"; "ft11";
    |]
  [@@ocamlformat "disable"]

  let general_register row n =
    if n < 0 || n >= file then refuse_kind row
    else if n = 3 || n = 4 then
      refuse row (strf "the system reads %s" general_names.(n))
    else n

  let in_file k row n = if n / file = k then n mod file else refuse_kind row
  let float_register = in_file 1
  let vector_register = in_file 2

  (* Encoding *)

  (* Toward zero, the one rounding an operation of a kernel names. *)
  let rtz = 1

  (* What [vsetvli] names: lanes of [elt] bits in a whole register, or in half
     of one, with those past the last and those a mask leaves out left to
     chance. *)
  let vtype ?(half = false) elt =
    0xc0 lor (log2_bytes elt lsl 3) lor if half then 7 else 0

  let vtypes =
    let named half part elt =
      (vtype ~half elt, strf "e%d, %s, ta, ma" elt part)
    in
    List.map (named false "m1") widths
    @ List.map (named true "mf2") [ 8; 16; 32 ]

  (* [v] where an instruction has it, if it has a place for it. *)
  let immediate_field kind v =
    let n = Int64.to_int v in
    let only valid field = if valid then Some field else None in
    match kind with
    | _ when not (Int64.equal (Int64.of_int n) v) -> None
    | Uint (bits, at) -> only (0 <= n && n < 1 lsl bits) (n lsl at)
    | Sint (bits, at) ->
        let bound = 1 lsl (bits - 1) in
        only (-bound <= n && n < bound) ((n land ((2 * bound) - 1)) lsl at)
    | Rounding -> only (n = rtz) (n lsl 12)
    | Vtype -> only (List.mem_assoc n vtypes) (n lsl 20)

  let address_field row access { base; disp } =
    let no_form () =
      refuse row (strf "a displacement of %d has no form" disp)
    in
    let disp =
      match access with
      | Unit_stride -> if disp = 0 then 0 else no_form ()
      | (Load | Store) when disp < -2048 || disp >= 2048 -> no_form ()
      | Load -> (disp land 0xfff) lsl 20
      | Store -> (((disp asr 5) land 127) lsl 25) lor ((disp land 31) lsl 7)
    in
    disp lor (general_register row base lsl rs1)

  (* [auipc] adds a multiple of 4096 and [addi] from -2048 to 2047. *)
  let split d =
    let high = (d + 0x800) asr 12 in
    (high, d - (high lsl 12))

  (* The field of a distance in bytes. The bits of a jump's are out of order. *)
  let distance_field row kind l d =
    let within bits d =
      if d < -(1 lsl (bits - 1)) || d >= 1 lsl (bits - 1) then
        refuse row (strf "label %d is too far" l)
    in
    let bits ~from ~count ~at =
      ((d asr from) land ((1 lsl count) - 1)) lsl at
    in
    match kind with
    | Branch ->
        if d land 1 = 1 then
          refuse row (strf "label %d is at an odd distance" l);
        within 13 d;
        bits ~from:12 ~count:1 ~at:31
        lor bits ~from:5 ~count:6 ~at:25
        lor bits ~from:1 ~count:4 ~at:8
        lor bits ~from:11 ~count:1 ~at:7
    | Pcrel ->
        let high, _ = split d in
        within 20 high;
        (high land 0xfffff) lsl 12

  (* Where the argument of an operand stands. [distance l] is that of the label
     [l], in bytes. *)
  let field row ~distance operand arg =
    match (operand, arg) with
    | X at, Register n -> general_register row n lsl at
    | F at, Register n -> float_register row n lsl at
    | (V at | Apart at), Register n -> vector_register row n lsl at
    | V0, Register n when n = mask -> 0
    | M access, Memory a -> address_field row access a
    | Imm kind, Immediate v -> (
        match immediate_field kind v with
        | Some field -> field
        | None -> refuse row (strf "%Ld has no encoding" v))
    | Target kind, Label l -> distance_field row kind l (distance l)
    | (X _ | F _ | V _ | Apart _ | V0 | M _ | Imm _ | Target _), _ ->
        refuse_kind row

  (* A processor may refuse a vector written over one that is read at another
     width or in another order, and a merge whose mask is another of its vectors
     too: it has one width for a mask and one for lanes. *)
  let check_overlap (row : row) args =
    match (row.operands, args) with
    | Apart _ :: _, d :: read when List.mem d read ->
        refuse row "it writes over a register it reads"
    | operands, args when List.mem V0 operands ->
        let masks = List.filter (( = ) (Register mask)) args in
        if List.length masks > 1 then
          refuse row "its mask is another of its vectors"
    | _ -> ()

  (* The bytes of an instruction. *)
  let size (row : row) =
    match row.operands with [ _; Target Pcrel ] -> 8 | _ -> 4

  (* Holds an address or a constant for the next instruction. *)
  let scratch = 31

  (* A conditional jump reaches 4 KiB. Where its label may be farther, [blt a0,
     a1, .L0] becomes [bge a0, a1, .L7], [lla t6, .L0], [jr t6] and the mark of
     [.L7], a label no line names. A label may be as far as with every
     conditional jump between written so. *)
  let reach_labels lines =
    let far_jump = List.fold_left (fun n row -> n + size row) 4 [ lla; jr ] in
    let most = function
      | Mark _ -> 0
      | Data bytes -> String.length bytes
      | Ins ({ operands = [ _; _; Target Branch ]; _ }, _) -> far_jump
      | Ins (row, _) -> size row
    in
    let places = Hashtbl.create 16 in
    let place (at, last) line =
      let last =
        match line with
        | Mark l ->
            Hashtbl.replace places l at;
            max last l
        | Ins (_, args) ->
            let after last = function Label l -> max last l | _ -> last in
            List.fold_left after last args
        | Data _ -> last
      in
      (at + most line, last)
    in
    let _, last = List.fold_left place (0, 0) lines in
    let reach (at, next) line =
      let is_far l =
        match Hashtbl.find_opt places l with
        | Some place -> abs (place - at) >= 4096
        | None -> false
      in
      let following = at + most line in
      match line with
      | Ins
          (({ operands = [ _; _; Target Branch ]; _ } as row), [ a; b; Label l ])
        when is_far l ->
          let condition = (row.code lsr 12) land 7 in
          let over = List.assoc (inverse condition) branch in
          let at = Register scratch in
          ( (following, next + 1),
            [
              Ins (over, [ a; b; Label next ]);
              Ins (lla, [ at; Label l ]);
              Ins (jr, [ at ]);
              Mark next;
            ] )
      | line -> ((following, next), [ line ])
    in
    List.concat (snd (List.fold_left_map reach (0, last + 1) lines))

  (* Zeros before each table, so that it starts at a multiple of 8 bytes: a
     processor may refuse a number that does not start at one of its size. *)
  let align_tables lines =
    let rec go at = function
      | (Mark _ as place) :: (Data bytes as table) :: rest ->
          let pad = -at land 7 in
          let zeros =
            if pad = 0 then [] else [ Data (String.make pad '\000') ]
          in
          zeros @ (place :: table :: go (at + pad + String.length bytes) rest)
      | (Ins (row, _) as line) :: rest -> line :: go (at + size row) rest
      | (Data bytes as line) :: rest ->
          line :: go (at + String.length bytes) rest
      | (Mark _ as line) :: rest -> line :: go at rest
      | [] -> []
    in
    go 0 lines

  let laid_out lines = align_tables (reach_labels lines)

  (* The second instruction of [lla]. *)
  let add_low d rd_ =
    let _, low = split d in
    0x00000013 lor (rd_ lsl rd) lor (rd_ lsl rs1) lor ((low land 0xfff) lsl 20)

  let add_instruction code ~distance (row : row) args =
    let add_word word = Buffer.add_int32_le code (Int32.of_int word) in
    let place word operand arg = word lor field row ~distance operand arg in
    let word = fold_args place row.code row args in
    check_overlap row args;
    add_word word;
    match (row.operands, args) with
    | [ _; Target Pcrel ], [ Register d; Label l ] ->
        add_word (add_low (distance l) d)
    | _ -> ()

  let assemble lines = Listing.assemble ~size add_instruction (laid_out lines)

  (* Printing *)

  let add_arg b (row : row) operand arg =
    let add = Buffer.add_string b in
    match (operand, arg) with
    | X _, Register n -> add general_names.(general_register row n)
    | F _, Register n -> add float_names.(float_register row n)
    | (V _ | Apart _), Register n ->
        add ("v" ^ string_of_int (vector_register row n))
    | V0, Register n when n = mask -> add "v0"
    | M _, Memory { base; disp } ->
        add (strf "%d(%s)" disp general_names.(general_register row base))
    | Imm Rounding, Immediate v ->
        if Int64.to_int v = rtz then add "rtz"
        else refuse row (strf "%Ld is no rounding" v)
    | Imm Vtype, Immediate v -> (
        match List.assoc_opt (Int64.to_int v) vtypes with
        | Some name -> add name
        | None -> refuse row (strf "%Ld is no vtype" v))
    | Imm _, Immediate v -> add (Int64.to_string v)
    | Target _, Label l -> add (label_name l)
    | (X _ | F _ | V _ | Apart _ | V0 | M _ | Imm _ | Target _), _ ->
        refuse_kind row

  let print lines = Listing.print add_arg (laid_out lines)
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
