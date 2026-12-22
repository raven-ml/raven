(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Listing

let strf = Printf.sprintf
let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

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
  val lanes_read : Ops.t -> (int * int) option
  val renderer : Helpers.Target.t -> Renderer.t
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

  (* Calls the function at a label, in two instructions: [auipc], then
     [jalr]. *)
  let call = row "call" 0x00000097 [ Target Pcrel ]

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

  (* [d, a, b, c]: [d = a * b + c], rounded once, with the opposite of the
     product and of [c] as [(product, c)] says. *)
  let fused =
    let form mnemonic word =
      on_floats mnemonic (word lor rounds) [ rd; rs1; rs2; rs3 ]
    in
    [
      ((false, false), form "fmadd" 0x00000043);
      ((false, true), form "fmsub" 0x00000047);
      ((true, false), form "fnmsub" 0x0000004b);
      ((true, true), form "fnmadd" 0x0000004f);
    ]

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
  let fle = fcompare "fle" 0xa0000053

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

  (* With the opposite of the product and of [d] as [(product, d)] says. *)
  let vfused =
    let form = multiply_add [ fvv; fvf ] in
    [
      ((false, false), form "vfmacc" 0x2c);
      ((false, true), form "vfmsac" 0x2e);
      ((true, false), form "vfnmsac" 0x2f);
      ((true, true), form "vfnmacc" 0x2d);
    ]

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
  let vmfle = lanes [ fvv; fvf ] "vmfle" 0x19
  let vmfge = lanes [ fvf ] "vmfge" 0x1f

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
        all [ fadd; fsub; fmul; fdiv; fsqrt; fsgnjn; feq; flt; fle ];
        all (List.map snd fused);
        [ fsgnj ];
        all [ fmv_of_x; x_of_fmv ];
        all [ fcvt; to_sint; to_uint; of_sint; of_uint ];
        all [ branch ];
        [ jr; jalr; call; ret; lla; vsetvli; vsetivli ];
        all [ vle; vse ];
        all [ vadd; vsub; vrsub; vminu; vmin; vmaxu; vmax; vand; vor; vxor ];
        all [ vsll; vsrl; vsra; vmul; vdivu; vdiv; vremu; vrem; vmacc ];
        all [ vfadd; vfsub; vfrsub; vfmul; vfdiv; vfrdiv; vfsgnjn ];
        all (List.map snd vfused);
        [ vfsqrt ];
        all [ vmseq; vmsne; vmsltu; vmslt; vmsgtu; vmsgt ];
        all [ vmfeq; vmfne; vmflt; vmfgt; vmfle; vmfge ];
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
    match row.operands with
    | [ _; Target Pcrel ] | [ Target Pcrel ] -> 8
    | _ -> 4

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
      | Align n -> n - 1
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
        | Align _ | Data _ -> last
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

  (* The second instruction of [lla]. *)
  let add_low d rd_ =
    let _, low = split d in
    0x00000013 lor (rd_ lsl rd) lor (rd_ lsl rs1) lor ((low land 0xfff) lsl 20)

  (* The second instruction of [call]. *)
  let jump_low d =
    let _, low = split d in
    0x000080e7 lor ((low land 0xfff) lsl 20)

  let add_instruction code ~distance (row : row) args =
    let add_word word = Buffer.add_int32_le code (Int32.of_int word) in
    let place word operand arg = word lor field row ~distance operand arg in
    let word = fold_args place row.code row args in
    check_overlap row args;
    add_word word;
    match (row.operands, args) with
    | [ _; Target Pcrel ], [ Register d; Label l ] ->
        add_word (add_low (distance l) d)
    | [ Target Pcrel ], [ Label l ] -> add_word (jump_low (distance l))
    | _ -> ()

  let assemble lines =
    Listing.assemble ~size add_instruction (reach_labels lines)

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

  let print lines = Listing.print add_arg (reach_labels lines)

  (* Registers

     An integer or a boolean alone is in a general register, and so is a float
     that instructions do not compute ([is_emulated]), as its bits. An integer
     of 32 bits is extended to 64 by its sign, an unsigned one too, as
     instructions on words leave it. The bits above a narrower one are
     unspecified, but for a boolean, which is 0 or 1 in the whole register. Any
     other float alone is in a register of floats, and lanes are in a vector
     one, from its first element on, the rest unspecified. Lanes of booleans are
     a mask there. *)

  open Selection

  let is = Ops.is
  let nth = Ops.nth
  let dtype = Ops.dtype
  let word dt = max 32 (bits dt)
  let zero = Isa.reg 0
  let link = Isa.reg 1
  let stack_pointer = Isa.reg 2

  (* Two registers are written by one line and read by the next ones alone, so
     none takes them from allocation. [condition] holds the comparison that a
     jump follows: a jump compares registers by itself, but at the end of a loop
     allocation may fill some between the comparison and the jump. [fused] makes
     one of the two where nothing stands between. [gate] is [v0], the one
     register that a merge reads its mask in. *)
  let condition = Isa.reg 30
  let gate = Isa.reg mask
  let scratch = Isa.reg scratch
  let range first last = List.init (last - first + 1) (( + ) first)

  (* A kernel may write the others without restoring them. *)
  let saved = [ 8; 9 ] @ range 18 27
  let callee = saved @ List.map (( + ) file) saved

  (* The registers of the arguments and those to restore go last. *)
  let general_file =
    List.map Isa.reg ([ 5; 6; 7; 28; 29 ] @ range 13 17 @ range 10 12 @ saved)

  let float_file =
    List.map
      (fun n -> Isa.reg (file + n))
      (range 0 7 @ range 28 31 @ range 10 17 @ saved)

  let vector_file = List.map Isa.reg (range (mask + 1) (mask + 31))
  let number r = (Ops.param_arg_of r).slot

  (* What of a processor selection asks. *)
  type cpu = {
    vector_bits : int; (* a vector register's, or 0 *)
    halves : bool; (* whether it computes floats of 16 bits *)
    zba : bool;
    zbb : bool;
    zfhmin : bool;
    zvfhmin : bool;
  }

  let is_emulated cpu dt =
    dt = Dtype.Bfloat16 || (dt = Float16 && not cpu.halves)

  let in_vector u = lanes u > 1
  let is_float_alone cpu dt = Dtype.is_float dt && not (is_emulated cpu dt)

  (* The registers [u] may be in. *)
  let file_of cpu u =
    if in_vector u then vector_file
    else if is_float_alone cpu (dtype u) then float_file
    else general_file

  (* Legalization *)

  let rule = Ops.Pattern_matcher.rule

  let float_of w =
    List.find (fun dt -> bits dt = w) Dtype.[ Float16; Float32; Float64 ]

  (* Conversions of lanes that have no instruction, in steps that have one: each
     changes the width, or the kind and the width by a factor of two at most.
     All are exact but the last: an integer that float32 rounds is past the
     halves. One to a bfloat16 is left to the conversion that rounds once. *)
  let steps u x =
    let dt = dtype u and dx = dtype x in
    let w = bits dt and wx = bits dx in
    let int_of w = if signed dx then sint_of w else uint_of w in
    let through dt' = Some (Ops.cast (Ops.cast x dt') dt) in
    match (Dtype.is_float dx, Dtype.is_float dt) with
    | _ when lanes u = 1 || is_bool x || is_bool u || Ops.is_literal x -> None
    | true, true when w > 2 * wx -> through Float32
    | true, false when w > 2 * wx -> through (float_of (w / 2))
    | true, false when wx > 2 * w -> through (sint_of (wx / 2))
    | false, true when w > 2 * wx -> through (int_of (w / 2))
    | false, true when wx > 2 * w && dt <> Bfloat16 -> through Float32
    | _ -> None

  (* [x] without its fraction. Below the power of two from which a float has
     none, it is what an integer holds of it, with the sign of [x]. *)
  let truncated x =
    let dt = dtype x in
    let w = bits dt in
    let whole_from = match w with 16 -> 0x1p10 | 32 -> 0x1p23 | _ -> 0x1p52 in
    let of_bits v = Ops.cconst (uint_of w) (`Int v) in
    let sign = Bigint.shift_left Bigint.one (w - 1) in
    let b = Ops.bitcast x (uint_of w) in
    let size = Ops.O.(b land of_bits (Bigint.sub sign Bigint.one)) in
    let whole = Ops.cast (Ops.cast x (sint_of w)) dt in
    let whole =
      Ops.O.(Ops.bitcast whole (uint_of w) lor (b land of_bits sign))
    in
    let has_fraction =
      Ops.lt size (of_bits (Dtype.to_bits dt (`Float whole_from)))
    in
    Ops.bitcast (Ops.where has_fraction whole b) dt

  (* The conversion [u] between halves and float32, on their bits. *)
  let converted_bits u =
    let x = nth u 0 in
    let convert from into =
      Decomp_dtype.f2f (Ops.bitcast x (uint_of (bits from))) from into
    in
    match (dtype x, dtype u) with
    | Float16, Float32 -> Some (convert Float16 Float32)
    | Float32, Float16 -> Some (Ops.bitcast (convert Float32 Float16) Float16)
    | _ -> None

  (* [x] as [dt]. *)
  let cast x dt =
    if Ops.is_literal x then Ops.cconst dt (Ops.value x) else Ops.cast x dt

  (* The selection [u] of one of two floats, as one of their bits: instructions
     select in general registers alone, where one after another then stays. *)
  let selected_bits cpu u =
    let dt = dtype u and a = nth u 1 and b = nth u 2 in
    if in_vector u || in_memory a || in_memory b || not (is_float_alone cpu dt)
    then None
    else
      let as_bits x =
        let x = cast x dt and uint = uint_of (bits dt) in
        match if Ops.is_literal x then Ops.value x else `Invalid with
        | #Dtype.value as v -> Ops.cconst uint (`Int (Dtype.to_bits dt v))
        | `Invalid -> Ops.bitcast x uint
      in
      Some (Ops.bitcast (Ops.where (nth u 0) (as_bits a) (as_bits b)) dt)

  let extra_matcher cpu =
    let emulated, native =
      List.partition (is_emulated cpu)
        Dtype.[ Float16; Bfloat16; Float32; Float64 ]
    in
    let on ?dtype ops f =
      rule
        (Ops.Upat.v ?dtype ~op:(Op.Set.of_list ops) ~name:"u" ())
        (fun m -> f (m "u"))
    in
    let added u =
      if in_vector u then None else Some Ops.O.((nth u 0 * nth u 1) + nth u 2)
    in
    let truncated u =
      if is_emulated cpu (dtype u) then None else Some (truncated (nth u 0))
    in
    let split u =
      if cpu.vector_bits = 0 then None
      else in_registers ~in_vector ~joins_masks:false cpu.vector_bits u
    in
    Ops.Pattern_matcher.concat
      [
        Ops.Pattern_matcher.v (fun () ->
            [
              on ~dtype:emulated [ Op.Neg ] (fun u -> Some (negate_bits u));
              on ~dtype:native [ Op.Bitcast ] negation_of_bits;
              on ~dtype:Dtype.ints [ Op.Mulacc ] added;
              on [ Op.Trunc ] truncated;
              on [ Op.Where ] (selected_bits cpu);
              on [ Op.Cast ] (fun u -> steps u (nth u 0));
            ]);
        Cstyle.pm_defined_shift;
        Cstyle.create_non_native_float_pats emulated;
        Cstyle.pm_manual_bf16_cast;
        Ops.Pattern_matcher.v (fun () ->
            [
              on [ Op.Cast ] (fun u ->
                  if cpu.zfhmin then None else converted_bits u);
              rule (Ops.Upat.v ~op:Op.Set.elementwise ~name:"u" ()) (fun m ->
                  split (m "u"));
            ]);
        pm_stacked_lanes;
      ]

  (* Selected instructions *)

  let by_name = Lines.by_name rows
  let row_of = Lines.row_of by_name
  let ins = Lines.ins
  let of_width = Lines.of_width

  (* Whether an instruction takes the constant [v] beside a register. *)
  let is_near v = Option.is_some (immediate_field (Sint (12, 20)) v)

  (* The constant [v] in a general register: 12 bits, or 32, or the bits above
     the last 12 moved up and those added. All have one type, so that equal ones
     are one value. *)
  let rec constant v =
    let dt = Dtype.Int64 in
    let add w x low =
      if low = 0 then x else ins dt (of_width w add_imm) [ x; imm low ]
    in
    if Int64.equal v 0L then zero
    else if is_near v then ins dt (of_width 64 add_imm) [ zero; imm64 v ]
    else if Int64.(equal (of_int32 (to_int32 v)) v) then
      let high, low = split (Int64.to_int v) in
      add 32 (ins dt lui [ imm (high land 0xfffff) ]) low
    else
      let low = Int64.(to_int (shift_right (shift_left v 52) 52)) in
      let rest = Int64.(sub v (of_int low)) in
      let rec zeros n =
        if Int64.(logand (shift_right_logical rest n) 1L) = 1L then n
        else zeros (n + 1)
      in
      let n = zeros 12 in
      let x = constant (Int64.shift_right rest n) in
      add 64 (ins dt (of_width 64 sll_imm) [ x; imm n ]) low

  (* Whether [x] is a constant, perhaps after some effects. *)
  let is_fixed x = Option.is_some (literal (Ops.without_after x))

  (* [f x], and where [x] is a constant after some effects, that after them. *)
  let after_effects f x =
    if is Op.After x && is_fixed x then
      Ops.after (f (nth x 0)) (List.tl (Ops.src x))
    else x

  (* [x] in a general register: put there if it is a constant. *)
  let rec general x =
    match literal x with
    | Some v -> constant v
    | None -> after_effects general x

  (* [x] in a register of floats. *)
  let rec floating x =
    match literal x with
    | Some v ->
        ins (dtype x) (of_width (bits (dtype x)) fmv_of_x) [ constant v ]
    | None -> after_effects floating x

  (* The bits of [x] in a general register. *)
  let in_general cpu x =
    let dt = dtype x in
    if is_fixed x || not (is_float_alone cpu dt) then general x
    else ins (uint_of (bits dt)) (of_width (bits dt) x_of_fmv) [ x ]

  (* The integer [x] with the bits above its own as its value has them, where an
     instruction reads them. *)
  let wide x =
    let dt = dtype x in
    if in_vector x || is_bool x || bits dt >= 32 || Dtype.is_float dt then x
    else
      let dt' = if signed dt then Dtype.Int32 else Uint32 in
      cast x dt'

  (* [a + v]. *)
  let plus dt a v =
    let w = word dt in
    if Int64.equal v 0L then a
    else if is_near v then ins dt (of_width w add_imm) [ a; imm64 v ]
    else ins dt (of_width w add) [ a; constant v ]

  (* Memory *)

  (* [base + scale * index], in one register. *)
  let scaled cpu base scale index =
    let dt = Dtype.Uint64 and index = general (Ops.cast index Dtype.Int64) in
    if scale > 1 && cpu.zba then ins dt (of_width scale shadd) [ index; base ]
    else
      let by = imm (log2_bytes (8 * scale)) in
      let index =
        if scale = 1 then index else ins dt (of_width 64 sll_imm) [ index; by ]
      in
      ins dt (of_width 64 add) [ base; index ]

  (* The address [at] as a base and a displacement. *)
  let rec based cpu at =
    match Ops.op at with
    | Op.Bitcast -> based cpu (nth at 0)
    | Op.After ->
        let base, disp = based cpu (nth at 0) in
        (ordered base (List.tl (Ops.src at)), disp)
    | Op.Index | Op.Shrink ->
        let scale = Dtype.itemsize (dtype at) in
        let index, c, deps = terms (nth at 1) in
        let base = ordered (pointer cpu (nth at 0)) deps in
        ( Option.fold index ~none:base ~some:(scaled cpu base scale),
          Int64.(mul c (of_int scale)) )
    | Op.Binary -> (ins Dtype.Uint64 lla [ at ], 0L)
    | _ -> (at, 0L)

  (* The address [at] in one register. *)
  and pointer cpu at =
    let base, disp = based cpu at in
    plus Dtype.Uint64 base disp

  (* The operands an access takes the address [at] as. Accesses beyond a
     displacement's reach share the register of the multiple of 4096 near
     them. *)
  let operands cpu at =
    let base, disp = based cpu at in
    if is_near disp then [ base; imm64 disp ]
    else
      let low = Int64.(shift_right (shift_left disp 52) 52) in
      [ plus Dtype.Uint64 base (Int64.sub disp low); imm64 low ]

  (* Lanes

     An instruction on lanes has after its operands how many there are and their
     type ([Vtype]), in one constant, from which [configured] sets them. One on
     masks names no type, as it has the same result for all. *)

  let lane_bits = 8 (* of the type, below the number of lanes *)

  (* [n] lanes of [w] bits, in a whole register or at most half of one. *)
  let shape ?half n w = imm ((n lsl lane_bits) lor vtype ?half w)
  let on_lanes ?half dt n w row srcs = ins dt row (srcs @ [ shape ?half n w ])
  let on_mask n row srcs = ins Dtype.Bool row (srcs @ [ imm (n lsl lane_bits) ])

  (* Whether the last operand of [row] that is a constant can be [v]. *)
  let takes v (row : row) =
    List.exists
      (function
        | Imm kind -> Option.is_some (immediate_field kind v) | _ -> false)
      row.operands

  (* The row of [family] that takes for every lane the number [x] is, and what
     it takes it as. *)
  let beside cpu family x =
    let s = uniform x in
    let family_of kind = List.assoc_opt kind family in
    let in_register kind f =
      Option.map (fun row -> (row, f s)) (family_of kind)
    in
    if in_vector s then None
    else
      match (literal s, family_of Vi) with
      | Some v, Some row when takes v row -> Some (row, imm64 v)
      | Some _, _ when List.mem_assoc Vx family -> in_register Vx general
      | _ when is_float_alone cpu (dtype s) -> in_register Vf floating
      | _ -> in_register Vx general

  (* [x] in each of [n] lanes, or its lanes. *)
  let vector cpu n x =
    match beside cpu splat x with
    | Some (row, s) -> on_lanes (dtype x) n (bits (dtype x)) row [ s ]
    | None -> x

  (* [a op b] of [n] lanes, [family] being the instructions of [op] and
     [reversed] those of [b op a], which take [a] beside [b]. *)
  let binary ?reversed cpu dt n family a b =
    let row, first, second =
      match beside cpu family b with
      | Some (row, s) -> (row, vector cpu n a, s)
      | None -> (
          match Option.bind reversed (fun family -> beside cpu family a) with
          | Some (row, s) -> (row, vector cpu n b, s)
          | None -> (of_width Vv family, vector cpu n a, vector cpu n b))
    in
    on_lanes dt n (bits (dtype a)) row [ first; second ]

  (* Masks *)

  (* The booleans [x], or the one in each of [n] lanes. A register's bits are
     written 64 at a time. *)
  let mask_of n x =
    let s = uniform x in
    let write kind s =
      on_lanes Dtype.Bool ((n + 63) / 64) 64 (of_width kind splat) [ s ]
    in
    match literal s with
    | _ when in_vector s -> x
    | Some v -> write Vi (imm64 (Int64.neg v))
    | None -> write Vx (ins Dtype.Bool (of_width 64 sub) [ zero; general s ])

  (* The mask whose lanes have [bits], 0 or 1. *)
  let constant_mask bits =
    let add bit word = Int64.(logor (shift_left word 1) bit) in
    let word = constant (List.fold_right add bits 0L) in
    on_lanes Dtype.Bool 1 64 (of_width Vx splat) [ word ]

  (* The operation [u] on masks. *)
  let on_masks u =
    let n = lanes u in
    let value k = mask_of n (nth u k) in
    let on row a b = on_mask n row [ a; b ] in
    let a = value 0 and b = value 1 in
    match Ops.op u with
    | Op.And -> Some (on vmand a b)
    | Op.Or -> Some (on vmor a b)
    | Op.Xor | Op.Cmpne -> Some (on vmxor a b)
    | Op.Cmpeq -> Some (on vmxnor a b)
    | Op.Cmplt -> Some (on vmand (on vmxor a b) b)
    | Op.Where ->
        let rest = value 2 in
        Some (on vmxor (on vmand (on vmxor b rest) a) rest)
    | _ -> None

  (* Whether the booleans [u] are one comparison of numbers. *)
  let compares_numbers u =
    Option.is_some (at_most u) || (compares u && not (is_bool (nth u 0)))

  (* The comparison [u] of lanes, as a mask. *)
  let compared_lanes cpu u =
    let on (a, b) family reversed =
      binary ~reversed cpu Dtype.Bool (lanes u) family a b
    in
    match at_most u with
    | Some operands -> on operands vmfle vmfge
    | None -> (
        let dt = compared u in
        let compare = on (nth u 0, nth u 1) in
        let either family = compare family family in
        match Ops.op u with
        | Op.Cmpeq -> either (if Dtype.is_float dt then vmfeq else vmseq)
        | Op.Cmpne -> either (if Dtype.is_float dt then vmfne else vmsne)
        | _ when Dtype.is_float dt -> compare vmflt vmfgt
        | _ when signed dt -> compare vmslt vmsgt
        | _ -> compare vmsltu vmsgtu)

  (* The instruction that writes the mask [m], into [gate]. Like a compare of
     flags it has type [Void], so that each merge has its own right before
     it. *)
  let into_gate m =
    Ops.ins ~dtype:Dtype.Void gate
      (Option.get (Isa.code m))
      (Ops.src_without_body m)

  (* The merge [row] of [n] lanes of [b] and [a], by the mask [mask]. *)
  let merge dt n row b a mask =
    ins dt row [ b; a; gate; shape n (bits dt); mask ]

  (* Lanes of [a] where the mask that [mask] writes into [gate] holds, and of
     [b] elsewhere. *)
  let merged cpu dt n mask a b =
    let row, a =
      match beside cpu vmerge a with
      | Some beside -> beside
      | None -> (of_width Vv vmerge, a)
    in
    merge dt n row (vector cpu n b) a mask

  (* The booleans [c] as the mask of a merge of [n] lanes. *)
  let gate_of cpu n c =
    if in_vector c && compares_numbers c then into_gate (compared_lanes cpu c)
    else ins Dtype.Void vmv_whole [ gate; mask_of n c ]

  (* The booleans [x] as ones and zeros of [dt]. *)
  let ones cpu dt n x =
    let number v = Ops.cconst dt (`Int (Bigint.of_int v)) in
    merged cpu dt n (gate_of cpu n x) (number 1) (number 0)

  (* Vectors from lanes *)

  (* A lane may hold anything where it is [None]. *)
  let is_constant = function Some (Bits _) | None -> true | _ -> false

  let both p l l' =
    match (l, l') with Some l, Some l' -> p l l' | None, _ | _, None -> true

  let same = both same

  (* Whether two are of one vector, or of none. *)
  let are_beside =
    both (fun l l' ->
        match (l, l') with
        | Lane (v, _), Lane (v', _) -> v == v'
        | Lane _, _ | _, Lane _ -> false
        | _ -> true)

  (* The vector that has [lanes] in turn, and the place there of the first. *)
  let run lanes =
    let start i = function
      | Some (Lane (v, k)) -> Some (v, k - i)
      | _ -> None
    in
    match List.find_map Fun.id (List.mapi start lanes) with
    | Some (v, at) when at >= 0 ->
        let is_there i l = same l (Some (Lane (v, at + i))) in
        if List.for_all Fun.id (List.mapi is_there lanes) then Some (v, at)
        else None
    | _ -> None

  (* The constants [lanes], of [w] bits each, as lanes of 64 bits. *)
  let rec packed w = function
    | [] -> []
    | lanes ->
        let n = 64 / w in
        let add (word, at) lane =
          let v = match lane with Some (Bits v) -> v | _ -> 0L in
          let low =
            Int64.(shift_right_logical (shift_left v (64 - w)) (64 - w))
          in
          (Int64.(logor word (shift_left low at)), at + w)
        in
        let word, _ = List.fold_left add (0L, 0) (List.take n lanes) in
        Some (Bits word) :: packed w (List.drop n lanes)

  (* [gather cpu dt w lanes] is the vector of [lanes], of [w] bits each. Those
     of one vector are moved at once. Those of several are moved so from each,
     and then one is written above the other, or both are merged. *)
  let rec gather cpu dt w lanes =
    let n = List.length lanes in
    let on family srcs x =
      let row, x = Option.get (beside cpu family x) in
      on_lanes dt n w row (srcs @ [ x ])
    in
    let number = function
      | Some (Scalar x) -> x
      | Some (Bits v) -> imm64 v
      | _ -> imm 0
    in
    let first = List.find_map Fun.id lanes in
    let are_alike = List.for_all (same first) lanes in
    match (first, run lanes) with
    | _, Some (v, 0) -> v
    | Some (Lane (v, k)), _ when are_alike -> on vrgather [ v ] (imm k)
    | _, Some (v, k) -> on vslidedown [ v ] (imm k)
    | _ when are_alike -> on splat [] (number first)
    | _ when List.for_all is_constant lanes && w < 64 ->
        constants cpu dt w lanes
    | _ when not (List.for_all (are_beside first) lanes) ->
        joined cpu dt w first lanes
    | Some (Lane (v, _)), _ ->
        let place = function Lane (_, k) -> Bits (Int64.of_int k) | l -> l in
        let places = List.map (Option.map place) lanes in
        let places = gather cpu (uint_of w) w places in
        on_lanes dt n w (of_width Vv vrgather) [ v; places ]
    | _ ->
        let add v l = on slide1down [ v ] (number l) in
        List.fold_left add
          (on splat [] (number (List.hd lanes)))
          (List.tl lanes)

  (* By bytes where they are large enough, and else 64 bits at a time. *)
  and constants cpu dt w lanes =
    let is_byte = function
      | Some (Bits v) -> Int64.equal v (Int64.logand v 0xffL)
      | _ -> true
    in
    if w > 8 && List.for_all is_byte lanes then
      let bytes = gather cpu Dtype.Uint8 8 lanes in
      on_lanes dt (List.length lanes) w (of_width (w / 8) vzext) [ bytes ]
    else gather cpu dt 64 (packed w lanes)

  and joined cpu dt w first lanes =
    let n = List.length lanes and is_mine = are_beside first in
    let rec leading = function
      | l :: rest when is_mine l -> 1 + leading rest
      | _ -> 0
    in
    let k = leading lanes in
    let rest = List.drop k lanes in
    let only p = List.map (fun l -> if p l then l else None) in
    if List.for_all Option.is_none (only is_mine rest) then
      let low = gather cpu dt w (List.take k lanes) in
      let row, k = Option.get (beside cpu vslideup (imm k)) in
      on_lanes dt n w row [ low; gather cpu dt w rest; k ]
    else
      let mine = gather cpu dt w (only is_mine lanes) in
      let others = gather cpu dt w (only (Fun.negate is_mine) lanes) in
      let bit l = if is_mine l then 1L else 0L in
      let mask = into_gate (constant_mask (List.map bit lanes)) in
      merge dt n (of_width Vv vmerge) others mine mask

  (* The mask of [lanes], gathered as ones and zeros but where it is one that is
     there, or constant. *)
  let gather_masks cpu lanes =
    let n = List.length lanes in
    match run lanes with
    | Some (v, 0) -> v
    | _ when List.for_all is_constant lanes ->
        constant_mask (List.map (function Some (Bits v) -> v | _ -> 0L) lanes)
    | _ ->
        let dt = Dtype.Uint8 in
        let as_ones = function
          | Lane (v, k) -> Lane (ones cpu dt (Selection.lanes v) v, k)
          | l -> l
        in
        let bytes = gather cpu dt 8 (List.map (Option.map as_ones) lanes) in
        on_lanes Dtype.Bool n 8 (of_width Vi vmsne) [ bytes; imm 0 ]

  let gathered cpu u =
    let lane x =
      match (literal x, lane_of x) with
      | Some v, _ -> Some (Bits v)
      | None, Some (v, k) -> Some (Lane (v, k))
      | None, None -> Some (Scalar x)
    in
    let lanes = List.map lane (Ops.src u) and dt = dtype u in
    if is_bool u then gather_masks cpu lanes else gather cpu dt (bits dt) lanes

  (* Arithmetic *)

  (* The comparison [c] of numbers alone: an instruction, whether it gives 0 or
     1 or any number but 0 for 1, and whether [c] holds where it does not give
     0. A constant that fits is in the instruction where [in_place] holds of
     it. *)
  let comparison ?(in_place = Fun.const true) c =
    match at_most c with
    | Some (a, b) ->
        let row = of_width (bits (dtype a)) fle in
        (row, [ floating a; floating b ], true, true)
    | None ->
        let dt = compared c in
        let a = wide (nth c 0) and b = wide (nth c 1) in
        let is_equality = Ops.op c <> Op.Cmplt in
        let holds = Ops.op c <> Op.Cmpeq in
        if Dtype.is_float dt then
          let row = of_width (bits dt) (if is_equality then feq else flt) in
          (row, [ floating a; floating b ], true, holds <> is_equality)
        else
          let row, row_imm =
            if is_equality then (xor, xor_imm)
            else if signed dt then (slt, slt_imm)
            else (sltu, sltu_imm)
          in
          let row, b =
            match literal b with
            | Some v when is_near v && in_place v -> (row_imm, imm64 v)
            | _ -> (row, general b)
          in
          (row, [ general a; b ], (not is_equality) || Dtype.is_bool dt, holds)

  (* Whether the comparison [c] holds, as 0 or 1. *)
  let compared_alone c =
    let row, srcs, is_bit, holds = comparison c in
    let on row srcs = ins Dtype.Bool row srcs in
    let x =
      match srcs with
      | [ x; y ] when row == xor_imm && literal y = Some 0L -> x
      | _ -> on row srcs
    in
    match (is_bit, holds) with
    | true, true -> x
    | true, false -> on xor_imm [ x; imm 1 ]
    | false, true -> on sltu [ zero; x ]
    | false, false -> on sltu_imm [ x; imm 1 ]

  (* The comparison that a jump follows for the boolean [c], and the jump's
     condition. A jump compares two registers, or one with zero, by itself
     ([fused]). *)
  let flags c =
    let row, srcs, holds =
      if compares c || Option.is_some (at_most c) then
        let row, srcs, _, holds = comparison ~in_place:(Int64.equal 0L) c in
        (row, srcs, holds)
      else (xor_imm, [ general c; imm 0 ], true)
    in
    (ins Dtype.Void row (condition :: srcs), if holds then ne else eq)

  (* [a], in a register, with [b] by a row for a register or a constant. *)
  let logical dt (row, row_imm) a b =
    match literal b with
    | Some v when is_near v -> ins dt row_imm [ a; imm64 v ]
    | _ -> ins dt row [ a; general b ]

  (* Where [c] holds, [a], and [b] elsewhere: bits in general registers, or
     constants. [c] is 0 or 1, so that what is taken from zero for it is zeros
     or ones. *)
  let select_general dt c a b =
    let masked mask x = logical dt (and_, and_imm) mask x in
    let where_holds = ins dt (of_width 64 sub) [ zero; general c ] in
    let elsewhere = plus Dtype.Int64 (general c) (-1L) in
    let xored a b =
      match (literal a, literal b) with
      | Some v, Some v' -> imm64 (Int64.logxor v v')
      | Some _, None -> logical dt (xor, xor_imm) b a
      | None, _ -> logical dt (xor, xor_imm) a b
    in
    match (literal a, literal b) with
    | _, Some 0L -> masked where_holds a
    | Some 0L, _ -> masked elsewhere b
    | _ -> xored (masked where_holds (xored a b)) b

  (* The row for the least or the greatest of two integers, where [u] selects
     it: of the least's signed and unsigned ones, then the greatest's. *)
  let extremum u (least, least_unsigned, most, most_unsigned) =
    let dt = dtype u in
    let one signed_ unsigned = if signed dt then signed_ else unsigned in
    let row = function
      | Least -> one least least_unsigned
      | Greatest -> one most most_unsigned
    in
    if Dtype.mem dt Dtype.ints then Option.map row (Selection.extremum u)
    else None

  (* The operation [u] on integers or booleans alone, or on bits. *)
  let on_general cpu u =
    let dt = dtype u in
    let w = word dt in
    let a = nth u 0 in
    let b () = nth u 1 in
    let on a b row = Some (ins dt row [ general a; general b ]) in
    let shift x family_imm family =
      match literal (b ()) with
      | Some v -> Some (ins dt (of_width w family_imm) [ general x; imm64 v ])
      | None -> on x (b ()) (of_width w family)
    in
    let divide signed_ unsigned =
      let family = if signed dt then signed_ else unsigned in
      on (wide a) (wide (b ())) (of_width w family)
    in
    (* An index is scaled as it is added. *)
    let shifted x =
      match Ops.src x with
      | [ i; by ] when is Op.Shl x && cpu.zba && w = 64 ->
          Option.bind (literal by) (fun v ->
              List.assoc_opt (1 lsl Int64.to_int v) shadd)
          |> Option.map (fun row -> (row, i))
      | _ -> None
    in
    match Ops.op u with
    | _ when compares u || Option.is_some (at_most u) -> Some (compared_alone u)
    | Op.Add -> (
        match (shifted a, shifted (b ()), literal (b ())) with
        | Some (row, i), _, _ -> on i (b ()) row
        | None, Some (row, i), _ -> on i a row
        | None, None, Some v -> Some (plus dt (general a) v)
        | None, None, None -> on a (b ()) (of_width w add))
    | Op.Sub -> (
        match literal (b ()) with
        | Some v -> Some (plus dt (general a) (Int64.neg v))
        | None -> on a (b ()) (of_width w sub))
    | Op.Mul -> on a (b ()) (of_width w mul)
    | Op.And -> Some (logical dt (and_, and_imm) (general a) (b ()))
    | Op.Or -> Some (logical dt (or_, or_imm) (general a) (b ()))
    | Op.Xor -> Some (logical dt (xor, xor_imm) (general a) (b ()))
    | Op.Neg -> Some (ins dt (of_width w sub) [ zero; general a ])
    | Op.Shl -> shift a sll_imm sll
    | Op.Shr when signed dt -> shift (wide a) sra_imm sra
    | Op.Shr -> shift (wide a) srl_imm srl
    | Op.Truncdiv -> divide div divu
    | Op.Truncmod -> divide rem remu
    | Op.Where -> (
        match if cpu.zbb then extremum u (min_, minu, max_, maxu) else None with
        | Some row -> on (wide (b ())) (wide (nth u 2)) row
        | None -> Some (select_general dt a (b ()) (nth u 2)))
    | _ -> None

  (* The operation [u] on floats alone. *)
  let on_floating cpu u =
    let dt = dtype u in
    let w = bits dt in
    let value k = floating (nth u k) in
    let on family srcs = Some (ins dt (of_width w family) srcs) in
    let binary family = on family [ value 0; value 1 ] in
    match Ops.op u with
    | Op.Add -> binary fadd
    | Op.Sub -> binary fsub
    | Op.Mul -> binary fmul
    | Op.Fdiv -> binary fdiv
    | Op.Neg -> on fsgnjn [ value 0; value 0 ]
    | Op.Sqrt -> on fsqrt [ value 0 ]
    | Op.Mulacc ->
        let signs, (a, b, c) = Selection.multiply_add u in
        on (List.assoc signs fused) (List.map floating [ a; b; c ])
    | Op.Where -> selected_bits cpu u
    | _ -> None

  (* The operation [u] on lanes of numbers. *)
  let on_vector cpu u =
    let dt = dtype u and n = lanes u in
    let w = bits dt in
    let is_float = Dtype.is_float dt in
    let value k = vector cpu n (nth u k) in
    let on ?reversed ?(b = nth u 1) family =
      Some (binary ?reversed cpu dt n family (nth u 0) b)
    in
    let either floats ints =
      let family = if is_float then floats else ints in
      on ~reversed:family family
    in
    let shift family =
      let by = nth u 1 in
      let is_one = not (in_vector (uniform by)) in
      on ~b:(if is_one then by else Ops.cast by (uint_of w)) family
    in
    let alone row = Some (on_lanes dt n w row [ value 0 ]) in
    match Ops.op u with
    | Op.Add -> either vfadd vadd
    | Op.Sub ->
        if is_float then on ~reversed:vfrsub vfsub else on ~reversed:vrsub vsub
    | Op.Mul -> either vfmul vmul
    | Op.Fdiv -> on ~reversed:vfrdiv vfdiv
    | Op.Truncdiv -> on (if signed dt then vdiv else vdivu)
    | Op.Truncmod -> on (if signed dt then vrem else vremu)
    | Op.And -> either vand vand
    | Op.Or -> either vor vor
    | Op.Xor -> either vxor vxor
    | Op.Shl -> shift vsll
    | Op.Shr -> shift (if signed dt then vsra else vsrl)
    | Op.Neg when is_float ->
        Some (on_lanes dt n w (of_width Vv vfsgnjn) [ value 0; value 0 ])
    | Op.Neg -> Some (on_lanes dt n w (of_width Vi vrsub) [ value 0; imm 0 ])
    | Op.Sqrt -> alone vfsqrt
    | Op.Mulacc ->
        let signs, (a, b, c) = Selection.multiply_add u in
        let family = if is_float then List.assoc signs vfused else vmacc in
        let row, a, b =
          match (beside cpu family a, beside cpu family b) with
          | Some (row, s), _ -> (row, s, vector cpu n b)
          | None, Some (row, s) -> (row, s, vector cpu n a)
          | None, None -> (of_width Vv family, vector cpu n a, vector cpu n b)
        in
        Some (on_lanes dt n w row [ vector cpu n c; a; b ])
    | Op.Where -> (
        match extremum u (vmin, vminu, vmax, vmaxu) with
        | Some family ->
            Some (binary ~reversed:family cpu dt n family (nth u 1) (nth u 2))
        | None ->
            let mask = gate_of cpu n (nth u 0) in
            Some (merged cpu dt n mask (nth u 1) (nth u 2)))
    | _ -> None

  (* Conversions *)

  (* The integer [x] of fewer than 64 bits with those above as its value has
     them, in the whole register. *)
  let extended cpu dt x =
    let dx = dtype x in
    let wx = bits dx in
    let by family x = ins dt (of_width 64 family) [ x; imm (64 - wx) ] in
    let is_loaded = is Op.Load x && not (is_register (nth x 0)) in
    let x = general x in
    if signed dx then
      match if cpu.zbb then List.assoc_opt wx sext else None with
      | _ when is_loaded || wx = 32 -> x
      | Some row -> ins dt row [ x ]
      | None -> by sra_imm (by sll_imm x)
    else if is_loaded && wx < 32 then x
    else if wx = 8 then ins dt and_imm [ x; imm 255 ]
    else if wx = 16 && cpu.zbb then ins dt zext_h [ x ]
    else if wx = 32 && cpu.zba then ins dt add_uw [ x; zero ]
    else by srl_imm (by sll_imm x)

  let converted_alone cpu u =
    let x = nth u 0 in
    let dt = dtype u and dx = dtype x in
    let w = bits dt and wx = bits dx in
    let through dt' = Some (Ops.cast (Ops.cast x dt') dt) in
    let is_half dt = is_emulated cpu dt in
    match (Dtype.is_float dx, Dtype.is_float dt) with
    | true, true ->
        let x =
          if is_half dx then ins dx (of_width 16 fmv_of_x) [ general x ]
          else floating x
        in
        let y = ins dt (of_width (wx, w) fcvt) [ x ] in
        Some (if is_half dt then ins dt (of_width 16 x_of_fmv) [ y ] else y)
    | true, false when w < 32 -> through Dtype.Int32
    | true, false ->
        let family = if signed dt then to_sint else to_uint in
        Some (ins dt (of_width (wx, w) family) [ floating x; imm rtz ])
    | false, true when wx < 32 && not (is_bool x) -> Some (Ops.cast (wide x) dt)
    | false, true ->
        let family = if signed dx || is_bool x then of_sint else of_uint in
        Some (ins dt (of_width (w, max 32 wx) family) [ general x ])
    | false, false when is_bool x || w = wx || (w < wx && w < 32) ->
        Some (general x)
    | false, false when w < wx ->
        Some (ins dt (of_width 32 add_imm) [ general x; imm 0 ])
    | false, false when wx = 32 && fits 31 x -> Some (general x)
    | false, false -> Some (extended cpu dt x)

  let converted_lanes cpu u =
    let x = nth u 0 and n = lanes u in
    let dt = dtype u and dx = dtype x in
    let w = bits dt and wx = bits dx in
    (* By the narrower of two widths, whose lanes fill half a register at
       most. *)
    let convert family =
      let change, half =
        if w = wx then (Same, false)
        else ((if w > wx then Wider else Narrower), true)
      in
      on_lanes ~half dt n (min w wx) (of_width change family) [ vector cpu n x ]
    in
    let rec narrowed wx x =
      if wx = w then x
      else
        let wx = wx / 2 in
        narrowed wx (on_lanes ~half:true dt n wx vnsrl [ x; imm 0 ])
    in
    match (Dtype.is_float dx, Dtype.is_float dt) with
    | _ when is_bool x -> Some (ones cpu dt n x)
    | true, true when max w wx = 2 * min w wx && (min w wx > 16 || cpu.zvfhmin)
      ->
        Some (convert vfcvt)
    | true, true -> None
    | true, false -> Some (convert (if signed dt then vto_sint else vto_uint))
    | false, true -> Some (convert (if signed dx then vof_sint else vof_uint))
    | false, false when w > wx ->
        let family = if signed dx then vsext else vzext in
        Some (on_lanes dt n w (of_width (w / wx) family) [ vector cpu n x ])
    | false, false -> Some (narrowed wx (vector cpu n x))

  let converted cpu u =
    let x = nth u 0 in
    if is_bool u then
      let zero = Ops.cconst (dtype x) (`Int Bigint.zero) in
      Some (Ops.alu x Op.Cmpne [ zero ])
    else if in_vector u then converted_lanes cpu u
    else converted_alone cpu u

  (* The first lane of the register [v], of type [dt]. *)
  let first_lane cpu dt n v =
    let row = if is_float_alone cpu dt then f_of_lane else x_of_lane in
    on_lanes dt n (bits dt) row [ v ]

  (* A value of the same bits, which stays where it is unless registers of
     another kind hold one type. Booleans are not in registers as in memory. *)
  let reinterpreted cpu u =
    let x = nth u 0 and dt = dtype u in
    let is_float = is_float_alone cpu in
    match (in_vector x, in_vector u) with
    | _ when is_bool x <> is_bool u -> Ops.cast x dt
    | true, true -> vector cpu (lanes x) x
    | true, false -> first_lane cpu dt 1 (vector cpu (lanes x) x)
    | false, true ->
        let w = bits (dtype x) in
        on_lanes dt 1 w (of_width Vx splat) [ in_general cpu x ]
    | false, false when is_float dt && not (is_float (dtype x)) ->
        ins dt (of_width (bits dt) fmv_of_x) [ general x ]
    | false, false -> if is_float dt then floating x else in_general cpu x

  (* Nodes *)

  (* The lane [k] of the vector [v], alone. A mask is the low bits of its
     register, of which there are no more than 64. *)
  let indexed cpu u =
    let v = nth u 0 and k = nth u 1 and dt = dtype u in
    let n = lanes v in
    let k = cast k Dtype.Int64 in
    if n = 1 then v
    else if is_bool v then
      let word = on_lanes Dtype.Uint64 1 64 x_of_lane [ v ] in
      let bit =
        match literal k with
        | Some k -> ins Dtype.Uint64 (of_width 64 srl_imm) [ word; imm64 k ]
        | None -> ins Dtype.Uint64 (of_width 64 srl) [ word; k ]
      in
      ins dt and_imm [ bit; imm 1 ]
    else if literal k = Some 0L then first_lane cpu dt n v
    else
      let row, k = Option.get (beside cpu vslidedown k) in
      first_lane cpu dt n (on_lanes dt n (bits dt) row [ v; k ])

  let loaded cpu u =
    let at = nth u 0 and dt = dtype u and n = lanes u in
    let w = bits dt in
    let load_lanes dt =
      on_lanes dt n w (of_width w vle) [ pointer cpu at; imm 0 ]
    in
    match Isa.register_of at with
    | Some buf -> Isa.copy buf
    | None when n > 1 && is_bool u ->
        (* Memory holds bytes of 0 and 1. *)
        let bytes = load_lanes Dtype.Uint8 in
        on_lanes dt n w (of_width Vi vmsne) [ bytes; imm 0 ]
    | None when n > 1 -> load_lanes dt
    | None ->
        let is_extended = signed dt || w >= 32 in
        let family =
          if is_float_alone cpu dt then fload
          else if is_extended then load
          else loadu
        in
        ins dt (of_width w family) (operands cpu at)

  let stored cpu u =
    let at = nth u 0 and x = nth u 1 in
    let dt = dtype x and n = lanes at in
    let w = bits dt in
    let alone x = if is_float_alone cpu dt then floating x else general x in
    match Isa.register_of at with
    | Some buf ->
        let x =
          if n = 1 then alone x
          else if Dtype.is_bool dt then mask_of n x
          else vector cpu n x
        in
        let file = file_of cpu (Ops.load at []) in
        let reg = Isa.vreg (number (Ops.without_after buf)) (dtype buf) file in
        Ops.group [ Isa.copy ~reg (Ops.after x [ buf ]) ]
    | None when n = 1 ->
        let family = if is_float_alone cpu dt then fstore else store in
        ins Dtype.Void (of_width w family) (alone x :: operands cpu at)
    | None ->
        let x =
          if Dtype.is_bool dt then ones cpu Dtype.Uint8 n x else vector cpu n x
        in
        let at = [ pointer cpu at; imm 0 ] in
        on_lanes Dtype.Void n w (of_width w vse) (x :: at)

  let computed cpu u =
    let n = lanes u in
    match Ops.op u with
    | Op.Cast -> converted cpu u
    | Op.Stack -> Some (gathered cpu u)
    | _ when n > 1 && compares_numbers u -> Some (compared_lanes cpu u)
    | _ when n > 1 && is_bool u -> on_masks u
    | _ when n > 1 -> on_vector cpu u
    | _ when is_float_alone cpu (dtype u) -> on_floating cpu u
    | _ -> on_general cpu u

  let jump_if c place flags =
    ins Dtype.Void (of_width c branch) [ place; flags ]

  let calls =
    let address = 6 in
    let is_written n = n <> address && not (List.mem n callee) in
    {
      (* By the RISC-V ABIs. A function may write each register that it need not
         restore. Its address is in none that a processor takes for one to
         return to. *)
      Host.arguments = range 10 17;
      call = jalr;
      call_code = call;
      address;
      written =
        List.map number (general_file @ float_file @ vector_file)
        |> List.filter is_written;
    }

  let selection cpu =
    {
      Lines.name = "RISCV64";
      rows = by_name;
      pointer = pointer cpu;
      loaded = loaded cpu;
      stored = stored cpu;
      indexed = indexed cpu;
      reinterpreted = reinterpreted cpu;
      computed = computed cpu;
      (* A selection reads a register. *)
      by_flags = (fun _ _ -> false);
      select_pointer = select_general Dtype.Uint64;
      (* A jump compares registers alone. *)
      jump =
        (fun ~holds c place ->
          let compare, condition = flags c in
          jump_if (if holds then condition else inverse condition) place compare);
      own = Host.own calls ~general ~pointer:(pointer cpu);
    }

  (* Lists *)

  let file_of_operand : operand -> Ops.t list = function
    | V _ | Apart _ | V0 -> vector_file
    | F _ -> float_file
    | _ -> general_file

  let is_vector r = number r >= mask
  let is_floating r = number r / file = 1

  let is_jump u =
    match row_of u with
    | Some { operands = [ _; _; Target _ ]; _ } -> true
    | _ -> false

  let calls u =
    match row_of u with Some row -> row == jalr || row == call | None -> false

  (* How many lanes the instruction [u] is on, and their type or 0, if it is on
     lanes: the source after those that its row's operands are. *)
  let lanes_read u =
    let is_lanes = function V _ | Apart _ | V0 -> true | _ -> false in
    match row_of u with
    | Some row when row != vmv_whole && List.exists is_lanes row.operands -> (
        let add n = function M _ -> n + 2 | _ -> n + 1 in
        let read = List.fold_left add 0 row.operands in
        let read = if Isa.regs u = [] || row.tied then read else read - 1 in
        match
          Option.bind (List.nth_opt (Ops.src_without_body u) read) literal
        with
        | Some v ->
            let v = Int64.to_int v in
            Some (v lsr lane_bits, v land ((1 lsl lane_bits) - 1))
        | None -> refuse row "it names no lanes")
    | _ -> None

  (* The lines that set [n] lanes of the type [vtype]. More than the constant
     has the bits for are in [scratch], which no line holds then: a place in the
     frame that takes it is of 8 lanes at most. *)
  let set_lanes (n, vtype) =
    if Option.is_some (immediate_field (Uint (5, 0)) (Int64.of_int n)) then
      [ ins Dtype.Void vsetivli [ zero; imm n; imm vtype ] ]
    else
      let add = of_width 64 add_imm in
      let n = ins ~regs:[ scratch ] Dtype.Int64 add [ zero; imm n ] in
      [ n; ins Dtype.Void vsetvli [ zero; n; imm vtype ] ]

  (* A list by its loops and branches: the lines of a loop up to its label, then
     those up to its end; those of a branch from its start to its end. *)
  type block =
    | Line of Ops.t
    | Loop of Ops.t list * block list
    | Branch of Ops.t * block list

  (* The blocks of [lines] up to the end of the loop or the branch they are in,
     and the lines after it. [before] is the blocks before them, reversed. *)
  let rec blocks before = function
    | [] -> (List.rev before, [])
    | u :: rest when is Op.Range u ->
        let label = Option.get (List.find_index Isa.is_label rest) in
        let body, after = blocks [] (List.drop (label + 1) rest) in
        blocks (Loop (u :: List.take (label + 1) rest, body) :: before) after
    | u :: rest when is Op.If u ->
        let body, after = blocks [] rest in
        blocks (Branch (u, body) :: before) after
    | u :: rest when ends_block u -> (List.rev (Line u :: before), rest)
    | u :: rest -> blocks (Line u :: before) rest

  (* A loop of no count ends by a jump back. *)
  and ends_block u =
    let goes_back u =
      let place = List.hd (Ops.src_without_body u) in
      is Op.Range place && dtype place = Dtype.Void
    in
    is Op.End u || is Op.Endif u || (is_jump u && goes_back u)

  let rec first_lanes blocks =
    List.find_map
      (function
        | Line u -> lanes_read u
        | Loop (_, body) | Branch (_, body) -> first_lanes body)
      blocks

  (* [n] lanes of [type_], or of any if it is 0, where those known to be set are
     [set]: what is then set, and the lines that set it. *)
  let with_lanes set (n, type_) =
    match set with
    | Some (n', type') when n = n' && (type_ = type' || type_ = 0) -> (set, [])
    | _ ->
        let lanes = (n, if type_ = 0 then vtype 8 else type_) in
        (Some lanes, set_lanes lanes)

  (* The lines of [blocks] with their lanes set where they change, after the
     lanes known to be set at their end. [set] are those known at their
     start. *)
  let rec configured set blocks =
    let set, lines = List.fold_left_map configure set blocks in
    (set, List.concat lines)

  and configure set = function
    | Line u ->
        let set, sets =
          Option.fold (lanes_read u) ~none:(set, []) ~some:(with_lanes set)
        in
        ((if calls u then None else set), sets @ [ u ])
    | Branch (start, body) ->
        let last, lines = configured set body in
        ((if last = set then set else None), start :: lines)
    | Loop (head, body) ->
        (* The lanes a loop needs first are set before it, if it ends with
           them. *)
        let first, sets =
          Option.fold (first_lanes body) ~none:(set, []) ~some:(with_lanes set)
        in
        let last, lines = configured first body in
        if last = first then (first, sets @ head @ lines)
        else
          let last, lines = configured None body in
          let is_skipped = List.exists is_jump head in
          ((if is_skipped && last <> set then None else last), head @ lines)

  (* The frame

     It is laid from its top, so that the registers stored, which come last, are
     within the reach of a displacement under stack buffers of any size. A
     kernel that calls stores its return address too. *)

  let in_frame = Lines.in_frame ~stack_pointer

  (* The lines that leave [stack_pointer + n] in [r], if they are not none,
     which hold the part past a displacement's reach in [scratch], and what is
     left to add to the register they give. *)
  let near_frame n =
    let write row srcs = ins ~regs:[ scratch ] Dtype.Uint64 row srcs in
    if is_near (Int64.of_int n) then ([], stack_pointer, n)
    else
      let high, low = split n in
      let far = write lui [ imm (high land 0xfffff) ] in
      let up = write (of_width 64 add) [ far; stack_pointer ] in
      ([ far; up ], up, low)

  (* [stack_pointer + n] into [r]. *)
  let frame_address n r =
    let lines, base, low = near_frame n in
    lines
    @ [ ins ~regs:[ r ] Dtype.Uint64 (of_width 64 add_imm) [ base; imm low ] ]

  (* The lines for [u] in a frame of [size] bytes: if it has a place there, its
     own with the displacement of that place. Lanes have no displacement. *)
  let placed size u =
    match Lines.placed ~stack_pointer ~size u with
    | None -> [ u ]
    | Some (before, at, rest) ->
        let from base low =
          Ops.replace u ~src:((Ops.body u :: before) @ (base :: imm low :: rest))
        in
        let is_access access =
          List.mem (M access) (Option.get (row_of u)).operands
        in
        if is_access Unit_stride then
          frame_address at scratch @ [ from scratch 0 ]
        else if is_access Load || is_access Store then
          let lines, base, low = near_frame at in
          lines @ [ from base low ]
        else frame_address at (Isa.rdef u)

  let move x r =
    let row, srcs =
      if is_vector r then (vmv_whole, [ x ])
      else if is_floating r then (fsgnj, [ x; x ])
      else (of_width 64 add_imm, [ x; imm 0 ])
    in
    ins ~regs:[ r ] (dtype x) row srcs

  let is_read_in_place u =
    is_jump u
    || dtype u = Dtype.Void
       && List.memq (List.hd (Ops.src_without_body u)) [ condition; gate ]

  let set cpu : _ Lines.set =
    {
      row_of;
      general = general_file;
      choices = file_of_operand;
      buffer_choices =
        (fun u ->
          if number u < 0 then file_of cpu u
          else if is_vector u then vector_file
          else if is_floating u then float_file
          else general_file);
      is_apart = (function Apart _ -> true | _ -> false);
      is_read_in_place;
      reserve = Lines.reserve;
      frame_address =
        (fun at -> ins Dtype.Uint64 (of_width 64 add_imm) (in_frame at));
      move;
    }

  (* A vector is stored as lanes of 64 bits. *)
  let stored_lanes cpu = shape (cpu.vector_bits / 64) 64

  let assign_spill_slot cpu ctx r =
    Lines.reserve ctx (if is_vector r then cpu.vector_bits / 8 else 8)

  let spill cpu at r =
    let row, lanes =
      if is_vector r then (of_width 64 vse, [ stored_lanes cpu ])
      else (of_width 64 (if is_floating r then fstore else store), [])
    in
    ins Dtype.Void row ((r :: in_frame at) @ lanes)

  let fill cpu at r =
    let row, lanes =
      if is_vector r then (of_width 64 vle, [ stored_lanes cpu ])
      else (of_width 64 (if is_floating r then fload else load), [])
    in
    ins ~regs:[ r ] (dtype r) row (in_frame at @ lanes)

  let framed cpu (ctx : Isa.linear_ctx) lines =
    let written = Ops.dedup_nodes (List.concat_map Isa.regs lines) in
    let is_saved r = is Op.Buffer r && List.mem (number r) callee in
    let saved =
      List.filter is_saved written
      @ if List.exists calls lines then [ link ] else []
    in
    let saves = List.map (fun r -> (assign_spill_slot cpu ctx r, r)) saved in
    let each f = List.map (fun (at, r) -> f cpu at r) saves in
    let size = Lines.frame_size ctx in
    let move_stack n = if n = 0 then [] else frame_address n stack_pointer in
    let body = List.concat_map (placed size) (each spill @ lines @ each fill) in
    List.concat
      [
        move_stack (-size);
        snd (configured None (fst (blocks [] body)));
        move_stack size;
        [ ins Dtype.Void ret [ stack_pointer ] ];
      ]

  (* The listing *)

  (* The arguments of a row, which leaves out what its instruction only waits
     for and its lanes. A jump follows whether [condition] is zero. *)
  let rec arguments ~label operands srcs =
    match (operands, srcs) with
    | [], _ -> []
    | [ X _; X _; Target _ ], place :: _ ->
        [ Register (number condition); Register 0; Label (label place) ]
    | M _ :: operands, base :: disp :: srcs ->
        let disp = Int64.to_int (integer disp) in
        Memory { base = number (Isa.rdef base); disp }
        :: arguments ~label operands srcs
    | Imm _ :: operands, u :: srcs ->
        Immediate (integer u) :: arguments ~label operands srcs
    (* A call comes first, as it writes registers. *)
    | [ Target _ ], _ :: code :: _ when is Op.Binary code ->
        [ Label (label code) ]
    | Target _ :: operands, u :: srcs ->
        Label (label u) :: arguments ~label operands srcs
    | (X _ | F _ | V _ | Apart _ | V0) :: operands, u :: srcs ->
        Register (number (Isa.rdef u)) :: arguments ~label operands srcs
    | _ -> invalid_arg "an instruction lacks an operand"

  (* The condition that the comparison an instruction makes is for a jump. *)
  let conditions_of =
    [
      (slt, lt);
      (slt_imm, lt);
      (sltu, ltu);
      (sltu_imm, ltu);
      (xor, ne);
      (xor_imm, ne);
    ]

  (* A jump right after the comparison it follows compares by itself: [slt t5,
     a0, a1] and [bne t5, zero, .L0] are [blt a0, a1, .L0]. *)
  let rec fused = function
    | (Ins (row, [ Register t; a; b ]) as compare)
      :: Ins (({ operands = [ X _; X _; Target _ ]; _ } as jump), args)
      :: rest
      when t = number condition && List.mem_assq row conditions_of ->
        let c = List.assq row conditions_of in
        let c = if jump == of_width ne branch then c else inverse c in
        let place = List.nth args 2 in
        let lines =
          match b with
          | Register _ -> [ Ins (of_width c branch, [ a; b; place ]) ]
          | Immediate 0L ->
              [ Ins (of_width c branch, [ a; Register 0; place ]) ]
          | _ -> [ compare; Ins (jump, args) ]
        in
        lines @ fused rest
    | line :: rest -> line :: fused rest
    | [] -> []

  let listing lines =
    let arguments ~label (row : row) = arguments ~label row.operands in
    fused (Lines.listing ~row_of ~arguments lines)

  (* The renderer *)

  let em_riscv = 243 (* ELF's number of the machine *)

  let isa cpu =
    Lines.isa ~reads_lanes:false
      ~selection:(Fun.const (selection cpu))
      ~files:
        (Fun.const
           [
             {
               Isa.registers = general_file @ float_file @ vector_file;
               overflow = Frame;
             };
           ])
      ~assign_spill_slot:(assign_spill_slot cpu) ~spill:(spill cpu)
      ~fill:(fill cpu) ~framed:(framed cpu)
      ~asm:(Host.asm ~machine:em_riscv (fun lines -> assemble (listing lines)))
      (set cpu)

  let renderer (target : Helpers.Target.t) =
    let arch = Cpu_arch.of_string target.arch in
    if arch.machine <> "riscv64" then
      invalid_argf
        "kernels in riscv64 instructions need a riscv64 processor, and this \
         one is %s"
        target.arch;
    let has = Cpu_arch.has_feature arch in
    let registers = Cpu_arch.registers arch in
    let vector_bits =
      Option.fold registers ~none:0 ~some:(fun (r : Renderer.registers) ->
          8 * r.bytes)
    in
    let cpu =
      {
        vector_bits;
        halves = has "zfh" && (vector_bits = 0 || has "zvfh");
        zba = has "zba";
        zbb = has "zbb";
        zfhmin = has "zfhmin" || has "zfh";
        zvfhmin = has "zvfhmin" || has "zvfh";
      }
    in
    let fma dt =
      Dtype.(mem dt [ Float16; Float32; Float64 ]) && not (is_emulated cpu dt)
    in
    Host.renderer ~name:"RISCV64" ~registers ~extra_matcher:(extra_matcher cpu)
      ~fma ~isa:(isa cpu)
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

let lanes_read u =
  let (module Set) = set () in
  Set.lanes_read u

let renderer target =
  let (module Set) = set () in
  Set.renderer target
