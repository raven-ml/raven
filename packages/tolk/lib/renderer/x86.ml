(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Listing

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

type code = {
  prefix : prefix;
  opcode : int;
  digit : int;
  reads : source option;
}

type row = (operand, code) Listing.row

let kind_name = function
  | R (w, _) -> strf "r%d" w
  | V (128, _) -> "xmm"
  | V _ -> "ymm"
  | M 0 -> "m"
  | M w -> strf "m%d" w
  | Imm (w, _) -> strf "imm%d" w
  | Target -> "rel32"

let is_replaced = function R (_, Rm) | V (_, Rm) -> true | _ -> false

let on_memory row =
  let on_bits { bits; _ } =
    let operand o = if is_replaced o then M bits else o in
    let operands = List.map operand row.operands in
    let code = { row.code with reads = None } in
    { row with name = row.name ^ " m"; operands; code }
  in
  Option.map on_bits row.code.reads

type address = { base : int; index : (int * int) option; disp : int }

type arg =
  | Register of int
  | Memory of address
  | Immediate of int64
  | Label of int

type line = (operand, code, arg) Listing.line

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
  let row ?writes ~digit prefix mnemonic opcode operands =
    Listing.row ?writes ~kind:kind_name mnemonic operands
      { prefix; opcode; digit; reads = None }

  (* An instruction without VEX, on operands of its first operand's width. *)
  let legacy ?writes ?(digit = 0) mnemonic opcode operands =
    let size = match operands with (R (w, _) | M w) :: _ -> w | _ -> 32 in
    row ?writes ~digit (Legacy size) mnemonic opcode operands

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
  let vex ?writes ?(digit = 0) ?(pp = p66) ?(map = m0f) ?(w = false) mnemonic
      opcode operands =
    let w =
      w || List.exists (function R (64, _) -> true | _ -> false) operands
    in
    let l = List.exists (function V (256, _) -> true | _ -> false) operands in
    row ?writes ~digit (Vex { pp; map; w; l }) mnemonic opcode operands

  (* [row], whose register in ModRM's [rm] may be [bits] of memory instead. *)
  let reading ?(commutes = false) bits row =
    { row with code = { row.code with reads = Some { bits; commutes } } }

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
  let arith ?(writes = Isa.Over_first) ?(widths = words) mnemonic digit =
    family widths (fun w ->
        let opcode = sized w ((digit lsl 3) lor 1) in
        legacy ~writes mnemonic opcode [ R (w, Rm); R (w, Reg) ])

  let arith_imm ?(writes = Isa.Over_first) ?(widths = words) mnemonic digit =
    family widths (fun w ->
        legacy ~writes ~digit mnemonic (sized w 0x81) [ R (w, Rm); imm w Arith ])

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
  let cmp = arith ~writes:Over_any ~widths "cmp" 7
  let cmp_imm = arith_imm ~writes:Over_any ~widths "cmp" 7
  let test = legacy "test" 0x85 [ R (32, Rm); R (32, Reg) ]

  let imul =
    family words (fun w ->
        legacy ~writes:Over_first "imul" 0x0faf [ R (w, Reg); R (w, Rm) ])

  let imul_imm =
    family words (fun w ->
        legacy "imul" 0x69 [ R (w, Reg); R (w, Rm); Imm (32, Short) ])

  let neg =
    family words (fun w ->
        legacy ~writes:Over_first ~digit:3 "neg" 0xf7 [ R (w, Rm) ])

  (* The dividend is in rdx and rax. The quotient replaces rax and the remainder
     rdx, where the divisor cannot stand. *)
  let divide mnemonic digit =
    family words (fun w ->
        legacy ~writes:Over_first ~digit mnemonic 0xf7 [ R (w, Rax); R (w, Rm) ])

  let div = divide "div" 6
  let idiv = divide "idiv" 7

  let shift_imm mnemonic digit =
    family words (fun w ->
        legacy ~writes:Over_first ~digit mnemonic 0xc1
          [ R (w, Rm); Imm (8, Count) ])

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

  (* A condition on the flags of a compare: equal and different, less, not less,
     greater and not greater of unsigned integers, and the same of signed
     ones. *)
  type condition = E | Ne | B | Ae | A | Be | L | Ge | G | Le

  let conditions = [ E; Ne; B; Ae; A; Be; L; Ge; G; Le ]

  let opposite = function
    | E -> Ne
    | Ne -> E
    | B -> Ae
    | Ae -> B
    | A -> Be
    | Be -> A
    | L -> Ge
    | Ge -> L
    | G -> Le
    | Le -> G

  (* The condition of the same compare with its operands the other way round. *)
  let swapped = function
    | E -> E
    | Ne -> Ne
    | B -> A
    | A -> B
    | Ae -> Be
    | Be -> Ae
    | L -> G
    | G -> L
    | Ge -> Le
    | Le -> Ge

  let condition = function
    | B -> ("b", 0x2)
    | Ae -> ("ae", 0x3)
    | E -> ("e", 0x4)
    | Ne -> ("ne", 0x5)
    | Be -> ("be", 0x6)
    | A -> ("a", 0x7)
    | L -> ("l", 0xc)
    | Ge -> ("ge", 0xd)
    | Le -> ("le", 0xe)
    | G -> ("g", 0xf)

  let setcc =
    family conditions (fun c ->
        let name, code = condition c in
        legacy ("set" ^ name) (0x0f90 + code) [ R (8, Rm) ])

  let cmov =
    family (pairs conditions words) (fun (c, w) ->
        let name, code = condition c in
        legacy ~writes:Over_first ("cmov" ^ name) (0x0f40 + code)
          [ R (w, Reg); R (w, Rm) ])

  let jump =
    family conditions (fun c ->
        let name, code = condition c in
        legacy ("j" ^ name) (0x0f80 + code) [ Target ])

  (* The function called may write rax, where its address is. *)
  let call =
    row ~writes:Over_first ~digit:2 (Legacy 32) "call" 0xff [ R (64, Rm) ]

  let call_code = legacy "call" 0xe8 [ Target ]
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

  let float_types =
    pairs [ 32 ] [ 32; 128; 256 ] @ pairs [ 64 ] [ 64; 128; 256 ]

  let scalar (elt, bits) = elt = bits
  let width (_, bits) = max bits 128

  let typed mnemonic ((elt, _) as t) =
    let lanes = if scalar t then "s" else "p" in
    let elt = if elt = 32 then "s" else "d" in
    mnemonic ^ lanes ^ elt

  let float_pp = function
    | 32, 32 -> pf3
    | 64, 64 -> pf2
    | 32, _ -> np
    | _ -> p66

  let floats ?commutes mnemonic opcode =
    family float_types (fun t ->
        vex ~pp:(float_pp t) (typed mnemonic t) opcode (rvm (width t))
        |> reading ?commutes (snd t))

  let vadd = floats ~commutes:true "vadd" 0x58
  let vmul = floats ~commutes:true "vmul" 0x59
  let vsub = floats "vsub" 0x5c
  let vdiv = floats "vdiv" 0x5e

  (* [d, a, b] is [a] where it is below [b], or above it, and [b] elsewhere, on
     a NaN and on two zeros too. *)
  let vmin = floats "vmin" 0x5d
  let vmax = floats "vmax" 0x5f

  (* On one element these take the rest of the register from a second
     operand. *)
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

  let vucomis =
    family words (fun w ->
        let pp = if w = 32 then np else p66 in
        vex ~pp (typed "vucomi" (w, w)) 0x2e (rm 128) |> reading w)

  let fused ?commutes mnemonic opcode =
    family float_types (fun ((elt, _) as t) ->
        let opcode = if scalar t then opcode + 1 else opcode in
        vex ~writes:Over_first ~map:m0f38 ~w:(elt = 64) (typed mnemonic t)
          opcode
          (rvm (width t))
        |> reading ?commutes (snd t))

  (* [d, a, b]: [d = a * b + d], and [d = a * d + b], with the opposite of the
     product in [vfnm] and of what is added in [sub]. The second form is for a
     constant [b], whose opposite is a constant too. *)
  let fused231 =
    [
      ((false, false), fused ~commutes:true "vfmadd231" 0xb8);
      ((false, true), fused ~commutes:true "vfmsub231" 0xba);
      ((true, false), fused ~commutes:true "vfnmadd231" 0xbc);
      ((true, true), fused ~commutes:true "vfnmsub231" 0xbe);
    ]

  let fused213 =
    [
      ((false, false), fused "vfmadd213" 0xa8);
      ((true, false), fused "vfnmadd213" 0xac);
    ]

  (* Conversions. Those between a general register and a float take the float's
     width, then the register's. *)

  let vcvtss2sd = vex ~pp:pf3 "vcvtss2sd" 0x5a (rvm 128)
  let vcvtsd2ss = vex ~pp:pf2 "vcvtsd2ss" 0x5a (rvm 128)
  let widen v = [ V (v, Reg); V (128, Rm) ]
  let narrow v = [ V (128, Reg); V (v, Rm) ]

  let vcvtps2pd =
    family vectors (fun v -> vex ~pp:np "vcvtps2pd" 0x5a (widen v))

  let vcvtpd2ps = family vectors (fun v -> vex "vcvtpd2ps" 0x5a (narrow v))

  let vcvtph2ps =
    family vectors (fun v -> vex ~map:m0f38 "vcvtph2ps" 0x13 (widen v))

  let vcvtps2ph =
    family vectors (fun v ->
        vex ~map:m0f3a "vcvtps2ph" 0x1d [ V (128, Rm); V (v, Reg); imm8 ])

  let vcvtdq2ps = family vectors (fun v -> vex ~pp:np "vcvtdq2ps" 0x5b (rm v))

  let vcvtdq2pd =
    family vectors (fun v -> vex ~pp:pf3 "vcvtdq2pd" 0xe6 (widen v))

  let vcvttps2dq =
    family vectors (fun v -> vex ~pp:pf3 "vcvttps2dq" 0x5b (rm v))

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
    ints ~commutes:true "vpadd"
      [ (8, 0xfc); (16, 0xfd); (32, 0xfe); (64, 0xd4) ]

  let vpsub = ints "vpsub" [ (8, 0xf8); (16, 0xf9); (32, 0xfa); (64, 0xfb) ]
  let vpmullw = on_vectors ~commutes:true (vex "vpmullw" 0xd5)
  let vpmulld = on_vectors ~commutes:true (vex ~map:m0f38 "vpmulld" 0x40)

  (* [d, a, b]: in each 64 bits, the product of the low 32 of [a] and [b]. *)
  let vpmuludq = on_vectors ~commutes:true (vex "vpmuludq" 0xf4)

  (* The same, of signed integers. *)
  let vpmuldq = on_vectors ~commutes:true (vex ~map:m0f38 "vpmuldq" 0x28)

  (* The compares of 64-bit integers came later, in another map. *)
  let vpcmpeq =
    ints ~commutes:true "vpcmpeq" [ (8, 0x74); (16, 0x75); (32, 0x76) ]
    @ ints ~commutes:true ~map:m0f38 "vpcmpeq" [ (64, 0x29) ]

  let vpcmpgt =
    ints "vpcmpgt" [ (8, 0x64); (16, 0x65); (32, 0x66) ]
    @ ints ~map:m0f38 "vpcmpgt" [ (64, 0x37) ]

  (* The least or the greatest of each pair of signed, or of unsigned,
     integers. *)
  let vpmins =
    ints ~commutes:true ~map:m0f38 "vpmins" [ (8, 0x38); (32, 0x39) ]
    @ ints ~commutes:true "vpmins" [ (16, 0xea) ]

  let vpmaxs =
    ints ~commutes:true ~map:m0f38 "vpmaxs" [ (8, 0x3c); (32, 0x3d) ]
    @ ints ~commutes:true "vpmaxs" [ (16, 0xee) ]

  let vpminu =
    ints ~commutes:true ~map:m0f38 "vpminu" [ (16, 0x3a); (32, 0x3b) ]
    @ ints ~commutes:true "vpminu" [ (8, 0xda) ]

  let vpmaxu =
    ints ~commutes:true ~map:m0f38 "vpmaxu" [ (16, 0x3e); (32, 0x3f) ]
    @ ints ~commutes:true "vpmaxu" [ (8, 0xde) ]

  let vpand = on_vectors ~commutes:true (vex "vpand" 0xdb)

  (* [d, a, b]: the bits of [b] that [a] lacks. *)
  let vpandn = on_vectors (vex "vpandn" 0xdf)
  let vpor = on_vectors ~commutes:true (vex "vpor" 0xeb)
  let vpxor = on_vectors ~commutes:true (vex "vpxor" 0xef)

  let vshift_imm mnemonic digit opcodes =
    by_element opcodes (fun elt opcode v ->
        vex ~digit
          (mnemonic ^ letter elt)
          opcode
          [ V (v, Vvvv); V (v, Rm); imm8 ])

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

  (* [d, a, b, m] is [b] where [m]'s sign is set and [a] elsewhere, by 32 bits
     or by bytes. *)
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

  (* [d, a, b]: each byte of [d] is the byte of the same 16 of [a] whose place
     is the byte of [b]. *)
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
    List.map row [ (8, 0x78); (16, 0x79); (32, 0x58); (64, 0x59) ]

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
      (8, vex ~map:m0f3a "vpinsrb" 0x20 (row 8));
      (16, vex "vpinsrw" 0xc4 (row 16));
      (32, vex ~map:m0f3a "vpinsrd" 0x22 (row 32));
    ]

  (* The second half of 16 bytes from memory, beside the first of a register. *)
  let vmovhps = vex ~pp:np "vmovhps" 0x16 [ V (128, Reg); V (128, Vvvv); M 64 ]
  let vpsrldq = vex ~digit:3 "vpsrldq" 0x73 [ V (128, Vvvv); V (128, Rm); imm8 ]

  let vextracti128 =
    vex ~map:m0f3a "vextracti128" 0x39 [ V (128, Rm); V (256, Reg); imm8 ]

  let vinserti128 =
    vex ~map:m0f3a "vinserti128" 0x38
      [ V (256, Reg); V (256, Vvvv); V (128, Rm); imm8 ]

  (* [d, a, b]: the halves of [d] are those of [a] and [b] that the immediate's
     two hexadecimal digits number, the first's lowest. *)
  let vperm2i128 =
    reading 256 (vex ~map:m0f3a "vperm2i128" 0x46 (rvm 256 @ [ imm8 ]))

  (* [d, at, a]: each 32 bits of [d] are those of [a] whose place [at] holds. *)
  let vpermd =
    reading 256
      (vex ~map:m0f38 "vpermd" 0x36
         [ V (256, Reg); V (256, Vvvv); V (256, Rm) ])

  let vpermq =
    reading 256
      (vex ~map:m0f3a ~w:true "vpermq" 0x00 [ V (256, Reg); V (256, Rm); imm8 ])

  (* [d, a, b]: each 32 bits of [d] are those of [b] where the immediate's bit
     is set and of [a] elsewhere. *)
  let vpblendd =
    reading 256 (vex ~map:m0f3a "vpblendd" 0x02 (rvm 256 @ [ imm8 ]))

  (* The instructions below act on each 16 bytes apart. *)
  let unpack mnemonic opcodes =
    let pair = function 8 -> "bw" | 16 -> "wd" | 32 -> "dq" | _ -> "qdq" in
    by_element opcodes (fun elt opcode v ->
        reading v (vex (mnemonic ^ pair elt) opcode (rvm v)))

  let vpunpckl =
    unpack "vpunpckl" [ (8, 0x60); (16, 0x61); (32, 0x62); (64, 0x6c) ]

  let vpunpckh =
    unpack "vpunpckh" [ (8, 0x68); (16, 0x69); (32, 0x6a); (64, 0x6d) ]

  (* The elements of both sources in half their width, saturated: a mask's stay
     a mask. *)
  let vpackss =
    by_element
      [ (16, 0x63); (32, 0x6b) ]
      (fun elt opcode v ->
        let name = if elt = 16 then "vpacksswb" else "vpackssdw" in
        reading v (vex name opcode (rvm v)))

  (* As [vpackss], for elements that the half holds without a sign. *)
  let vpackus =
    by_element
      [ (16, 0x67); (32, 0x2b) ]
      (fun elt opcode v ->
        let name, map =
          if elt = 16 then ("vpackuswb", m0f) else ("vpackusdw", m0f38)
        in
        reading v (vex ~map name opcode (rvm v)))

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
        [ test ];
        all [ add_imm; or_imm; and_imm; sub_imm; xor_imm; cmp_imm ];
        all [ imul; imul_imm; neg; div; idiv ];
        all [ shl_imm; shr_imm; sar_imm; shlx; sarx; shrx; rorx ];
        all [ setcc; jump ];
        all [ cmov ];
        [ call; call_code; ret; vzeroupper ];
        all [ vload; vstore; vmov_of_gpr; gpr_of_vmov ];
        [ vmov ];
        all [ vadd; vsub; vmul; vdiv; vmin; vmax ];
        all [ vsqrt; vround; vcmp ];
        all [ vucomis ];
        all (List.map snd (fused231 @ fused213));
        all [ vcvtsi2 ];
        all [ vcvtt2si ];
        [ vcvtss2sd; vcvtsd2ss ];
        all [ vcvtps2pd; vcvtpd2ps; vcvtph2ps; vcvtps2ph ];
        all [ vcvtdq2ps; vcvtdq2pd; vcvttps2dq; vcvttpd2dq ];
        all [ vpadd; vpsub; vpcmpeq; vpcmpgt ];
        all [ vpmins; vpmaxs; vpminu; vpmaxu ];
        all [ vpmullw; vpmulld; vpmuludq; vpmuldq; vpand; vpandn; vpor; vpxor ];
        all [ vpsll_imm; vpsrl_imm; vpsra_imm; vpsllv; vpsrlv; vpsrav ];
        all [ vblendvps; vpblendvb ];
        all [ vpmovsx; vpmovzx ];
        all [ vpbroadcast; vpunpckl; vpunpckh; vpackss; vpackus ];
        List.map snd load_broadcast;
        all [ vpextr; vpshufb; vpshufd; vshufps ];
        all [ vpinsr ];
        [ vmovhps ];
        [ vpsrldq; vextracti128; vinserti128; vperm2i128 ];
        [ vpermd; vpermq; vpblendd ];
      ]

  (* Arguments *)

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
      let extended = bits = 32 && row.code.prefix = Legacy 64 in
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
    | Relative ->
        modrm 0b00 rbp;
        Buffer.add_int32_le b 0l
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
    target : int option; (* The label whose distance stands in the bytes. *)
  }

  let place_arg row f operand arg =
    match (operand, arg) with
    | M _, Memory a ->
        ignore (general row a.base);
        Option.iter (fun (i, _) -> ignore (general row i)) a.index;
        { f with rm = Address a }
    | M _, Label l -> { f with rm = Relative; target = Some l }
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
        let opcode = (row.code.digit lsl 3) lor 4 lor (f.opcode land 1) in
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

  (* Adds an instruction, and gives the label whose distance it holds, with
     where: in place of an address, or in its last bytes. *)
  let encode b (row : row) args =
    let unplaced =
      {
        opcode = row.code.opcode;
        reg = row.code.digit;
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
    let f = shorten row (fold_args (place_arg row) unplaced row args) in
    add_prefix b row.code.prefix f;
    if f.opcode > 0xff then Buffer.add_uint8 b (f.opcode lsr 8);
    Buffer.add_uint8 b (f.opcode land 0xff lor (f.low land 7));
    add_modrm b row f.reg f.rm;
    let after_address = Buffer.length b in
    add_last b f.bits f.last;
    let held = if f.rm = Relative then after_address else Buffer.length b in
    Option.map (fun l -> (l, held - 4)) f.target

  let assemble lines =
    let b = Buffer.create 4096 in
    let labels = labels () in
    let distances = ref [] in
    let line = function
      | Mark l -> place labels l (Buffer.length b)
      | Ins (row, args) ->
          let distance (l, at) =
            distances := (l, at, Buffer.length b) :: !distances
          in
          Option.iter distance (encode b row args)
      | Align n -> add_zeros n b
      | Data bytes -> Buffer.add_string b bytes
    in
    List.iter line lines;
    (* A distance is from the instruction's end. *)
    let code = Buffer.to_bytes b in
    let patch (l, at, after) =
      Bytes.set_int32_le code at (Int32.of_int (find labels l - after))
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
    | M w, Label l ->
        add (memory_size w);
        add (strf "[rip + %s]" (label_name l))
    | (M _ | Imm _ | Target), _ -> refuse_kind row

  let print = Listing.print add_arg

  (* Registers

     An integer or a boolean alone is in a general register, whose bits above
     the value's own are unspecified; a boolean's own are 32, 0 or 1. Any other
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
  let vector_bytes =
    (Option.get Cpu_arch.(registers (of_string "x86_64,x86-64-v3"))).bytes

  open Selection

  let is = Ops.is
  let nth = Ops.nth
  let dtype = Ops.dtype
  let word dt = max 32 (bits dt)
  let vector_bits b = if b <= 128 then 128 else 8 * vector_bytes

  (* The files values are computed in *)

  (* A comparison of floats gives a mask, and one of integers sets flags. One of
     floats sets them too where a jump or a selection of general registers reads
     it alone. *)
  let gives_mask u = compares u && Dtype.is_float (compared u)

  (* The operations through which what a value is made of is looked for. Each
     node of a kernel is asked, so without a bound a chain would take the square
     of its length. *)
  let followed = 16

  (* Whether the integer or boolean [u], alone, is computed in a vector
     register: a comparison of floats, a float's bits, and what is made of them,
     so that a value does not cross to a general register and back. An operand
     read from a general register keeps it there. Only the first operand that is
     no constant is followed, through [left] operations at most: past them the
     value crosses, which costs little beside what they compute. *)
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
    | Op.Index when Option.is_some (Lanes.lane_of u) ->
        let v = nth u 0 in
        is Op.Bitcast v && Dtype.is_float (dtype (nth v 0))
    | Op.After -> first [ nth u 0 ]
    | Op.And | Op.Or | Op.Xor -> first (Ops.src u)
    | (Op.Add | Op.Sub | Op.Shl) when not (is_bool u) -> first (Ops.src u)
    (* There the shift of an [Int64] takes three or four instructions, and here
       one. *)
    | Op.Shr when not (dtype u = Int64) -> first [ nth u 0 ]
    | Op.Where when List.for_all Ops.is_literal (List.tl (Ops.src u)) ->
        first [ nth u 0 ]
    | Op.Where -> first (List.tl (Ops.src u))
    | _ when compares u -> gives_mask u || first (Ops.src u)
    | _ -> false

  (* Whether [u] is computed in a vector register. *)
  let in_vector u = lanes u > 1 || Dtype.is_float (dtype u) || from_floats u
  let mask_width = Selection.mask_width ~in_vector (8 * vector_bytes)

  (* Legalization *)

  let rule = Ops.Pattern_matcher.rule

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
    (* An integer of 32 bits has an instruction, and one of 52 is the low bits
       of a float64 of [0x1p52] and more. *)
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

  (* The operation [u] on integers in the type's own width or the least from
     which on x86-64 computes it: no instruction multiplies lanes of 8 bits, or
     shifts lanes of 16 by a count each or lanes of 8 with their signs, and a
     division and a right shift read the upper bits of a general register. *)
  let widened u =
    let dt = dtype u and one = lanes u = 1 in
    let least =
      match Ops.op u with
      | Op.Truncdiv -> 32
      | Op.Shr when one -> 32
      | (Op.Shl | Op.Shr) when not one ->
          if not (Ops.is_literal (uniform (nth u 1))) then 32
          else if Ops.op u = Op.Shr && signed dt then 16
          else 8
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
  let composed u =
    match (Ops.op u, Ops.src u) with
    | Op.Truncmod, [ x; y ] ->
        Some Ops.O.(x - (Ops.alu x Op.Truncdiv [ y ] * y))
    | Op.Mulacc, [ x; y; z ] -> Some Ops.O.((x * y) + z)
    | _ -> None

  let extra_matcher =
    let on_ints f =
      let u = Ops.Upat.v ~dtype:Dtype.ints ~op:Op.Set.alu ~name:"u" () in
      rule u (fun m -> f (m "u"))
    in
    Host.extra_matcher
      ~emulated:Dtype.[ Float16; Bfloat16 ]
      ~own:
        (Ops.Pattern_matcher.v (fun () ->
             on_ints composed :: on_ints widened :: steps))
      ~shifts:Decomp_op.pm_defined_div_shift
      ~split:(in_registers ~in_vector ~joins_masks:true (8 * vector_bytes))

  (* Selected instructions *)

  let by_name = Lines.by_name (rows @ List.filter_map on_memory rows)
  let row_of = Lines.row_of by_name
  let ins = Lines.ins
  let of_width = Lines.of_width
  let fits_int32 v = Int64.equal v (Int64.of_int32 (Int64.to_int32 v))

  (* The constant [u] where an instruction takes it as an immediate. *)
  let immediate_of u =
    match literal u with
    | Some v when fits_int32 v -> Some (imm64 v)
    | _ -> None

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

  let zero = imm 0

  (* What an address without an index has in its place. *)
  let none = zero

  (* The operands an instruction takes the address [m] as. *)
  let operands m =
    let index = Option.value m.index ~default:none in
    [ m.base; index; imm m.scale; imm64 m.disp ]

  let rec address at =
    match Ops.op at with
    | Op.Bitcast -> address (nth at 0)
    | Op.After ->
        let m = address (nth at 0) in
        { m with base = ordered m.base (List.tl (Ops.src at)) }
    | Op.Index | Op.Shrink ->
        let scale = Dtype.itemsize (dtype at) in
        let i, c, deps = terms at in
        let disp = Int64.(mul c (of_int scale)) in
        let base = ordered (pointer (nth at 0)) deps in
        let index i = general (Upper_cleared.extended_index i) in
        if fits_int32 disp then
          { base; index = Option.map index i; scale; disp }
        else
          let i = Ops.without_after (nth at 1) in
          { base; index = Some (index i); scale; disp = 0L }
    | Op.Binary ->
        let base = ins Dtype.Uint64 lea [ at ] in
        { base; index = None; scale = 1; disp = 0L }
    | _ -> { base = at; index = None; scale = 1; disp = 0L }

  (* The address [at] in one register. *)
  and pointer at =
    match address at with
    | { base; index = None; disp = 0L; _ } -> base
    | m -> ins Dtype.Uint64 lea (operands m)

  (* Lanes *)

  (* The vector whose first [w] bits are [low]'s and whose next are [high]'s. *)
  let join dt w low high =
    if w = 128 then ins dt vinserti128 [ low; high; imm 1 ]
    else ins dt (of_width (w, 128) vpunpckl) [ low; high ]

  (* The first half of [a], or its second if [i] is 1, and then that half of
     [b], of [w] bits each. Second halves are of 128 bits. *)
  let join_halves dt w (a, i) (b, j) =
    if i = 0 && j = 0 then join dt w a b
    else if i = 0 then ins dt vpblendd [ a; b; imm 0xf0 ]
    else ins dt vperm2i128 [ a; b; imm (i lor ((2 + j) lsl 4)) ]

  (* [x] from its bit [at] on, which is in the half of the register its [bits]
     end in. *)
  let past dt at x =
    let x = if at >= 128 then ins dt vextracti128 [ x; imm 1 ] else x in
    if at mod 128 = 0 then x else ins dt vpsrldq [ x; imm (at mod 128 / 8) ]

  (* [x], of [w] bits in a general register, in a vector one. *)
  let moved dt w x = ins dt (of_width (max 32 w) vmov_of_gpr) [ x ]

  (* [x], of [w] bits first in a vector register, in each of [n] lanes. *)
  let repeat dt w n x =
    if n = 1 then x
    else ins dt (of_width (w, vector_bits (n * w)) vpbroadcast) [ x ]

  (* A register of zeros and one of ones: instructions that give them whatever
     the registers they read hold, which are the result's own. *)
  let zeros dt = ins dt (of_width 128 vpxor) [ zero; zero ]
  let ones dt = ins dt (of_width (32, 8 * vector_bytes) vpcmpeq) [ zero; zero ]

  (* The lanes [vs] of [w] bits, and zeros past them, from a table. *)
  let table dt w vs =
    let b = Buffer.create vector_bytes in
    List.iter (add_last b w) vs;
    let bytes = Buffer.contents b in
    let length = String.length bytes in
    let size = List.find (( <= ) length) [ 16; vector_bytes ] in
    let bytes = bytes ^ String.make (size - String.length bytes) '\000' in
    ins dt (of_width (8 * size) vload) [ Ops.v Op.Binary ~arg:(Bytes bytes) ]

  (* The bits [v], of [w], in every lane of a register, so that a scalar and
     vectors of every length share it. *)
  let constant dt w v =
    let is x = Int64.equal (Int64.shift_left (Int64.logxor v x) (64 - w)) 0L in
    if is 0L then zeros dt
    else if is (-1L) then ones dt
    else table dt w (List.init (8 * vector_bytes / w) (Fun.const v))

  (* The [b] bits at the address [at]. A move from memory takes 32 bits at
     least. *)
  let load_vector dt =
    let load b at =
      let family = if b < 32 then load_broadcast else vload in
      ins dt (of_width b family) (operands at)
    in
    load_parts ~load ~join:(join dt)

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
      | Some v -> constant dt w v
      | None when is Op.After x && Ops.is_literal (Ops.without_after x) ->
          Ops.after (vector n (nth x 0)) (List.tl (Ops.src x))
      | None when fills_lanes x -> x
      | None when in_vector x -> repeat dt w n x
      | None -> repeat dt w n (crossed dt x)

  (* The integer or boolean [x] in a vector register: a lane of a vector never
     leaves them. *)
  and crossed dt x =
    let w = bits (dtype x) in
    match Lanes.lane_of x with
    | Some (v, k) when not (is_bool x) -> past dt (k * w) (vector 1 v)
    | _ -> moved dt w (general x)

  (* [Lane (v, k)], of [w] bits, as one of the 16 bytes that hold it. *)
  let in_16_bytes dt w v k =
    let half = 128 / w in
    if k < half then (v, k) else (past dt 128 v, k - half)

  (* The lanes of [w] bits as half as many of twice the width, where each pair
     is one place of two runs of 16 bytes, or of two vectors' first if the lanes
     fill more: the runs' lanes interleaved hold it. *)
  let zipped dt w lanes =
    let half = 128 / w in
    let is_near k = k < half || List.length lanes <= half in
    let rec go = function
      | [] -> Some []
      | Lane (a, k) :: Lane (b, k') :: rest
        when k mod half = k' mod half
             && (a != b || k <> k')
             && is_near k && is_near k' ->
          let a, k = in_16_bytes dt w a k and b, _ = in_16_bytes dt w b k' in
          let quarter = half / 2 in
          let family = if k < quarter then vpunpckl else vpunpckh in
          let both = ins dt (of_width (w, 128) family) [ a; b ] in
          Option.map (List.cons (Lane (both, k mod quarter))) (go rest)
      | _ -> None
    in
    if w < 64 then go lanes else None

  (* The first lane's vector and place, if the others follow it in the same 16
     bytes or from its start. *)
  let run w lanes =
    match lanes with
    | Lane (v, k) :: _ ->
        let follows i l = same l (Lane (v, k + i)) in
        let n = List.length lanes and half = 128 / w in
        let within = k = 0 || (k mod half) + n <= half in
        if within && List.for_all Fun.id (List.mapi follows lanes) then
          Some (v, k)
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
     is, they differ, and each may be loaded [anew], in the first 16 bytes of a
     register. *)
  let loaded_apart ~anew w parts =
    let address = function
      | (Scalar x | Lane (x, 0))
        when is_loaded x && lanes x * bits (dtype x) = w ->
          Some (nth x 0)
      | _ -> None
    in
    let found = Ops.dedup_nodes (List.filter_map address parts) in
    let is_whole =
      List.compare_lengths found parts = 0 && w * List.length parts <= 128
    in
    if is_whole && List.for_all anew found then found else []

  (* The element of [w] bits that [x] loads, in every lane of a register. *)
  let fill dt w x =
    ins dt (of_width w load_broadcast) (operands (address (nth x 0)))

  (* The lanes [places] of 32 or 64 bits of [v], in a whole register. A place
     that is [None] may hold any. *)
  let permute dt w v places =
    let stays i = Option.fold ~none:true ~some:(Int.equal i) in
    let given = List.map (Option.value ~default:0) places in
    if List.for_all Fun.id (List.mapi stays places) then v
    else if w = 64 then ins dt vpermq [ v; picks given ]
    else ins dt vpermd [ table dt 32 (List.map Int64.of_int given); v ]

  (* The vector each of [lanes], of [w] bits, is a lane of, if each is and a
     permutation moves them. *)
  let permuted_from w lanes =
    let source = function Lane (v, _) -> Some v | _ -> None in
    let sources = List.filter_map source lanes in
    if w < 32 || List.compare_lengths sources lanes < 0 then [] else sources

  (* The vector of [lanes], where they are one vector's, or fill a register and
     are two's, each permuted and the two blended. Halves that each lie in the
     first 16 bytes of one vector take no more joined: one shuffle each, at
     most. *)
  let permuted dt w lanes =
    let sources = permuted_from w lanes in
    let of_ v =
      let place = function Lane (v', k) when v' == v -> Some k | _ -> None in
      permute dt w v (List.map place lanes)
    in
    let half = 128 / w in
    let is_low lanes =
      let low v = function Lane (v', k) -> v' == v && k < half | _ -> false in
      List.exists (fun v -> List.for_all (low v) lanes) sources
    in
    match Ops.dedup_nodes sources with
    | [ v ] -> Some (of_ v)
    | [ a; b ]
      when List.length lanes = 2 * half
           && not
                (is_low (List.take half lanes) && is_low (List.drop half lanes))
      ->
        let all = (1 lsl (w / 32)) - 1 in
        let chosen i v = if v == b then all lsl (i * w / 32) else 0 in
        let places = List.fold_left ( lor ) 0 (List.mapi chosen sources) in
        Some (ins dt vpblendd [ of_ a; of_ b; imm places ])
    | _ -> None

  (* A vector and which of its halves, of [first] lanes, starts with [lanes], if
     one does: the second only if they start there. *)
  let half_of w first lanes =
    match run w lanes with
    | Some (v, 0) -> Some (v, 0)
    | Some (v, k) when first * w = 128 && k = first -> Some (v, 1)
    | _ -> None

  (* The vector of [lanes] whose two halves are each a vector's. *)
  let joined dt w lanes =
    let first = below (List.length lanes) in
    let half = half_of w first in
    match (half (List.take first lanes), half (List.drop first lanes)) with
    | Some a, Some b -> Some (join_halves dt (first * w) a b)
    | _ -> None

  (* [gather dt w lanes] is the vector of [lanes], of [w] bits each: what one
     instruction gives, or a pack, or else the first half and the rest, each
     gathered, joined. [anew] is whether an address may be loaded from again:
     the elements of 16 bytes are then each loaded into their place. *)
  let rec gather ?(anew = Fun.const false) dt w lanes =
    let n = List.length lanes in
    if n * w > 8 * vector_bytes then
      invalid_argf "X86 holds no vector of %d bits" (n * w);
    let alike = List.for_all (same (List.hd lanes)) lanes in
    let gather = gather ~anew in
    let apart = if 1 < n && n <= 8 then loaded_apart ~anew w lanes else [] in
    let bits =
      List.filter_map (function Bits v -> Some v | _ -> None) lanes
    in
    match lanes with
    | Bits v :: _ when alike -> constant dt w v
    | Bits _ :: _ when List.compare_lengths bits lanes = 0 -> table dt w bits
    | Scalar x :: _ when alike && w >= 32 -> fill dt w x
    | Scalar x :: _ when alike -> vector n x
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
          let srcs = v :: operands (address at) in
          let next =
            if w = 64 then ins dt vmovhps srcs
            else ins dt (of_width w vpinsr) (srcs @ [ imm i ])
          in
          (i + 1, next)
        in
        let first = gather dt w [ first ] in
        snd (List.fold_left insert (1, first) (List.tl apart))
    | _ -> (
        match (run w lanes, if w < 64 then paired w lanes else None) with
        | Some (v, k), _ -> past dt (k * w) v
        | None, Some pairs -> gather dt (2 * w) pairs
        | None, None -> (
            let halves () =
              let first = below n in
              let half lanes =
                match half_of w first lanes with
                | Some half -> half
                | None -> (gather dt w lanes, 0)
              in
              join_halves dt (first * w)
                (half (List.take first lanes))
                (half (List.drop first lanes))
            in
            let zipped dt w lanes =
              Option.map (gather dt (2 * w)) (zipped dt w lanes)
            in
            (* A permutation of one vector's lanes is one instruction, where the
               halves of a zip take one each and one to join them. *)
            let ways =
              match Ops.dedup_nodes (permuted_from w lanes) with
              | [ _ ] -> [ shuffled; permuted ]
              | _ -> [ zipped; shuffled; across; joined; blended; permuted ]
            in
            match List.find_map (fun way -> way dt w lanes) ways with
            | Some u -> u
            | None -> halves ()))

  (* The vector of [lanes] where one instruction gives it from one or two
     vectors, or packs what is kept of two. Those on 32 bytes act on each 16
     alike. *)
  and shuffled dt w lanes =
    let half = 128 / w in
    let low = List.take half lanes and high = List.drop half lanes in
    let lane = function
      | Scalar x when w >= 32 -> Some (fill dt w x, 0)
      | Bits _ | Scalar _ -> None
      | Lane (v, k) when high = [] -> Some (in_16_bytes dt w v k)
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

  (* The vector of [lanes] that fill a register where one instruction gives it
     with its second and third quarters exchanged, as the low halves of the
     elements of two vectors are. *)
  and across dt w lanes =
    let n = List.length lanes in
    if n * w < 8 * vector_bytes then None
    else
      let quarter i = List.take (n / 4) (List.drop (i * n / 4) lanes) in
      let order = [ 0; 2; 1; 3 ] in
      let exchange v = ins dt vpermq [ v; picks order ] in
      Option.map exchange (shuffled dt w (List.concat_map quarter order))

  (* The vector of [lanes] of two vectors or more, no two at one place of
     theirs: the vectors are blended, each lane in its place, and the blend
     permuted. A constant may be at any place, so it is at its own. The columns
     of rows of 3 lie so in the vectors that hold the rows. *)
  and blended dt w lanes =
    let bits = function Bits v -> Bits v | Lane _ | Scalar _ -> Bits 0L in
    let constants = lazy (gather dt w (List.map bits lanes)) in
    let source i = function
      | Lane (v, k) -> Some (v, k)
      | Bits _ -> Some (Lazy.force constants, i)
      | Scalar _ -> None
    in
    let sources = List.filter_map Fun.id (List.mapi source lanes) in
    let places = List.map snd sources in
    let apart = List.sort_uniq Int.compare places in
    match Ops.dedup_nodes (List.map fst sources) with
    | first :: (_ :: _ as rest)
      when w >= 32 && List.compare_lengths apart lanes = 0 ->
        let blend x v =
          let place mask (v', k) =
            if v' == v then mask lor (((1 lsl (w / 32)) - 1) lsl (k * w / 32))
            else mask
          in
          ins dt vpblendd [ x; v; imm (List.fold_left place 0 sources) ]
        in
        let blend = List.fold_left blend first rest in
        Some (gather dt w (List.map (fun k -> Lane (blend, k)) places))
    | _ -> None

  (* The vector of [bits] bits in which every 16 bytes pick [lanes] from their
     own 16 bytes of the sources. *)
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
        let places = List.map Int64.of_int (List.concat_map place lanes) in
        let rest = List.init (16 - List.length places) (Fun.const 0L) in
        let twice = if bits = 128 then [] else rest @ places in
        apply bits vpshufb [ a; table dt 8 (places @ twice) ]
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
        (* Whether the lanes are the low halves of the elements of [a], then of
           [b], or with [k] = 1 the high ones. *)
        let are_halves k =
          let quarter = half / 2 in
          let at i (v, k') =
            (v == if i < quarter then a else b)
            && k' = (2 * (i mod quarter)) + k
          in
          w < 32
          && List.length lanes = half
          && List.for_all Fun.id (List.mapi at lanes)
        in
        let pack part = apply (2 * w, bits) vpackus [ part a; part b ] in
        let low v =
          let kept = constant dt (2 * w) (Int64.of_int ((1 lsl w) - 1)) in
          ins dt (of_width bits vpand) [ v; kept ]
        in
        let high v = ins dt (of_width (2 * w, bits) vpsrl_imm) [ v; imm w ] in
        if interleaved 0 then apply (w, bits) vpunpckl [ a; b ]
        else if interleaved (half / 2) then apply (w, bits) vpunpckh [ a; b ]
        else if by_halves then apply bits vshufps [ a; b; picks words ]
        else if are_halves 0 then pack low
        else if are_halves 1 then pack high
        else if alternate && bits = 128 && w < 32 then
          (* [blended] takes no lanes so narrow. *)
          let of_ x =
            let here = List.filter (fun (v, _) -> v == x) lanes in
            gather dt w (List.map (fun (v, k) -> Lane (v, k)) here)
          in
          apply (w, bits) vpunpckl [ of_ a; of_ b ]
        else None
    | _ -> None

  let store_vector =
    let store b at x =
      if b < 32 then
        let x = ins (dtype x) (of_width 32 gpr_of_vmov) [ x ] in
        ins Dtype.Void (of_width b store) (operands at @ [ x ])
      else ins Dtype.Void (of_width b vstore) (operands at @ [ x ])
    in
    store_parts ~store ~drop:(fun w x -> past (dtype x) w x)

  (* Booleans as masks *)

  (* The masks [lanes] in one vector at [w] bits, each given as a vector of
     masks, their width, at least [w], and its place there. Wider ones are
     packed from two registers at a time by halves, whose order a permutation
     mends. *)
  let rec masks w lanes =
    let n = List.length lanes in
    let first = below n in
    let halves w =
      (masks w (List.take first lanes), masks w (List.drop first lanes))
    in
    let pack b (x, y) =
      ins Dtype.Bool (of_width (min (2 * w) 32, b) vpackss) [ x; y ]
    in
    if List.exists (fun (_, own, _) -> own = w) lanes then
      let part (v, own, k) = Lane (v, k * (own / w)) in
      gather Dtype.Bool w (List.map part lanes)
    else if n * w <= 64 then
      let x = masks (2 * w) lanes in
      pack 128 (x, x)
    else if n <> 2 * first then
      let low, high = halves w in
      join Dtype.Bool (first * w) low high
    else if n * w = 128 then pack 128 (halves (2 * w))
    else
      let both = pack 256 (halves (2 * w)) in
      ins Dtype.Bool vpermq [ both; picks [ 0; 2; 1; 3 ] ]

  (* Masks of [n] lanes of [w] bits as masks of [w'], which are repeats or parts
     of them. *)
  let resized n w w' x =
    if w' > w then
      ins Dtype.Bool (of_width ((w, w'), vector_bits (n * w')) vpmovsx) [ x ]
    else if w' = w || n = 1 then x
    else masks w' (List.init n (fun k -> (x, w, k)))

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

  (* The comparison [u] of integers, as 32 bits. *)
  let widened u =
    let wide x =
      if Ops.is_literal x then Ops.cconst Int32 (Ops.vmin x :> Dtype.const)
      else Ops.cast x Int32
    in
    Ops.alu (wide (nth u 0)) (Ops.op u) [ wide (nth u 1) ]

  (* The booleans [u] as masks of [w] bits in [n] lanes. *)
  let rec mask n w u =
    if lanes u > 1 then resized n (mask_width u) w u
    else
      match literal u with
      | Some v -> constant Dtype.Bool w (Int64.neg v)
      | None ->
          let one =
            if from_floats u then resized 1 (mask_width u) w u
            else if
              compares u
              && (not (is_bool (nth u 0)))
              && (w <= 32 || bits (compared u) >= 32)
            then
              let u = if bits (compared u) < 32 then widened u else u in
              resized 1 (mask_width u) w (compared_lanes u)
            else
              let w = max 32 w in
              moved Dtype.Bool w (ins Dtype.Bool (of_width w neg) [ general u ])
          in
          repeat Dtype.Bool w n one

  (* [x] in [n] lanes of [w] bits, masks if it is boolean. *)
  and held n w x = if is_bool x then mask n w x else vector n x

  (* The comparison [u], as masks as wide as what it compares. *)
  and compared_lanes u =
    let n = lanes u and w = mask_width u in
    let b = vector_bits (n * w) in
    let logic family x y = ins Dtype.Bool (of_width b family) [ x; y ] in
    let integers family x y =
      ins Dtype.Bool (of_width (w, b) family) [ x; y ]
    in
    let constant = constant Dtype.Bool w in
    let value k = held n w (nth u k) in
    match Ops.op u with
    | _ when gives_mask u -> float_mask n u
    | Op.Cmpeq -> integers vpcmpeq (value 0) (value 1)
    | Op.Cmpne when Dtype.is_bool (compared u) ->
        logic vpxor (value 0) (value 1)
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

  (* The selection [u] in [n] lanes of [w] bits. *)
  let choice dt w n u =
    let c = nth u 0 and a = nth u 1 and b = nth u 2 in
    let b' = vector_bits (n * w) in
    let key = (w, if n = 1 && Dtype.is_float dt then w else b') in
    let held = held n w and on family srcs = ins dt (of_width b' family) srcs in
    let least, greatest =
      if Dtype.is_float dt then (vmin, vmax)
      else if signed dt then (vpmins, vpmaxs)
      else (vpminu, vpmaxu)
    in
    let family = function Least -> least | Greatest -> greatest in
    match Option.bind (extremum u) (fun e -> List.assoc_opt key (family e)) with
    | Some row -> ins dt row [ held a; held b ]
    | None -> (
        let mask = mask n w c in
        match (lane_bits a, lane_bits b) with
        | _, Some 0L -> on vpand [ mask; held a ]
        | Some 0L, _ -> on vpandn [ mask; held b ]
        | Some -1L, _ -> on vpor [ mask; held b ]
        | _ ->
            on
              (if w < 32 then vpblendvb else vblendvps)
              [ held b; held a; mask ])

  (* Arithmetic *)

  (* Immediates that choose how an instruction rounds: towards zero without
     raising that it did, and to the nearest, ties to even, whatever MXCSR
     says. *)
  let truncate = 0b1011
  let nearest_even = 0

  (* [u]'s operation with a constant second operand as an immediate where it
     fits one. *)
  let arithmetic ?(commutes = true) dt family family_imm a b =
    let w = word dt in
    let a, b = if commutes && Ops.is_literal a then (b, a) else (a, b) in
    match immediate_of b with
    | Some b -> ins dt (of_width w family_imm) [ general a; b ]
    | None -> ins dt (of_width w family) [ general a; general b ]

  (* What the comparison [c] of floats has the flags of [vucomis] say, if one
     condition says it: its operands and the condition. The flags are those of
     unsigned integers, and of a NaN those of less and of equal at once, so that
     only greater and not less are false of it. *)
  let ordered_flags c =
    match (Ops.op c, Ops.src c) with
    | _ when lanes c > 1 -> None
    | Op.Cmplt, [ a; b ] when gives_mask c -> Some (b, a, A)
    | Op.Cmpeq, [ a; b ] when gives_mask c && a == b -> Some (a, a, Ae)
    | Op.Cmpne, [ a; b ] when gives_mask c && a == b -> Some (a, a, B)
    | _ -> Option.map (fun (a, b) -> (b, a, Ae)) (at_most c)

  (* The compare whose flags say whether the boolean [c] holds, and their
     condition. A comparison of floats that a loop holds is compared again each
     trip too: a mask of it would be tested again each trip. *)
  let rec flags c =
    let compare w condition a b =
      let a, b, condition =
        if Ops.is_literal a then (b, a, swapped condition) else (a, b, condition)
      in
      let row, b =
        match immediate_of b with
        | Some b -> (of_width w cmp_imm, b)
        | None -> (of_width w cmp, general b)
      in
      (ins Dtype.Void row [ general a; b ], condition)
    in
    match (inverted c, ordered_flags c) with
    | Some x, _ ->
        let compare, condition = flags x in
        (compare, opposite condition)
    | None, Some (a, b, condition) ->
        let row = of_width (bits (dtype a)) vucomis in
        (ins Dtype.Void row [ vector 1 a; vector 1 b ], condition)
    | None, None when from_floats c ->
        let w = mask_width c in
        compare w Ne (ins (uint_of w) (of_width w gpr_of_vmov) [ c ]) zero
    | None, None when compares c ->
        let dt = compared c in
        let condition =
          match Ops.op c with
          | Op.Cmplt -> if signed dt then L else B
          | Op.Cmpeq -> E
          | _ -> Ne
        in
        compare (bits dt) condition (nth c 0) (nth c 1)
    | None, None when is Op.And c ->
        (ins Dtype.Void test [ general (nth c 0); general (nth c 1) ], Ne)
    | None, None -> compare 8 Ne c zero

  (* An opposite of a comparison is left joined, though [flags] reads one: in
     turn, a binary search of several lanes runs them one after another and
     takes 1.2 to 1.35 times as long. *)
  let by_flags u c =
    (not (in_vector u))
    && (Option.is_some (ordered_flags c)
       || compares c
          && (not (Dtype.is_bool (compared c)))
          && not (from_floats c))

  (* Where [c] holds, [a], and [b] elsewhere, in general registers of [w] bits.
     It is written over [b], or over [a] if only [b] is the same on every trip
     of a loop: the next trip reads it again. *)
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
    (* A comparison gives its opposite by the other condition. *)
    let is_opposite_of_held u =
      Option.fold (inverted u) ~none:false ~some:(Fun.negate compares)
    in
    let dt = dtype u in
    let w = word dt in
    let a () = nth u 0 and b () = nth u 1 in
    let arithmetic ?commutes family family_imm =
      Some (arithmetic ?commutes dt family family_imm (a ()) (b ()))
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
    | Op.Sub -> arithmetic ~commutes:false sub sub_imm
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
    | (Op.Cmpeq | Op.Cmpne) when is_opposite_of_held u ->
        Some (ins dt (of_width w xor_imm) [ general (a ()); imm 1 ])
    | Op.Cmpne when is_bool (a ()) && Option.is_none (inverted u) ->
        arithmetic xor xor_imm
    | o when Op.Set.mem o Op.Set.comparison ->
        let compare, condition = flags u in
        Some (ins dt (of_width condition setcc) [ compare ])
    | _ -> None

  (* The products of [n] lanes of 64 bits, from those of their halves: the
     product of the high ones is beyond the result. *)
  let products dt n x y =
    let on family srcs = ins dt (of_width (vector_bits (n * 64)) family) srcs in
    let wide family srcs =
      ins dt (of_width (64, vector_bits (n * 64)) family) srcs
    in
    let a = vector n x and b = vector n y in
    let high v = wide vpsrl_imm [ v; imm 32 ] in
    let crossed x a b =
      if fits 32 x then [] else [ on vpmuludq [ high a; b ] ]
    in
    if fits_signed 32 x && fits_signed 32 y then on vpmuldq [ a; b ]
    else
      let low = on vpmuludq [ a; b ] in
      match crossed x a b @ crossed y b a with
      | [] -> low
      | c :: rest ->
          let sum = List.fold_left (fun s c -> wide vpadd [ s; c ]) c rest in
          wide vpadd [ low; wide vpsll_imm [ sum; imm 32 ] ]

  (* [u], a float or lanes, where an instruction computes all of it. A load may
     be made anew from an address that [is_settled], which the kernel stores at
     no more. *)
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
    let shift ?(x = value 0) family_imm family =
      match literal (uniform (nth u 1)) with
      | Some c when w = 8 ->
          (* Lanes of 16 bits shift by pairs, and a mask leaves out the bits
             that came from a lane's neighbour. *)
          let moved =
            if is Op.Shl u then Int64.shift_left else Int64.shift_right
          in
          let pairs = ins dt (of_width (16, b) family_imm) [ x; imm64 c ] in
          row b vpand [ pairs; constant dt w (moved 255L (Int64.to_int c)) ]
      | Some c -> row key family_imm [ x; imm64 c ]
      | None ->
          let count = nth u 1 in
          let count =
            if bits (dtype count) = w then count else Ops.cast count (uint_of w)
          in
          row key family [ x; vector n count ]
    in
    (* No row shifts lanes of 64 bits with their signs. Shifted without it, a
       sign is a lower bit [s] of [x], and [(x ^ s) - s] copies it above. *)
    let shift_with_sign () =
      let shift x = Option.get (shift ~x vpsrl_imm vpsrlv) in
      let sign =
        match literal (uniform (nth u 1)) with
        | Some c -> constant dt w Int64.(shift_right_logical min_int (to_int c))
        | None -> shift (constant dt w Int64.min_int)
      in
      let flipped = ins dt (of_width b vpxor) [ shift (value 0); sign ] in
      ins dt (of_width key vpsub) [ flipped; sign ]
    in
    match Ops.op u with
    | Op.Add -> floats vadd vpadd
    | Op.Sub -> floats vsub vpsub
    | Op.Mul when w = 64 && not (Dtype.is_float dt) ->
        Some (products dt n (nth u 0) (nth u 1))
    | Op.Mul when w = 16 -> row b vpmullw [ value 0; value 1 ]
    | Op.Mul ->
        floats vmul (if w = 32 then [ (key, of_width b vpmulld) ] else [])
    | Op.Fdiv -> floats vdiv []
    | Op.And -> (
        match (inverted (nth u 0), inverted (nth u 1)) with
        | Some a, _ -> row b vpandn [ held n w a; value 1 ]
        | None, Some a -> row b vpandn [ held n w a; value 0 ]
        | None, None -> row b vpand [ value 0; value 1 ])
    | Op.Or when Option.is_some (at_most u) ->
        Some (float_mask ~predicate:le_os n (nth u 0))
    | Op.Or -> row b vpor [ value 0; value 1 ]
    | Op.Xor -> row b vpxor [ value 0; value 1 ]
    | Op.Neg when Dtype.is_float dt ->
        let sign = constant dt w (Int64.shift_left 1L (w - 1)) in
        row b vpxor [ value 0; sign ]
    | Op.Neg -> row key vpsub [ constant dt w 0L; value 0 ]
    | Op.Shl -> shift vpsll_imm vpsllv
    | Op.Shr when signed dt && w = 64 -> Some (shift_with_sign ())
    | Op.Shr when signed dt -> shift vpsra_imm vpsrav
    | Op.Shr -> shift vpsrl_imm vpsrlv
    | Op.Sqrt -> unary vsqrt []
    | Op.Trunc -> unary vround [ imm truncate ]
    (* A constant is read by others, and is not written over. *)
    | Op.Mulacc ->
        let signs, (a, b, c) = multiply_add u in
        let is_constant x = Ops.is_literal (uniform x) in
        let by forms srcs =
          row key (List.assoc signs forms) (List.map (vector n) srcs)
        in
        if snd signs || not (is_constant c) then by fused231 [ c; a; b ]
        else if is_constant a then by fused213 [ b; a; c ]
        else by fused213 [ a; b; c ]
    | Op.Where ->
        let w = if n = 1 then max 32 w else w in
        Some (choice dt w n u)
    | Op.Stack ->
        let lane_at v k =
          let x, k' = narrowed_from w v k in
          if x == v then Lane (held (lanes v) w v, k)
          else Lane (vector (lanes v) x, k')
        in
        let lane x =
          match (literal x, Lanes.lane_of x) with
          | Some v, _ -> Bits (if is_bool x then Int64.neg v else v)
          | None, Some (v, k) -> lane_at v k
          | None, None when is_loaded x && (w < 32 || is_settled (nth x 0)) ->
              Scalar x
          | None, None -> Lane (held 1 w x, 0)
        in
        let mask_at (v, k) =
          let own = Int.max w (mask_width v) in
          (mask (lanes v) own v, own, k)
        in
        let x = uniform u in
        let read =
          if is_bool u then List.filter_map Lanes.lane_of (Ops.src u) else []
        in
        if x != u && Option.is_none (Lanes.lane_of x) then Some (held n w x)
        else if List.compare_length_with read n = 0 then
          Some (masks w (List.map mask_at read))
        else Some (gather ~anew:is_settled dt w (List.map lane (Ops.src u)))
    | _ -> None

  (* Conversions *)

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
    | Bool, _ when in_vector u ->
        let one = Option.get (literal (Ops.cconst dt (`Int Bigint.one))) in
        row b vpand [ mask n w x; constant dt w one ]
    | Bool, _ -> Some (general x)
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
        row w vcvtsi2 [ constant dt w 0L; general x ]
    | (Float32 | Float64), (Int32 | Int64) when n = 1 ->
        row (wx, w) vcvtt2si [ vector n x ]
    | Float32, Int32 -> row bx vcvttps2dq [ x ]
    | Float64, Int32 -> row bx vcvttpd2dq [ x ]
    | _ when is_float dx || is_float dt -> None
    | _ when n > 1 && w <= wx ->
        let lane k =
          let x, k = narrowed_from w u k in
          Lane (vector n x, k)
        in
        Some (if w = wx then x else gather dt w (List.init n lane))
    | _ when n > 1 ->
        row ((wx, w), b) (if signed dx then vpmovsx else vpmovzx) [ x ]
    | _ when w <= wx -> Some (general x)
    | _
      when wx = 32
           && Upper_cleared.fills_register x
           && (Dtype.is_unsigned dx || Dtype.Value.(of_int 0 <= Ops.vmin x)) ->
        Some (general x)
    | _ when wx = 32 ->
        Some
          (ins dt (if signed dx then movsxd else of_width 32 mov) [ general x ])
    | _ when signed dx -> row (word dt, wx) movsx [ general x ]
    | _ when is_loaded x -> Some (general x)
    | _ -> row wx movzx [ general x ]

  (* A value of the same bits, which stays where it is unless one type is a
     float's and the other an integer's. *)
  let reinterpreted u =
    let x = nth u 0 and dt = dtype u in
    let w = max 32 (lanes x * bits (dtype x)) in
    match (in_vector x, in_vector u) with
    | true, true -> vector 1 x
    | false, false when is_bool u -> ins dt (of_width 8 movzx) [ general x ]
    | false, false -> general x
    | false, true -> crossed dt x
    | true, false -> ins dt (of_width w gpr_of_vmov) [ vector 1 x ]

  (* Nodes *)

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
    (* Made of lanes that vector registers hold, an integer is in one. *)
    let held x = if in_vector u then x else general x in
    if lanes v = 1 then held v
    else if from_floats u then crossed (dtype u) u
    else if Ops.is_literal k then
      extracted (dtype u) (Dtype.Value.to_int (Ops.vmax k)) v
    else held (Selection.indexed (fun i -> lane i v) (lanes v) k)

  let loaded u =
    let at = nth u 0 and dt = dtype u and n = lanes u in
    let whole () = load_vector dt (n * bits dt) (address at) in
    match Isa.register_of at with
    | Some buf -> Isa.copy buf
    | None when n > 1 && Dtype.is_bool dt ->
        (* Memory holds bytes of 0 and 1, whose opposites are masks. *)
        let negated = of_width (8, vector_bits (8 * n)) vpsub in
        ins dt negated [ constant dt 8 0L; whole () ]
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
        let store = Lines.store_register buf in
        if masks then store vector_file (mask n (mask_width (Ops.load at [])) x)
        else if n > 1 || Dtype.is_float dt then store vector_file (vector n x)
        else store general_file (general x)
    | None, Some v when n = 1 ->
        ins Dtype.Void (of_width w store_imm) (operands (address at) @ [ v ])
    | None, _ when n = 1 && not (Dtype.is_float dt) ->
        let x = general x in
        ins Dtype.Void (of_width w store) (operands (address at) @ [ x ])
    | None, _ ->
        let x =
          if not masks then vector n x
          else
            let ones = constant dt 8 1L in
            ins dt (of_width (vector_bits (8 * n)) vpand) [ mask n 8 x; ones ]
        in
        store_vector (n * w) (address at) x

  let computed ~is_settled ~in_turn u =
    match (Ops.op u, Ops.src u) with
    | Op.Cast, _ -> converted u
    | Op.Where, [ c; a; b ] when in_memory a ->
        Some (select_general Dtype.Uint64 64 c (pointer a) (pointer b))
    | _ when in_vector u && compares u -> Some (compared_lanes u)
    | _ -> (
        match in_turn u with
        | Some _ as turned -> turned
        | None when in_vector u -> on_vector ~is_settled u
        | None -> on_general u)

  let jump_if condition place flags =
    ins Dtype.Void (of_width condition jump) [ place; flags ]

  let calls =
    {
      (* By System V. A function may write each register that a kernel may. *)
      Host.arguments = [ rdi; rsi; rdx; rcx; 8; 9 ];
      call;
      call_code;
      address = rax;
      written = (rdx :: caller) @ List.map number vector_file;
    }

  (* The selection of the kernel [sink]. Each store and call of [sink] that may
     write what a settled address [at] reaches comes before it, so what is there
     changes no more. *)
  let selection sink =
    let writers = lazy (Uniform.writers (Ops.toposort ~calls:Skip sink)) in
    let is_settled at =
      let reached = Uniform.storages at in
      let comes_before w =
        Ops.Nodes.mem w (Ops.backward_slice ~calls:Skip at)
      in
      let is_written_before b =
        List.for_all comes_before (Ops.Tbl.listed (Lazy.force writers) b)
      in
      reached <> [] && List.for_all is_written_before reached
    in
    {
      Lines.name = "X86";
      rows = by_name;
      loaded;
      stored;
      indexed;
      reinterpreted;
      computed =
        computed ~is_settled ~in_turn:(Selection.in_turn ~by_flags sink);
      jump =
        (fun ~holds c place ->
          let compare, condition = flags c in
          jump_if
            (if holds then condition else opposite condition)
            place compare);
      own = Host.own calls ~general ~pointer;
    }

  (* Lists *)

  let is_vector r = number r >= file

  (* The place of [bytes] more in the frame, on a multiple of a vector
     register's where they fill one. *)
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

  let move x r =
    let row = if is_vector r then vmov else of_width 64 mov in
    ins ~regs:[ r ] (dtype x) row [ x ]

  let unit_bytes r = if is_vector r then vector_bytes else 8

  let set : _ Lines.set =
    {
      row_of;
      general = general_file;
      choices = (function V _ -> vector_file | _ -> general_file);
      buffer_choices =
        (fun u ->
          if is_vector u || in_vector u then vector_file else general_file);
      is_read_in_place =
        (fun u ->
          match row_of u with
          | Some row ->
              List.mem row.mnemonic [ "cmp"; "test"; "vucomiss"; "vucomisd" ]
              || (row.operands = [ Target ] && row != call_code)
          | None -> false);
      reserve;
      unit_bytes;
      frame_address = (fun at -> ins Dtype.Uint64 lea (in_frame at));
      move;
    }

  let is_set u =
    match row_of u with
    | Some row -> List.exists (fun (_, set) -> set == row) setcc
    | None -> false

  (* {!zeros} and {!ones}. *)
  let is_filled_alone u =
    match (row_of u, Ops.src_without_body u) with
    | Some { operands = [ _; V _; _ ]; _ }, x :: _ -> Ops.is_literal x
    | _ -> false

  (* [setcc] writes a byte of a register and waits for whoever wrote the rest,
     the trip before in a loop: the register is cleared first. The compare,
     which may read it, is a line above, and [mov] sets no flag. *)
  let allocated u =
    if is_set u then
      Some (u, [ ins ~regs:[ Isa.rdef u ] Dtype.Uint32 mov_imm32 [ zero ]; u ])
    else if is_filled_alone u then
      let r = Isa.rdef u in
      let u = Ops.replace u ~src:[ Ops.body u; r; r ] in
      Some (u, [ u ])
    else None

  (* The frame

     The stack pointer moves down once, to a multiple of a vector register's
     bytes, as a call needs, and the frame holds what it was. *)

  let spill at r =
    let row =
      if is_vector r then of_width (8 * vector_bytes) vstore
      else of_width 64 store
    in
    ins Dtype.Void row (in_frame at @ [ r ])

  let from_memory u k load =
    match (row_of u, row_of load) with
    | ( Some ({ code = { reads = Some { bits; commutes }; _ }; _ } as row),
        Some { operands = [ _; M filled ]; _ } )
      when bits <= filled ->
        let m =
          Option.get (List.find_index is_replaced row.operands)
          - Lines.unread row u
        in
        if k = m || (commutes && k = m - 1) then
          let others =
            List.filteri (fun i _ -> i <> k) (Ops.src_without_body u)
          in
          let at = Ops.src_without_body load in
          let srcs = List.take m others @ at @ List.drop m others in
          let form = Option.get (on_memory row) in
          Some (ins ~regs:(Isa.regs u) (dtype u) form srcs)
        else None
    | _ -> None

  let fill at r =
    let row =
      if is_vector r then of_width (8 * vector_bytes) vload
      else of_width 64 load
    in
    ins ~regs:[ r ] (dtype r) row (in_frame at)

  let framed (ctx : Isa.linear_ctx) lines =
    let written = Ops.dedup_nodes (List.concat_map Isa.regs lines) in
    let written = List.filter (is Op.Buffer) written in
    let saved = List.filter (fun r -> List.mem (number r) callee) written in
    let saves = List.map (fun r -> (reserve ctx (unit_bytes r), r)) saved in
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
      let at = reserve ctx (unit_bytes entered) in
      let down row n =
        ins ~regs:[ stack_pointer ] dt (of_width 64 row)
          [ stack_pointer; imm n ]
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

  (* What the processor runs at once *)

  (* LLVM's model of a performance core of Lunar Lake (LunarlakePModel) states
     these: the instructions on vectors that a core holds, those it starts a
     cycle, and the cycles until what each returns can be read, on 256 bits.
     [held] and [starts] are the vector unit's, and {!Linearizer.by_need} counts
     every instruction by them: loads, and what computes in general registers,
     which a core holds and starts apart. A kernel is listed so for any
     processor. *)
  let held = 180
  let starts = 4

  let latency =
    let all families = List.concat_map (List.map snd) families in
    let of_bits bits = List.filter (fun ((elt, _), _) -> elt = bits) in
    let general =
      [
        (2, all [ setcc ]); (3, all [ imul; imul_imm ]); (15, all [ div; idiv ]);
      ]
    in
    let vector =
      [
        (3, all [ vadd; vsub; vmul ]);
        (3, all [ vmov_of_gpr; gpr_of_vmov ]);
        (3, all [ vblendvps; vpblendvb ]);
        (3, all [ vpmovsx; vpmovzx ]);
        (3, all [ vpbroadcast ]);
        (3, [ vextracti128; vinserti128; vperm2i128; vpermd; vpermq ]);
        (4, all (List.map snd (fused231 @ fused213)));
        (4, all [ vcmp; vmin; vmax ]);
        (4, all [ vpmullw; vpmuludq; vpmuldq; vcvtdq2ps; vcvttps2dq; vpextr ]);
        (5, [ vcvtss2sd; vcvtsd2ss ]);
        (7, all [ vcvtps2pd; vcvtpd2ps; vcvtph2ps; vcvtps2ph ]);
        (7, all [ vcvtdq2pd; vcvttpd2dq ]);
        (7, all [ vcvtt2si; of_bits 32 vdiv ]);
        (8, all [ vcvtsi2 ]);
        (8, all [ vround ]);
        (10, all [ vpmulld ]);
        (10, all [ of_bits 64 vdiv; of_bits 32 vsqrt ]);
        (15, all [ of_bits 64 vsqrt ]);
      ]
    in
    let with_loads load cycles =
      let loaded (n, rows) = (n + load, List.filter_map on_memory rows) in
      cycles @ List.map loaded cycles
    in
    let cycles =
      ((7, all [ vpinsr ]) :: with_loads 3 general) @ with_loads 7 vector
    in
    let is_memory = function M _ -> true | _ -> false in
    let others (row : row) =
      match row.operands with
      | V _ :: sources when List.exists is_memory sources -> 1 + 7
      | R _ :: sources when List.exists is_memory sources -> 1 + 3
      | _ -> 1
    in
    Lines.latency ~row_of cycles ~others

  (* The listing *)

  (* The arguments of a row, which leaves out what its instruction only waits
     for: the flags, and rdx. *)
  let arguments ~label (row : row) srcs =
    let register u = number (Isa.rdef u) in
    let small u = Int64.to_int (integer u) in
    let argument operand srcs =
      match (operand, srcs) with
      | M _, table :: srcs when is Op.Binary table ->
          Some (Label (label table), srcs)
      | M _, base :: index :: scale :: disp :: srcs ->
          let index =
            if index == none then None else Some (register index, small scale)
          in
          Some (Memory { base = register base; index; disp = small disp }, srcs)
      | Imm _, u :: srcs -> Some (Immediate (integer u), srcs)
      (* A call comes first, as it writes registers. *)
      | Target, _ :: code :: srcs when Lines.calls_program code ->
          Some (Label (label code), srcs)
      | Target, u :: srcs -> Some (Label (label u), srcs)
      | (R _ | V _), u :: srcs -> Some (Register (register u), srcs)
      | _ -> None
    in
    Lines.arguments argument row srcs

  let listing = Lines.listing ~row_of ~arguments

  (* The renderer *)

  let em_x86_64 = 62 (* ELF's number of the machine *)

  let isa =
    Lines.isa ~reads_lanes:false ~selection ~allocated ~from_memory
      ~meeting:None
      ~files:
        (Fun.const
           [
             { Isa.registers = general_file; overflow = Frame; banks = 1 };
             { Isa.registers = vector_file; overflow = Frame; banks = 1 };
           ])
      ~spill ~fill ~framed
      ~pace:(Holds { latency; held; starts })
      ~asm:(Host.asm ~machine:em_x86_64 (fun lines -> assemble (listing lines)))
      set

  (* The features that the rows need are x86-64-v3's. *)
  let check_target arch =
    let cpu = Cpu_arch.of_string arch in
    let lacks f = String.starts_with ~prefix:"-" f in
    if
      cpu.machine <> "x86_64"
      || (not (List.mem cpu.cpu [ "x86-64-v3"; "x86-64-v4" ]))
      || List.exists lacks cpu.features
    then
      Printf.ksprintf
        (fun reason -> raise (Renderer.Uncomputable reason))
        "kernels in x86-64 instructions need a processor of level x86-64-v3 or \
         above, with AVX2, FMA and BMI2, and this one is %s"
        arch;
    cpu

  let renderer (target : Helpers.Target.t) =
    let cpu = check_target target.arch in
    Host.renderer ~name:"X86" ~registers:(Cpu_arch.registers cpu) ~extra_matcher
      ~fma:(fun dt -> Dtype.mem dt Dtype.[ Float32; Float64 ])
      ~isa
      ~print:(fun lines -> print (listing lines))
      target
end

let set = Helpers.once (fun () : (module S) -> (module Make ()))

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
