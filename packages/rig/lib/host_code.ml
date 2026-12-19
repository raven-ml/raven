(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf

(* The host *)

external error_message : int -> string = "caml_rig_host_error_message"

let em_x86_64 = 62
let em_aarch64 = 183
let em_riscv = 243

(* Whether rig can make code it wrote run on a riscv64 host: there, only under
   Linux ([rig_code_memory.c]). *)
external syncs_riscv64 : unit -> bool = "caml_rig_host_syncs_riscv64"

(* The ELF machine of each instruction set rig links code for. *)
let machines =
  let riscv64 = if syncs_riscv64 () then [ ("riscv64", em_riscv) ] else [] in
  ("x86_64", em_x86_64) :: ("arm64", em_aarch64) :: riscv64

let links_for isa = List.mem_assoc isa machines

(* The host's, 0 for another instruction set. *)
let host =
  let isa = Cpu.instruction_set Cpu.host_arch in
  Option.value ~default:0 (List.assoc_opt isa machines)

(* Refusals: a link raises [Refused] where it finds the object unfit, and
   returns it as its [Error]. *)

exception Refused of string

let refusef fmt = Printf.ksprintf (fun m -> raise (Refused m)) fmt

(* Errors *)

(* The errors by which the system refuses the process executable memory, and
   their remedies. On macOS, mapping MAP_JIT memory fails with EPERM without the
   entitlement; making memory executable fails with EACCES under a policy such
   as SELinux's execmem. Windows reports its own codes. *)
let eperm = 1
let eacces = 13

let err_map size align e =
  let remedy =
    if Sys.win32 || e <> eperm then ""
    else
      "; sign the program with the com.apple.security.cs.allow-jit entitlement"
  in
  refusef
    "mapping %d bytes of executable memory at a multiple of %d bytes: %s%s" size
    align (error_message e) remedy

let err_protect size e =
  let remedy =
    if Sys.win32 || e <> eacces then ""
    else
      "; the system's security policy, such as SELinux's execmem, refuses \
       executable memory to the process"
  in
  refusef "making %d bytes executable: %s%s" size (error_message e) remedy

(* Code memory: a mapping at a multiple of an alignment, which the collector
   unmaps. [base] is its address, or the system's error, negated, if mapping
   failed; [install] is [0] or that error. *)

external map : int -> int -> Def.code = "caml_rig_host_map"
external base : Def.code -> int = "caml_rig_host_base"
external install : Def.code -> bytes -> int = "caml_rig_host_install"
external process_symbol : string -> int = "caml_rig_host_symbol"

(* On arm64 macOS, a forked child of a process that maps code sets its thread's
   write protection again ([rig_code_memory.c]); registered as rig starts. *)
external watch_forks : unit -> unit = "caml_rig_host_watch_forks"

let () = watch_forks ()

(* Objects *)

let et_rel = 1
let shf_write = 0x1
let shf_alloc = 0x2
let shf_execinstr = 0x4

(* Relocations, from the x86-64 psABI, aaelf64 and the RISC-V psABI. *)

let r_x86_64_pc32 = 2
let r_x86_64_plt32 = 4
let r_aarch64_adr_prel_pg_hi21 = 275
let r_aarch64_add_abs_lo12_nc = 277
let r_aarch64_ldst8_abs_lo12_nc = 278
let r_aarch64_jump26 = 282
let r_aarch64_call26 = 283
let r_aarch64_ldst16_abs_lo12_nc = 284
let r_aarch64_ldst32_abs_lo12_nc = 285
let r_aarch64_ldst64_abs_lo12_nc = 286
let r_aarch64_ldst128_abs_lo12_nc = 299
let r_riscv_call = 18
let r_riscv_call_plt = 19
let r_riscv_pcrel_hi20 = 23
let r_riscv_pcrel_lo12_i = 24

(* What a relocation makes of its symbol's address, and the field it patches.

   On x86_64 a displacement, where [Jump32] is a jump's or a call's. On arm64
   the page distance of an ADRP, the low 12 bits of an address, counted in
   accesses of [2^n] bytes, or a branch's distance. On riscv64 the upper bits of
   a distance, the lower ones of the distance that the patch at its symbol has,
   or both in the two instructions of a call. *)
type patch =
  | Distance32
  | Jump32
  | Page21
  | Low12 of int
  | Jump26
  | Upper20
  | Lower12
  | Call

(* Those rig links for the host, by type. *)
let patches =
  if host = em_x86_64 then
    [ (r_x86_64_pc32, Distance32); (r_x86_64_plt32, Jump32) ]
  else if host = em_riscv then
    [
      (r_riscv_call, Call);
      (r_riscv_call_plt, Call);
      (r_riscv_pcrel_hi20, Upper20);
      (r_riscv_pcrel_lo12_i, Lower12);
    ]
  else
    [
      (r_aarch64_adr_prel_pg_hi21, Page21);
      (r_aarch64_add_abs_lo12_nc, Low12 0);
      (r_aarch64_ldst8_abs_lo12_nc, Low12 0);
      (r_aarch64_ldst16_abs_lo12_nc, Low12 1);
      (r_aarch64_ldst32_abs_lo12_nc, Low12 2);
      (r_aarch64_ldst64_abs_lo12_nc, Low12 3);
      (r_aarch64_ldst128_abs_lo12_nc, Low12 4);
      (r_aarch64_jump26, Jump26);
      (r_aarch64_call26, Jump26);
    ]

let patch_of (r : Rig_elf.relocation) =
  match List.assoc_opt r.kind patches with
  | Some patch -> patch
  | None ->
      refusef "relocation of type %d at 0x%x is unsupported" r.kind r.offset

(* The bytes a patch has: a displacement, an instruction, or two. *)
let patch_bytes = function Call -> 8 | _ -> 4

(* Fields *)

let fits bits x = -(1 lsl (bits - 1)) <= x && x < 1 lsl (bits - 1)
let page_of a = a land lnot 0xfff
let set32 b at x = Bytes.set_int32_le b at (Int32.of_int x)

(* Replaces the [width] bits from [lo] of the instruction at [at] by [x]'s low
   bits. *)
let set_bits b at ~lo ~width x =
  let insn = Int32.to_int (Bytes.get_int32_le b at) in
  let mask = ((1 lsl width) - 1) lsl lo in
  set32 b at (insn land lnot mask lor ((x lsl lo) land mask))

(* Slots

   A slot follows the image for each symbol the object refers to and does not
   define: a stub at its start that jumps to the word at its end, which holds
   the symbol's address. On x86_64 the stub is [jmp [rip + 2]], whose 6 bytes
   end 2 before the word; on arm64 [ldr x17, #8; br x17]; on riscv64 [auipc t3,
   0; ld t3, 16(t3); jr t3], whose 12 bytes end 4 before it. A branch goes
   through the stub when the symbol is out of its reach. *)

let word_at = if host = em_riscv then 16 else 8
let slot_bytes = word_at + 8

(* The symbols [o] refers to and does not define, by name: each one's address
   in the process and its slot's index. *)
let externals (o : Rig_elf.t) =
  let externals = Hashtbl.create 8 in
  let target name =
    match process_symbol name with
    | 0 -> refusef "symbol %S is defined by no library of the process" name
    | a -> a
  in
  let add ({ symbol = { name; place }; _ } : Rig_elf.relocation) =
    match place with
    | Undefined when not (Hashtbl.mem externals name) ->
        Hashtbl.add externals name (target name, Hashtbl.length externals)
    | _ -> ()
  in
  List.iter add o.relocations;
  externals

let write_slot b ~at a =
  if host = em_x86_64 then begin
    Bytes.set_uint16_le b at 0x25ff;
    set32 b (at + 2) 2
  end
  else if host = em_riscv then begin
    set32 b at 0x00000e17;
    set32 b (at + 4) 0x010e3e03;
    set32 b (at + 8) 0x000e0067
  end
  else begin
    set32 b at 0x58000051;
    set32 b (at + 4) 0xd61f0220
  end;
  Bytes.set_int64_le b (at + word_at) (Int64.of_int a)

(* Relocating *)

(* On riscv64 a distance is the upper 20 bits that one instruction holds and the
   lower 12 of another, which are signed, so the upper ones are those of the
   distance and half of 4096. *)
let half_page = 0x800
let reaches bits x = fits bits (if host = em_riscv then x + half_page else x)

let checked ~at bits x ~target =
  if reaches bits x then x
  else
    refusef
      "relocation at 0x%x reaches 0x%x, which does not fit its %d-bit field" at
      target bits

(* A branch lands at [S + A] on arm64 and riscv64 and at [S + A + 4] on x86_64,
   whose displacement counts from the field's end. Out of reach, it goes to
   [stub], if there is one and its addend lands it on the stub's start. *)
let branch_addend = if host = em_x86_64 then -4 else 0

let branch ~at ~p ~stub bits s a =
  let x = s + a - p in
  match stub with
  | Some l when (not (reaches bits x)) && a = branch_addend ->
      checked ~at bits (l + a - p) ~target:(s + a)
  | _ -> checked ~at bits x ~target:(s + a)

(* ADRP's 21-bit immediate, the page distance [x], in two fields. *)
let adrp b ~at x ~target =
  let x = checked ~at 33 x ~target asr 12 in
  set_bits b at ~lo:29 ~width:2 x;
  set_bits b at ~lo:5 ~width:19 (x asr 2)

(* The two parts of the distance [x] on riscv64, in an [auipc] and in a load, an
   [addi] or a [jalr]. *)
let upper b ~at x = set_bits b at ~lo:12 ~width:20 ((x + half_page) asr 12)
let lower b ~at x = set_bits b at ~lo:20 ~width:12 x

(* Makes [patch] at [at] in the image [b], for a relocation of addend [a] and
   the symbol at [s], whose distance is from [p]. *)
let relocate b ~p ~stub ~at ~a patch s =
  let distance () = checked ~at 32 (s + a - p) ~target:(s + a) in
  match patch with
  | Distance32 -> set32 b at (distance ())
  | Jump32 -> set32 b at (branch ~at ~p ~stub 32 s a)
  | Page21 -> adrp b ~at (page_of (s + a) - page_of p) ~target:(s + a)
  | Low12 log2 -> set_bits b at ~lo:10 ~width:12 (((s + a) land 0xfff) lsr log2)
  | Jump26 -> set_bits b at ~lo:0 ~width:26 (branch ~at ~p ~stub 28 s a asr 2)
  | Upper20 -> upper b ~at (distance ())
  | Lower12 -> lower b ~at (s + a - p)
  | Call ->
      let x = branch ~at ~p ~stub 32 s a in
      upper b ~at x;
      lower b ~at:(at + 4) x

(* Linking *)

let check (o : Rig_elf.t) =
  let machine m =
    match List.find_opt (fun (_, m') -> m' = m) machines with
    | Some (isa, _) -> strf "machine %d (%s)" m isa
    | None -> strf "machine %d" m
  in
  let writable (s : Rig_elf.section) =
    s.size > 0 && s.flags land shf_write <> 0 && s.flags land shf_alloc <> 0
  in
  let isa = Cpu.instruction_set Cpu.host_arch in
  if not (links_for isa) then
    refusef
      "rig links host code on x86_64, arm64 and, under Linux, riscv64, not on \
       %s"
      (if isa = "" then "an instruction set it does not know" else isa);
  if o.bits <> 64 then refusef "the object is 32-bit, expected 64-bit";
  if o.kind <> et_rel then
    refusef "the object is of type %d, expected ET_REL (1)" o.kind;
  if o.machine <> host then
    refusef "the object is for %s, expected %s" (machine o.machine) isa;
  match Iarray.find_opt writable o.sections with
  | Some s ->
      refusef
        "section %S is writable and not empty; pass variables through the \
         parameters"
        s.name
  | None -> ()

(* The address of each named symbol of an executable section of [o], linked
   at [base]. *)
let functions (o : Rig_elf.t) ~base =
  let code (s : Rig_elf.symbol) =
    match s.place with
    | Image { section; offset }
      when s.name <> ""
           && (Iarray.get o.sections section).flags land shf_execinstr <> 0 ->
        Some (s.name, base + offset)
    | _ -> None
  in
  List.filter_map code (Iarray.to_list o.symbols)

let image (o : Rig_elf.t) size =
  let b = Bytes.make size '\000' in
  let put (s : Rig_elf.section) =
    match s.offset with
    | Some off -> Bytes.blit_string o.file s.at b off s.length
    | None -> ()
  in
  Iarray.iter put o.sections;
  b

(* [o] linked at [base]: its image, then its slots from [slots_at], then its
   relocations applied. *)
let write (o : Rig_elf.t) externals ~slots_at ~size ~base =
  let b = image o size in
  let slot i = slots_at + (slot_bytes * i) in
  Hashtbl.iter (fun _ (a, i) -> write_slot b ~at:(slot i) a) externals;
  let patched = List.map (fun r -> (patch_of r, r)) o.relocations in
  (* The relocation whose distance one takes: a lower part's symbol is the
     instruction of the upper part, whose relocation has the distance. *)
  let uppers = Hashtbl.create 8 in
  let add_upper (patch, (r : Rig_elf.relocation)) =
    if patch = Upper20 then Hashtbl.replace uppers r.offset r
  in
  List.iter add_upper patched;
  let stating patch (r : Rig_elf.relocation) =
    match (patch, r.symbol.place) with
    | Lower12, Image { offset; _ } when Hashtbl.mem uppers offset ->
        Hashtbl.find uppers offset
    | Lower12, _ ->
        refusef "relocation at 0x%x names no R_RISCV_PCREL_HI20" r.offset
    | _ -> r
  in
  let apply (patch, (r : Rig_elf.relocation)) =
    let at = r.offset in
    if at + patch_bytes patch > o.size then
      refusef "relocation at 0x%x patches past the image's end" at;
    let r = stating patch r in
    let a =
      match r.addend with
      | Explicit a -> a
      | Implicit _ ->
          refusef "relocation at 0x%x has its addend in its field (SHT_REL)" at
    in
    let s, stub =
      match r.symbol.place with
      | Image { offset; _ } -> (base + offset, None)
      | Absolute v -> (v, None)
      | Undefined ->
          let a, i = Hashtbl.find externals r.symbol.name in
          (a, Some (base + slot i))
      | Outside _ -> refusef "symbol %S lies outside the image" r.symbol.name
    in
    relocate b ~p:(base + r.offset) ~stub ~at ~a patch s
  in
  List.iter apply patched;
  b

let link_exn obj =
  let o =
    match Rig_elf.of_string obj with Ok o -> o | Error e -> raise (Refused e)
  in
  check o;
  let externals = externals o in
  let n = Hashtbl.length externals in
  if o.size > max_int - (slot_bytes * (n + 1)) then
    refusef "the image's %d bytes and %d stubs exceed max_int" o.size n;
  let slots_at = (o.size + slot_bytes - 1) / slot_bytes * slot_bytes in
  let size = Int.max 1 (slots_at + (slot_bytes * n)) in
  let code = map size o.align in
  let base = base code in
  if base < 0 then err_map size o.align (-base);
  let b = write o externals ~slots_at ~size ~base in
  match install code b with
  | 0 -> { Def.code; functions = functions o ~base }
  | e -> err_protect size (-e)

(* Sharing

   The links of objects, by object, while a link is reachable. Linked code
   holds no variables, since [check] refuses writable sections, so one link
   serves every image of its object, on any device. An object's entry goes
   once its link is collected, and its next load links it again. It takes no
   lock, so a driver call that reads or adds an entry holds none, and a
   finaliser that runs inside [share] or [forget] only makes its exchange
   fail and run again. *)
module Objects = Map.Make (String)

let links : Def.linked Weak.t Objects.t Atomic.t = Atomic.make Objects.empty
let find obj m = Option.bind (Objects.find_opt obj m) (fun w -> Weak.get w 0)

let rec forget obj w =
  let m = Atomic.get links in
  match Objects.find_opt obj m with
  | Some w' when w' == w ->
      if not (Atomic.compare_and_set links m (Objects.remove obj m)) then
        forget obj w
  | Some _ | None -> ()

(* Called once, before the next exchange that adds a link: set only by rig's
   tests. *)
let exchanging : (int -> unit) option Atomic.t = Atomic.make None
let on_exchange f = Atomic.set exchanging (Some f)

(* [c], which [w] holds, or the link another load made of [obj] first. *)
let rec share obj w (c : Def.linked) =
  let m = Atomic.get links in
  match find obj m with
  | Some c' -> c'
  | None ->
      Option.iter (fun f -> f (base c.code)) (Atomic.exchange exchanging None);
      if Atomic.compare_and_set links m (Objects.add obj w m) then c
      else share obj w c

let link obj =
  match find obj (Atomic.get links) with
  | Some c -> Ok c
  | None -> (
      match link_exn obj with
      | exception Refused e -> Error e
      | c ->
          let w = Weak.create 1 in
          Weak.set w 0 (Some c);
          (* [forget] runs once [c] is collected and [w] emptied. *)
          Gc.finalise_last (fun () -> forget obj w) c;
          Ok (share obj w c))

let entry (c : Def.linked) f = List.assoc_opt f c.functions
