(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Code objects, the programs AMD GPUs run.

    A code object is the ELF object a compiler links for one processor: a
    GPU, or a generic processor whose code objects every GPU of a generation
    runs. A device loads its {e image} at an address of its memory, and runs
    its kernels from there. Each kernel has a {e kernel descriptor} in the
    image, which a dispatch reads: where the kernel's code starts, the memory
    it takes, and the registers it sets up for its waves.

    The image ({!image}) is {!size} bytes: the object's sections laid out
    as {!Rig_elf} lays out its image, zeros up to {!size}, then the word
    each of its relocations computes written over them, in the object's
    order. It starts at the object's lowest section the image holds, so the
    headers and tables a linker puts before its code are not loaded. Each
    relocation writes an [R_AMDGPU_REL64] word, [S + A - P]: its target's
    offset plus the relocation's addend, less the word's own offset. The
    image therefore holds wherever it is loaded. A loader writes it into its
    destination.

    Offsets are offsets in the image, in bytes. *)

type t
(** The type for code objects: an ELF object for AMD GPUs, and what its
    relocations write over its image. *)

val of_string : string -> (t, string) result
(** [of_string obj] reads the code object [obj]. It is [Error msg], [msg]
    saying why, if:
    {ul
    {- [obj] is not an ELF object for AMD GPUs ({!Rig_elf.of_string});}
    {- it names no processor LLVM knows, or a generic one in a code object
       before version 6 or of generic version [0];}
    {- a relocation is of a kind other than [R_AMDGPU_REL64], keeps its
       addend outside its entry, or reaches outside the image;}
    {- its image exceeds [2{^48}] bytes, or a kernel's descriptor or first
       instruction lies outside it;}
    {- a kernel takes more than a dispatch gives: over 511 * 512 bytes of
       LDS, or more scratch per lane than a wave's scratch register holds on
       its generation, 131056 bytes on GFX9 and GFX10, 131068 on GFX11 and
       1048572 from GFX12;}
    {- a note runs past its section, or the metadata is malformed, bounds a
       kernel's workgroups outside \[[1];[1024]\] work-items, or places an
       argument outside the kernel's arguments.}} *)

val target : t -> string
(** [target co] is the processor [co] is compiled for, as LLVM names it: a
    GPU, such as ["gfx1201"], or a generic processor, such as
    ["gfx12-generic"]. *)

val runs_on : t -> Gpu.t -> bool
(** [runs_on co g] is [true] iff [g] runs [co]: [co] is compiled for
    {!Gpu.processor}[ g], or for a generic processor that LLVM lists it
    under. *)

val size : t -> int
(** [size co] is the length of [co]'s image, in bytes: the size of the
    object's image as {!Rig_elf} lays it out, rounded up to whole 32-bit
    words. *)

val image : t -> string
(** [image co] is [co]'s image: {!size} bytes, laid out as the module's
    preamble says. *)

val kernels : t -> string list
(** [kernels co] is the names of [co]'s kernels, in increasing order: each
    [name] such that [co] defines the symbol [name ^ ".kd"] in its image. *)

(** The type for the axes of a grid. *)
type axis = X | Y | Z

(** The type for the implicit arguments a kernel reads, which its dispatcher
    writes among its arguments. A kernel learns its grid's and its
    workgroups' sizes from them. *)
type hidden =
  | Block_count of axis
      (** Its grid's whole workgroups along the axis, 32 bits. *)
  | Group_size of axis
      (** The work-items of its whole workgroups along the axis, 16 bits. *)
  | Remainder of axis
      (** The work-items of its last workgroup along the axis, if that one
          is partial, else [0], 16 bits. *)
  | Global_offset of axis
      (** The index of its first work-item along the axis, 64 bits. *)
  | Grid_dims  (** The axes of its grid, [1] to [3], 16 bits. *)
  | Dynamic_lds_size
      (** The bytes of LDS its dispatch adds to its group segment, 32
          bits. *)
  | Other of string
      (** Another, by its value kind, such as ["hidden_printf_buffer"]: a
          service of its runtime. *)

type kernel = {
  descriptor : int;  (** The offset of its kernel descriptor. *)
  entry : int;  (** The offset of its first instruction. *)
  group_segment : int;  (** The bytes of LDS a workgroup takes. *)
  private_segment : int;  (** The bytes of scratch a work-item takes. *)
  kernarg_size : int;
      (** The bytes of its arguments: the descriptor's size if nonzero,
          otherwise the metadata's [.kernarg_segment_size], or [0] if
          neither gives one. *)
  rsrc1 : int;  (** Its [COMPUTE_PGM_RSRC1], as the compiler set it. *)
  rsrc2 : int;  (** Its [COMPUTE_PGM_RSRC2], as the compiler set it. *)
  rsrc3 : int;  (** Its [COMPUTE_PGM_RSRC3], as the compiler set it. *)
  wave32 : bool;  (** [true] iff its waves are 32 lanes wide, else 64. *)
  dispatch_ptr : bool;
      (** [true] iff its waves read the address of their dispatch packet
          from user SGPRs. *)
  private_segment_buffer : bool;
      (** [true] iff its waves read a buffer descriptor of their scratch from
          their first four user SGPRs. *)
  max_threads : int;
      (** The most work-items its workgroups have: its
          [.max_flat_workgroup_size] in the object's metadata, or 1024, the
          most of any GPU, if the metadata does not bound it. *)
  hidden : (hidden * int) list;
      (** The implicit arguments it reads, each with its offset among its
          arguments, by increasing offset, as the object's metadata lists
          them; [[]] if the metadata lists none. *)
  explicit_size : int;
      (** The bytes of its explicit arguments, which its caller writes: the
          end of the last argument of its metadata that is not implicit
          ({!type-hidden}). It is [0] if its metadata lists no explicit
          argument, and [kernarg_size] if the metadata does not describe
          the kernel. *)
}
(** The type for kernels, as their code object describes them. *)

val kernel : t -> string -> kernel option
(** [kernel co name] is the kernel [name] of [co], whose descriptor is at
    the symbol [name ^ ".kd"], if [co] defines it ({!kernels}). *)

(** {1:writing Writing} *)

type entry = {
  vectors : int;
      (** The vector registers each work-item uses, from [0] to [256]: one more
          than its code's highest. *)
  group_segment : int;
      (** The bytes of LDS a workgroup takes. The code finds them at address [0]
          of its LDS. *)
  private_segment : int;
      (** The bytes of scratch a work-item takes. The code finds them at address
          [0] of its scratch. *)
  args : int list;
      (** The size of each argument, in order, a power of two. Each stands at
          the next multiple of its size, the first at [0], and zeros complete
          the last 32-bit word. *)
}
(** The type for what a kernel's code does not say of itself. *)

val of_code : processor:string -> name:string -> entry -> string -> string
(** [of_code ~processor ~name e code] is a code object for [processor], as
    ["gfx1201"], of the one kernel [name], whose machine code is [code] and
    which needs [e]. {!of_string} reads it and {!val-kernel} then finds [name]
    with [e]'s numbers.

    [code] must be whole, with no reference to patch, and end each of its paths.
    Its waves are 32 lanes wide, and a workgroup's all run on one compute unit.
    They start with:
    - the address of the arguments in [s0] and [s1], low word first;
    - each work-item's index in its workgroup in [v0]: along {!X} in bits 0 to
      9, along {!Y} in bits 10 to 19 and along {!Z} in bits 20 to 29;
    - the workgroup's index in the grid along {!X} in [ttmp9], along {!Y} in the
      low 16 bits of [ttmp7], and along {!Z} in its high 16 bits;
    - every lane that holds a work-item set in [exec];
    - the float mode that rounds to nearest, ties to even, and keeps subnormals,
      in every width.

    The other registers hold anything.

    A workgroup takes as many work-items as its compute unit has registers for,
    which is {!field-max_threads}: [1024] up to 96 vector registers, and [320]
    at 256.

    {!image} is all that loads: the object has no program headers, so AMD's own
    runtime does not load it.

    Raises [Invalid_argument] if [processor] is neither ["gfx1200"] nor
    ["gfx1201"], if [name] is empty or holds a null byte, if [code] is empty or
    not of whole 32-bit words, or if a number of [e] is out of range: [vectors],
    an argument's size, or a segment's, which {!of_string} bounds. *)

val max_vectors : threads:int -> int
(** [max_vectors ~threads] is the most vector registers, up to [256], that an
    entry may use ({!type-entry}) for its workgroups to have [threads]
    work-items ({!field-max_threads}).

    Raises [Invalid_argument] if [threads] is not from [1] to [1024]. *)

(**/**)

(* What lays out the image, which tests check against the object. *)

val elf : t -> Rig_elf.t
(** [elf co] is the object [co] was read from, which lays out its image:
    {!image} starts at [(elf co).address] and holds [(elf co).size] bytes
    of it. *)

val patches : t -> (int * string) list
(** [patches co] is what [co]'s relocations write over its image, in the
    order of the object's relocations. Each [(off, p)] puts the 8
    little-endian bytes [p] of a relocation's word at offset [off], and
    [off + 8 <= size co]. *)
