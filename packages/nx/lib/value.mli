(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Values and operations: nx's central types, defined together because each
    mentions the other. This module has no implementation.

    Every value has a placement. A value is concrete, arrays on the devices
    of its placement, or an interpretation's stand-in, whose form names the
    placement its eager twin has. The brand ['d] is phantom ({!Devices}). A
    value's arrays lie on its placement's devices: {!Repr} checks those a caller
    gives, and the engine makes values only of arrays it put there.

    [Nx.Prim] re-exports the operations and the types of forms, payloads and
    reaches, and states what each means. This module documents what the engine
    adds: the constructors of values, their deaths, the fields of an
    interpretation and the types of a walk. It lies above {!Devices}; {!Prim}
    holds the functions over its types. *)

type ('v, 's) dtype = ('v, 's) Nx_array.Dtype.t

type ('v, 's, +'d) payload = ..

(** {1:walks Walks}

    [Ptree] re-exports these types and holds their functions. They are defined
    here because a representation keeps a walk of its values' parts ({!walker}).
*)

type seg = Field of string | Index of int

type path = seg list
(** The steps from a part back to the root, so that adding a step shares. *)

type report = Int of int | Case of string | Present of bool | Length of int

(** {1:values Values} *)

type ('v, 's, 'd) t =
  | Array of {
      at : 'd Devices.placement;
      a : ('v, 's) Nx_array.t;
      mutable dead : string option; [@atomic]
          (** The value's {e word}: [Some why] once it has ended, [why] what it
              was, as ["donated"]. Values are made [None]. {!Donate.donate} sets
              the word of the value it donates, for good, by one compare-and-set
              from [None]. *)
    }  (** On [at]'s one device. *)
  | Shards of {
      at : 'd Devices.placement;
      shape : int array;  (** The whole's. *)
      arrays : ('v, 's) Nx_array.t iarray;
      mutable dead : string option; [@atomic]  (** Its word. *)
    }
      (** On [at]'s devices, two or more: per device, in [at]'s order, its
          window of the value ({!Devices.window}). *)
  | Handle of {
      over : ('v, 's, 'd) t;
          (** The [Array] or [Shards] the handle reads: the value donated,
              dead from the donation, or the result of the movement that
              passed the handle on, a view of the donated memory or a copy of
              it. *)
    }
      (** A handle one operation reads. Its placement, dtype, shape and arrays
          are [over]'s, whatever [over]'s word says. It lives while its memory
          does: once a consumer has taken or freed that memory, it is dead
          with the reason rig gives ({!Rig.Buffer.dead}). *)
  | Traced of {
      form : ('v, 's, 'd) form;
      owner : interpretation;
      payload : ('v, 's, 'd) payload;
      held : ('v, 's, 'd) payload option;
          (** [Some payload], made with the value, so that asking for the
              payload allocates nothing. *)
      twin : ('v, 's, 'd) t option;
          (** A value of [form] that a read reads while [owner] is around
              it. *)
      mutable dead : string option; [@atomic]  (** Its word. *)
    }  (** An interpretation's stand-in: its form, and what [owner] keeps. *)

and ('v, 's, 'd) form = {
  dtype : ('v, 's) dtype;
  layout : Nx_array.Layout.t;
  placement : 'd Devices.placement;
}

and 'd any = Any : ('v, 's, 'd) t -> 'd any

(** {1:interpretations Interpretations} *)

and reach = Values | Extent

and interpretation = {
  name : string;  (** In messages, as ["Rune.grad"]. *)
  reach : reach;
  rule : 'r. interpretation -> by:string -> 'r prim -> 'r;
      (** What it makes of the operations it receives. *)
  state : state Atomic.t;
  self : interpretation option;
      (** [Some] of itself, so that asking for a value's owner allocates
          nothing. *)
}
(** An interpretation. Only {!Eval} makes one and writes [state]. *)

and state =
  | Live  (** Until its extent ends. *)
  | Returned  (** Once its extent has ended. *)
  | Representation of representation
      (** A representation, from its making on. It has no extent and no handler:
          its [rule] receives no operation. *)

and representation = {
  refusal : string;
  answer : 'r. by:string -> 'r prim -> 'r option;
      (** An operation's result, computed from its values' parts, or [None] to
          refuse it. {!Eval} asks it at the call. *)
  walk : walker option;
      (** Its values' walk as their parts; without one, a structure passes a
          value as an array. *)
  cases : (string * report) list Atomic.t;
      (** The case a walk reports for a value of each dtype, by the dtype's
          name, made at the first walk of a value of that dtype. *)
}

and ('d, 'e) visitor = {
  by : string;  (** The function that walks, as its refusals name it. *)
  tensor : 'v 's. path -> ('v, 's, 'd) t -> ('v, 's, 'e) t;
  report : path -> report -> unit;
}
(** What a walk does at an array of a fixed type and at a report. *)

and ('a, 'b, 'd, 'e) cursor = {
  path : path;
  leaf : ('a, 'b, 'd, 'e) cursor -> 'a -> 'b;
      (** It takes the cursor at the position, so that a represented value there
          walks with it. *)
  visitor : ('d, 'e) visitor;
}

and walker = {
  walk :
    'v 's 'w 'r 'a 'b 'd 'e.
    by:string ->
    ('a, 'b, 'd, 'e) cursor ->
    ('w, 'r) dtype ->
    ('v, 's, 'd) t ->
    ('w, 'r, 'e) t;
}
(** A representation's walk of one of its values: its parts walked as fixed
    arrays, and the value rebuilt over them at a dtype. [by] names the function
    that walks, for its refusals. *)

(** {1:operations Operations} *)

and 'd load =
  | Plain : ('v, 's, 'd) t -> 'd load
  | Padded : {
      x : ('v, 's, 'd) t;
      fill : 'v;
      pad : Nx_kernel.pad;
    }
      -> 'd load

(* Declared before [reductions] and [outs]: an unannotated [Prim.[ ... ]] is the
   list type declared last, [outs]. *)
and ('d, _) data =
  | [] : ('d, unit) data
  | ( :: ) : ('v, 's, 'd) t * ('d, 'e) data -> ('d, 'v * 'e) data

and ('d, _) reduction =
  | Monoid :
      Nx_kernel.monoid * int * ('v, 's) dtype
      -> ('d, ('v, 's, 'd) t) reduction
  | Logsumexp : int * ('v, 's) dtype -> ('d, ('v, 's, 'd) t) reduction
  | Moments :
      int * ('v, 's) dtype
      -> ('d, ('v, 's, 'd) t * ('v, 's, 'd) t) reduction
  | Arg :
      Nx_kernel.extreme * int * ('v, 's) dtype
      -> ( 'd,
           ('v, 's, 'd) t * (int64, Nx_array.Dtype.int64_elt, 'd) t )
         reduction

and ('d, _) reductions =
  | [] : ('d, unit) reductions
  | ( :: ) :
      ('d, 'a) reduction * ('d, 'r) reductions
      -> ('d, 'a * 'r) reductions

and ('d, _) outs =
  | [] : ('d, unit) outs
  | ( :: ) : ('v, 's) dtype * ('d, 'r) outs -> ('d, ('v, 's, 'd) t * 'r) outs

and 'd index = (int64, Nx_array.Dtype.int64_elt, 'd) t
(** Positions held in data. *)

and 'd scale =
  | Exponent of (int, Nx_array.Dtype.int8_unsigned_elt, 'd) t
  | Value : ('v, 's, 'd) t -> 'd scale
(** A contraction operand's block scale ({!Nx_kernel.type-scale}). *)

and _ prim =
  | Map : {
      layout : Nx_array.Layout.t;
      prog : Nx_kernel.Prog.t;
      outs : ('d, 'r) outs;
      loads : 'd load iarray;
      at : 'd Devices.placement option;
          (** Where a map of no loads lies; [None] for a map with loads. *)
    }
      -> 'r prim
  | Reduce : {
      layout : Nx_array.Layout.t;
      axes : int iarray;
      prog : Nx_kernel.Prog.t;
      reductions : ('d, 'r) reductions;
      loads : 'd load iarray;
      at : 'd Devices.placement option;
          (** Where a reduction of no loads lies; [None] for one with loads. *)
    }
      -> 'r prim
  | Scan : {
      layout : Nx_array.Layout.t;
      axis : int;
      prog : Nx_kernel.Prog.t;
      reduction : ('d, 'r) reduction;
      loads : 'd load iarray;
      carry : 'd any option;
      at : 'd Devices.placement option;
          (** Where a scan of no loads lies; [None] for one with loads. *)
    }
      -> 'r prim
  | Gather : {
      axis : int;
      idx : 'd index;
      x : ('v, 's, 'd) t;
    }
      -> ('v, 's, 'd) t prim
  | Gather_ranges : {
      size : int;
      starts : 'd index;
      ends : 'd index;
      x : ('v, 's, 'd) t;
    }
      -> ('v, 's, 'd) t prim
  | Scatter : {
      combine : Nx_kernel.combine;
      unique : bool;
      axis : int;
      idx : 'd index;
      updates : ('v, 's, 'd) t;
      into : ('v, 's, 'd) t;
    }
      -> ('v, 's, 'd) t prim
  | Sort : {
      axis : int;
      descending : bool;
      k : int option;
      x : ('v, 's, 'd) t;
    }
      -> (('v, 's, 'd) t * 'd index) prim
  | Unique : {
      size : int;
      keys : 'd index;
    }
      -> ('d index * 'd index * 'd index * 'd index) prim
  | Fold : {
      shape : int iarray;
      pad : Nx_kernel.pad;
      x : ('v, 's, 'd) t;
    }
      -> ('v, 's, 'd) t prim
  | Assemble : {
      dtype : ('v, 's) dtype;
      shape : int iarray;
      fill : 'v;
      pieces : (Nx_array.Move.range iarray * ('v, 's, 'd) t) list;
    }
      -> ('v, 's, 'd) t prim
  | Contract : {
      batch : (int * int) iarray;
      contracting : (int * int) iarray;
      acc : Nx_array.Dtype.any;
      out : ('v, 's) dtype;
      a : ('a, 'b, 'd) t;
      b : ('c, 'e, 'd) t;
      init : ('v, 's, 'd) t option;
      a_scale : 'd scale option;
      b_scale : 'd scale option;
      segments : 'd index Nx_kernel.segments option;
      sum : bool;
    }
      -> ('v, 's, 'd) t prim
  | Fft : ('d, 'r) fft -> 'r prim
  | Linalg : ('d, 'r) linalg -> 'r prim
  | Copy : ('v, 's, 'd) t -> ('v, 's, 'd) t prim
  | Move : Nx_array.Move.t * ('v, 's, 'd) t -> ('v, 's, 'd) t prim
  | Bitcast : ('w, 'r) dtype * ('v, 's, 'd) t -> ('w, 'r, 'd) t prim
  | Place : 'e Devices.placement * ('v, 's, 'd) t -> ('v, 's, 'e) t prim
  | Check : {
      ok : (bool, Nx_array.Dtype.bool_elt, 'd) t;
      data : ('d, 'e) data;
      fail : int array -> 'e -> exn;
      lanes : int;
    }
      -> unit prim
  | Attention : {
      prog : Nx_kernel.Prog.t;
      scale : float;
      acc : (float, 'a) dtype;
      out : ('w, 'r) dtype;
      q : ('v, 's, 'd) t;
      kv : ('v, 's, 'd) kv;
      lengths : 'd index option;
      starts : 'd index option;
      loads : 'd any iarray;
    }
      -> (('w, 'r, 'd) t * (float, 'a, 'd) t) prim

(** Keys and values, as {!Nx_kernel.type-kv} states them. *)
and ('v, 's, 'd) kv =
  | Dense of { k : ('v, 's, 'd) t; v : ('v, 's, 'd) t }
  | Paged of {
      k : ('v, 's, 'd) t;
      v : ('v, 's, 'd) t;
      table : 'd index;
      rows : 'd index option;
    }

and ('d, _) fft =
  | C2c : {
      direction : Nx_kernel.direction;
      axes : int iarray;
      x : (Complex.t, 's, 'd) t;
    }
      -> ('d, (Complex.t, 's, 'd) t) fft
  | R2c : {
      dtype : (Complex.t, 'c) dtype;
      axes : int iarray;
      x : (float, 's, 'd) t;
    }
      -> ('d, (Complex.t, 'c, 'd) t) fft
  | C2r : {
      dtype : (float, 'r) dtype;
      n : int;
      axes : int iarray;
      x : (Complex.t, 's, 'd) t;
    }
      -> ('d, (float, 'r, 'd) t) fft

and ('d, _) linalg =
  | Cholesky : {
      triangle : Nx_kernel.triangle;
      a : ('v, 's, 'd) t;
    }
      -> ('d, ('v, 's, 'd) t) linalg
  | Lu : ('v, 's, 'd) t -> ('d, ('v, 's, 'd) t * 'd index * 'd index) linalg
  | Qr : {
      factors : Nx_kernel.factors;
      a : ('v, 's, 'd) t;
    }
      -> ('d, ('v, 's, 'd) t * ('v, 's, 'd) t) linalg
  | Svd_values : {
      dtype : (float, 'r) dtype;
      a : ('v, 's, 'd) t;
    }
      -> ('d, (float, 'r, 'd) t) linalg
  | Svd : {
      factors : Nx_kernel.factors;
      dtype : (float, 'r) dtype;
      a : ('v, 's, 'd) t;
    }
      -> ('d, (float, 'r, 'd) t * ('v, 's, 'd) t * ('v, 's, 'd) t) linalg
  | Eigh_values : {
      dtype : (float, 'r) dtype;
      a : ('v, 's, 'd) t;
    }
      -> ('d, (float, 'r, 'd) t) linalg
  | Eigh : {
      dtype : (float, 'r) dtype;
      a : ('v, 's, 'd) t;
    }
      -> ('d, (float, 'r, 'd) t * ('v, 's, 'd) t) linalg
  | Eig_values : {
      dtype : (Complex.t, 'c) dtype;
      a : ('v, 's, 'd) t;
    }
      -> ('d, (Complex.t, 'c, 'd) t) linalg
  | Eig : {
      dtype : (Complex.t, 'c) dtype;
      a : ('v, 's, 'd) t;
    }
      -> ('d, (Complex.t, 'c, 'd) t * (Complex.t, 'c, 'd) t) linalg
  | Solve_triangular : {
      triangle : Nx_kernel.triangle;
      adjoint : bool;
      unit_diagonal : bool;
      a : ('v, 's, 'd) t;
      b : ('v, 's, 'd) t;
    }
      -> ('d, ('v, 's, 'd) t) linalg
