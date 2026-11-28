(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What notebook code calls.

    Every runner links this library, so a cell names its modules without
    declaring it. It depends on nothing: a program that links it outside quill
    computes what [quill run] stores. *)

(** {1:inputs Inputs} *)

(** Values a reader sets on the live page.

    An input is a value with a label, a kind and a default. [quill run] and
    [quill check] give every input its default, so a notebook's file stores what
    its defaults compute; so does a program that links this library outside
    quill. On the live page, a cell that reads an input shows a control for it
    in its outputs, and the input is the value a reader set with that control,
    when it is one the input takes: in its range, or one of its choices. Until a
    reader sets one, it is its default. Setting a value runs the notebook again
    from the first cell that read the label, and changes no file.

    A label names one input of a notebook. Declaring a label again with the same
    kind, range, choices and default reads the same input. Declaring it with any
    other raises [Invalid_argument], which fails the cell. A cell that runs
    again after an edit declares its inputs anew, beside the labels the cells
    above it declared. *)
module Input : sig
  val float :
    ?step:float -> min:float -> max:float -> default:float -> string -> float
  (** [float ?step ~min ~max ~default label] is the input [label], a float in
      \[[min];[max]\] that a slider sets, by steps of [step] when given.

      Raises [Invalid_argument] if [min <= default <= max] does not hold, if
      [step] is not positive and finite, or if [label] names another input. *)

  val int : min:int -> max:int -> default:int -> string -> int
  (** [int ~min ~max ~default label] is the input [label], an integer in
      \[[min];[max]\] that a slider sets.

      Raises [Invalid_argument] if [min <= default <= max] does not hold, or if
      [label] names another input. *)

  val bool : default:bool -> string -> bool
  (** [bool ~default label] is the input [label], which a checkbox sets.

      Raises [Invalid_argument] if [label] names another input. *)

  val choice : default:string -> string list -> string -> string
  (** [choice ~default choices label] is the input [label], one of [choices],
      which a menu lists in their order.

      Raises [Invalid_argument] if [choices] does not hold [default] or holds a
      string twice, or if [label] names another input. *)

  val text : default:string -> string -> string
  (** [text ~default label] is the input [label], a string that a text field
      sets.

      Raises [Invalid_argument] if [label] names another input. *)
end

(**/**)

(** The runner's side of inputs. A cell that calls this module itself can change
    what the runner records of its reads. *)
module Session : sig
  (** The type for the kinds of inputs, as the control that sets one. *)
  type control =
    | Float of { min : float; max : float; step : float option }
        (** A slider over floats in \[[min];[max]\], by steps of [step] when
            given. *)
    | Int of { min : int; max : int }
        (** A slider over the integers in \[[min];[max]\]. *)
    | Bool  (** A checkbox. *)
    | Choice of string list  (** A menu of these strings, in this order. *)
    | Text  (** A text field. *)

  type read = {
    label : string;  (** The input's label, which names it in the notebook. *)
    control : control;
    default : string;  (** The input's default, as text. *)
    value : string;  (** The value the read returned, as text. *)
    refused : string option;
        (** The value set, when the input does not take it. *)
  }
  (** The type for a read of an input. Text is {!float_text} of a float, an
      integer in decimal, [true] or [false], or the string itself. *)

  val float_text : float -> string
  (** [float_text x] is the shortest decimal of at most 17 significant digits
      that reads back as [x]. *)

  val set : read:(read -> unit) -> (string * string) list -> unit
  (** [set ~read values] makes [values] the values readers set, by label, each
      as text, as OCaml reads a float or an integer, and forgets the labels read
      so far. From then on, the first read of each label calls [read] before it
      returns. *)

  type labels
  (** The type for the labels declared so far. *)

  val labels : unit -> labels
  (** [labels ()] is the labels declared so far. *)

  val restore : labels -> unit
  (** [restore l] makes [l] the labels declared so far. *)
end

(**/**)
