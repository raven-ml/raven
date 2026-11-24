(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf

module Labels = Map.Make (String)

type control =
  | Float of { min : float; max : float; step : float option }
  | Int of { min : int; max : int }
  | Bool
  | Choice of string list
  | Text

type read = {
  label : string;
  control : control;
  default : string;
  value : string;
  refused : string option;
}

type declared = { control : control; default : string }

(* What the runner sets. Outside a runner nothing does: every input is its
   default, and its reads go nowhere. The lock guards the labels, since cells
   may read inputs from several domains. *)
let lock = Mutex.create ()
let declared : declared Labels.t ref = ref Labels.empty
let values : (string * string) list ref = ref []
let read_labels : string list ref = ref []
let on_read : (read -> unit) ref = ref ignore

(* The shortest of three precisions that reads back as [x]; 17 digits always
   do. *)
let float_text x =
  let reads_back p =
    let s = strf "%.*g" p x in
    if float_of_string s = x then Some s else None
  in
  match List.find_map reads_back [ 15; 16 ] with
  | Some s -> s
  | None -> strf "%.17g" x

let declare label control default =
  match Labels.find_opt label !declared with
  | None -> declared := Labels.add label { control; default } !declared
  | Some was when was.control = control && was.default = default -> ()
  | Some _ ->
      invalid_arg
        (strf
           "Quill2.Input: the input %S is declared with another kind, range, \
            choices or default"
           label)

(* [read label control ~default ~parse ~text] is the value of [label]: the value
   set, when [parse] takes it, and [default] otherwise. The first read of each
   label goes to the runner before it returns. *)
let read label control ~default ~parse ~text =
  let set, first, report =
    Mutex.protect lock @@ fun () ->
    declare label control (text default);
    let first = not (List.mem label !read_labels) in
    if first then read_labels := label :: !read_labels;
    (List.assoc_opt label !values, first, !on_read)
  in
  let v, refused =
    match set with
    | None -> (default, None)
    | Some s -> (
        match parse s with Some v -> (v, None) | None -> (default, Some s))
  in
  if first then
    report { label; control; default = text default; value = text v; refused };
  v

module Input = struct
  let float ?step ~min ~max ~default label =
    if not (min <= default && default <= max) then
      invalid_arg
        (strf "Quill2.Input.float: %s is not in [%s; %s]" (float_text default)
           (float_text min) (float_text max));
    (match step with
    | Some s when not (s > 0. && Float.is_finite s) ->
        invalid_arg
          (strf "Quill2.Input.float: the step %s is not positive and finite"
             (float_text s))
    | _ -> ());
    let parse s =
      match float_of_string_opt s with
      | Some x when min <= x && x <= max -> Some x
      | _ -> None
    in
    read label (Float { min; max; step }) ~default ~parse ~text:float_text

  let int ~min ~max ~default label =
    if not (min <= default && default <= max) then
      invalid_arg
        (strf "Quill2.Input.int: %d is not in [%d; %d]" default min max);
    let parse s =
      match int_of_string_opt s with
      | Some n when min <= n && n <= max -> Some n
      | _ -> None
    in
    read label (Int { min; max }) ~default ~parse ~text:string_of_int

  let bool ~default label =
    read label Bool ~default ~parse:bool_of_string_opt ~text:string_of_bool

  let choice ~default choices label =
    if not (List.mem default choices) then
      invalid_arg (strf "Quill2.Input.choice: %S is not a choice" default);
    if List.length (List.sort_uniq String.compare choices) < List.length choices
    then invalid_arg "Quill2.Input.choice: a choice is given twice";
    let parse s = if List.mem s choices then Some s else None in
    read label (Choice choices) ~default ~parse ~text:Fun.id

  let text ~default label =
    read label Text ~default ~parse:Option.some ~text:Fun.id
end

module Session = struct
  type nonrec control = control =
    | Float of { min : float; max : float; step : float option }
    | Int of { min : int; max : int }
    | Bool
    | Choice of string list
    | Text

  type nonrec read = read = {
    label : string;
    control : control;
    default : string;
    value : string;
    refused : string option;
  }

  let float_text = float_text

  let set ~read v =
    Mutex.protect lock @@ fun () ->
    values := v;
    read_labels := [];
    on_read := read

  type labels = declared Labels.t

  let labels () = Mutex.protect lock (fun () -> !declared)
  let restore l = Mutex.protect lock (fun () -> declared := l)
end
