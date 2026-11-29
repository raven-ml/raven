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
           "Quill.Input: the input %S is declared with another kind, range, \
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
        (strf "Quill.Input.float: %s is not in [%s; %s]" (float_text default)
           (float_text min) (float_text max));
    (match step with
    | Some s when not (s > 0. && Float.is_finite s) ->
        invalid_arg
          (strf "Quill.Input.float: the step %s is not positive and finite"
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
        (strf "Quill.Input.int: %d is not in [%d; %d]" default min max);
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
      invalid_arg (strf "Quill.Input.choice: %S is not a choice" default);
    if List.length (List.sort_uniq String.compare choices) < List.length choices
    then invalid_arg "Quill.Input.choice: a choice is given twice";
    let parse s = if List.mem s choices then Some s else None in
    read label (Choice choices) ~default ~parse ~text:Fun.id

  let text ~default label =
    read label Text ~default ~parse:Option.some ~text:Fun.id
end

(* Data *)

(* [json_error s] says where [s] stops being a JSON text (RFC 8259), if it does.
   The grammar is checked with an explicit stack of open containers, so that
   nesting costs no OCaml stack. *)
let json_error s =
  let n = String.length s in
  let exception Bad of int * string in
  let bad i what = raise (Bad (i, what)) in
  let rec space i =
    if i < n then
      match s.[i] with ' ' | '\t' | '\n' | '\r' -> space (i + 1) | _ -> i
    else i
  in
  let is_digit i = i < n && s.[i] >= '0' && s.[i] <= '9' in
  let rec digits i = if is_digit i then digits (i + 1) else i in
  let is_hex c =
    match c with '0' .. '9' | 'a' .. 'f' | 'A' .. 'F' -> true | _ -> false
  in
  let number i =
    let i = if i < n && s.[i] = '-' then i + 1 else i in
    let i =
      if i < n && s.[i] = '0' then i + 1
      else if is_digit i then digits i
      else bad i "a digit"
    in
    let i =
      if i < n && s.[i] = '.' then
        if is_digit (i + 1) then digits (i + 1) else bad (i + 1) "a digit"
      else i
    in
    if i < n && (s.[i] = 'e' || s.[i] = 'E') then
      let i =
        if i + 1 < n && (s.[i + 1] = '+' || s.[i + 1] = '-') then i + 2
        else i + 1
      in
      if is_digit i then digits i else bad i "a digit"
    else i
  in
  let rec string i =
    if i >= n then bad i "a closing quote"
    else
      match s.[i] with
      | '"' -> i + 1
      | '\\' -> (
          if i + 1 >= n then bad (i + 1) "an escape"
          else
            match s.[i + 1] with
            | '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' -> string (i + 2)
            | 'u' ->
                if i + 5 < n && String.for_all is_hex (String.sub s (i + 2) 4)
                then string (i + 6)
                else bad (i + 2) "four hex digits"
            | _ -> bad (i + 1) "an escape")
      | '\x00' .. '\x1f' -> bad i "a character other than a control"
      | _ -> string (i + 1)
  in
  let literal i word =
    let k = String.length word in
    if i + k <= n && String.sub s i k = word then i + k else bad i "a value"
  in
  (* [value stack i] reads a value at [i]; [after stack i] what follows one,
     [stack] the open containers, innermost first: ['['] or ['{']. *)
  let rec value stack i =
    let i = space i in
    if i >= n then bad i "a value"
    else
      match s.[i] with
      | '{' ->
          let j = space (i + 1) in
          if j < n && s.[j] = '}' then after stack (j + 1)
          else key ('{' :: stack) j
      | '[' ->
          let j = space (i + 1) in
          if j < n && s.[j] = ']' then after stack (j + 1)
          else value ('[' :: stack) j
      | '"' -> after stack (string (i + 1))
      | '-' | '0' .. '9' -> after stack (number i)
      | 't' -> after stack (literal i "true")
      | 'f' -> after stack (literal i "false")
      | 'n' -> after stack (literal i "null")
      | _ -> bad i "a value"
  and key stack i =
    let i = space i in
    if i >= n || s.[i] <> '"' then bad i "a string, an object's key"
    else
      let i = space (string (i + 1)) in
      if i < n && s.[i] = ':' then value stack (i + 1) else bad i "a colon"
  and after stack i =
    let i = space i in
    match stack with
    | [] -> if i = n then () else bad i "the end of the text"
    | c :: up -> (
        if i >= n then
          bad i (if c = '[' then "a comma or ]" else "a comma or }")
        else
          match (c, s.[i]) with
          | '[', ',' -> value stack (i + 1)
          | '{', ',' -> key stack (i + 1)
          | '[', ']' | '{', '}' -> after up (i + 1)
          | '[', _ -> bad i "a comma or ]"
          | _ -> bad i "a comma or }")
  in
  if not (String.is_valid_utf_8 s) then Some "it is not valid UTF-8"
  else
    match value [] 0 with
    | () -> None
    | exception Bad (i, what) -> Some (strf "byte %d is not %s" i what)

let data_display = "quill.display\napplication/json\n\n"

let data s =
  match json_error s with
  | Some why -> invalid_arg (strf "Quill.data: this is not JSON: %s" why)
  | None ->
      let ppf = Format.std_formatter in
      Format.pp_open_stag ppf (Format.String_tag (data_display ^ s));
      Format.pp_close_stag ppf ()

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
