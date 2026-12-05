(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Cmarkit

(* Locations and errors *)

type loc = {
  file : string;
  first_line : int;
  first : int;
  last_line : int;
  last : int;
}

let pp_loc ppf l =
  if l.first_line = l.last_line then
    Format.fprintf ppf "File \"%s\", line %d, characters %d-%d" l.file
      l.first_line l.first l.last
  else
    Format.fprintf ppf "File \"%s\", lines %d-%d, characters %d-%d" l.file
      l.first_line l.last_line l.first l.last

type error = { loc : loc; message : string }

let pp_error ppf e = Format.fprintf ppf "%a:@\nError: %s" pp_loc e.loc e.message

let compare_error e0 e1 =
  match Int.compare e0.loc.first_line e1.loc.first_line with
  | 0 -> Int.compare e0.loc.first e1.loc.first
  | c -> c

(* Bytes *)

let is_hex = function '0' .. '9' | 'a' .. 'f' -> true | _ -> false
let is_blank c = c = ' ' || c = '\t'
let is_line_break c = c = '\n' || c = '\r'

(* [before_line_breaks s i] is the last position at or before [i] that is not a
   line break, or [0]. *)
let before_line_breaks s i =
  let rec loop i = if i > 0 && is_line_break s.[i] then loop (i - 1) else i in
  loop i

(* [line_end s i] is the position of the line ending of the line holding [i], or
   the length of [s] on the last line. *)
let line_end s i =
  let n = String.length s in
  let rec loop i = if i >= n || is_line_break s.[i] then i else loop (i + 1) in
  loop i

(* [line_start s i] is the position where the line holding [i] starts. *)
let line_start s i =
  let rec loop i =
    if i > 0 && not (is_line_break s.[i - 1]) then loop (i - 1) else i
  in
  loop i

(* [newline_at s i] is the line ending that starts at [i], if any. *)
let newline_at s i =
  let n = String.length s in
  if i >= n then None
  else
    match s.[i] with
    | '\n' -> Some "\n"
    | '\r' when i + 1 < n && s.[i + 1] = '\n' -> Some "\r\n"
    | '\r' -> Some "\r"
    | _ -> None

(* [has_at s i sub] is [true] iff [sub] occurs in [s] at [i]. *)
let has_at s i sub =
  let k = String.length sub in
  i + k <= String.length s && String.equal (String.sub s i k) sub

(* [find s sub i] is the first position of [sub] in [s] at or after [i]. *)
let find s sub i =
  let rec loop i =
    if i + String.length sub > String.length s then None
    else if has_at s i sub then Some i
    else loop (i + 1)
  in
  loop i

let longest_backtick_run s =
  let longest = ref 0 and run = ref 0 in
  String.iter
    (fun c ->
      if c = '`' then (
        incr run;
        longest := max !longest !run)
      else run := 0)
    s;
  !longest

(* Regions *)

type format = Svg | Png
type figure = { digest : Digest.BLAKE128.t; format : format; alt : string }
type text = string

let escape_byte c = Printf.sprintf "\\x%02X" (Char.code c)

(* The line being written is a sequence of characters, each its UTF-8 bytes or
   its escape, so that a carriage return overwrites whole characters and the
   text stays valid UTF-8. *)
let stored s =
  let n = String.length s in
  let out = Buffer.create n in
  let line = Dynarray.create () in
  let col = ref 0 in
  let put c =
    if !col < Dynarray.length line then Dynarray.set line !col c
    else Dynarray.add_last line c;
    incr col
  in
  let newline () =
    Dynarray.iter (Buffer.add_string out) line;
    Buffer.add_char out '\n';
    Dynarray.clear line;
    col := 0
  in
  let rec loop i =
    if i < n then
      match s.[i] with
      | '\n' ->
          newline ();
          loop (i + 1)
      | '\r' when i + 1 < n && s.[i + 1] = '\n' ->
          newline ();
          loop (i + 2)
      | '\r' ->
          col := 0;
          loop (i + 1)
      | '\t' ->
          put "\t";
          loop (i + 1)
      | ('\x00' .. '\x1F' | '\x7F') as c ->
          put (escape_byte c);
          loop (i + 1)
      | _ ->
          let d = String.get_utf_8_uchar s i in
          let len = Uchar.utf_decode_length d in
          let bytes = String.sub s i len in
          if Uchar.utf_decode_is_valid d then put bytes
          else String.iter (fun c -> put (escape_byte c)) bytes;
          loop (i + len)
  in
  loop 0;
  if Dynarray.length line > 0 then newline ();
  Buffer.contents out

let text s = match stored s with "" -> None | t -> Some t

type output = Text of text | Figure of figure | Data of Digest.BLAKE128.t
type region = { outputs : output list; error : text option }

let equal_output o0 o1 =
  match (o0, o1) with
  | Text s0, Text s1 -> String.equal s0 s1
  | Figure f0, Figure f1 ->
      Digest.BLAKE128.equal f0.digest f1.digest
      && f0.format = f1.format && String.equal f0.alt f1.alt
  | Data d0, Data d1 -> Digest.BLAKE128.equal d0 d1
  | _ -> false

let equal_region r0 r1 =
  List.equal equal_output r0.outputs r1.outputs
  && Option.equal String.equal r0.error r1.error

(* Cells *)

type cell = {
  loc : loc;
  source : string;
  fails : bool;
  hide : bool;
  states : bool;
  id : string option;
  caption : string option;
  region : region;
}

type Block.t += Cell of cell node

type attributes = {
  run : bool;
  hide : bool;
  fails : bool;
  states : bool;
  id : string option;
  caption : string option;
}

let no_attributes =
  {
    run = false;
    hide = false;
    fails = false;
    states = false;
    id = None;
    caption = None;
  }

let err_twice name = Printf.sprintf "the attribute %s appears twice" name

let err_unknown name =
  Printf.sprintf
    "unknown attribute %s: a cell takes .run, .hide, .fails, .states, #id and \
     caption=\"…\""
    name

(* An id is an anchor, so it holds what anchors hold. *)
let is_id s =
  String.is_valid_utf_8 s
  && String.for_all
       (function
         | 'a' .. 'z' | 'A' .. 'Z' | '0' .. '9' | '-' | '_' | '\x80' .. '\xff'
           ->
             true
         | _ -> false)
       s

let err_id = "an #id holds only letters, digits, - and _"

(* [parse_attributes s] reads [s], the braces after [ocaml] and what they hold:
   [.run], [.hide], [.fails], [.states], [#id] and [caption="…"], separated by
   blanks. *)
let parse_attributes s =
  let n = String.length s in
  let caption_start = "caption=\"" in
  let word_end i =
    let rec loop i =
      if i < n - 1 && not (is_blank s.[i]) then loop (i + 1) else i
    in
    loop i
  in
  let rec loop a i =
    if i >= n - 1 then Ok a
    else if is_blank s.[i] then loop a (i + 1)
    else if has_at s i caption_start then
      caption a (i + String.length caption_start)
    else
      let j = word_end i in
      match String.sub s i (j - i) with
      | ".run" when a.run -> Error (err_twice ".run")
      | ".run" -> loop { a with run = true } j
      | ".hide" when a.hide -> Error (err_twice ".hide")
      | ".hide" -> loop { a with hide = true } j
      | ".fails" when a.fails -> Error (err_twice ".fails")
      | ".fails" -> loop { a with fails = true } j
      | ".states" when a.states -> Error (err_twice ".states")
      | ".states" -> loop { a with states = true } j
      | w when String.length w > 1 && w.[0] = '#' ->
          let id = String.sub w 1 (String.length w - 1) in
          if Option.is_some a.id then Error (err_twice "#id")
          else if not (is_id id) then Error err_id
          else loop { a with id = Some id } j
      | w -> Error (err_unknown w)
  and caption a i =
    match String.index_from_opt s i '"' with
    | None -> Error "this caption is never closed: end it with a double quote"
    | Some j ->
        let c = String.sub s i (j - i) in
        if String.contains c '`' then Error "a caption holds no backtick"
        else if Option.is_some a.caption then Error (err_twice "caption")
        else loop { a with caption = Some c } (j + 1)
  in
  if n < 2 || s.[n - 1] <> '}' then
    Error "cell attributes are written in braces: ocaml {.run …}"
  else
    match loop no_attributes 1 with
    | Ok a when not a.run -> Error "a cell needs .run: ocaml {.run …}"
    | Ok a when a.states && Option.is_none a.caption ->
        Error ".states groups a captioned cell's figures: give it caption=\"…\""
    | r -> r

(* Islands *)

type part = Markup of string | Script of string | Src of string

type island = {
  loc : loc;
  source : string;
  hide : bool;
  cell : int;
  parts : part list;
}

type Block.t += Island of island node

let err_island_attribute = "an island takes .island and .hide: html {.island}"

(* [island_attributes s] is whether the braces [s] after [html] hold [.hide],
   when they hold [.island] and at most [.hide] besides, each once. *)
let island_attributes s =
  let n = String.length s in
  if n < 2 || s.[n - 1] <> '}' then Error err_island_attribute
  else
    let words =
      String.split_on_char ' ' (String.sub s 1 (n - 2))
      |> List.concat_map (String.split_on_char '\t')
      |> List.filter (( <> ) "")
    in
    let rec loop ~island ~hide = function
      | [] when island -> Ok hide
      | [] -> Error err_island_attribute
      | ".island" :: _ when island -> Error (err_twice ".island")
      | ".island" :: rest -> loop ~island:true ~hide rest
      | ".hide" :: _ when hide -> Error (err_twice ".hide")
      | ".hide" :: rest -> loop ~island ~hide:true rest
      | _ -> Error err_island_attribute
    in
    loop ~island:false ~hide:false words

(* Reading an island's HTML. The reader finds what a page needs: each script's
   text or [src], and each attribute name, to refuse inline handlers, which the
   page's policy would not run. It follows HTML's tokenizer where an island can
   tell: comments, the raw text of [script], [style] and the like, and quoted
   attribute values. A script whose text holds [<!--] is refused, since HTML
   then reads its end differently. *)

(* An error on the bytes \[[first];[last]\) of an island's HTML. *)
exception Html_error of int * int * string

let html_error_on first last fmt =
  Printf.ksprintf (fun m -> raise (Html_error (first, last, m))) fmt

let html_error i fmt = html_error_on i i fmt

(* [find_ci s sub i] is the first position of [sub], in lowercase, in [s] at or
   after [i], ignoring ASCII case. *)
let find_ci s sub i =
  let n = String.length s and k = String.length sub in
  let rec at j =
    if j + k > n then None
    else if String.lowercase_ascii (String.sub s j k) = sub then Some j
    else at (j + 1)
  in
  at i

let is_letter c = match c with 'a' .. 'z' | 'A' .. 'Z' -> true | _ -> false
let is_html_space c = c = ' ' || c = '\t' || c = '\n' || c = '\x0c' || c = '\r'

(* Elements whose text HTML reads raw, up to their end tag. *)
let raw_text =
  [
    "style";
    "textarea";
    "title";
    "xmp";
    "iframe";
    "noembed";
    "noframes";
    "noscript";
  ]

(* A [src] is a path relative to the notebook, spelled plainly. *)
let is_src_char = function
  | 'a' .. 'z' | 'A' .. 'Z' | '0' .. '9' | '-' | '_' | '.' | '~' | '/' -> true
  | _ -> false

let err_src =
  "a script's src is a path relative to the notebook, of letters, digits, -, \
   _, ., ~ and /"

type attribute = {
  name : string;
  value : string;
  lead : int;
  first : int;
  last : int;
}
(* An attribute named [name], in lowercase, of the value [value], on the bytes
   \[[first];[last]\) of its tag, after the blanks from [lead]. *)

let attribute_error (a : attribute) fmt = html_error_on a.first a.last fmt

(* [start_tag s i] is the name, in lowercase, and the attributes of the start
   tag at [i], and the byte after its [>]. *)
let start_tag s i =
  let n = String.length s in
  let rec word j stop =
    if j < n && not (stop s.[j]) then word (j + 1) stop else j
  in
  let name_end =
    word (i + 1) (fun c -> is_html_space c || c = '/' || c = '>')
  in
  let name = String.lowercase_ascii (String.sub s (i + 1) (name_end - i - 1)) in
  let rec attributes acc lead =
    let j = word lead (fun c -> not (is_html_space c || c = '/')) in
    if j >= n then html_error i "this tag is never closed: end it with >"
    else if s.[j] = '>' then (List.rev acc, j + 1)
    else
      let first = j in
      let name_end =
        word (j + 1) (fun c -> is_html_space c || c = '/' || c = '>' || c = '=')
      in
      let name = String.lowercase_ascii (String.sub s j (name_end - j)) in
      let k = word name_end (fun c -> not (is_html_space c)) in
      if k < n && s.[k] = '=' then
        let k = word (k + 1) (fun c -> not (is_html_space c)) in
        if k < n && (s.[k] = '"' || s.[k] = '\'') then
          match String.index_from_opt s (k + 1) s.[k] with
          | None -> html_error first "this attribute's value is never closed"
          | Some e ->
              let value = String.sub s (k + 1) (e - k - 1) in
              attributes
                ({ name; value; lead; first; last = e + 1 } :: acc)
                (e + 1)
        else
          let e = word k (fun c -> is_html_space c || c = '>') in
          let value = String.sub s k (e - k) in
          attributes ({ name; value; lead; first; last = e } :: acc) e
      else
        attributes
          ({ name; value = ""; lead; first; last = name_end } :: acc)
          name_end
  in
  let attrs, after = attributes [] name_end in
  (name, attrs, after)

(* [end_tag s name i] is where the end tag of [name] starts, at or after [i],
   and the byte after its [>]. *)
let end_tag s name i =
  let n = String.length s in
  let close = "</" ^ name in
  let rec from j =
    match find_ci s close j with
    | None -> None
    | Some k ->
        let e = k + String.length close in
        if e < n && (is_html_space s.[e] || s.[e] = '/' || s.[e] = '>') then
          match String.index_from_opt s e '>' with
          | Some gt -> Some (k, gt + 1)
          | None -> None
        else from (k + 1)
  in
  from i

(* [html_parts s] is the HTML [s] cut into markup, scripts' texts and scripts'
   sources, in order. *)
let html_parts s =
  let n = String.length s in
  let parts = ref [] in
  let markup = Buffer.create n in
  let flush () =
    if Buffer.length markup > 0 then begin
      parts := Markup (Buffer.contents markup) :: !parts;
      Buffer.clear markup
    end
  in
  let add i j = Buffer.add_substring markup s i (j - i) in
  let script i attrs after =
    let src = List.find_opt (fun a -> a.name = "src") attrs in
    (* The opening tag goes without its [src], which the page replaces with the
       file's text. *)
    (match src with
    | None -> add i after
    | Some a ->
        add i a.lead;
        add a.last after);
    match end_tag s "script" after with
    | None -> html_error i "this script is never closed: end it with </script>"
    | Some (k, close_end) ->
        let text = String.sub s after (k - after) in
        if Option.is_some (find_ci text "<!--" 0) then
          html_error i "a script's text holds no <!--, which HTML reads apart";
        flush ();
        (match src with
        | None -> parts := Script text :: !parts
        | Some a ->
            if String.trim text <> "" then
              html_error i "a script with a src holds no text of its own";
            if
              a.value = ""
              || a.value.[0] = '/'
              || not (String.for_all is_src_char a.value)
            then attribute_error a "%s" err_src;
            parts := Src a.value :: !parts);
        add k close_end;
        close_end
  in
  let rec loop i =
    match String.index_from_opt s i '<' with
    | None -> add i n
    | Some j when j + 3 < n && String.sub s j 4 = "<!--" -> (
        add i j;
        match find_ci s "-->" (j + 2) with
        | None -> html_error j "this comment is never closed: end it with -->"
        | Some k ->
            add j (k + 3);
            loop (k + 3))
    | Some j when j + 1 < n && is_letter s.[j + 1] ->
        add i j;
        let name, attrs, after = start_tag s j in
        List.iter
          (fun a ->
            if
              String.length a.name > 2 && String.starts_with ~prefix:"on" a.name
            then
              attribute_error a
                "%s: an island takes no inline handler, which its page's \
                 policy never runs; add a listener in its script"
                a.name)
          attrs;
        if name = "plaintext" then html_error j "an island holds no plaintext";
        if name = "script" then loop (script j attrs after)
        else if List.mem name raw_text then (
          match end_tag s name after with
          | None ->
              html_error j "this %s is never closed: end it with </%s>" name
                name
          | Some (_, close_end) ->
              add j close_end;
              loop close_end)
        else begin
          add j after;
          loop after
        end
    | Some j
      when j + 1 < n && (s.[j + 1] = '/' || s.[j + 1] = '!' || s.[j + 1] = '?')
      -> (
        add i j;
        match String.index_from_opt s j '>' with
        | None -> html_error j "this tag is never closed: end it with >"
        | Some k ->
            add j (k + 1);
            loop (k + 1))
    | Some j ->
        add i (j + 1);
        loop (j + 1)
  in
  match loop 0 with
  | () ->
      flush ();
      Ok (List.rev !parts)
  | exception Html_error (first, last, m) -> Error ((first, last), m)

(* Documents *)

type code = {
  code_first : int;
  code_last : int;
  pad : string;
  fence : string;
  code_nl : string;
}
(* A cell's source in the file: the bytes \[[code_first];[code_last]\), the
   lines between its fences. Each line is written after [pad], the opening
   fence's indentation, and ends with [code_nl], the opening fence line's line
   ending. [fence] is the opening fence's characters, such as [```]. *)

type slot = {
  cell : cell;
  info : string;
  first : int;
  last : int;
  nl : string;
  code : code;
}
(* A cell, its fence's info string, its source's bytes, and its region's bytes
   \[[first];[last]\) in the file: from the end of the cell's closing fence line
   to the end of the region's last line. A new region uses the line ending
   [nl]. *)

type stamp = { hex : string; first : int; last : int; prev : int }
(* The stamp, on the bytes \[[first];[last]\), and [prev] the end of the content
   before it. *)

type t = {
  file : string;
  figure_dir : string;
  text : string;
  doc : Doc.t;
  slots : slot list;
  islands : island list;
  stamp : stamp option;
  nl : string;
}

let to_string t = t.text
let file t = t.file
let doc t = t.doc
let cells t = List.map (fun (s : slot) -> s.cell) t.slots
let islands t = t.islands
let figure_dir t = t.figure_dir

let figure_name f =
  let ext = match f.format with Svg -> ".svg" | Png -> ".png" in
  Digest.BLAKE128.to_hex f.digest ^ ext

let figure_path t f = t.figure_dir ^ "/" ^ figure_name f
let data_name d = Digest.BLAKE128.to_hex d ^ ".json"
let data_path t d = t.figure_dir ^ "/" ^ data_name d

(* [percent_encode s] is [s] with each byte outside [A-Za-z0-9-._~] written
   [%XX], so that it reads back from a link destination as written: no byte ends
   the destination, starts a fragment or a query, names a scheme or a character
   reference, or is replaced by the parser. *)
let percent_encode s =
  let b = Buffer.create (String.length s) in
  let add = function
    | ('A' .. 'Z' | 'a' .. 'z' | '0' .. '9' | '-' | '.' | '_' | '~') as c ->
        Buffer.add_char b c
    | c -> Buffer.add_string b (Printf.sprintf "%%%02X" (Char.code c))
  in
  String.iter add s;
  Buffer.contents b

(* The digest of a framed sequence: each piece is its decimal length, a colon
   and its bytes, so that no two sequences frame to the same string. *)
let digest pieces =
  let b = Buffer.create 4096 in
  let add s =
    Buffer.add_string b (string_of_int (String.length s));
    Buffer.add_char b ':';
    Buffer.add_string b s
  in
  let add_piece ((s : slot), region) =
    add s.info;
    add s.cell.source;
    add region
  in
  List.iter add_piece pieces;
  Digest.BLAKE128.to_hex (Digest.BLAKE128.string (Buffer.contents b))

let region_bytes t (s : slot) = String.sub t.text s.first (s.last - s.first)
let stored_digest t = digest (List.map (fun s -> (s, region_bytes t s)) t.slots)

(* Locations *)

(* [digits s i] is the number written at [i] in [s], and where it ends. *)
let digits s i =
  let n = String.length s in
  let rec stop j =
    if j < n && s.[j] >= '0' && s.[j] <= '9' then stop (j + 1) else j
  in
  let j = stop i in
  if j = i then None else Some (int_of_string (String.sub s i (j - i)), j)

let starts_at s i sub =
  i + String.length sub <= String.length s
  && String.sub s i (String.length sub) = sub

(* A cell's name is the notebook's, then [cell_word], then its number. *)
let cell_word = ", cell "
let cell_name t i = Filename.basename t.file ^ cell_word ^ string_of_int i

(* The runner counts each cell's lines from 1. The cells' lines are found only
   for a text that names one. *)
let place t s =
  let starts =
    lazy
      (Array.of_list (List.map (fun (c : cell) -> c.loc.first_line) (cells t)))
  in
  let file = Filename.basename t.file in
  let prefix = "File \"" ^ file ^ cell_word in
  let n = String.length s in
  let b = Buffer.create n in
  (* [location i] reads [K", line N] or [K", lines N-M] at [i], and is the
     location it names in the file and where it ends. *)
  let location i =
    let ( let* ) = Option.bind in
    let* k, i = digits s i in
    let starts = Lazy.force starts in
    let* () = if k >= 1 && k <= Array.length starts then Some () else None in
    let by = starts.(k - 1) in
    let line = "\", line " and lines = "\", lines " in
    if starts_at s i line then
      let* l, j = digits s (i + String.length line) in
      Some
        ( Printf.sprintf "File \"%s\", line %d (cell %d, line %d)" file (l + by)
            k l,
          j )
    else if starts_at s i lines then
      let* l, j = digits s (i + String.length lines) in
      let* () = if starts_at s j "-" then Some () else None in
      let* m, j = digits s (j + 1) in
      Some
        ( Printf.sprintf "File \"%s\", lines %d-%d (cell %d, lines %d-%d)" file
            (l + by) (m + by) k l m,
          j )
    else None
  in
  let rec go i =
    if i >= n then ()
    else if starts_at s i prefix then (
      match location (i + String.length prefix) with
      | Some (placed, j) ->
          Buffer.add_string b placed;
          go j
      | None ->
          Buffer.add_char b s.[i];
          go (i + 1))
    else begin
      Buffer.add_char b s.[i];
      go (i + 1)
    end
  in
  go 0;
  Buffer.contents b

(* A location placed is stored text still: [place] changes only the name and the
   numbers of a location. *)
let placed t r =
  let output = function Text s -> Text (place t s) | o -> o in
  { outputs = List.map output r.outputs; error = Option.map (place t) r.error }

let stale t =
  match (t.slots, t.stamp) with
  | [], _ -> false
  | _, None -> true
  | _, Some st -> not (String.equal st.hex (stored_digest t))

let stamp_prefix = "<!-- quill "
let stamp_suffix = " -->"
let hex_length = 32
let stamp_line hex = stamp_prefix ^ hex ^ stamp_suffix

let stamp_hex s =
  let s = String.trim s in
  let p = String.length stamp_prefix in
  let is_stamp =
    String.length s = p + hex_length + String.length stamp_suffix
    && String.starts_with ~prefix:stamp_prefix s
    && String.ends_with ~suffix:stamp_suffix s
  in
  if not is_stamp then None
  else
    let hex = String.sub s p hex_length in
    if String.for_all is_hex hex then Some hex else None

(* Reading *)

type reader = {
  text : string;
  figure_prefix : string; (* [NAME.figures/], percent-encoded *)
  defs : Label.defs;
  nl : string;
  mutable labels : (string * Meta.t) list;
      (* Math fences' labels, latest first. *)
  mutable errors : error list;
}

(* Textlocs, as cmarkit 0.4.0 gives them with [~locs:true ~layout:true]: a
   block's first byte is its first byte after any indentation, and its last byte
   the last of its last line, before the line ending: a fenced block ends with
   its closing fence and the blanks after it, or with its last line when no
   fence closes it; an HTML block with its last line; a paragraph with its last
   character before trailing blanks. [first_line] and [last_line] pair a line
   number with the byte where the line starts. Blank lines between blocks are
   [Blank_line] blocks of their own, except that a list followed by two blank
   lines ends with the line ending of the first. A CRLF line ending counts as
   one, so byte columns stay on the line. *)
let loc_of_textloc l =
  let first_line, first_start = Textloc.first_line l in
  let last_line, last_start = Textloc.last_line l in
  let first = Textloc.first_byte l in
  if Textloc.is_empty l then
    {
      file = Textloc.file l;
      first_line;
      first = first - first_start;
      last_line = first_line;
      last = first - first_start;
    }
  else
    {
      file = Textloc.file l;
      first_line;
      first = first - first_start;
      last_line;
      last = Textloc.last_byte l + 1 - last_start;
    }

let loc_of_meta meta = loc_of_textloc (Meta.textloc meta)

let report r meta message =
  r.errors <- { loc = loc_of_meta meta; message } :: r.errors

let source r meta =
  let l = Meta.textloc meta in
  let first = Textloc.first_byte l in
  String.sub r.text first (Textloc.last_byte l - first + 1)

type fence =
  | Code
  | Cell_fence of {
      info : string node;
      attributes : string;
      fenced : Block.Code_block.fenced_layout;
    }
  | Island_fence of { attributes : string; info_meta : Meta.t }
  | Output_fence
  | Error_fence
  | Stray_attributes of Meta.t

(* An info string with a brace holds attributes, which only [ocaml] and a space
   may precede. *)
let fence_kind cb =
  match (Block.Code_block.layout cb, Block.Code_block.info_string cb) with
  | `Indented, _ | _, None -> Code
  | `Fenced _, Some ("output", _) -> Output_fence
  | `Fenced _, Some ("error", _) -> Error_fence
  | `Fenced fenced, Some ((info, meta) as node) -> (
      if not (String.contains info '{') then Code
      else
        match Block.Code_block.language_of_info_string info with
        | Some ("ocaml", rest) when String.starts_with ~prefix:"{" rest ->
            Cell_fence { info = node; attributes = rest; fenced }
        | Some ("html", rest) when String.starts_with ~prefix:"{" rest ->
            Island_fence { attributes = rest; info_meta = meta }
        | _ -> Stray_attributes meta)

let fence_text cb =
  String.concat ""
    (List.map (fun (l, _) -> l ^ "\n") (Block.Code_block.code cb))

let link_dest r l =
  match Inline.Link.reference_definition r.defs l with
  | Some (Link_definition.Def (ld, _)) ->
      Option.map fst (Link_definition.dest ld)
  | _ -> None

let in_figure_dir r dest =
  match dest with
  | Some d -> String.starts_with ~prefix:r.figure_prefix d
  | None -> false

(* The parser joins the lines of an image's text with spaces; a character
   reference can still hold a line break, which becomes a space too. *)
let alt_of_image l =
  let lines = Inline.to_plain_text ~break_on_soft:false (Inline.Link.text l) in
  let alt = String.concat " " (List.map (String.concat "") lines) in
  String.map (fun c -> if is_line_break c then ' ' else c) alt

(* [figure r l] is the figure the image [l] names, if its file name is a
   lowercase hex digest and a format. *)
let figure r l =
  let dest = Option.value ~default:"" (link_dest r l) in
  let dir = String.length r.figure_prefix in
  let name = String.sub dest dir (String.length dest - dir) in
  let ext_length = 4 in
  if String.length name <> hex_length + ext_length then None
  else
    let hex = String.sub name 0 hex_length in
    let format =
      match String.sub name hex_length ext_length with
      | ".svg" -> Some Svg
      | ".png" -> Some Png
      | _ -> None
    in
    match format with
    | Some format when String.for_all is_hex hex ->
        let digest = Digest.BLAKE128.of_hex hex in
        Some { digest; format; alt = alt_of_image l }
    | _ -> None

let err_data r =
  Printf.sprintf
    "a cell's data is [data](%sHEX.json), HEX the lowercase hex digest of its \
     bytes"
    r.figure_prefix

(* [data r l] is the digest of the data the link [l] names, if its text is
   [data] and its file name a lowercase hex digest and [.json]. *)
let data r l =
  let dest = Option.value ~default:"" (link_dest r l) in
  let dir = String.length r.figure_prefix in
  let name = String.sub dest dir (String.length dest - dir) in
  let ext = ".json" in
  let text = Inline.to_plain_text ~break_on_soft:false (Inline.Link.text l) in
  let hex = Filename.chop_suffix_opt ~suffix:ext name in
  match (text, hex) with
  | [ [ "data" ] ], Some hex
    when String.length hex = hex_length && String.for_all is_hex hex ->
      Some (Digest.BLAKE128.of_hex hex)
  | _ -> None

(* Checks *)

let allowed_schemes = [ "http"; "https"; "mailto" ]

(* [scheme d] is the lowercased scheme of the URI [d], if any: a letter, then
   letters, digits, [+], [-] or [.], before a colon. *)
let scheme d =
  let is_letter = function 'a' .. 'z' | 'A' .. 'Z' -> true | _ -> false in
  let is_scheme_char = function
    | 'a' .. 'z' | 'A' .. 'Z' | '0' .. '9' | '+' | '-' | '.' -> true
    | _ -> false
  in
  match String.index_opt d ':' with
  | None | Some 0 -> None
  | Some i ->
      let s = String.sub d 0 i in
      if is_letter s.[0] && String.for_all is_scheme_char s then
        Some (String.lowercase_ascii s)
      else None

(* A browser drops spaces and C0 controls around a URL, and tabs and newlines
   inside it, so that [java&#9;script:] reads as [javascript:]. *)
let is_blank_or_control c = c <= ' ' || c = '\x7f'

let check_dest r meta dest =
  match dest with
  | None -> ()
  | Some d when String.exists is_blank_or_control d ->
      report r meta
        "a destination holds no space or control character: percent-encode it, \
         as %20"
  | Some d -> (
      match scheme d with
      | Some s when not (List.mem s allowed_schemes) ->
          report r meta
            (Printf.sprintf
               "a link to %s: is rejected: link to http, https, mailto or a \
                relative path"
               s)
      | _ -> ())

(* A comment ends at its first [-->], which HTML reads overlapping the opening
   [<!--], as in [<!-->], and also at [--!>]. *)
let is_comment h =
  String.starts_with ~prefix:"<!--" h
  && find h "-->" 2 = Some (String.length h - 3)
  && Option.is_none (find h "--!>" 2)

let err_raw_html =
  "raw HTML is rejected: write Markdown, or a comment <!-- … -->"

(* quill's beta format marked cells and their outputs with comments whose text
   starts with quill: (a cell's id, the start of its outputs, the figures line),
   /quill: (the end of its outputs) or out: (each output). Accepted as comments,
   the old outputs between them would stay as the author's text beside new
   ones. *)
let beta_prefixes = [ "<!-- quill:"; "<!-- /quill:"; "<!-- out:" ]

let is_beta_marker h =
  List.exists (fun prefix -> String.starts_with ~prefix h) beta_prefixes

let err_beta_marker =
  "this is a marker of quill's beta format; see CHANGES.md under Quill for its \
   replacement"

let check_comment r h meta =
  if is_beta_marker h then report r meta err_beta_marker

let check_html_block r lines meta =
  let h = String.trim (String.concat "\n" (List.map fst lines)) in
  if Option.is_some (stamp_hex h) then
    report r meta "a quill stamp stands only on the file's last line"
  else if is_comment h then check_comment r h meta
  else if String.starts_with ~prefix:"<!--" h && Option.is_none (find h "-->" 2)
  then report r meta "this comment is never closed: end it with -->"
  else report r meta err_raw_html

(* Math *)

(* [backtick_run s i] is the length of the run of backticks at [i] in [s]. *)
let backtick_run s i =
  let rec go j = if j < String.length s && s.[j] = '`' then go (j + 1) else j in
  go i - i

(* [has_run s n] is [true] when [s] holds a run of exactly [n] backticks. *)
let has_run s n =
  let rec go i =
    if i >= String.length s then false
    else
      let k = backtick_run s i in
      if k = n then true else go (i + max k 1)
  in
  go 0

(* cmarkit reads [$`…`$] as a math span whose text is the code span between the
   dollars. The code span's text drops one space at each end when both ends have
   one and it is not all spaces. *)
let inline_math m =
  if Inline.Math_span.display m then None
  else
    let s = Inline.Math_span.tex m in
    let n = String.length s in
    let run = backtick_run s 0 in
    let closing =
      let rec go j = if j > 0 && s.[j - 1] = '`' then go (j - 1) else j in
      n - go n
    in
    if run = 0 || run = n || closing <> run then None
    else
      let code = String.sub s run (n - (2 * run)) in
      let k = String.length code in
      if has_run code run then None
      else if
        k >= 2
        && code.[0] = ' '
        && code.[k - 1] = ' '
        && not (String.for_all (fun c -> c = ' ') code)
      then Some (String.sub code 1 (k - 2))
      else Some code

let err_dollar =
  "GitHub reads $…$ apart from quill: write math as $`…`$, and a dollar as \\$"

(* Bare dollars *)

(* [run s c i stop] is the length of the run of [c] at [i], before [stop]. *)
let run s c i stop =
  let rec go j = if j < stop && s.[j] = c then go (j + 1) else j in
  go i - i

(* [after_backticks s i stop] is the byte after the code span whose backticks
   start at [i], or after the backticks when no run of as many closes them. *)
let after_backticks s i stop =
  let n = run s '`' i stop in
  let rec close j =
    if j >= stop then i + n
    else if s.[j] = '`' then
      let k = run s '`' j stop in
      if k = n then j + k else close (j + k)
    else close (j + 1)
  in
  close (i + n)

(* [quill_math_end s i stop] is the byte after [$`…`$] at [i], if it is. *)
let quill_math_end s i stop =
  if i + 1 >= stop || s.[i + 1] <> '`' then None
  else
    let n = run s '`' (i + 1) stop in
    let e = after_backticks s (i + 1) stop in
    if e > i + 1 + n && e < stop && s.[e] = '$' then Some (e + 1) else None

let is_space_or_break c = is_blank c || is_line_break c

(* [bare_math s first stop] is the spans of [s] between [first] and [stop] that
   GitHub may draw as math, as [(first, last)] byte ranges: a run of one or two
   dollars that a character other than a space follows, up to the next run of
   dollars that such a character precedes; and a run of two that a line break
   follows, GitHub's displayed math, up to the next run of dollars. Escaped
   dollars, those in code spans and in [$`…`$], and runs of three or more are
   text. *)
let bare_math s first stop =
  let rec closer ~display j =
    if j >= stop then None
    else
      match s.[j] with
      | '\\' -> closer ~display (j + 2)
      | '`' -> closer ~display (after_backticks s j stop)
      | '$' ->
          let k = run s '$' j stop in
          if display || not (is_space_or_break s.[j - 1]) then Some (j + k)
          else closer ~display (j + k)
      | _ -> closer ~display (j + 1)
  in
  (* [opening i n] is whether the run of [n] dollars at [i] opens math, and
     whether as displayed math. *)
  let opening i n =
    if n > 2 || i + n >= stop then None
    else if n = 2 && is_line_break s.[i + n] then Some true
    else if is_space_or_break s.[i + n] then None
    else Some false
  in
  let rec scan i spans =
    if i >= stop then List.rev spans
    else
      match s.[i] with
      | '\\' -> scan (i + 2) spans
      | '`' -> scan (after_backticks s i stop) spans
      | '$' -> (
          match quill_math_end s i stop with
          | Some e -> scan e spans
          | None -> (
              let n = run s '$' i stop in
              match opening i n with
              | None -> scan (i + n) spans
              | Some display -> (
                  match closer ~display (i + n) with
                  | Some last -> scan last ((i, last) :: spans)
                  | None -> scan (i + n) spans)))
      | _ -> scan (i + 1) spans
  in
  scan first []

(* [table_cells s first stop] is the byte ranges of the cells of the table rows
   between [first] and [stop]: each line cut at its unescaped pipes. *)
let table_cells s first stop =
  let rec go i start acc =
    if i >= stop then List.rev ((start, stop) :: acc)
    else
      match s.[i] with
      | '\\' -> go (i + 2) start acc
      | '|' -> go (i + 1) (i + 1) ((start, i) :: acc)
      | c when is_line_break c -> go (i + 1) (i + 1) ((start, i) :: acc)
      | _ -> go (i + 1) start acc
  in
  go first first []

(* [line_of s i] is the number of the line that holds byte [i], from 1. *)
let line_of s i =
  let rec go j line =
    if j >= i then line
    else
      match newline_at s j with
      | Some nl -> go (j + String.length nl) (line + 1)
      | None -> go (j + 1) line
  in
  go 0 1

(* [byte_range meta] is the bytes [meta] spans, if it has a location. *)
let byte_range meta =
  let l = Meta.textloc meta in
  if Textloc.is_none l then None
  else Some (Textloc.first_byte l, Textloc.last_byte l + 1)

(* [no_math b] is the byte ranges of the block [b] where GitHub reads no math:
   the destinations and titles of links and images, after their text, autolinks,
   and raw HTML. *)
let no_math b =
  let inline f acc = function
    | Inline.Autolink (_, meta) | Inline.Raw_html (_, meta) ->
        Folder.ret (Option.to_list (byte_range meta) @ acc)
    | Inline.Link (l, meta) | Inline.Image (l, meta) ->
        let text = Inline.Link.text l in
        let tail =
          match (byte_range meta, byte_range (Inline.meta text)) with
          | Some (_, stop), Some (_, text_stop) -> Some (text_stop, stop)
          | whole, _ -> whole
        in
        Folder.ret (Folder.fold_inline f (Option.to_list tail @ acc) text)
    | _ -> Folder.default
  in
  Folder.fold_block (Folder.make ~inline ()) [] b

(* [without ranges holes] is [ranges] less the byte ranges [holes]. *)
let without ranges holes =
  let cut (first, stop) (hole_first, hole_stop) =
    if hole_stop <= first || hole_first >= stop then [ (first, stop) ]
    else
      List.filter
        (fun (a, b) -> a < b)
        [ (first, hole_first); (hole_stop, stop) ]
  in
  List.fold_left
    (fun ranges hole -> List.concat_map (fun r -> cut r hole) ranges)
    ranges holes

let check_bare_dollars r b meta ~table =
  let l = Meta.textloc meta in
  let first = Textloc.first_byte l and stop = Textloc.last_byte l + 1 in
  let ranges =
    if table then table_cells r.text first stop else [ (first, stop) ]
  in
  let ranges = without ranges (no_math b) in
  let report_span (first, last) =
    let loc =
      {
        file = Textloc.file l;
        first_line = line_of r.text first;
        first = first - line_start r.text first;
        last_line = line_of r.text (last - 1);
        last = last - line_start r.text (last - 1);
      }
    in
    r.errors <- { loc; message = err_dollar } :: r.errors
  in
  List.iter
    (fun (first, stop) -> List.iter report_span (bare_math r.text first stop))
    ranges

(* A math fence's info string is [math], or [math] and a label in braces. *)
let label_of_info info =
  match Block.Code_block.language_of_info_string info with
  | Some ("math", "") -> Ok None
  | Some ("math", rest) ->
      let n = String.length rest in
      if n >= 3 && rest.[0] = '{' && rest.[1] = '#' && rest.[n - 1] = '}' then
        let id = String.sub rest 2 (n - 3) in
        if id <> "" && is_id id then Ok (Some id) else Error err_id
      else
        Error "a math fence takes only a label after a space: ```math {#eq-x}"
  | _ -> Ok None

let math_label cb =
  match Block.Code_block.info_string cb with
  | None -> None
  | Some (info, _) -> Option.join (Result.to_option (label_of_info info))

let check_math_fence r cb meta =
  match Block.Code_block.info_string cb with
  | None -> ()
  | Some (info, info_meta) -> (
      match label_of_info info with
      | Ok None -> ()
      | Ok (Some id) -> r.labels <- (id, info_meta) :: r.labels
      | Error message ->
          report r (if Meta.is_none info_meta then meta else info_meta) message)

let err_island_place =
  "an island stands at top level, directly after a captioned cell, whose \
   figure is its still"

let check_fence r cb meta =
  match fence_kind cb with
  | Code -> ()
  | Cell_fence _ ->
      report r meta
        "a cell stands at top level, outside lists, quotes and footnotes"
  | Island_fence _ -> report r meta err_island_place
  | Stray_attributes meta ->
      report r meta
        "only ocaml and html take attributes, after a space: ocaml {.run …}, \
         html {.island}"
  | Output_fence ->
      report r meta
        "an output fence stands only after a cell, separated by a blank line"
  | Error_fence ->
      report r meta
        "an error fence stands only after a cell, separated by a blank line"

(* A paragraph line that holds only [:::] is a text inline between breaks whose
   bytes are [:::]; an escaped [\:::] has the same text. *)
let check_colons r inline =
  let inlines =
    match Inline.normalize inline with
    | Inline.Inlines (is, _) -> is
    | i -> [ i ]
  in
  let is_break = function Inline.Break _ -> true | _ -> false in
  let rec loop after_break = function
    | [] -> ()
    | i :: rest ->
        let before_break =
          match rest with [] -> true | next :: _ -> is_break next
        in
        (match i with
        | Inline.Text (":::", meta)
          when after_break && before_break && String.equal (source r meta) ":::"
          ->
            report r meta
              "a line of ::: is reserved for containers: write \\::: for the \
               text"
        | _ -> ());
        loop (is_break i) rest
  in
  loop true inlines

let check_image r l meta =
  let dest = link_dest r l in
  check_dest r meta dest;
  if in_figure_dir r dest then
    report r meta
      (Printf.sprintf
         "a figure of %s stands only after a cell, separated by a blank line"
         r.figure_prefix)

let check_link r l meta =
  let dest = link_dest r l in
  check_dest r meta dest;
  if in_figure_dir r dest then
    report r meta
      (Printf.sprintf
         "a link to %s stands only after a cell, as its data, separated by a \
          blank line"
         r.figure_prefix)

let check_raw_html r h meta =
  let h = String.concat "\n" (List.map Block_line.tight_to_string h) in
  if is_comment h then check_comment r h meta else report r meta err_raw_html

let checker r =
  let block _ () b =
    (match b with
    | Block.Code_block (cb, meta) -> check_fence r cb meta
    | Block.Ext_math_block (cb, meta) -> check_math_fence r cb meta
    | Block.Html_block (lines, meta) -> check_html_block r lines meta
    | Block.Paragraph (p, meta) ->
        check_colons r (Block.Paragraph.inline p);
        check_bare_dollars r b meta ~table:false
    | Block.Heading (_, meta) -> check_bare_dollars r b meta ~table:false
    | Block.Ext_table (_, meta) -> check_bare_dollars r b meta ~table:true
    | _ -> ());
    Folder.default
  in
  let inline _ () i =
    (match i with
    | Inline.Link (l, meta) -> check_link r l meta
    | Inline.Image (l, meta) -> check_image r l meta
    | Inline.Autolink (a, meta) when not (Inline.Autolink.is_email a) ->
        check_dest r meta (Some (fst (Inline.Autolink.link a)))
    | Inline.Raw_html (h, meta) -> check_raw_html r h meta
    | _ -> ());
    Folder.default
  in
  Folder.make ~block ~inline ()

(* A top-level fence without its closing line runs to the end of the file; a
   nested one ends with its container. *)
let check_closed r b =
  match b with
  | Block.Code_block (cb, meta) | Block.Ext_math_block (cb, meta) -> (
      match Block.Code_block.layout cb with
      | `Fenced { closing_fence = None; opening_fence = fence, _; _ } ->
          report r meta
            (Printf.sprintf "this fence is never closed: end it with %s" fence)
      | _ -> ())
  | _ -> ()

(* [unique taken id] is [id], or the first of [id-1], [id-2], … not in [taken],
   as GitHub names the anchors of headings with one text. *)
let unique taken id =
  let rec loop n =
    let candidate = Printf.sprintf "%s-%d" id n in
    if List.mem candidate taken then loop (n + 1) else candidate
  in
  if List.mem id taken then loop 1 else id

(* [find a n u] is the index of the record, of [n] ints from the first, of the
   sorted array of records [a] whose first int is the greatest at or below [u],
   or [-1]. *)
let find a n u =
  let rec go lo hi =
    if lo > hi then hi
    else
      let mid = (lo + hi) / 2 in
      if a.(mid * n) <= u then go (mid + 1) hi else go lo (mid - 1)
  in
  go 0 ((Array.length a / n) - 1)

let is_kept u =
  let i = find Slug_data.kept 2 u in
  i >= 0 && u <= Slug_data.kept.((2 * i) + 1)

(* [lower u] is the lowercase of [u], in UTF-8. *)
let lower u =
  match List.assoc_opt u (Array.to_list Slug_data.lower_long) with
  | Some l -> l
  | None ->
      let r = Slug_data.lower and i = find Slug_data.lower 4 u in
      let maps =
        i >= 0
        && u <= r.((4 * i) + 1)
        && (u - r.(4 * i)) mod r.((4 * i) + 2) = 0
      in
      let l = if maps then u + r.((4 * i) + 3) else u in
      let b = Buffer.create 4 in
      Buffer.add_utf_8_uchar b (Uchar.of_int l);
      Buffer.contents b

(* [slug s] is GitHub's anchor for a heading whose text is [s]: [s] in
   lowercase, without the characters other than letters, marks, numbers, spaces,
   [-] and [_], each space a [-]. Bytes that are not UTF-8 are dropped. *)
let slug s =
  let b = Buffer.create (String.length s) in
  let keep d =
    let u = Uchar.to_int (Uchar.utf_decode_uchar d) in
    if u = Char.code ' ' then Buffer.add_char b '-'
    else if u = Char.code '-' || u = Char.code '_' || is_kept u then
      Buffer.add_utf_8_uchar b (Uchar.of_int u)
  in
  let rec each s i f =
    if i < String.length s then begin
      let d = String.get_utf_8_uchar s i in
      if Uchar.utf_decode_is_valid d then f d;
      each s (i + Uchar.utf_decode_length d) f
    end
  in
  each s 0 (fun d ->
      let l = lower (Uchar.to_int (Uchar.utf_decode_uchar d)) in
      each l 0 keep);
  Buffer.contents b

(* A heading's text is its plain text without its line breaks, as a page gives
   it. *)
let heading_text h =
  let lines =
    Inline.to_plain_text ~break_on_soft:true (Block.Heading.inline h)
  in
  String.concat "" (List.map (String.concat "") lines)

(* [with_anchors b] is [b] with each heading's id its anchor, and the anchors in
   document order. *)
let with_anchors b =
  let anchors = ref [] in
  let block _ = function
    | Block.Heading (h, meta) ->
        let anchor = unique !anchors (slug (heading_text h)) in
        anchors := anchor :: !anchors;
        let h =
          Block.Heading.make ~id:(`Id anchor) ~layout:(Block.Heading.layout h)
            ~level:(Block.Heading.level h) (Block.Heading.inline h)
        in
        Mapper.ret (Block.Heading (h, meta))
    | _ -> Mapper.default
  in
  let b = Mapper.map_block (Mapper.make ~block ()) b in
  (Option.value ~default:Block.empty b, List.rev !anchors)

(* cmarkit 0.4.0, keeping the layout as [of_string] asks it to, reads a table's
   delimiter row only when its cells hold no blanks, [|---|]: a row [| --- |]
   stays data, and the row above it is no header. [delimiter c] is the separator
   the cell [c] spells, if it does, as cmarkit reads [|---|]. *)
let delimiter = function
  | Inline.Text (s, meta), _ ->
      let n = String.length s in
      let left = n > 0 && s.[0] = ':' and right = n > 1 && s.[n - 1] = ':' in
      let first = Bool.to_int left in
      let dashes = String.sub s first (n - first - Bool.to_int right) in
      if dashes = "" || not (String.for_all (Char.equal '-') dashes) then None
      else
        let align =
          match (left, right) with
          | false, false -> None
          | true, true -> Some `Center
          | true, false -> Some `Left
          | false, true -> Some `Right
        in
        Some ((align, String.length dashes), meta)
  | _ -> None

(* [sep_text s] is the cell that spells the separator [s]. *)
let sep_text ((align, dashes), meta) =
  let l, r =
    match align with
    | None -> ("", "")
    | Some `Left -> (":", "")
    | Some `Right -> ("", ":")
    | Some `Center -> (":", ":")
  in
  (Inline.Text (l ^ String.make dashes '-' ^ r, meta), ("", ""))

let row_cells = function
  | `Header cells | `Data cells -> cells
  | `Sep seps -> List.map sep_text seps

let row_seps row =
  let ds = List.map delimiter (row_cells row) in
  if ds <> [] && List.for_all Option.is_some ds then
    Some (List.filter_map Fun.id ds)
  else None

(* [with_delimiters b] is [b] with its tables' rows read as GitHub reads them: a
   table's second row is its delimiter row if its cells spell separators, and
   then its first row is its header; every other row is data. *)
let with_delimiters b =
  let data ((row, meta), blanks) = ((`Data (row_cells row), meta), blanks) in
  let rows = function
    | ((first, m0), b0) :: (((second, m1), b1) :: rest as after) -> (
        match row_seps second with
        | Some seps ->
            ((`Header (row_cells first), m0), b0)
            :: ((`Sep seps, m1), b1)
            :: List.map data rest
        | None -> data ((first, m0), b0) :: List.map data after)
    | rows -> List.map data rows
  in
  let block _ = function
    | Block.Ext_table (t, meta) ->
        let indent = Block.Table.indent t in
        let t = Block.Table.make ~indent (rows (Block.Table.rows t)) in
        Mapper.ret (Block.Ext_table (t, meta))
    | _ -> Mapper.default
  in
  Option.value ~default:Block.empty (Mapper.map_block (Mapper.make ~block ()) b)

(* A cell's id names its figure's anchor and a math fence's label its
   equation's, so no other cell, equation or heading takes it. *)
let check_ids r headings slots =
  let check seen (id, meta) =
    if List.mem id seen then
      report r meta
        (Printf.sprintf "the id %s is taken by an earlier cell or equation" id)
    else if List.mem id headings then
      report r meta (Printf.sprintf "the id %s is a heading's anchor" id);
    id :: seen
  in
  let ids =
    List.filter_map
      (fun ((s : slot), meta) -> Option.map (fun id -> (id, meta)) s.cell.id)
      slots
  in
  let by_position (_, m0) (_, m1) =
    Int.compare
      (Textloc.first_byte (Meta.textloc m0))
      (Textloc.first_byte (Meta.textloc m1))
  in
  let ids = List.stable_sort by_position (ids @ r.labels) in
  ignore (List.fold_left check [] ids)

(* Cells and regions *)

type region_part =
  | Text_part of string
  | Error_part of string
  | Figure_part of Inline.Link.t
  | Data_part of Inline.Link.t

let region_part r b =
  match b with
  | Block.Code_block (cb, meta) -> (
      match fence_kind cb with
      | Output_fence -> Some (Text_part (fence_text cb), meta)
      | Error_fence -> Some (Error_part (fence_text cb), meta)
      | _ -> None)
  | Block.Paragraph (p, meta) -> (
      match Inline.normalize (Block.Paragraph.inline p) with
      | Inline.Image (l, _) when in_figure_dir r (link_dest r l) ->
          Some (Figure_part l, meta)
      | Inline.Link (l, _) when in_figure_dir r (link_dest r l) ->
          Some (Data_part l, meta)
      | _ -> None)
  | _ -> None

let rec drop_blanks = function
  | Block.Blank_line _ :: bs -> drop_blanks bs
  | bs -> bs

(* [take_region r bs] splits [bs], the blocks after a cell, into the parts of
   the cell's region, each after a blank line, and the blocks after. *)
let take_region r bs =
  let rec loop parts bs =
    let part, rest =
      match bs with
      | Block.Blank_line _ :: _ -> (
          match drop_blanks bs with
          | b :: rest -> (region_part r b, rest)
          | [] -> (None, []))
      | _ -> (None, bs)
    in
    match part with
    | Some p -> loop (p :: parts) rest
    | None -> (List.rev parts, bs)
  in
  loop [] bs

let read_region r parts =
  let err_name =
    Printf.sprintf
      "a figure is named %sHEX.svg or %sHEX.png, HEX the lowercase hex digest \
       of its bytes"
      r.figure_prefix r.figure_prefix
  in
  let rec loop outputs = function
    | [] -> { outputs = List.rev outputs; error = None }
    | [ (Error_part e, meta) ] -> (
        match text e with
        | Some e -> { outputs = List.rev outputs; error = Some e }
        | None ->
            report r meta "an error fence holds at least one line";
            loop outputs [])
    | (Error_part _, meta) :: rest ->
        report r meta "an error fence is the last block of its region";
        loop outputs rest
    | (Text_part s, meta) :: rest -> (
        match text s with
        | Some s -> loop (Text s :: outputs) rest
        | None ->
            report r meta "an output fence holds at least one line";
            loop outputs rest)
    | (Figure_part l, meta) :: rest -> (
        match figure r l with
        | Some f -> loop (Figure f :: outputs) rest
        | None ->
            report r meta err_name;
            loop outputs rest)
    | (Data_part l, meta) :: rest -> (
        match data r l with
        | Some d -> loop (Data d :: outputs) rest
        | None ->
            report r meta (err_data r);
            loop outputs rest)
  in
  loop [] parts

(* [cell_loc r l] is the location of the opening fence's line of the block at
   [l]. *)
let cell_loc r l =
  let line, start = Textloc.first_line l in
  let first = Textloc.first_byte l in
  let last = line_end r.text first in
  {
    file = Textloc.file l;
    first_line = line;
    first = first - start;
    last_line = line;
    last = last - start;
  }

(* [code r fenced l] is where the source of the cell at [l], under the fence
   [fenced], is in the file. A cell's fence is closed: an open one is an
   error. *)
let code r (fenced : Block.Code_block.fenced_layout) l =
  let opening_end = line_end r.text (Textloc.first_byte l) in
  let code_nl = Option.value ~default:r.nl (newline_at r.text opening_end) in
  {
    code_first = opening_end + String.length code_nl;
    code_last = line_start r.text (Textloc.last_byte l);
    pad = String.make fenced.indent ' ';
    fence = fst fenced.opening_fence;
    code_nl;
  }

let read_cell r cb fenced meta (info, info_meta) attributes parts =
  let region = read_region r parts in
  match parse_attributes attributes with
  | Error message ->
      report r info_meta message;
      None
  | Ok a ->
      let l = Meta.textloc meta in
      let cell =
        {
          loc = cell_loc r l;
          source = fence_text cb;
          fails = a.fails;
          hide = a.hide;
          states = a.states;
          id = a.id;
          caption = a.caption;
          region;
        }
      in
      let first = line_end r.text (Textloc.last_byte l) in
      let last_l, last =
        match List.rev parts with
        | [] -> (l, first)
        | (_, m) :: _ ->
            let last_l = Meta.textloc m in
            (last_l, line_end r.text (Textloc.last_byte last_l))
      in
      let nl = Option.value ~default:r.nl (newline_at r.text first) in
      let block = Cell (cell, Meta.make ~textloc:(Textloc.span l last_l) ()) in
      Some
        ( { cell; info; first; last; nl; code = code r fenced l },
          info_meta,
          block )

(* [read_island r cb meta info_meta attributes after] is the island of the fence
   [cb], whose braces [attributes] are at [info_meta], that follows the cell
   [after], given as its index and itself, when it follows one. Errors in its
   HTML are at their line. *)
let read_island r cb meta info_meta attributes after =
  let fence_loc = loc_of_meta meta in
  let source = fence_text cb in
  (* [position i] is the line and column of the byte [i] of [source]. *)
  let position i =
    let line = ref (fence_loc.first_line + 1) and start = ref 0 in
    String.iteri
      (fun j c ->
        if j < i && c = '\n' then begin
          incr line;
          start := j + 1
        end)
      source;
    (!line, i - !start)
  in
  let at (first, last) message =
    let first_line, first = position first
    and last_line, last = position last in
    let loc = { file = fence_loc.file; first_line; first; last_line; last } in
    r.errors <- { loc; message } :: r.errors
  in
  match (island_attributes attributes, after) with
  | Error message, _ ->
      report r info_meta message;
      None
  | Ok _, None ->
      report r meta err_island_place;
      None
  | Ok _, Some (_, (c : cell)) when Option.is_none c.caption ->
      report r meta err_island_place;
      None
  | Ok hide, Some (cell, _) -> (
      match html_parts source with
      | Error (span, message) ->
          at span message;
          None
      | Ok parts ->
          let l = Meta.textloc meta in
          Some { loc = cell_loc r l; source; hide; cell; parts })

(* [read_blocks r bs] is the top-level blocks [bs] with each cell and its region
   as one [Cell] block, and the cells' slots with the meta of their info
   strings. *)
let read_blocks r bs =
  let folder = checker r in
  let islands = ref [] in
  let rec loop blocks slots = function
    | [] -> (List.rev blocks, List.rev slots, List.rev !islands)
    | b :: rest -> (
        match b with
        | Block.Code_block (cb, meta) -> (
            match fence_kind cb with
            | Cell_fence { info; attributes; fenced } -> (
                let parts, rest = take_region r rest in
                match read_cell r cb fenced meta info attributes parts with
                | Some (slot, info_meta, cell) ->
                    loop (cell :: blocks) ((slot, info_meta) :: slots) rest
                | None -> loop (b :: blocks) slots rest)
            | Island_fence { attributes; info_meta } -> (
                let after =
                  match drop_blanks blocks with
                  | Cell (c, _) :: _ -> Some (List.length slots - 1, c)
                  | _ -> None
                in
                match read_island r cb meta info_meta attributes after with
                | Some island ->
                    islands := island :: !islands;
                    loop (Island (island, meta) :: blocks) slots rest
                | None -> loop (b :: blocks) slots rest)
            | _ -> other blocks slots b rest)
        | _ -> other blocks slots b rest)
  and other blocks slots b rest =
    Folder.fold_block folder () b;
    loop (b :: blocks) slots rest
  in
  loop [] [] bs

(* [split_stamp r bs] is the top-level blocks [bs] without the stamp, their last
   block other than blank lines, and the stamp. *)
let split_stamp r bs =
  let rec split after = function
    | (Block.Blank_line _ as b) :: rev -> split (b :: after) rev
    | Block.Html_block ([ (line, _) ], meta) :: rev_before -> (
        match stamp_hex line with
        | None -> (bs, None)
        | Some hex ->
            let first = Textloc.first_byte (Meta.textloc meta) in
            let last = line_end r.text first in
            let prev =
              match drop_blanks rev_before with
              | [] -> 0
              | b :: _ ->
                  let last = Textloc.last_byte (Meta.textloc (Block.meta b)) in
                  line_end r.text (before_line_breaks r.text last)
            in
            (List.rev_append rev_before after, Some { hex; first; last; prev }))
    | _ -> (bs, None)
  in
  split [] (List.rev bs)

let of_string ~file s =
  let name =
    match Filename.chop_suffix_opt ~suffix:".md" (Filename.basename file) with
    | Some name -> name
    | None ->
        invalid_arg
          (Printf.sprintf "Quill_doc.of_string: %S does not end with .md" file)
  in
  let figure_dir = name ^ ".figures" in
  let doc = Doc.of_string ~file ~locs:true ~layout:true ~strict:false s in
  let r =
    {
      text = s;
      figure_prefix = percent_encode figure_dir ^ "/";
      defs = Doc.defs doc;
      nl = Doc.nl doc;
      labels = [];
      errors = [];
    }
  in
  let root, anchors = with_anchors (with_delimiters (Doc.block doc)) in
  let bs = match root with Block.Blocks (bs, _) -> bs | b -> [ b ] in
  List.iter (check_closed r) bs;
  let bs, stamp = split_stamp r bs in
  let bs, slots, islands = read_blocks r bs in
  check_ids r anchors slots;
  match r.errors with
  | [] ->
      let block = Block.Blocks (bs, Block.meta root) in
      let doc = Doc.make ~nl:r.nl ~defs:r.defs block in
      let slots = List.map fst slots in
      Ok { file; figure_dir; text = s; doc; slots; islands; stamp; nl = r.nl }
  | errors -> Error (List.stable_sort compare_error (List.rev errors))

(* Writing *)

let fence nl info text =
  let ticks = String.make (max 3 (longest_backtick_run text + 1)) '`' in
  let body = String.concat nl (String.split_on_char '\n' text) in
  ticks ^ info ^ nl ^ body ^ ticks

let escape ~is_special s =
  let b = Buffer.create (String.length s) in
  let add c =
    if is_special c then Buffer.add_char b '\\';
    Buffer.add_char b c
  in
  String.iter add s;
  Buffer.contents b

(* The parser drops the blanks that start an image's text, so they are written
   as character references. The characters escaped are those that start Markdown
   inside an image's text: escapes, code spans, emphasis, links, autolinks and
   raw HTML, character references, strikethrough and math. *)
let alt_markdown alt =
  let n = String.length alt in
  let rec lead i = if i < n && is_blank alt.[i] then lead (i + 1) else i in
  let k = lead 0 in
  let refs =
    String.concat ""
      (List.init k (fun i -> Printf.sprintf "&#%d;" (Char.code alt.[i])))
  in
  let is_special c = String.contains "\\`*_[]<&~$" c in
  refs ^ escape ~is_special (String.sub alt k (n - k))

let image t f =
  let dest = percent_encode t.figure_dir ^ "/" ^ figure_name f in
  "![" ^ alt_markdown f.alt ^ "](" ^ dest ^ ")"

let render_region t nl r =
  let b = Buffer.create 256 in
  let block s =
    Buffer.add_string b nl;
    Buffer.add_string b nl;
    Buffer.add_string b s
  in
  let output = function
    | Text s -> block (fence nl "output" s)
    | Figure f -> block (image t f)
    | Data d ->
        block ("[data](" ^ percent_encode t.figure_dir ^ "/" ^ data_name d ^ ")")
  in
  List.iter output r.outputs;
  Option.iter (fun e -> block (fence nl "error" e)) r.error;
  Buffer.contents b

(* [line_follows s i] is [true] iff a line that is not blank follows the line
   ending at [i]. *)
let line_follows s i =
  match newline_at s i with
  | None -> false
  | Some nl ->
      let start = i + String.length nl in
      let stop = line_end s start in
      let rec blank j = j >= stop || (is_blank s.[j] && blank (j + 1)) in
      not (blank start)

(* [region_edit t slot r] is the bytes of [r] in [slot], and the edit that puts
   them there. A new region gets a blank line before a following line of text,
   which would otherwise continue its last block or end the region. *)
let region_edit (t : t) (slot : slot) r =
  if equal_region r slot.cell.region then
    let bytes = region_bytes t slot in
    (bytes, (~first:slot.first, ~last:slot.last, ~bytes))
  else
    let region = render_region t slot.nl r in
    let follows = region <> "" && line_follows t.text slot.last in
    let bytes = if follows then region ^ slot.nl else region in
    (region, (~first:slot.first, ~last:slot.last, ~bytes))

let stamp_edit (t : t) hex =
  let n = String.length t.text in
  match (t.slots, t.stamp) with
  | [], None -> []
  | [], Some st -> [ (~first:st.prev, ~last:st.last, ~bytes:"") ]
  | _, Some st -> [ (~first:st.first, ~last:st.last, ~bytes:(stamp_line hex)) ]
  | _, None ->
      let ends_with_newline = n > 0 && is_line_break t.text.[n - 1] in
      let bytes =
        if ends_with_newline then t.nl ^ stamp_line hex ^ t.nl
        else t.nl ^ t.nl ^ stamp_line hex
      in
      [ (~first:n, ~last:n, ~bytes) ]

(* [splice s edits] replaces in [s] the bytes \[[first];[last]\) of each edit
   with its bytes. The edits are sorted and disjoint. *)
let splice s edits =
  let b = Buffer.create (String.length s) in
  let add pos (~first, ~last, ~bytes) =
    Buffer.add_substring b s pos (first - pos);
    Buffer.add_string b bytes;
    last
  in
  let pos = List.fold_left add 0 edits in
  Buffer.add_substring b s pos (String.length s - pos);
  Buffer.contents b

(* Sources *)

(* [source_lines s] is the lines of the source [s], each without its newline. *)
let source_lines s =
  match List.rev (String.split_on_char '\n' s) with
  | "" :: rev -> List.rev rev
  | rev -> List.rev rev

(* [written code l] is the line [l] of a source as the file holds it. *)
let written code l = if l = "" then "" else code.pad ^ l

(* [closes code l] holds when the line [l] of the file closes the fence: up to
   three spaces, at least as many of the fence's character, then blanks. *)
let closes code l =
  let n = String.length l in
  let rec skip p i = if i < n && p l.[i] then skip p (i + 1) else i in
  let start = min (skip (( = ) ' ') 0) 3 in
  let stop = skip (( = ) code.fence.[0]) start in
  stop - start >= String.length code.fence && skip is_blank stop = n

(* [reads_as cells t] holds when the cells of [t] are [cells]. Locations move
   with the lines. *)
let reads_as expected t =
  List.equal
    (fun (a : cell) (b : cell) -> { a with loc = b.loc } = b)
    expected (cells t)

(* [as_fence b] is [b], an island as the fence it was read from. *)
let as_fence = function
  | Island (i, meta) ->
      let info = if i.hide then "html {.island .hide}" else "html {.island}" in
      let lines =
        match List.rev (String.split_on_char '\n' i.source) with
        | "" :: rev -> List.rev rev
        | rev -> List.rev rev
      in
      Block.Code_block
        ( Block.Code_block.make ~info_string:(info, Meta.none)
            (List.map (fun l -> (l, Meta.none)) lines),
          meta )
  | b -> b

(* [prose_html t] is the HTML of [t]'s blocks other than its cells: what a
   reader sees of them, locations and layout aside. *)
let prose_html t =
  let keep = function Cell _ | Block.Blank_line _ -> false | _ -> true in
  let bs =
    match Doc.block t.doc with Block.Blocks (bs, _) -> bs | b -> [ b ]
  in
  let block =
    Block.Blocks (List.map as_fence (List.filter keep bs), Meta.none)
  in
  Cmarkit_html.of_doc ~safe:false (Doc.make ~defs:(Doc.defs t.doc) block)

(* [spliced t edit cells] is [t] with [edit] spliced in, if it reads back with
   the cells [cells] and its other blocks as they were: removing a cell can join
   the blocks around it, and adding one can split them. *)
let spliced t edit expected =
  match of_string ~file:t.file (splice t.text [ edit ]) with
  | Ok t'
    when reads_as expected t' && String.equal (prose_html t) (prose_html t') ->
      Some t'
  | _ -> None

let slot_at name t i =
  match List.nth_opt t.slots i with
  | Some s when i >= 0 -> s
  | _ -> invalid_arg (Printf.sprintf "Quill_doc.%s: no cell of index %d" name i)

let cell_end t i = (slot_at "cell_end" t i).last

let with_source (t : t) i source =
  let slot = slot_at "with_source" t i in
  let error message = Error { loc = slot.cell.loc; message } in
  let lines = List.map (written slot.code) (source_lines source) in
  if String.equal source slot.cell.source then Ok t
  else if source <> "" && not (String.ends_with ~suffix:"\n" source) then
    error "the source's last line does not end with a newline"
  else if String.contains source '\r' then
    error
      "the source holds a carriage return, which Markdown reads as a newline"
  else
    match List.find_index (closes slot.code) lines with
    | Some k ->
        error
          (Printf.sprintf "line %d of the source closes the cell's fence, %s"
             (k + 1) slot.code.fence)
    | None -> (
        let bytes =
          String.concat "" (List.map (fun l -> l ^ slot.code.code_nl) lines)
        in
        let first = slot.code.code_first and last = slot.code.code_last in
        let expected =
          List.mapi
            (fun j (s : slot) ->
              if j = i then { s.cell with source } else s.cell)
            t.slots
        in
        match spliced t (~first, ~last, ~bytes) expected with
        | Some t' -> Ok t'
        | None -> error "the source does not read back as written")

let empty_cell loc =
  {
    loc;
    source = "";
    fails = false;
    hide = false;
    states = false;
    id = None;
    caption = None;
    region = { outputs = []; error = None };
  }

let empty_fence nl = "```ocaml {.run}" ^ nl ^ "```"

let with_cell_below (t : t) i =
  let slot = slot_at "with_cell_below" t i in
  let nl = slot.nl in
  let bytes = nl ^ nl ^ empty_fence nl in
  let expected =
    List.concat
      (List.mapi
         (fun j (s : slot) ->
           if j = i then [ s.cell; empty_cell s.cell.loc ] else [ s.cell ])
         t.slots)
  in
  match spliced t (~first:slot.last, ~last:slot.last, ~bytes) expected with
  | Some t' -> Ok t'
  | None ->
      Error
        { loc = slot.cell.loc; message = "a cell below this one does not read" }

(* [content_end t] is where the line of [t]'s last block ends, before the line
   breaks and the stamp after it. *)
let content_end (t : t) =
  match t.stamp with
  | Some s -> s.prev
  | None ->
      let n = ref (String.length t.text) in
      while !n > 0 && is_line_break t.text.[!n - 1] do
        decr n
      done;
      !n

(* A cell above another goes at the start of its opening fence's line, a blank
   line between them. A notebook without cells takes one at its end, and one
   with cells after its last block, a blank line between them. *)
let with_cell_above (t : t) i =
  let first, bytes, loc =
    match t.slots with
    | _ :: _ when i = List.length t.slots ->
        let last = List.nth t.slots (i - 1) in
        (content_end t, t.nl ^ t.nl ^ empty_fence t.nl, last.cell.loc)
    | [] when i = 0 ->
        let n = String.length t.text in
        let lead =
          if n = 0 then ""
          else if is_line_break t.text.[n - 1] then t.nl
          else t.nl ^ t.nl
        in
        let loc =
          { file = t.file; first_line = 1; first = 0; last_line = 1; last = 0 }
        in
        (n, lead ^ empty_fence t.nl ^ t.nl, loc)
    | _ ->
        let slot = slot_at "with_cell_above" t i in
        let opening =
          line_start t.text
            (slot.code.code_first - String.length slot.code.code_nl)
        in
        (opening, empty_fence slot.nl ^ slot.nl ^ slot.nl, slot.cell.loc)
  in
  let expected =
    let cells = List.map (fun s -> s.cell) t.slots in
    List.filteri (fun j _ -> j < i) cells
    @ (empty_cell loc :: List.filteri (fun j _ -> j >= i) cells)
  in
  match spliced t (~first, ~last:first, ~bytes) expected with
  | Some t' -> Ok t'
  | None -> Error { loc; message = "a cell above this one does not read" }

let with_cell_bytes (t : t) ~at s =
  if at < 0 || at > String.length t.text then
    invalid_arg (Printf.sprintf "Quill_doc.with_cell_bytes: no byte %d" at);
  let before = List.map (fun s -> s.cell) t.slots in
  let same (a : cell) (b : cell) = { a with loc = b.loc } = b in
  let without j l = List.filteri (fun k _ -> k <> j) l in
  let one_more after =
    List.length after = List.length before + 1
    && List.exists
         (fun j -> List.equal same before (without j after))
         (List.init (List.length after) Fun.id)
  in
  match
    of_string ~file:t.file (splice t.text [ (~first:at, ~last:at, ~bytes:s) ])
  with
  | Ok t'
    when one_more (cells t') && String.equal (prose_html t) (prose_html t') ->
      Ok t'
  | _ ->
      let loc =
        { file = t.file; first_line = 1; first = 0; last_line = 1; last = 0 }
      in
      Error
        {
          loc;
          message =
            Printf.sprintf
              "the bytes at %d do not read as one more cell with the other \
               blocks as they were"
              at;
        }

(* [content_end s p] is where the last line before the line starting at [p] that
   is not blank ends, if one is. *)
let rec content_end s p =
  if p = 0 then None
  else
    let crlf = p >= 2 && s.[p - 2] = '\r' && s.[p - 1] = '\n' in
    let stop = p - if crlf then 2 else 1 in
    let start = line_start s stop in
    let rec blank i = i >= stop || (is_blank s.[i] && blank (i + 1)) in
    if blank start then content_end s start else Some stop

(* A deleted cell takes the blank lines above it, so that the blank lines below
   it keep the blocks around it apart. A line of text right below it takes its
   place, and the blank lines above stay. *)
let without_cell (t : t) i =
  let slot = slot_at "without_cell" t i in
  let opening =
    line_start t.text (slot.code.code_first - String.length slot.code.code_nl)
  in
  let edit =
    match content_end t.text opening with
    | Some first when not (line_follows t.text slot.last) ->
        (~first, ~last:slot.last, ~bytes:"")
    | _ ->
        let nl = newline_at t.text slot.last in
        let last = slot.last + Option.fold ~none:0 ~some:String.length nl in
        (~first:opening, ~last, ~bytes:"")
  in
  let expected =
    List.filteri (fun j _ -> j <> i) (List.map (fun s -> s.cell) t.slots)
  in
  match spliced t edit expected with
  | Some t' -> Ok t'
  | None ->
      Error
        {
          loc = slot.cell.loc;
          message = "the text around this cell reads otherwise without it";
        }

(* An alternative text reads back as written when it is one line of valid UTF-8
   without U+0000, which the parser replaces. *)
let check_alt = function
  | Text _ | Data _ -> ()
  | Figure f ->
      if String.exists is_line_break f.alt then
        invalid_arg
          "Quill_doc.with_regions: a figure's alt text holds a newline";
      if String.contains f.alt '\x00' || not (String.is_valid_utf_8 f.alt) then
        invalid_arg
          "Quill_doc.with_regions: a figure's alt text is not valid UTF-8 \
           without U+0000"

let with_regions (t : t) rs =
  let cells = List.length t.slots and regions = List.length rs in
  if cells <> regions then
    invalid_arg
      (Printf.sprintf "Quill_doc.with_regions: %d regions for %d cells" regions
         cells);
  List.iter (fun r -> List.iter check_alt r.outputs) rs;
  let edits = List.map2 (region_edit t) t.slots rs in
  let pieces = List.map2 (fun s (region, _) -> (s, region)) t.slots edits in
  let hex = digest pieces in
  let text = splice t.text (List.map snd edits @ stamp_edit t hex) in
  (* The new bytes differ from the parsed ones only by regions and a stamp,
     written in the forms reading accepts. The inputs that reach them are
     checked or encoded: alt texts by [check_alt], the figure directory by
     [percent_encode]. *)
  match of_string ~file:t.file text with
  | Ok t -> t
  | Error _ -> assert false

(* Prose *)

(* [bounds name t k] is the bytes \[[first];[last]\) of the prose block [k]:
   from the end of the cell above, or the file's start, to the start of the
   opening fence's line of the cell below, or else to the end of the text before
   the stamp, or the file's end. *)
let bounds name t k =
  let n = List.length t.slots in
  if k < 0 || k > n then
    invalid_arg (Printf.sprintf "Quill_doc.%s: no block %d" name k);
  let first = if k = 0 then 0 else (List.nth t.slots (k - 1)).last in
  let last =
    if k < n then
      let s = List.nth t.slots k in
      line_start t.text (s.code.code_first - String.length s.code.code_nl)
    else
      match t.stamp with
      | Some s -> max first s.prev
      | None -> String.length t.text
  in
  (first, last)

let blank_span s first last =
  let rec go i = i >= last || (is_blank s.[i] && go (i + 1)) in
  go first

(* [content s first last] is where the text of the bytes \[[first];[last]\) of
   [s] starts and ends: the start of their first line that is not blank and the
   end of their last, or [None] when every line is blank. *)
let content s first last =
  let rec lines i found =
    if i >= last then found
    else
      let e = min last (line_end s i) in
      let found = if blank_span s i e then found else (i, e) :: found in
      match newline_at s e with
      | Some nl -> lines (e + String.length nl) found
      | None -> found
  in
  match lines first [] with
  | [] -> None
  | (_, last) :: _ as found -> Some (fst (List.hd (List.rev found)), last)

(* [unix_lines s] is [s] with each line ending a newline. *)
let unix_lines s =
  let n = String.length s in
  let b = Buffer.create n in
  let rec go i =
    if i < n then
      match newline_at s i with
      | Some nl ->
          Buffer.add_char b '\n';
          go (i + String.length nl)
      | None ->
          Buffer.add_char b s.[i];
          go (i + 1)
  in
  go 0;
  Buffer.contents b

let block_text t k =
  let first, last = bounds "prose" t k in
  match content t.text first last with
  | None -> ""
  | Some (c, d) -> unix_lines (String.sub t.text c (d - c))

let prose t = List.init (List.length t.slots + 1) (block_text t)

(* [trim_blank_lines s] is [s] without the blank lines that start and end it. *)
let trim_blank_lines s =
  let blank l = String.for_all is_blank l in
  let rec drop = function l :: ls when blank l -> drop ls | ls -> ls in
  let lines = String.split_on_char '\n' s in
  String.concat "\n" (List.rev (drop (List.rev (drop lines))))

(* [line_of s p] is the line, from 1, that holds the byte [p] of [s]. *)
let line_of s p =
  let rec go i line =
    if i >= p then line
    else
      match newline_at s i with
      | Some nl -> go (i + String.length nl) (line + 1)
      | None -> go (i + 1) line
  in
  go 0 1

(* [blocks_html t] is the HTML of each prose block of [t], read with the link
   definitions of the whole document. *)
let blocks_html t =
  let html group =
    let block = Block.Blocks (List.rev group, Meta.none) in
    Cmarkit_html.of_doc ~safe:false (Doc.make ~defs:(Doc.defs t.doc) block)
  in
  let rec go group acc = function
    | [] -> List.rev (html group :: acc)
    | Cell _ :: rest -> go [] (html group :: acc) rest
    | Block.Blank_line _ :: rest -> go group acc rest
    | b :: rest -> go (as_fence b :: group) acc rest
  in
  go [] []
    (match Doc.block t.doc with Block.Blocks (bs, _) -> bs | b -> [ b ])

(* [prose_edit t k text] is the edit that makes [text] the text of block [k]. A
   text replaces the old one's lines. A block that was empty takes a blank line
   from each cell beside it, and a block emptied keeps one between its cells. *)
let prose_edit t k text =
  let first, last = bounds "with_prose" t k in
  let n = List.length t.slots in
  let nl = t.nl in
  let bytes = String.concat nl (String.split_on_char '\n' text) in
  let above = if k > 0 then nl ^ nl else "" in
  let below =
    if k < n then nl ^ nl else if Option.is_some t.stamp then "" else nl
  in
  match content t.text first last with
  | Some (c, d) when text <> "" -> (~first:c, ~last:d, ~bytes)
  | Some _ when k = 0 -> (~first, ~last, ~bytes:"")
  | Some _ -> (~first, ~last, ~bytes:below)
  | None -> (~first, ~last, ~bytes:(above ^ bytes ^ below))

let err_code_cell = "Text can't hold a code cell; add one with + Code"

let with_prose t k s =
  let first, _ = bounds "with_prose" t k in
  let line = line_of t.text first + if k > 0 then 1 else 0 in
  let loc =
    { file = t.file; first_line = line; first = 0; last_line = line; last = 0 }
  in
  let error message = Error { loc; message } in
  let text = trim_blank_lines s in
  let written (c : cell) =
    { c with loc; region = { outputs = []; error = None } }
  in
  let regions t = List.map (fun (c : cell) -> c.region) (cells t) in
  let hex t = Option.map (fun (s : stamp) -> s.hex) t.stamp in
  let others t = List.filteri (fun j _ -> j <> k) (blocks_html t) in
  if String.contains s '\r' then
    error "the text holds a carriage return, which Markdown reads as a newline"
  else if String.equal text (block_text t k) then Ok t
  else
    match of_string ~file:t.file (splice t.text [ prose_edit t k text ]) with
    | Error (e :: _) -> Error e
    | Error [] -> error "the text does not read"
    | Ok t' when List.map written (cells t) <> List.map written (cells t') ->
        error err_code_cell
    | Ok t' when regions t <> regions t' ->
        error "the text reads as outputs of the cell above"
    | Ok t' when hex t <> hex t' ->
        error "the text holds a stamp, which runs write"
    | Ok t' when others t <> others t' ->
        error "the text changes how the text of another block reads"
    | Ok t' -> Ok t'
