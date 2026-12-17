(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC

  Python's unpickling machine, as CPython's Lib/pickletools.py documents its
  opcodes, run with each call kept as data.
  ---------------------------------------------------------------------------*)

open Bigarray

type value =
  | Null
  | Bool of bool
  | Int of int
  | Long of string
  | Float of float
  | String of string
  | Bytes of string
  | Global of string
  | Node of node

and node = { id : int; at : int; kind : kind; mutable changed : int }

and kind =
  | Tuple of value array
  | List of value Dynarray.t
  | Set of value Dynarray.t
  | Dict of (value * value) Dynarray.t
  | Bytearray of string
  | Persistent of int
  | Call of call
  | New of { class_ : value; mutable states : (int * value) list }

and call = {
  fn : value;
  args : value array;
  items : value Dynarray.t;
  entries : (value * value) Dynarray.t;
  mutable built : bool;
}

type decoded = {
  value : value;
  stop : int;
  nodes : int;
  ids : (int * value) array;
}

(* The highest protocol, and the first that Python 3 reads without mapping
   Python 2's names (pickle.py, find_class). *)
let highest_protocol = 5
let python3_protocol = 3

(* Python 2's modules that Python 3 reads under other names
   (_compat_pickle.IMPORT_MAPPING), of those a load recognises. *)
let python2_modules = [ ("__builtin__", "builtins"); ("copy_reg", "copyreg") ]

(* The longest dotted name of a global, past any Python has: [STACK_GLOBAL]
   writes one from two strings of the memo, so a few bytes could write a long
   one again and again. *)
let max_name = 1024

(* Integers *)

(* [integer s] is the integer whose two's complement, little-endian, is [s], as
   LONG1 and LONG4 hold it. *)
let integer s =
  let byte i = Char.code s.[i] in
  let negative n = n > 0 && byte (n - 1) >= 0x80 in
  (* A last byte that only extends the sign of the one before is redundant. *)
  let rec fewest n =
    if n >= 2 && byte (n - 1) = if negative (n - 1) then 0xff else 0 then
      fewest (n - 1)
    else n
  in
  let n = fewest (String.length s) in
  let long = String.sub s 0 n in
  if n > 8 then Long long
  else
    let sign = if negative n then '\xff' else '\000' in
    let v = String.get_int64_le (long ^ String.make (8 - n) sign) 0 in
    let i = Int64.to_int v in
    if Int64.equal (Int64.of_int i) v then Int i else Long long

(* CPython's bound on the decimal digits of an int it reads from text, its
   [sys.int_info.default_max_str_digits]: [int (s, 0)] refuses more. *)
let max_str_digits = 4300

(* [decimal at s] is the integer of the decimal [s]: an optional [-], then at
   most [max_str_digits] digits with no leading zero but in zero itself, as
   Python's [int (s, 0)] reads INT's and LONG's text. *)
let decimal at s =
  let negative = String.starts_with ~prefix:"-" s in
  let first = Bool.to_int negative in
  let count = String.length s - first in
  let digits = String.sub s first count in
  if
    count = 0
    || (not (String.for_all (fun c -> c >= '0' && c <= '9') digits))
    || (digits.[0] = '0' && not (String.for_all (Char.equal '0') digits))
  then Fail.malformedf "byte %d: %S is not a decimal integer" at s;
  if count > max_str_digits then
    Fail.malformedf "byte %d: an integer of more than %d decimal digits" at
      max_str_digits;
  (* The two's complement, in 32 bits for each nine digits and 32 more for the
     rest and the sign: nine digits a step, each multiplies it by their power of
     ten and adds them, or subtracts them below zero. A product fits an int. *)
  let words = (count / 9) + 1 in
  let twos = Bytes.make (4 * words) '\000' in
  let rec add pos =
    if pos < count then begin
      let n = Int.min 9 (count - pos) in
      let scale = int_of_string ("1" ^ String.make n '0') in
      let step = int_of_string (String.sub digits pos n) in
      let carry = ref (if negative then -step else step) in
      for i = 0 to words - 1 do
        let word = Int32.to_int (Bytes.get_int32_le twos (4 * i)) in
        let v = (word land 0xffff_ffff * scale) + !carry in
        Bytes.set_int32_le twos (4 * i) (Int32.of_int v);
        carry := v asr 32
      done;
      add (pos + n)
    end
  in
  add 0;
  integer (Bytes.unsafe_to_string twos)

(* Strings *)

(* [utf8 s] is whether [s] is UTF-8 in which the encodings of surrogate code
   points may occur, as Python's [surrogatepass] writes a lone one: the byte ed,
   then two continuation bytes. *)
let utf8 s =
  let continues i = i < String.length s && Char.code s.[i] land 0xc0 = 0x80 in
  let rec go i =
    i >= String.length s
    ||
    let d = String.get_utf_8_uchar s i in
    if Uchar.utf_decode_is_valid d then go (i + Uchar.utf_decode_length d)
    else s.[i] = '\xed' && continues (i + 1) && continues (i + 2) && go (i + 3)
  in
  go 0

(* The machine *)

type machine = {
  data : Storage.bytes;
  start : int;
  mutable pos : int;
  stack : value Dynarray.t;
  mutable marks : int list;  (** The stack's lengths at each [MARK]. *)
  memo : (int, value) Hashtbl.t;
  mutable proto : int;
  mutable nodes : int;
  pids : (int * value) Dynarray.t;
}

let fail m at fmt = Fail.malformedf ("byte %d: " ^^ fmt) (at - m.start)

(* [take m at n] is the next [n] bytes of the opcode at [at]. *)
let take m at n =
  if n < 0 || n > Array1.dim m.data - m.pos then
    fail m at "the pickle ends inside an opcode";
  let p = m.pos in
  m.pos <- p + n;
  String.init n (fun i -> Char.unsafe_chr m.data.{p + i})

let u8 m at = Char.code (take m at 1).[0]
let u16 m at = String.get_uint16_le (take m at 2) 0
let i32 m at = Int32.to_int (String.get_int32_le (take m at 4) 0)
let u32 m at = i32 m at land 0xffff_ffff

(* An 8-byte length, which a pickle states unsigned. *)
let u64 m at =
  let n = String.get_int64_le (take m at 8) 0 in
  match Int64.unsigned_to_int n with
  | Some n -> n
  | None -> fail m at "a length beyond OCaml's int"

let line m at =
  let rec ends i =
    if i >= Array1.dim m.data then fail m at "a line without its newline"
    else if m.data.{i} = Char.code '\n' then i
    else ends (i + 1)
  in
  let s = take m at (ends m.pos - m.pos) in
  m.pos <- m.pos + 1;
  s

let push m v = Dynarray.add_last m.stack v

let make m at kind =
  let at = at - m.start in
  push m (Node { id = m.nodes; at; kind; changed = at });
  m.nodes <- m.nodes + 1

let top m at =
  let floor = match m.marks with k :: _ -> k | [] -> 0 in
  if Dynarray.length m.stack <= floor then fail m at "an empty stack";
  Dynarray.get_last m.stack

let pop m at =
  let v = top m at in
  Dynarray.remove_last m.stack;
  v

(* [pop_mark m at] is the values above the last [MARK], which it removes with
   the mark. *)
let pop_mark m at =
  match m.marks with
  | [] -> fail m at "no MARK"
  | k :: rest ->
      let above i = Dynarray.get m.stack (k + i) in
      let items = Array.init (Dynarray.length m.stack - k) above in
      Dynarray.truncate m.stack k;
      m.marks <- rest;
      items

let pairs m at items =
  let n = Array.length items in
  if n mod 2 <> 0 then fail m at "a key without its value";
  Array.init (n / 2) (fun i -> (items.(2 * i), items.((2 * i) + 1)))

(* [target m at what] is the kind of the node that the opcode at [at] adds
   [what] to. *)
let target m at what =
  match top m at with
  | Node n ->
      n.changed <- at - m.start;
      n.kind
  | _ -> fail m at "%s added to a value that takes none" what

let add_items m at items =
  match target m at "items" with
  | List d | Set d | Call { items = d; _ } -> Dynarray.append_array d items
  | New _ -> ()
  | _ -> fail m at "items added to a value that takes none"

let add_entries m at entries =
  match target m at "entries" with
  | Dict d | Call { entries = d; _ } -> Dynarray.append_array d entries
  | New _ -> ()
  | _ -> fail m at "entries added to a value that takes none"

let build m at state =
  match target m at "a state" with
  | Call c -> c.built <- true
  | New o -> o.states <- (at - m.start, state) :: o.states
  | _ -> fail m at "a state set on a value that takes none"

let arguments m at =
  match pop m at with
  | Node { kind = Tuple a; _ } -> a
  | _ -> fail m at "a call's arguments are not a tuple"

let global m at module_ name =
  if String.length module_ + String.length name > max_name then
    fail m at "a global's name of more than %d bytes" max_name;
  let module_ =
    match List.assoc_opt module_ python2_modules with
    | Some renamed when m.proto < python3_protocol -> renamed
    | Some _ | None -> module_
  in
  push m (Global (module_ ^ "." ^ name))

let unicode m at s =
  if not (utf8 s) then fail m at "a string that is not UTF-8";
  push m (String s)

(* A Python 2 string, read as UTF-8 as [torch.load] reads it. *)
let py2_string m at s =
  if not (String.is_valid_utf_8 s) then
    fail m at "a Python 2 string that is not UTF-8";
  push m (String s)

let memo_get m at i =
  match Hashtbl.find_opt m.memo i with
  | Some v -> push m v
  | None -> fail m at "memo entry %d is unset" i

let memo_put m at i = Hashtbl.replace m.memo i (top m at)

let step m at = function
  | '\x80' ->
      m.proto <- u8 m at;
      if m.proto > highest_protocol then
        fail m at "protocol %d, past %d" m.proto highest_protocol
  | '\x95' -> ignore (u64 m at)
  (* The stack and the memo *)
  | '(' -> m.marks <- Dynarray.length m.stack :: m.marks
  | '0' -> ignore (pop m at)
  | '1' -> ignore (pop_mark m at)
  | '2' -> push m (top m at)
  | 'h' -> memo_get m at (u8 m at)
  | 'j' -> memo_get m at (u32 m at)
  | 'q' -> memo_put m at (u8 m at)
  | 'r' -> memo_put m at (u32 m at)
  | '\x94' -> memo_put m at (Hashtbl.length m.memo)
  (* Scalars *)
  | 'N' -> push m Null
  | '\x88' -> push m (Bool true)
  | '\x89' -> push m (Bool false)
  | 'I' -> (
      match line m at with
      | "00" -> push m (Bool false)
      | "01" -> push m (Bool true)
      | s -> push m (decimal (at - m.start) s))
  | 'L' ->
      let s = line m at in
      let long = String.ends_with ~suffix:"L" s in
      let digits = String.sub s 0 (String.length s - Bool.to_int long) in
      push m (decimal (at - m.start) digits)
  | 'K' -> push m (Int (u8 m at))
  | 'M' -> push m (Int (u16 m at))
  | 'J' -> push m (Int (i32 m at))
  | '\x8a' -> push m (integer (take m at (u8 m at)))
  | '\x8b' -> push m (integer (take m at (i32 m at)))
  | 'G' ->
      let bits = String.get_int64_be (take m at 8) 0 in
      push m (Float (Int64.float_of_bits bits))
  | 'X' -> unicode m at (take m at (u32 m at))
  | '\x8c' -> unicode m at (take m at (u8 m at))
  | '\x8d' -> unicode m at (take m at (u64 m at))
  | 'T' -> py2_string m at (take m at (i32 m at))
  | 'U' -> py2_string m at (take m at (u8 m at))
  | 'B' -> push m (Bytes (take m at (u32 m at)))
  | 'C' -> push m (Bytes (take m at (u8 m at)))
  | '\x8e' -> push m (Bytes (take m at (u64 m at)))
  | '\x96' -> make m at (Bytearray (take m at (u64 m at)))
  | '\x98' -> ignore (top m at)
  | 'c' ->
      let module_ = line m at in
      let name = line m at in
      if not (String.is_valid_utf_8 module_ && String.is_valid_utf_8 name) then
        fail m at "a global's name that is not UTF-8";
      global m at module_ name
  | '\x93' -> (
      let name = pop m at in
      match (pop m at, name) with
      | String module_, String name -> global m at module_ name
      | _ -> fail m at "STACK_GLOBAL of values that are not strings")
  (* Containers *)
  | ')' -> make m at (Tuple [||])
  | '\x85' -> make m at (Tuple [| pop m at |])
  | '\x86' ->
      let b = pop m at in
      let a = pop m at in
      make m at (Tuple [| a; b |])
  | '\x87' ->
      let c = pop m at in
      let b = pop m at in
      let a = pop m at in
      make m at (Tuple [| a; b; c |])
  | 't' -> make m at (Tuple (pop_mark m at))
  | ']' -> make m at (List (Dynarray.create ()))
  | 'l' -> make m at (List (Dynarray.of_array (pop_mark m at)))
  | '}' -> make m at (Dict (Dynarray.create ()))
  | 'd' -> make m at (Dict (Dynarray.of_array (pairs m at (pop_mark m at))))
  | '\x8f' -> make m at (Set (Dynarray.create ()))
  | '\x91' -> make m at (Set (Dynarray.of_array (pop_mark m at)))
  | 'a' ->
      let v = pop m at in
      add_items m at [| v |]
  | 'e' | '\x90' -> add_items m at (pop_mark m at)
  | 's' ->
      let v = pop m at in
      let k = pop m at in
      add_entries m at [| (k, v) |]
  | 'u' -> add_entries m at (pairs m at (pop_mark m at))
  (* Calls *)
  | 'R' ->
      let args = arguments m at in
      let fn = pop m at in
      let items = Dynarray.create () and entries = Dynarray.create () in
      make m at (Call { fn; args; items; entries; built = false })
  | '\x81' ->
      ignore (arguments m at);
      make m at (New { class_ = pop m at; states = [] })
  | '\x92' ->
      ignore (pop m at);
      ignore (arguments m at);
      make m at (New { class_ = pop m at; states = [] })
  | 'b' ->
      let state = pop m at in
      build m at state
  | 'Q' ->
      Dynarray.add_last m.pids (at - m.start, pop m at);
      make m at (Persistent (Dynarray.length m.pids - 1))
  | op -> fail m at "the opcode 0x%02x, which is not read" (Char.code op)

let decode data ~pos =
  let m =
    {
      data;
      start = pos;
      pos;
      stack = Dynarray.create ();
      marks = [];
      memo = Hashtbl.create ~random:true 64;
      proto = 0;
      nodes = 0;
      pids = Dynarray.create ();
    }
  in
  let rec run () =
    let at = m.pos in
    if at >= Array1.dim data then fail m at "the pickle ends before its STOP";
    match Char.chr (u8 m at) with
    | '.' ->
        if m.marks <> [] then fail m at "a MARK left at STOP";
        if Dynarray.length m.stack <> 1 then
          fail m at "%d values at STOP" (Dynarray.length m.stack);
        {
          value = Dynarray.get_last m.stack;
          stop = m.pos;
          nodes = m.nodes;
          ids = Dynarray.to_array m.pids;
        }
    | op ->
        step m at op;
        run ()
  in
  run ()
