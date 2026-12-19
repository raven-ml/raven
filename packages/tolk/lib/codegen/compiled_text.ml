(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops

let symbol = "tolk_kernel"

(* Renaming *)

(* The trades of [name], a kernel's name, and of the parameters of its
   instructions [lines]: [name] and [symbol], and each parameter's name and
   [tolk_argN], [N] its slot. The two identifiers of a trade change places
   wherever either is one, which renames without changing what the source means,
   the trades being apart. A parameter's name ends in [_] and any digits, so it
   is never [tolk_argN]. Should the kernel's name be one of the parameters'
   words, the parameters keep their names. *)
let trades name lines =
  let kernel = (name, symbol) in
  let param u =
    if is Op.Param u then
      let slot = (param_arg_of u).slot in
      Some (Cstyle.param_name u, Printf.sprintf "tolk_arg%d" slot)
    else None
  in
  let params = List.sort_uniq Stdlib.compare (List.filter_map param lines) in
  let words (a, b) = if String.equal a b then [ a ] else [ a; b ] in
  let all = List.concat_map words (kernel :: params) in
  let apart =
    List.compare_lengths (List.sort_uniq String.compare all) all = 0
  in
  if apart then kernel :: params else [ kernel ]

(* Reading the source

   The source is read as the tokens of C and C++, every renderer writing a
   dialect of one. A comment, [/* */] or [//] to its line's end, becomes a
   space, as C reads it. A literal is kept as it is: a string or character
   literal, a raw string [R"d( )d"], and a number, whose digit separators
   ([1'000]) open no character literal. Every other word is an identifier or a
   keyword.

   The reading is conservative, not C's: C joins lines at a backslash before a
   newline, which Clang allows blanks between, and reads [??/] as a backslash
   where trigraphs are on, before any of this. A source holding either, which no
   renderer writes but code passed through may, keeps its comments: only the
   renaming applies, whose misreading leaves the name unrenamed, a missing
   symbol, or renames text that is the name. Such kernels share no binary.

   The functions below take the source and read it in place, allocating nothing
   for a character scanned. *)

let is_word = function
  | 'a' .. 'z' | 'A' .. 'Z' | '0' .. '9' | '_' -> true
  | _ -> false

let is_digit c = c >= '0' && c <= '9'

(* Whether [src] holds [s] at [i], the first [j] characters of [s] found. *)
let rec same src s i j =
  j = String.length s || (src.[i + j] = s.[j] && same src s i (j + 1))

let at src i s = i + String.length s <= String.length src && same src s i 0

(* The first position from [i] where [src] holds [s], or its end. *)
let rec find src s i =
  if i >= String.length src then String.length src
  else if at src i s then i
  else find src s (i + 1)

let word_at src i = i < String.length src && is_word src.[i]

(* Past the word from [i]; a number's digit separators are within it. *)
let rec past_word src ~number i =
  if word_at src i || (number && at src i "'" && word_at src (i + 1)) then
    past_word src ~number (i + 1)
  else i

(* Past the literal opened before [i] by [q]: its closing quote, unescaped, or
   the end of its line, which a literal does not cross. *)
let rec past_literal src q i =
  if i >= String.length src then String.length src
  else if src.[i] = '\n' then i
  else if src.[i] = '\\' then past_literal src q (i + 2)
  else if src.[i] = q then i + 1
  else past_literal src q (i + 1)

(* Whether the word from [i] to [j] opens a raw string, [R"d( )d"]. *)
let opens_raw src i j =
  let prefix p = j - i = String.length p && at src i p in
  at src j "\"" && List.exists prefix [ "R"; "LR"; "uR"; "UR"; "u8R" ]

(* Past the raw string whose quote is at [i]. *)
let past_raw src i =
  let delimiter = String.sub src (i + 1) (find src "(" (i + 1) - i - 1) in
  let close = ")" ^ delimiter ^ "\"" in
  let body = i + String.length delimiter + 2 in
  min (String.length src) (find src close body + String.length close)

(* Whether [src] holds a backslash, blanks and a newline, or [??]. *)
let spliced src =
  let rec newline i =
    i < String.length src
    &&
    match src.[i] with
    | '\n' -> true
    | ' ' | '\t' | '\r' -> newline (i + 1)
    | _ -> false
  in
  let rec from i =
    i < String.length src
    && ((src.[i] = '\\' && newline (i + 1)) || at src i "??" || from (i + 1))
  in
  from 0

(* The word of [src] from [i] to [j], or the one it trades places with. *)
let rec traded src i j = function
  | [] -> String.sub src i (j - i)
  | (a, b) :: trades ->
      let holds w = j - i = String.length w && at src i w in
      if holds a then b else if holds b then a else traded src i j trades

(* [src] without its comments, its identifiers traded by [trades]. *)
let without_display trades src =
  let n = String.length src in
  let b = Buffer.create n and comments = not (spliced src) in
  let rec from i =
    if i < n then
      match src.[i] with
      | '/' when comments && at src i "/*" ->
          let close = find src "*/" (i + 2) in
          if close >= n then copy i n
          else begin
            Buffer.add_char b ' ';
            from (close + 2)
          end
      | '/' when comments && at src i "//" ->
          Buffer.add_char b ' ';
          from (find src "\n" (i + 2))
      | ('"' | '\'') as q -> copy i (past_literal src q (i + 1))
      | c when is_word c ->
          let j = past_word src ~number:(is_digit c) i in
          if opens_raw src i j then copy i (past_raw src j)
          else begin
            Buffer.add_string b (traded src i j trades);
            from j
          end
      | c ->
          Buffer.add_char b c;
          from (i + 1)
  and copy i j =
    Buffer.add_substring b src i (j - i);
    from j
  in
  from 0;
  Buffer.contents b

(* The host's entry *)

(* The call of the split program [prg]'s kernel on a copy of its arguments whose
   bounds are [first] and [end], [end] at most the iterations of the whole loop,
   which the launch passes as its bound [hi]. The copies are inline, where Clang
   compiles a copy of many bytes as a call of [memcpy], which a remote Windows
   host's object, compiled for no system, would call by the wrong convention. *)
let call_block prg (split : split) =
  let params = Shape.kernel_params prg in
  let layout = Renderer.Tiny_elf.layout params in
  let past size (offset, dt) = max size (offset + Dtype.itemsize dt) in
  let size = List.fold_left past 0 layout in
  let field slot =
    let in_slot (p, _) = (param_arg_of p).slot = slot in
    let _, (offset, dt) = List.find in_slot (List.combine params layout) in
    match Dtype.itemsize dt with
    | 4 -> (offset, "int")
    | 8 -> (offset, "long long")
    | n -> invalid_argf "a split bound of %d bytes" n
  in
  let lo, lo_ty = field split.lo and hi, hi_ty = field split.hi in
  Printf.sprintf
    "unsigned char a[%d] __attribute__((aligned(8))); \
     __builtin_memcpy_inline(a, p, sizeof a); %s hi; \
     __builtin_memcpy_inline(&hi, a + %d, sizeof hi); if (end > hi) end = hi; \
     if (first < end) { %s lo = first; hi = end; __builtin_memcpy_inline(a + \
     %d, &lo, sizeof lo); __builtin_memcpy_inline(a + %d, &hi, sizeof hi); \
     %s_(a); }"
    size hi_ty hi lo_ty lo hi symbol

(* The host calls a program as [void f(const void *p, long long first, long long
   end)] (rig's host code). The kernel, which takes [p] alone, is renamed
   [NAME_], [NAME] being [symbol], and [NAME] becomes the entry that passes [p]
   on, or for a split program a copy of its bytes. On x86_64 Windows, whose
   object calls by Windows' convention, the entry is declared System V's, by
   which rig calls it. *)
let with_entry ~arch prg (kernel : kernel_info) text =
  let call =
    match kernel.split with
    | None -> Printf.sprintf "%s_((unsigned char *)p);" symbol
    | Some split -> call_block prg split
  in
  let convention =
    if Cpu_arch.win64 (Cpu_arch.of_string arch) then
      "__attribute__((sysv_abi)) "
    else ""
  in
  String.concat "\n"
    [
      Printf.sprintf "#define %s %s_" symbol symbol;
      text;
      Printf.sprintf "#undef %s" symbol;
      Printf.sprintf
        "%svoid %s(const void *p, long long first, long long end) { %s }"
        convention symbol call;
    ]

let v (ren : Renderer.t) prg =
  match (arg (nth prg 0), arg (nth prg 2)) with
  | Kernel k, String source ->
      let trades = trades (function_name k) (src (nth prg 1)) in
      let text = without_display trades source in
      if ren.target.device = "CPU" then
        with_entry ~arch:ren.target.arch prg k text
      else text
  | _ -> invalid_arg "a text is compiled for a rendered program"
