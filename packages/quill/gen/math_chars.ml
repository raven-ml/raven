(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* [math_chars.exe] prints the characters quill's formulas show, one hexadecimal
   code point a line: the list math_font.py makes the math font from.

   [math_chars.exe check LIST FONT] fails unless the font FONT was made from
   that list. math_font.py writes LIST: a line [stamp HEX], then the list it
   made FONT from. HEX is the hex BLAKE2b-128 of the list's lines and FONT's
   bytes, so that a list edited by hand, or a font not made from it, fails. *)

let printed () =
  String.concat ""
    (List.map
       (fun u -> Printf.sprintf "%04X\n" (Uchar.to_int u))
       Quill_math.chars)

let regenerate =
  "regenerate it from the repository's root with uv run --no-project --with \
   fonttools==4.68.0 --with brotli==1.2.1 python -I \
   packages/quill/gen/math_font.py STIXTwoMath-Regular.ttf, as \
   packages/quill/lib/html/fonts/README.md says"

let read file = In_channel.with_open_bin file In_channel.input_all

let check list font =
  let fail why =
    prerr_endline ("math_chars: " ^ why ^ ": " ^ regenerate);
    exit 1
  in
  let stamp, chars =
    match String.index_opt (read list) '\n' with
    | Some i ->
        let s = read list in
        (String.sub s 0 i, String.sub s (i + 1) (String.length s - i - 1))
    | None -> fail (list ^ " has no stamp")
  in
  if chars <> printed () then
    fail "the math font does not hold the characters the converter shows";
  let made = Digest.BLAKE128.(to_hex (string (chars ^ read font))) in
  if stamp <> "stamp " ^ made then fail (font ^ " was not made from " ^ list)

let () =
  match Sys.argv with
  | [| _ |] -> print_string (printed ())
  | [| _; "check"; list; font |] -> check list font
  | _ ->
      prerr_endline "usage: math_chars.exe [check LIST FONT]";
      exit 2
