(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A layout lists its axes, each as the names it merges, major first: [1] merges
   none and [(h d)] two. Until it meets a shape, [...] is an axis of one name of
   its own. *)
type 'n layout = 'n list list

type t = {
  text : string;
  names : string array;
  operands : int layout list;
  result : int layout;
  plain : bool;
}

let pp ppf p = Format.fprintf ppf "%S" p.text

(* Raises naming [by] and the pattern's text [s]. *)
let fail ~by s fmt =
  Format.kasprintf
    (fun m -> invalid_arg (Printf.sprintf "%s: %S: %s" by s m))
    fmt

(* Text *)

let is_letter c = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
let is_name_char c = is_letter c || (c >= '0' && c <= '9') || c = '_'

let dots = "..."

let axis_text = function
  | [] -> "1"
  | [ n ] -> n
  | ns -> "(" ^ String.concat " " ns ^ ")"

let layout_text l = String.concat " " (List.map axis_text l)

let text ~operands ~result ~summed =
  String.concat ", " (List.map layout_text operands)
  ^ " -> " ^ layout_text result
  ^ match summed with [] -> "" | ns -> " | " ^ String.concat " " ns

(* Parsing *)

type token =
  | Word of string
  | Unit1
  | Dots
  | Open
  | Close
  | Comma
  | Arrow
  | Bar

let tokens ~by s =
  let n = String.length s in
  let rec go i acc =
    if i >= n then List.rev acc
    else
      match s.[i] with
      | ' ' | '\t' | '\n' | '\r' -> go (i + 1) acc
      | '(' -> go (i + 1) (Open :: acc)
      | ')' -> go (i + 1) (Close :: acc)
      | ',' -> go (i + 1) (Comma :: acc)
      | '|' -> go (i + 1) (Bar :: acc)
      | '-' when i + 1 < n && s.[i + 1] = '>' -> go (i + 2) (Arrow :: acc)
      | '.' when i + 2 < n && s.[i + 1] = '.' && s.[i + 2] = '.' ->
          go (i + 3) (Dots :: acc)
      | '1' when i + 1 >= n || not (is_name_char s.[i + 1]) ->
          go (i + 1) (Unit1 :: acc)
      | c when is_letter c ->
          let j = ref (i + 1) in
          while !j < n && is_name_char s.[!j] do
            incr j
          done;
          go !j (Word (String.sub s i (!j - i)) :: acc)
      | c -> fail ~by s "unexpected %C at %d" c i
  in
  go 0 []

(* [ts] cut at each [sep]. *)
let cut sep ts =
  let rec go cur acc = function
    | [] -> List.rev (List.rev cur :: acc)
    | t :: ts when t = sep -> go [] (List.rev cur :: acc) ts
    | t :: ts -> go (t :: cur) acc ts
  in
  go [] [] ts

let layout ~by s ts =
  let rec group names = function
    | Word n :: ts -> group (n :: names) ts
    | Close :: ts ->
        if names = [] then fail ~by s "an empty group; write 1";
        (List.rev names, ts)
    | [] -> fail ~by s "a group is not closed"
    | _ -> fail ~by s "a group holds names only"
  in
  let rec go acc = function
    | [] -> List.rev acc
    | Word n :: ts -> go ([ n ] :: acc) ts
    | Unit1 :: ts -> go ([] :: acc) ts
    | Dots :: ts -> go ([ dots ] :: acc) ts
    | Open :: ts ->
        let g, ts = group [] ts in
        go (g :: acc) ts
    | Close :: _ -> fail ~by s "a group is closed but not opened"
    | (Comma | Arrow | Bar) :: _ -> fail ~by s "a layout holds axes only"
  in
  go [] ts

let is_dots = function [ n ] -> String.equal n dots | _ -> false
let names l = List.concat_map (fun ns -> if is_dots ns then [] else ns) l
let has_ellipsis l = List.exists is_dots l

(* [ns] without repeats, each name where it first appears. *)
let uniq ns =
  List.rev
    (List.fold_left
       (fun acc n -> if List.mem n acc then acc else n :: acc)
       [] ns)

(* Raises if a name of [ns] repeats [where]. *)
let once ~by s where ns =
  let rec go seen = function
    | [] -> ()
    | n :: ns ->
        if List.mem n seen then fail ~by s "%s repeats %s" n where;
        go (n :: seen) ns
  in
  go [] ns

(* [...] at most once in [l], called [where]. *)
let one_ellipsis ~by s where l =
  if List.length (List.filter is_dots l) > 1 then
    fail ~by s "... appears twice %s" where

(* No name twice and [...] at most once in [l], called [where]. *)
let distinct ~by s where l =
  once ~by s where (names l);
  one_ellipsis ~by s where l

let repeats l =
  let ns = names l in
  List.length (uniq ns) <> List.length ns

(* Raises unless the names and [...] stand where [Nx.Pattern.v] lets them. *)
let check ~by s operands result summed =
  List.iteri
    (fun i l -> one_ellipsis ~by s (Printf.sprintf "in operand %d" (i + 1)) l)
    operands;
  distinct ~by s "in the result" result;
  once ~by s "after |" summed;
  let ns = List.map names operands and nr = names result in
  let holders n = List.length (List.filter (List.mem n) ns) in
  List.iter
    (fun n ->
      if holders n = 0 then fail ~by s "%s is summed but in no operand" n;
      if List.mem n nr then fail ~by s "%s is summed and in the result" n)
    summed;
  List.iter
    (fun n -> if holders n = 0 then fail ~by s "%s is not on the left" n)
    nr;
  List.iter
    (fun n ->
      if not (List.mem n nr || List.mem n summed) then
        let k = holders n in
        fail ~by s
          "%s is in %s and not in the result; to sum it, write it after |" n
          (if k = 1 then "one operand" else Printf.sprintf "%d operands" k))
    (uniq (List.concat ns));
  let all = result :: operands in
  let leads = function [ n ] :: _ -> n = dots | _ -> false in
  if List.exists has_ellipsis all then
    match operands with
    | [ operand ] when summed = [] && not (repeats operand) ->
        if not (List.for_all has_ellipsis all) then
          fail ~by s "... is on one side only"
    | _ ->
        if not (List.for_all leads all) then
          fail ~by s "... leads every layout or none"

(* [operands] and [result] with each name numbered by its first place among the
   operands, and [...] after them. *)
let number operands result =
  let names = uniq (List.concat_map names operands) in
  let all = names @ [ dots ] in
  let place n = Option.get (List.find_index (String.equal n) all) in
  let numbered = List.map (List.map place) in
  (Array.of_list names, List.map numbered operands, numbered result)

let words ~by s =
  let ts = tokens ~by s in
  let left, right =
    match cut Arrow ts with
    | [ l; r ] -> (l, r)
    | _ -> fail ~by s "a pattern has one ->"
  in
  let operands = List.map (layout ~by s) (cut Comma left) in
  let result, summed =
    match cut Bar right with
    | [ r ] -> (layout ~by s r, [])
    | [ _; [] ] -> fail ~by s "| needs a name"
    | [ r; sum ] ->
        let name = function
          | Word n -> n
          | _ -> fail ~by s "names alone follow |"
        in
        (layout ~by s r, List.map name sum)
    | _ -> fail ~by s "| appears twice"
  in
  check ~by s operands result summed;
  (* No diagonal, and each summed name in two operands or more. *)
  let holders n =
    List.length (List.filter (fun l -> List.mem n (names l)) operands)
  in
  let plain =
    (not (List.exists repeats operands))
    && List.for_all (fun n -> holders n > 1) summed
  in
  let names, operands, result = number operands result in
  { text = s; names; operands; result; plain }

(* The pattern a string in NumPy's einsum notation means, each letter a name and
   the names not in the result summed; [None] for a string not in that
   notation. *)
let numpy s =
  let letters l =
    let l = String.trim l in
    let rec go i acc =
      if i >= String.length l then Some (List.rev acc)
      else if is_letter l.[i] then go (i + 1) ([ String.make 1 l.[i] ] :: acc)
      else if i + 2 < String.length l && String.sub l i 3 = "..." then
        go (i + 3) ([ dots ] :: acc)
      else None
    in
    go 0 []
  in
  let layouts ls =
    List.fold_right
      (fun l acc ->
        match (letters l, acc) with
        | Some l, Some acc -> Some (l :: acc)
        | _ -> None)
      ls (Some [])
  in
  match String.split_on_char '>' s with
  | [ l; r ] when String.ends_with ~suffix:"-" l -> (
      let l = String.sub l 0 (String.length l - 1) in
      match (layouts (String.split_on_char ',' l), letters r) with
      | Some operands, Some result
        when List.exists
               (fun l -> List.length (names l) > 1)
               (result :: operands) ->
          let summed =
            List.filter
              (fun n -> not (List.mem n (names result)))
              (uniq (List.concat_map names operands))
          in
          Some (text ~operands ~result ~summed)
      | _ -> None)
  | _ -> None

let parses s =
  match words ~by:"" s with _ -> true | exception Invalid_argument _ -> false

let v ~by s =
  match words ~by s with
  | p -> p
  | exception (Invalid_argument _ as e) -> (
      match numpy s with
      | Some s' when parses s' ->
          invalid_arg
            (Printf.sprintf "%s: %S is in NumPy's einsum notation; write %S" by
               s s')
      | _ -> raise e)

let inverse ~by p =
  match p.operands with
  | [ _ ] when not p.plain ->
      invalid_arg
        (Printf.sprintf "%s: %S takes a diagonal or sums within one operand"
           by p.text)
  | [ operand ] ->
      let name n = if n < Array.length p.names then p.names.(n) else dots in
      let named = List.map (List.map name) in
      let left = named p.result and right = named operand in
      let names, operands, result = number [ left ] right in
      {
        text = text ~operands:[ left ] ~result:right ~summed:[];
        names;
        operands;
        result;
        plain = true;
      }
  | operands ->
      invalid_arg
        (Printf.sprintf "%s: %S has %d operands" by p.text
           (List.length operands))

(* Extents *)

(* A pattern met with operands: [by] and [label] for messages, each name's
   extent, [-1] where unknown, then those of the axes [...] covers, and [where],
   the operand each was learned from, or [-1] for [~sizes]. A call allocates
   this and walks the layouts with first-order functions, so that [rearrange]
   costs about its movements. *)
type state = {
  by : string;
  p : t;
  label : int -> string;
  ext : int array;
  where : int array;
}

let shape_text s =
  "[" ^ String.concat "; " (Array.to_list (Array.map string_of_int s)) ^ "]"

let axes k = if k = 1 then "1 axis" else string_of_int k ^ " axes"

(* Name [n] of [p], or [...k] for the [k]th axis [...] covers. *)
let name p n =
  let m = Array.length p.names in
  if n < m then p.names.(n) else dots ^ string_of_int (n - m)

let group_text p ns = axis_text (List.map (name p) ns)
let source st k = if k < 0 then "~sizes" else st.label k

(* Whether the layout [l] of [p] writes [...]. *)
let rec covers p = function
  | [] -> false
  | [ n ] :: l -> n = Array.length p.names || covers p l
  | _ :: l -> covers p l

(* The number of axes [...] covers in the [k]th operand on, [c] in those before:
   raises unless it is the same in each, and each operand's rank fits its
   layout. *)
let rec covered ~by ~label p k c ls xs =
  match (ls, xs) with
  | l :: ls, (dt, s) :: xs ->
      let dots = covers p l and r = Array.length s in
      let w = List.length l - Bool.to_int dots in
      if (dots && r < w) || ((not dots) && r <> w) then
        invalid_arg
          (Printf.sprintf "%s: %S names %s%s for %s; %s is %s %s" by p.text
             (if dots then "at least " else "")
             (axes w) (label k) (label k) dt (shape_text s));
      if k > 0 && r - w <> c then
        fail ~by p.text "... is %s in %s and %d in %s" (axes c) (label 0)
          (r - w) (label k);
      covered ~by ~label p (k + 1) (r - w) ls xs
  | _ -> c

(* [l] with [...] written out as the [c] axes it covers, each a name. *)
let spelled p c l =
  let m = Array.length p.names in
  let axis = function
    | [ n ] when n = m -> List.init c (fun e -> [ m + e ])
    | ns -> [ ns ]
  in
  List.concat_map axis l

let rec has_zero ext = function
  | [] -> false
  | n :: ns -> ext.(n) = 0 || has_zero ext ns

(* The product of the known extents of [ns], none [0], times [q]: [-1] past an
   int. *)
let rec known ext q = function
  | [] -> q
  | n :: ns ->
      let d = ext.(n) in
      if d < 0 || q < 0 then known ext q ns
      else if d > max_int / q then known ext (-1) ns
      else known ext (q * d) ns

(* The product of the known extents of [ns]: [0] if one is, [-1] past an int. *)
let product ext ns = if has_zero ext ns then 0 else known ext 1 ns

let rec unknowns ext = function
  | [] -> 0
  | n :: ns -> (if ext.(n) < 0 then 1 else 0) + unknowns ext ns

(* Gives the first unknown name of [ns] the extent [d], from operand [k]. *)
let rec learn st k d = function
  | [] -> ()
  | n :: ns ->
      if st.ext.(n) >= 0 then learn st k d ns
      else begin
        st.ext.(n) <- d;
        st.where.(n) <- k
      end

let rec given st = function
  | [] -> ()
  | (s, d) :: sizes ->
      let fail fmt = fail ~by:st.by st.p.text fmt in
      (match Array.find_index (String.equal s) st.p.names with
      | None -> fail "~sizes names %s, which it lacks" s
      | Some n when st.ext.(n) >= 0 -> fail "%s is twice in ~sizes" s
      | Some _ when d < 0 -> fail "%s = %d in ~sizes is negative" s d
      | Some n -> learn st (-1) d [ n ]);
      given st sizes

(* Raises for the axis [a] of the [k]th operand, of extent [d], whose names [ns]
   multiply to [q]. *)
let differs st k a d ns q =
  let x = st.label k and fail fmt = fail ~by:st.by st.p.text fmt in
  match ns with
  | [] -> fail "axis %d of %s is 1 in the pattern and %d in %s" a x d x
  | [ n ] ->
      let from = source st st.where.(n) in
      fail "%s is %d in %s and %d in %s" (name st.p n) q from d x
  | ns ->
      fail "%s is %d in %s, and its names multiply to %s" (group_text st.p ns) d
        x
        (if q < 0 then "more than an int counts" else string_of_int q)

(* Solves each axis of the [k]th operand, of layout [l], from its axis [a] of
   shape [s] on. An axis's extent is the product of its names', so they multiply
   to it, or divide it exactly and leave the one unknown name the quotient; an
   axis with a known name of [0] teaches nothing. Returns [left] plus the number
   of axes that two unknown names or more leave for a later pass. *)
let rec solve st k s a left = function
  | [] -> left
  | ns :: l ->
      let d = s.(a) in
      let q = product st.ext ns and u = unknowns st.ext ns in
      if u > 1 && q <> 0 then solve st k s (a + 1) (left + 1) l
      else begin
        let known = u = 0 || q = 0 in
        if known && q <> d then differs st k a d ns q
        else if known then ()
        else if d = 0 then learn st k 0 ns
        else if q > 0 && d mod q = 0 then learn st k (d / q) ns
        else
          fail ~by:st.by st.p.text "%s is %d in %s, which %s does not divide"
            (group_text st.p ns) d (st.label k)
            (if q < 0 then "a product past an int" else string_of_int q);
        solve st k s (a + 1) left l
      end

let rec pass st k left ls xs =
  match (ls, xs) with
  | l :: ls, (_, s) :: xs -> pass st (k + 1) (solve st k s 0 left l) ls xs
  | _ -> left

(* Passes over the operands until one leaves no axis, or as many as the pass
   before it left: that one learned nothing. *)
let rec passes st left ls xs =
  let left' = pass st 0 0 ls xs in
  if left' > 0 && left' < left then passes st left' ls xs

(* Raises if a group of the layouts [ls] holds an unknown name. *)
let solved st ls =
  let unknown n = st.ext.(n) < 0 in
  let group k ns =
    if List.exists unknown ns then
      fail ~by:st.by st.p.text "%s in %s leaves %s unknown; give one in ~sizes"
        (group_text st.p ns) (st.label k)
        (String.concat " and " (List.map (name st.p) (List.filter unknown ns)))
  in
  List.iteri (fun k l -> List.iter (group k) l) ls

(* Raises if an axis of the result's layout on multiplies past an int. *)
let rec bounded st = function
  | [] -> ()
  | ns :: l ->
      if product st.ext ns < 0 then
        fail ~by:st.by st.p.text "%s in the result multiplies past an int"
          (group_text st.p ns);
      bounded st l

let shape ext l =
  let s = Array.make (List.length l) 0 in
  let rec fill a = function
    | [] -> s
    | ns :: l ->
        s.(a) <- product ext ns;
        fill (a + 1) l
  in
  fill 0 l

let resolve ~by ~sizes ~label p xs =
  let c = covered ~by ~label p 0 0 p.operands xs in
  let m = Array.length p.names + c in
  let ext = Array.make m (-1) in
  let st = { by; p; label; ext; where = Array.make m (-1) } in
  (* Every layout writes [...], or none does. *)
  let operands, result =
    if covers p p.result then
      (List.map (spelled p c) p.operands, spelled p c p.result)
    else (p.operands, p.result)
  in
  given st sizes;
  passes st max_int operands xs;
  if Array.mem (-1) ext then solved st operands;
  bounded st result;
  (~extents:ext, ~operands, ~result)

(* Movements *)

(* The axes of the layout [l] between its split and its merge: each name of
   other than one element, and each axis of one element whole. The reshapes then
   add and drop no axis of one element: front-to-back pairing would guess
   which. *)
let rec parts ext l =
  match l with
  | [] -> l
  | (([] | [ _ ]) as ns) :: rest ->
      let rest' = parts ext rest in
      if rest' == rest then l else ns :: rest'
  | ns :: rest -> (
      match List.filter (fun n -> ext.(n) <> 1) ns with
      | [] -> ns :: parts ext rest
      | ns -> List.map (fun n -> [ n ]) ns @ parts ext rest)

(* The first axis of [src], from the [a]th on, whose first name is [n], or
   [-1]. *)
let rec axis src (n : int) a =
  if a = Array.length src then -1
  else match src.(a) with m :: _ when m = n -> a | _ -> axis src n (a + 1)

(* The place in [src] of each axis of [dst], [-1] for an axis of one element
   that [dst] adds. A name [src] repeats has an axis for each place, taken in
   order. *)
let axis_map src dst =
  let src = Array.of_list src in
  let rec take = function
    | [] -> -1
    | n :: ns ->
        let a = axis src n 0 in
        if a < 0 then take ns
        else begin
          src.(a) <- [];
          a
        end
  in
  Iarray.of_list (List.map take dst)

let rec is_identity map i =
  i = Iarray.length map || (Iarray.get map i = i && is_identity map (i + 1))

let rec same l l' =
  l == l'
  ||
  match (l, l') with
  | ns :: l, ns' :: l' -> List.equal Int.equal ns ns' && same l l'
  | _ -> false

(* The axis of [l] that each axis of [l'] is where [l] holds its group as it is,
   taken in order, else [-1]. *)
let own l l' =
  let l = Array.of_list l in
  let taken = Array.make (Array.length l) false in
  let rec find ns a =
    if a = Array.length l then -1
    else if (not taken.(a)) && List.equal Int.equal l.(a) ns then begin
      taken.(a) <- true;
      a
    end
    else find ns (a + 1)
  in
  Array.of_list (List.map (fun ns -> find ns 0) l')

let between ext src dst =
  if same src dst then []
  else
    let module M = Nx_array.Move in
    let reshape l l' =
      if same l l' then []
      else
        let s = shape ext l' and s0 = shape ext l in
        if s0 = s then []
        else if Array.mem 0 s then Route.stated s0 s (own l l')
        else [ M.Reshape (Iarray.of_array s) ]
    in
    let split = parts ext src and merge = parts ext dst in
    let map = axis_map split merge in
    let still = Iarray.length map = List.length split && is_identity map 0 in
    reshape src split
    @ (if still then [] else [ M.Permute map ])
    @ reshape merge dst

let moves ~by ~sizes p x =
  match p.operands with
  | [ _ ] when not p.plain ->
      fail ~by p.text
        "takes a diagonal or sums within one operand; use Nx.einsum"
  | [ _ ] ->
      let label _ = "x" in
      let ~extents, ~operands, ~result = resolve ~by ~sizes ~label p [ x ] in
      between extents (List.hd operands) result
  | operands ->
      fail ~by p.text "has %d operands; use Nx.einsum" (List.length operands)
