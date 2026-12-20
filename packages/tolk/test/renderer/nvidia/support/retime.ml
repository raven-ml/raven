(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk

exception Left_out of string

type need = Settle.dependence -> Ptxas.use -> Ptxas.use option -> Settle.need

let left_out fmt = Printf.ksprintf (fun s -> raise (Left_out s)) fmt

let read_words code =
  let read = Ptxas.reader () in
  Array.init
    (String.length code / Ptxas.bytes)
    (fun i ->
      match read code (i * Ptxas.bytes) with
      | Some word -> word
      | None ->
          let opcode = String.get_uint16_le code (i * Ptxas.bytes) land 0xfff in
          left_out "no row for opcode %#x" opcode)

(* The words that may run after each. A call is followed by the function's first
   word, and a return by the words after the calls of the functions that reach
   it. *)
let next (words : Ptxas.word array) =
  let count = Array.length words in
  let at byte = byte / Ptxas.bytes in
  let after i = if i + 1 < count then [ i + 1 ] else [] in
  let unless_guarded i nexts =
    if words.(i).is_guarded then nexts @ after i else nexts
  in
  (* The returns that [first] reaches, going past the calls. *)
  let returns first =
    let seen = Hashtbl.create 64 in
    let rec reach found = function
      | [] -> found
      | i :: rest when Hashtbl.mem seen i -> reach found rest
      | i :: rest -> (
          Hashtbl.add seen i ();
          match words.(i).flow with
          | Returns -> reach (i :: found) (unless_guarded i [] @ rest)
          | Ends -> reach found (unless_guarded i [] @ rest)
          | Jumps l -> reach found (unless_guarded i [ at l ] @ rest)
          | Calls _ | Goes_on | Pads -> reach found (after i @ rest))
    in
    reach [] [ first ]
  in
  let returned = Hashtbl.create 16 in
  let add_call i (w : Ptxas.word) =
    match w.flow with
    | Calls l ->
        List.iter (fun r -> Hashtbl.add returned r (i + 1)) (returns (at l))
    | _ -> ()
  in
  Array.iteri add_call words;
  Array.mapi
    (fun i (w : Ptxas.word) ->
      match w.flow with
      | Goes_on | Pads -> after i
      | Ends -> unless_guarded i []
      | Jumps l | Calls l -> unless_guarded i [ at l ]
      | Returns ->
          let calls = List.sort_uniq compare (Hashtbl.find_all returned i) in
          unless_guarded i calls)
    words

let words code =
  let words = read_words code in
  (words, next words)

(* A label stands where a jump, a call or a return goes. *)
let labels words next =
  let is_label = Array.make (Array.length words) false in
  let add i (w : Ptxas.word) =
    match w.flow with
    | Jumps _ | Calls _ | Returns ->
        List.iter (fun j -> is_label.(j) <- true) next.(i)
    | Goes_on | Ends | Pads -> ()
  in
  Array.iteri add words;
  is_label

type line = Label | Word of int

let longest = 15

(* The words that do nothing are room for the cycles of the one before them, as
   they are in what tolk assembles, so they are no lines. *)
let code ?(need = Ptxas.need) code =
  let words, next = words code in
  let is_label = labels words next in
  let lines =
    let line i (w : Ptxas.word) =
      (if is_label.(i) then [ Label ] else [])
      @ if w.flow = Pads then [] else [ Word i ]
    in
    List.concat (Array.to_list (Array.mapi line words))
  in
  let touches = function
    | Label -> { Settle.reads = []; writes = []; closes = true }
    | Word i -> words.(i).touched
  in
  let settled = Settle.settle ~touches ~need lines in
  let counters = Nvidia.count (List.map snd settled) in
  let out = Bytes.of_string code in
  let controls = Array.make (Array.length words) (Nvidia.delay 1) in
  let pads i =
    let rec count n =
      let j = i + n + 1 in
      let is_pad = j < Array.length words && words.(j).flow = Pads in
      if is_pad && not is_label.(j) then count (n + 1) else n
    in
    count 0
  in
  (* The cycles from each word to the next that does something, and the word
     before it with no label between them. What a word has no room for is put
     before it, where it leaves the later words as far from those before it. Too
     little may be left after the word itself, which the checker sees. *)
  let spans = Array.map (fun (w : Ptxas.word) -> w.least) words in
  let before = Array.make (Array.length words) None in
  let rec stall i cycles =
    let room = longest * (pads i + 1) in
    spans.(i) <- max spans.(i) (min cycles room);
    if cycles > room then
      match before.(i) with
      | None -> left_out "no room for %d cycles" cycles
      | Some j -> stall j (spans.(j) + cycles - room)
  in
  (* [last] is the word before the line, and [waits] the counters that the
     labels since then wait for, which the next word does. *)
  let add (last, waits) ((line, (w : Settle.wait)), (c : Nvidia.control)) =
    let waits = c.waits @ waits in
    if w.cycles > 1 then Option.iter (fun i -> stall i w.cycles) last;
    match line with
    | Label -> (None, waits)
    | Word i ->
        controls.(i) <- { c with waits };
        before.(i) <- last;
        (Some i, [])
  in
  ignore (List.fold_left add (None, []) (List.combine settled counters));
  (* The cycles of a word, over it and the ones that do nothing after it. *)
  let fill i (w : Ptxas.word) =
    let pads = pads i in
    let left = ref spans.(i) in
    if w.flow <> Pads then
      for j = i to i + pads do
        let least = if j = i then w.least else 1 in
        let cycles = max least (min longest (!left - (i + pads - j))) in
        let { Nvidia.yields; _ } = Nvidia.delay cycles in
        controls.(j) <- { (controls.(j)) with cycles; yields };
        left := !left - cycles
      done
  in
  Array.iteri fill words;
  let kept i =
    if i + 1 = Array.length words || is_label.(i + 1) then []
    else
      let line (w : Nvidia.word) = Listing.Ins (w.row, w.args) in
      match (words.(i).own, words.(i + 1).own) with
      | Some word, Some next -> Nvidia.kept (line word) (line next)
      | _ -> []
  in
  let put i c =
    Nvidia.reschedule out (i * Ptxas.bytes) { c with kept = kept i }
  in
  Array.iteri put controls;
  Bytes.unsafe_to_string out

let check ?(need = Ptxas.need) code =
  let words, next = words code in
  let word i (w : Ptxas.word) =
    {
      Timing.text = w.text;
      touched = w.touched;
      least = w.least;
      cycles = w.control.cycles;
      waits = w.control.waits;
      written = w.control.written;
      read = w.control.read;
      next = next.(i);
    }
  in
  Timing.check_controls
    (Array.map (fun (w : Ptxas.word) -> (w.own, w.control)) words);
  Timing.check ~raised:Nvidia.raised ~need (Array.mapi word words)

let cubin f obj =
  match Rig_elf.of_string obj with
  | Error e -> left_out "%s" e
  | Ok elf ->
      let obj = Bytes.of_string obj in
      let code (s : Rig_elf.section) =
        if String.starts_with s.name ~prefix:".text." then
          Bytes.blit_string
            (f (Bytes.sub_string obj s.at s.length))
            0 obj s.at s.length
      in
      Iarray.iter code elf.sections;
      Bytes.unsafe_to_string obj
