(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module B = Rig.Buffer
module M = Map.Make (Int)

(* A partial file: its name, its length, and the buffers that hold its bytes,
   each by the offset of its first. They are disjoint, and none is written once
   held, so partial files and values share them. *)
type t = { name : string; length : int; pieces : B.t M.t }

let v ~name ~length =
  if length < 0 then
    Fail.invalid_argf "Nx_io.Partial.v: length %d is negative" length;
  { name; length; pieces = M.empty }

let name p = p.name
let length p = p.length

(* The piece that holds byte [pos], or the one before it. *)
let piece p pos = M.find_last_opt (fun k -> k <= pos) p.pieces

(* [over p ~pos n f] applies [f] to each piece that holds some of the [n] bytes
   from [pos], in order, with the first of them and the byte past the last. *)
let over p ~pos n f =
  let first = match piece p pos with Some (k, _) -> k | None -> pos in
  Seq.take_while (fun (k, _) -> k < pos + n) (M.to_seq_from first p.pieces)
  |> Seq.iter (fun (k, b) ->
      let lo = Int.max k pos and hi = Int.min (k + B.length b) (pos + n) in
      if lo < hi then f (k, b) lo hi)

(* The ranges of the [n] bytes from [pos] that no piece holds, in order. *)
let gaps p ~pos n =
  match piece p pos with
  | Some (k, b) when k + B.length b >= pos + n -> []
  | _ ->
      let gaps = ref [] and upto = ref pos in
      let gap lo = if lo > !upto then gaps := (!upto, lo - !upto) :: !gaps in
      over p ~pos n (fun _ lo hi ->
          gap lo;
          upto := hi);
      gap (pos + n);
      List.rev !gaps

(* Reading *)

exception Lacking of (int * int) list

(* The [n] bytes from [pos] in the one piece that holds them all, if any. *)
let in_piece p ~pos n =
  match piece p pos with
  | Some (k, b) when k + B.length b >= pos + n ->
      Some (B.view b ~first:(pos - k) ~length:n)
  | _ -> None

let together p ~pos n =
  Storage.within ~length:p.length ~pos n;
  Option.is_some (in_piece p ~pos n)

let need p ~pos n =
  Storage.within ~length:p.length ~pos n;
  match gaps p ~pos n with [] -> () | rs -> raise (Lacking rs)

(* The [n] bytes from [pos], copied into [room ()] where they cross pieces. *)
let view_in p room ~pos n =
  Storage.within ~length:p.length ~pos n;
  match in_piece p ~pos n with
  | Some b -> b
  | None ->
      need p ~pos n;
      let dst = B.view (room ()) ~first:0 ~length:n in
      over p ~pos n (fun (k, b) lo hi ->
          let length = hi - lo in
          B.copy
            ~src:(B.view b ~first:(lo - k) ~length)
            ~dst:(B.view dst ~first:(lo - pos) ~length));
      dst

let view p ~pos n = view_in p (fun () -> B.create Rig.host n) ~pos n

(* Beside [reads], which takes ranges known beforehand, for an HDF5 window: a
   chunk never written has no range to index. *)
let reader p ~most =
  let room = lazy (B.create Rig.host most) in
  fun ~pos n f -> Storage.read (view_in p (fun () -> Lazy.force room) ~pos n) f

let string p ~pos n = Storage.string (view p ~pos n) ~pos:0 n

type lacks = (int * int) list ref

let attempt lacks f =
  match f () with
  | x -> Some x
  | exception Lacking rs ->
      lacks := List.rev_append rs !lacks;
      None

let gather f =
  let lacks = ref [] in
  match f lacks with
  | x -> if !lacks = [] then x else raise (Lacking !lacks)
  | exception Lacking rs -> raise (Lacking (List.rev_append rs !lacks))
  | exception Fail.Malformed _ when !lacks <> [] -> raise (Lacking !lacks)

let reads p count range =
  (* One search for the span of the ranges, rather than one for each. *)
  let lo = ref p.length and hi = ref 0 and most = ref 0 in
  for i = 0 to count - 1 do
    let pos, n = range i in
    Storage.within ~length:p.length ~pos n;
    lo := Int.min !lo pos;
    hi := Int.max !hi (pos + n);
    most := Int.max !most n
  done;
  match piece p !lo with
  | Some (k, b) when k + B.length b >= !hi ->
      fun i f ->
        let pos, n = range i in
        Storage.read (B.view b ~first:(pos - k) ~length:n) f
  | _ ->
      let lacks i =
        let pos, n = range i in
        gaps p ~pos n
      in
      let rs = List.concat (List.init count lacks) in
      if rs <> [] then raise (Lacking rs);
      let read = reader p ~most:!most in
      fun i f ->
        let pos, n = range i in
        read ~pos n f

(* [rs] sorted, disjoint, and merged where they touch. *)
let ranges rs =
  let merge acc (at, n) =
    match acc with
    | (a, m) :: rest when at <= a + m -> (a, Int.max m (at + n - a)) :: rest
    | _ -> (at, n) :: acc
  in
  List.sort compare rs |> List.fold_left merge [] |> List.rev

type error = [ `Missing of (int * int) list | `Malformed of string ]
type 'e source = { file : t; run : 'a. (unit -> 'a) -> ('a, 'e) result }

let part p =
  let run f =
    match Fail.file p.name f with
    | x -> Ok x
    | exception Lacking rs -> Error (`Missing (ranges rs))
    | exception Fail.Malformed m -> Error (`Malformed m)
  in
  { file = p; run }

let whole ~name b =
  let file = { name; length = B.length b; pieces = M.singleton 0 b } in
  { file; run = (fun f -> Fail.decode name f) }

(* Adding *)

let add p ~at s =
  let n = String.length s in
  if at < 0 || at > p.length - n then
    Fail.invalid_argf
      "Nx_io.Partial.add: %d bytes at byte %d lie outside the file's %d" n at
      p.length;
  over p ~pos:at n (fun (k, b) lo hi ->
      Storage.read b (fun held ->
          for i = lo to hi - 1 do
            if held.{i - k} <> Char.code s.[i - at] then
              Fail.failf "%s: byte %d differs from the byte already held" p.name
                i
          done));
  let hold pieces (pos, n) =
    let b = B.create Rig.host n in
    B.blit_from_string s (pos - at) b 0 n;
    M.add pos b pieces
  in
  { p with pieces = List.fold_left hold p.pieces (gaps p ~pos:at n) }
