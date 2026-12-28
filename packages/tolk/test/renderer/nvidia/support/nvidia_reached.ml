(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk
open Nvidia
open Reached

(* A register holds 32 bits, from 0, or [None] where they are not known. *)
type thread = {
  registers : int option array;
  predicates : bool option array;
  stack : (int, int option) Hashtbl.t; (* its own memory, by 4 bytes *)
  constant : int -> int option; (* the 4 bytes at a place of the constants *)
  special : int -> int option;
  mutable meetings : int list; (* the convergence registers it holds *)
  mutable reached : access list; (* the last first *)
}

type next = Goes_on | Jumps of int | Ends

let word_bytes = 16
let map2 f a b = match (a, b) with Some a, Some b -> Some (f a b) | _ -> None
let bit n i = n land (1 lsl i) <> 0

(* Registers *)

let get t n = if n = zero then Some 0 else t.registers.(n)
let set t n x = if n <> zero then t.registers.(n) <- Option.map low x

(* The 64 bits of two registers, and of what a source says is the first. *)
let wide lo hi =
  map2
    (fun lo hi -> Int64.(logor (of_int lo) (shift_left (of_int hi) 32)))
    lo hi

let get_wide t n = wide (get t n) (if n = zero then Some 0 else get t (n + 1))

let set_wide t n x =
  let half at = Option.map (fun x -> Int64.(to_int (shift_right x at))) x in
  set t n (half 0);
  if n <> zero then set t (n + 1) (half 32)

let holds t n = if n = always then Some true else t.predicates.(n - predicate 0)
let set_holds t n x = if n <> always then t.predicates.(n - predicate 0) <- x

(* Words *)

(* An integer compare, by its number. *)
let compared = function
  | 0 -> fun _ _ -> false
  | 1 -> ( < )
  | 2 -> ( = )
  | 3 -> ( <= )
  | 4 -> ( > )
  | 5 -> ( <> )
  | 6 -> ( >= )
  | _ -> fun _ _ -> true

(* That of 64 bits whose high halves are [a] and [b], where [below] is that of
   the low ones. *)
let compared_past number a b below =
  let is c = compared number (c : int) 0 in
  let c = compare a b in
  if c = 0 then below else is c

(* The bits whose places are where those of [a], [b] and [c] number a bit of
   [table]. *)
let by_table table a b c =
  let at i = (4 * Bool.to_int (bit a i)) + (2 * Bool.to_int (bit b i)) in
  let has i = bit table (at i + Bool.to_int (bit c i)) in
  List.fold_left
    (fun d i -> if has i then d lor (1 lsl i) else d)
    0 (List.init 32 Fun.id)

let shifted kind lo count hi =
  let long f =
    let x = Int64.(logor (of_int lo) (shift_left (of_int hi) 32)) in
    f x (min count 63)
  in
  match kind with
  | "l.u32" -> if count > 31 then 0 else lo lsl count
  | "r.u32.hi" -> if count > 31 then 0 else hi lsr count
  | "r.s32.hi" -> signed hi asr min count 31
  | "l.u64.hi" when count > 63 -> 0
  | "l.u64.hi" ->
      long (fun x n -> Int64.(to_int (shift_right_logical (shift_left x n) 32)))
  | "r.u64" when count > 63 -> 0
  | "r.u64" -> long (fun x n -> Int64.(to_int (shift_right_logical x n)))
  | "r.s64" -> long (fun x n -> Int64.(to_int (shift_right x n)))
  | _ -> refuse "no shift is named shf.%s" kind

let bytes_of_width = function
  | "u8" | "s8" -> 1
  | "u16" | "s16" -> 2
  | "b32" -> 4
  | "b64" -> 8
  | "b128" -> 16
  | w -> refuse "no width is named %s" w

(* Of the registers that an object states, those that no word names. *)
let kept_by_processor = 2

(* What a thread does at the word [w] of [kernel]. *)
let run (kernel : Rig_nv_abi.Cubin.kernel) (w : word) : thread -> next =
  let name = w.row.name in
  let kinds = Array.of_list (List.map (fun o -> o.Word.kind) w.row.operands)
  and args = Array.of_list w.args in
  let register n =
    match args.(n) with
    | Register r -> r
    | _ -> refuse "%s: operand %d is no register" name n
  and number n =
    match args.(n) with
    | Immediate i -> i
    | _ -> refuse "%s: operand %d is no number" name n
  in
  let units = function Rd units | R (units, _) -> units | _ -> 0 in
  Array.iter2
    (fun kind arg ->
      match arg with
      | Register r when units kind > 0 && r <> zero ->
          if r + units kind > kernel.registers - kept_by_processor then
            refuse "%s: r%d is past the kernel's registers" name r
      | _ -> ())
    kinds args;
  let value n t =
    match args.(n) with
    | Register r -> get t r
    | Immediate at when kinds.(n) = Constant -> t.constant at
    | Immediate i -> Some (low i)
    | Label _ -> refuse "%s: a label is no value" name
  and wide_value n t =
    match args.(n) with
    | Immediate at when kinds.(n) = Constant ->
        wide (t.constant at) (t.constant (at + 4))
    | _ -> get_wide t (register n)
  and condition n t = holds t (register n) in
  let known what = function
    | Some x -> x
    | None -> refuse "%s: its %s depends on what is not known" name what
  in
  let goes f t =
    f t;
    Goes_on
  in
  let gives f = goes (fun t -> set t (register 0) (f t)) in
  let decides f = goes (fun t -> set_holds t (register 0) (f t)) in
  (* Whether the source [letter] of a sum is negated. *)
  let is_negated letter =
    let at = Array.length args - 1 in
    match kinds.(at) with
    | Sum_signs letters -> (
        match String.index_opt letters letter with
        | Some i -> bit (number at) i
        | None -> false)
    | _ -> refuse "%s has no signs" name
  in
  let turned letter x = if is_negated letter then low (lnot x) else x in
  let negated letter x = turned letter x + Bool.to_int (is_negated letter) in
  let reach t space ~writes at bytes =
    if space = Shared && (at < 0 || at + bytes > kernel.shared_bytes) then
      refuse "%s: %d is outside the kernel's shared memory" name at;
    t.reached <- { space; writes; at; bytes } :: t.reached
  in
  let global n t =
    Int64.to_int (known "address" (get_wide t (register n))) + number (n + 1)
  and near n t = known "address" (get t (register n)) + number (n + 1) in
  (* What [w] writes is not known. *)
  let forget t =
    let written n = function
      | Rd units when register n <> zero ->
          List.iter
            (fun k -> set t (register n + k) None)
            (List.init units Fun.id)
      | Pd -> set_holds t (register n) None
      | _ -> ()
    in
    Array.iteri written kinds
  in
  let act =
    match String.split_on_char '.' w.row.mnemonic with
    | [ "mov" ] -> gives (value 1)
    | [ "s2r" ] -> gives (fun t -> t.special (number 1))
    | [ "sel" ] ->
        gives (fun t ->
            Option.bind (condition 3 t) (fun c -> value (if c then 1 else 2) t))
    | [ "iadd3" ] ->
        gives (fun t ->
            let sum = map2 ( + ) in
            let part letter n = Option.map (negated letter) (value n t) in
            sum (part 'a' 1) (sum (part 'b' 2) (part 'c' 3)))
    | [ "iadd"; "co" ] ->
        goes (fun t ->
            let part letter n = Option.map (negated letter) (value n t) in
            let sum = map2 ( + ) (part 'a' 2) (part 'b' 3) in
            set t (register 0) sum;
            set_holds t (register 1) (Option.map (fun s -> s <> low s) sum))
    | [ "iadd"; "x" ] ->
        gives (fun t ->
            let part letter n = Option.map (turned letter) (value n t) in
            let carry = Option.map Bool.to_int (condition 3 t) in
            map2 ( + ) (map2 ( + ) (part 'a' 1) (part 'b' 2)) carry)
    | [ "imad" ] ->
        let product a b = Int64.(to_int (mul (of_int a) (of_int b))) in
        gives (fun t ->
            map2 ( + ) (map2 product (value 1 t) (value 2 t)) (value 3 t))
    | [ "imad"; "wide"; of_type ] ->
        let read = if of_type = "s32" then signed else low in
        let product a b = Int64.(mul (of_int (read a)) (of_int (read b))) in
        goes (fun t ->
            let product = map2 product (value 1 t) (value 2 t) in
            set_wide t (register 0) (map2 Int64.add product (wide_value 3 t)))
    | [ "lop3" ] ->
        gives (fun t ->
            let of_two = map2 (by_table (number 4)) (value 1 t) (value 2 t) in
            map2 (fun f c -> f c) of_two (value 3 t))
    | "shf" :: kind ->
        let kind = String.concat "." kind in
        gives (fun t ->
            let of_two = map2 (shifted kind) (value 1 t) (value 2 t) in
            map2 (fun f hi -> f hi) of_two (value 3 t))
    | [ "sgxt" ] ->
        let unused = 32 - min 32 (number 2) in
        gives (fun t ->
            Option.map (fun a -> signed (a lsl unused) asr unused) (value 1 t))
    | [ "imnmx"; extremum; of_type ] ->
        let read = if of_type = "s32" then signed else low in
        let f = if extremum = "min" then min else max in
        gives (fun t ->
            map2 (fun a b -> f (read a) (read b)) (value 1 t) (value 2 t))
    | [ "isetp"; of_type ] ->
        let read = if of_type = "s32" then signed else low in
        let f a b = compared (number 3) (read a) (read b) in
        decides (fun t -> map2 f (value 1 t) (value 2 t))
    | [ "isetp"; "ex"; of_type ] ->
        let read = if of_type = "s32" then signed else low in
        let f a b = compared_past (number 4) (read a) (read b) in
        decides (fun t ->
            map2
              (fun f below -> f below)
              (map2 f (value 1 t) (value 2 t))
              (condition 3 t))
    | [ "isetp"; join; of_type ] ->
        let read = if of_type = "s32" then signed else low in
        let f a b = compared (number 4) (read a) (read b) in
        let join = if join = "and" then ( && ) else ( || ) in
        decides (fun t ->
            map2 join (map2 f (value 1 t) (value 2 t)) (condition 3 t))
    | [ "plop3" ] ->
        let f a b c =
          let n p = Bool.to_int p in
          bit (number 4) ((4 * n a) + (2 * n b) + n c)
        in
        decides (fun t ->
            map2
              (fun f c -> f c)
              (map2 f (condition 1 t) (condition 2 t))
              (condition 3 t))
    | [ "ldc"; w ] ->
        goes (fun t ->
            let at = known "address" (value 1 t) + number 2 in
            if w = "b64" then
              set_wide t (register 0)
                (wide (t.constant at) (t.constant (at + 4)))
            else set t (register 0) (t.constant at))
    | [ "ldg"; w ] ->
        goes (fun t ->
            reach t Global ~writes:false (global 1 t) (bytes_of_width w);
            forget t)
    | [ "stg"; w ] ->
        goes (fun t ->
            reach t Global ~writes:true (global 0 t) (bytes_of_width w))
    | [ "lds"; w ] ->
        goes (fun t ->
            reach t Shared ~writes:false (near 1 t) (bytes_of_width w);
            forget t)
    | [ "sts"; w ] ->
        goes (fun t ->
            reach t Shared ~writes:true (near 0 t) (bytes_of_width w))
    | [ "ldgsts"; w ] ->
        goes (fun t ->
            if known "predicate" (condition 4 t) then
              reach t Global ~writes:false (global 2 t) (bytes_of_width w);
            reach t Shared ~writes:true (near 0 t) (bytes_of_width w))
    | [ "stl"; w ] ->
        goes (fun t ->
            let at = near 0 t and bytes = bytes_of_width w in
            for k = 0 to ((bytes + 3) / 4) - 1 do
              let x = if bytes < 4 then None else get t (register 2 + k) in
              let x = if register 2 = zero then Some 0 else x in
              Hashtbl.replace t.stack ((at / 4) + k) x
            done)
    | [ "ldl"; w ] ->
        goes (fun t ->
            let at = near 1 t and bytes = bytes_of_width w in
            forget t;
            if bytes >= 4 then
              for k = 0 to (bytes / 4) - 1 do
                let x = Hashtbl.find_opt t.stack ((at / 4) + k) in
                set t (register 0 + k) (Option.join x)
              done)
    | [ "bra" ] -> (
        match args.(0) with
        | Label l -> fun _ -> Jumps l
        | _ -> refuse "%s goes to no label" name)
    | [ "bssy" ] ->
        let meeting = register 0 in
        goes (fun t ->
            if List.mem meeting t.meetings then
              refuse "%s: the register keeps another meeting" name;
            t.meetings <- meeting :: t.meetings)
    | [ "bsync" ] ->
        let meeting = register 0 in
        goes (fun t ->
            if not (List.mem meeting t.meetings) then
              refuse "%s: the register keeps no meeting" name;
            t.meetings <- List.filter (( <> ) meeting) t.meetings)
    | [ "exit" ] ->
        fun t ->
          if t.meetings <> [] then refuse "a thread ends that others wait for";
          Ends
    | _ -> goes forget
  in
  match Array.find_index (fun kind -> kind = When) kinds with
  | None -> act
  | Some at ->
      let wanted = number at = 0 in
      let computes = w.row.code.time = Fma in
      fun t ->
        let holds = condition (at + 1) t in
        if computes && holds = None then goes forget t
        else if known "guard" holds = wanted then act t
        else Goes_on

(* Programs *)

let kernel_of prg =
  match Rig_nv_abi.Cubin.of_string (binary prg) with
  | Error e -> refuse "%s" e
  | Ok cubin -> (
      match Rig_nv_abi.Cubin.kernel cubin Renderer.symbol with
      | Some k ->
          let image = Rig_nv_abi.Cubin.image cubin ~base:0 in
          (k, String.sub image k.code k.code_bytes)
      | None -> refuse "the object has no kernel")

(* Where the constants hold the top of the stack, which stands anywhere here. *)
let stack_top_at = 0x28
let stack_top = 0x10_0000

let threads ~argument prg =
  let kernel, code = kernel_of prg and read = reader (rows ()) in
  let words =
    Array.init
      (String.length code / word_bytes)
      (fun i ->
        match read code (i * word_bytes) with
        | Some w -> run kernel w
        | None -> refuse "the word %d is of no row" i)
  in
  let argument = arguments ~argument ~bytes:kernel.params_bytes prg in
  let constant at =
    if at = stack_top_at then Some stack_top
    else argument (at - kernel.params_offset)
  in
  let blocks, inside = indices prg in
  let thread block own =
    let special n =
      if n >= tid && n < tid + 3 then Some own.(n - tid)
      else if n >= ctaid && n < ctaid + 3 then Some block.(n - ctaid)
      else None
    in
    let t =
      {
        registers = Array.make 256 None;
        predicates = Array.make 7 None;
        stack = Hashtbl.create 8;
        constant;
        special;
        meetings = [];
        reached = [];
      }
    in
    follow (fun at ->
        match words.(at / word_bytes) t with
        | Goes_on -> Some (at + word_bytes)
        | Jumps l -> Some l
        | Ends -> None);
    List.rev t.reached
  in
  List.concat_map (fun b -> List.map (thread b) inside) blocks
