(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk
open Amd
open Reached

(* The bits of a register, of which [sure] are known. *)
type word = { bits : int; sure : int }

let is_vector r = r >= vector 0
let all = 0xffff_ffff
let unknown = { bits = 0; sure = 0 }
let exactly n = { bits = low n; sure = all }
let of_known = Option.fold ~none:unknown ~some:exactly
let known w = if w.sure = all then Some w.bits else None
let bit n i = n land (1 lsl i) <> 0
let bit_of w i = if bit w.sure i then Some (bit w.bits i) else None
let map2 f a b = match (a, b) with Some a, Some b -> Some (f a b) | _ -> None

(* A bit of two is known where one decides it. *)
let ( &&& ) a b =
  let zeros w = w.sure land lnot w.bits in
  let ones = a.bits land b.bits in
  { bits = ones; sure = ones lor zeros a lor zeros b }

let opposite w = { w with bits = w.sure land lnot w.bits }
let ( ||| ) a b = opposite (opposite a &&& opposite b)

let differ a b =
  let sure = a.sure land b.sure in
  { bits = a.bits lxor b.bits land sure; sure }

let is_not_zero w =
  if w.bits <> 0 then Some true else if w.sure = all then Some false else None

(* 64 bits, of the words of the low half and of the high one. *)

let wide low high =
  let join low high =
    Int64.(logor (of_int low) (shift_left (of_int high) 32))
  in
  map2 join (known low) (known high)

let halves x =
  let half at = Option.map (fun x -> Int64.(to_int (shift_right x at))) x in
  (of_known (half 0), of_known (half 32))

type wave = {
  started : int; (* A bit for each of its threads. *)
  scalars : word array;
  mutable scc : bool option;
  vectors : word array array; (* Each register's, by lane. *)
  frame : (int * int, word) Hashtbl.t; (* By lane, and by 4 bytes. *)
  argument : int -> int option; (* The 4 bytes at a place of the arguments. *)
  reached : access list array; (* By lane, the last first. *)
}

let lanes = 32

(* The address of the arguments: a place that no buffer of a test has, from
   which that of a second program's passes 32 bits. *)
let arguments_at = (1 lsl 60) + 0xffff_fff0

(* Arithmetic *)

let shifted_left a n = low (a lsl (n land 31))
let shifted_right a n = a lsr (n land 31)
let shifted_signed a n = signed a asr (n land 31)

(* The [count] bits of [a] from the bit [from]. *)
let field ~is_signed a from count =
  let count = min count (32 - from) in
  if count = 0 then 0
  else
    let x = (a lsr from) land ((1 lsl count) - 1) in
    if is_signed && bit x (count - 1) then x - (1 lsl count) else x

(* The operation of 32 bits that a name has once its prefix and its type's are
   off, on what the text says first. *)
let compute name =
  match name with
  | "add_nc_u32" | "add_co_u32" -> Some ( + )
  | "sub_nc_u32" | "sub_co_u32" -> Some ( - )
  | "mul_i32" | "mul_lo_u32" ->
      Some (fun a b -> Int64.(to_int (mul (of_int a) (of_int b))))
  | "min_i32" -> Some (fun a b -> min (signed a) (signed b))
  | "max_i32" -> Some (fun a b -> max (signed a) (signed b))
  | "min_u32" -> Some min
  | "max_u32" -> Some max
  | "lshl_b32" -> Some shifted_left
  | "lshr_b32" -> Some shifted_right
  | "ashr_i32" -> Some shifted_signed
  | "lshlrev_b32" -> Some (Fun.flip shifted_left)
  | "lshrrev_b32" -> Some (Fun.flip shifted_right)
  | "ashrrev_i32" -> Some (Fun.flip shifted_signed)
  | "bfe_u32" | "bfe_i32" ->
      let is_signed = name = "bfe_i32" in
      Some (fun a at -> field ~is_signed a (at land 31) ((at lsr 16) land 127))
  | _ -> None

let compute_three = function
  | "add3_u32" -> Some (fun a b c -> a + b + c)
  | "lshl_add_u32" -> Some (fun a n c -> shifted_left a n + c)
  | "mad_u32_u24" ->
      let part x = x land 0xff_ffff in
      Some (fun a b c -> (part a * part b) + c)
  | ("bfe_u32" | "bfe_i32") as name ->
      let is_signed = name = "bfe_i32" in
      Some
        (fun a from count -> field ~is_signed a (from land 31) (count land 31))
  | _ -> None

let compute_bits = function
  | "and_b32" | "and_b64" -> Some ( &&& )
  | "or_b32" | "or_b64" -> Some ( ||| )
  | "xor_b32" | "xor_b64" -> Some differ
  | "and_not1_b32" -> Some (fun a b -> a &&& opposite b)
  | _ -> None

let compute_wide = function
  | "add_nc_u64" -> Some Int64.add
  | "sub_nc_u64" -> Some Int64.sub
  | "mul_u64" -> Some Int64.mul
  | _ -> None

(* The shifts of 64 bits, of the value and the count. *)
let shift_wide name =
  let by f = Some (fun x n -> f x (n land 63)) in
  match name with
  | "lshl_b64" | "lshlrev_b64" -> by Int64.shift_left
  | "lshr_b64" | "lshrrev_b64" -> by Int64.shift_right_logical
  | "ashr_i64" | "ashrrev_i64" -> by Int64.shift_right
  | _ -> None

(* Whether [how] holds of integers of the type [dt] that compare as [c]. *)
let holds how c =
  match how with
  | "lt" -> c < 0
  | "eq" -> c = 0
  | "ne" | "lg" -> c <> 0
  | "ge" -> c >= 0
  | _ -> refuse "no comparison is named %s" how

let bytes_of_width = function
  | "u8" | "i8" | "b8" -> 1
  | "u16" | "i16" | "b16" -> 2
  | "b32" -> 4
  | "b64" -> 8
  | "b128" -> 16
  | w -> refuse "no width is named %s" w

(* Words *)

(* The mnemonic without its form and without what the text says of an
   address. *)
let name_of (row : row) =
  let name = List.hd (String.split_on_char ' ' row.mnemonic) in
  let cut suffix name =
    if String.ends_with ~suffix name then
      String.sub name 0 (String.length name - String.length suffix)
    else name
  in
  cut "_e32" (cut "_e64" name)

(* [name] past [prefix], if it starts so. *)
let past prefix name =
  if String.starts_with ~prefix name then
    let n = String.length prefix in
    Some (String.sub name n (String.length name - n))
  else None

type kernel = Rig_amd_abi.Code_object.kernel

(* What a wave does at the word of [row] and [args], and where it goes, [next]
   being the place after it. *)
let run (kernel : kernel) (row : row) args ~next : wave -> int option =
  let name = name_of row in
  let kinds = Array.of_list (List.map (fun o -> o.Word.kind) row.operands)
  and args = Array.of_list args in
  let most_vectors =
    Rig_amd_abi.Code_object.max_vectors ~threads:kernel.max_threads
  in
  let sure what = function
    | Some x -> x
    | None -> refuse "%s: its %s depends on what is not known" row.name what
  in
  let register n =
    match args.(n) with
    | Register r -> r
    | _ -> refuse "%s: operand %d is no register" row.name n
  and number n =
    match args.(n) with
    | Immediate i -> i
    | _ -> refuse "%s: operand %d is no number" row.name n
  in
  let vector r =
    let n = r - Amd.vector 0 in
    if n >= most_vectors then
      refuse "%s: v%d is past the kernel's registers" row.name n;
    n
  in
  let running w = sure "threads" (known w.scalars.(exec)) in
  (* The [k]th register of the operand [n]. *)
  let read ?(k = 0) n w lane =
    match args.(n) with
    | Register r when is_vector r -> w.vectors.(vector (r + k)).(lane)
    | Register r when r = null -> exactly 0
    | Register r -> w.scalars.(r + k)
    | Immediate i -> exactly (if k = 0 then i else i asr 32)
    | Real x when kinds.(n) = Src 1 || kinds.(n) = Ssrc 1 ->
        exactly (Int32.to_int (Int32.bits_of_float x))
    | Real _ | Label _ -> unknown
  in
  let read_wide n w lane = wide (read n w lane) (read ~k:1 n w lane) in
  (* How the operand [n], of the type [dt], compares with the next. *)
  let compared dt n w lane =
    let wide compare =
      map2 compare (read_wide n w lane) (read_wide (n + 1) w lane)
    and narrow of_type =
      let compare a b = compare (of_type a) (of_type b) in
      map2 compare (known (read n w lane)) (known (read (n + 1) w lane))
    in
    match dt with
    | "i64" -> wide Int64.compare
    | "u64" -> wide Int64.unsigned_compare
    | "i32" -> narrow signed
    | _ -> narrow low
  in
  let write_scalar w r x =
    if r >= ttmp 0 && r < null then
      refuse "%s: a kernel does not write it" row.name;
    if r = exec && x.bits land lnot w.started <> 0 then
      refuse "%s: it runs threads that were not started" row.name;
    if r <> null then w.scalars.(r) <- x
  in
  let write_vector ?(k = 0) n w lane x =
    w.vectors.(vector (register n + k)).(lane) <- x
  in
  let write_scalars w x =
    let low, high = halves x in
    write_scalar w (register 0) low;
    write_scalar w (register 0 + 1) high
  and write_vectors w lane x =
    let low, high = halves x in
    write_vector 0 w lane low;
    write_vector ~k:1 0 w lane high
  in
  let each w f =
    let running = running w in
    for lane = 0 to lanes - 1 do
      if bit running lane then f lane
    done
  in
  (* The threads that run where [f] holds, in the scalar [n]. *)
  let write_mask n w f =
    let running = running w in
    let add mask lane =
      if not (bit running lane) then mask
      else
        match f lane with
        | Some true -> { mask with bits = mask.bits lor (1 lsl lane) }
        | Some false -> mask
        | None -> { mask with sure = mask.sure land lnot (1 lsl lane) }
    in
    let none = exactly 0 in
    write_scalar w (register n)
      (List.fold_left add none (List.init lanes Fun.id))
  in
  (* What the word writes is not known. *)
  let forget w =
    let written n = function
      | Vd units | Vsum units ->
          each w (fun lane ->
              for k = 0 to units - 1 do
                write_vector ~k n w lane unknown
              done)
      | Sd units ->
          for k = 0 to units - 1 do
            write_scalar w (register n + k) unknown
          done
      | Maskd -> write_mask n w (fun _ -> None)
      | _ -> ()
    in
    Array.iteri written kinds;
    if row.code.time = Scalar then w.scc <- None
  in
  let goes f w =
    f w;
    Some next
  in
  let gives f =
    goes (fun w -> each w (fun lane -> write_vector 0 w lane (f w lane)))
  in
  let gives_wide f =
    goes (fun w -> each w (fun lane -> write_vectors w lane (f w lane)))
  in
  let reach w lane space ~writes at bytes =
    if space = Shared && (at < 0 || at + bytes > kernel.group_segment) then
      refuse "%s: %d is outside the kernel's shared memory" row.name at;
    w.reached.(lane) <- { space; writes; at; bytes } :: w.reached.(lane)
  in
  (* The sum of the operands [ns], the last an offset. *)
  let address ns w lane =
    let part n =
      match kinds.(n) with
      | V 2 | S 2 | Base -> Int64.to_int (sure "address" (read_wide n w lane))
      | V _ -> sure "address" (known (read n w lane))
      | _ -> number n
    in
    List.fold_left (fun at n -> at + part n) 0 ns
  in
  let last = Array.length args - 1 in
  let count n =
    match kinds.(n) with Vd units | V units | Sd units -> units | _ -> 0
  in
  let scalar name =
    match (name, compute_bits name, compute name, compute_wide name) with
    | "mov_b32", _, _, _ ->
        goes (fun w -> write_scalar w (register 0) (read 1 w 0))
    | "and_saveexec_b32", _, _, _ ->
        goes (fun w ->
            let came = w.scalars.(exec) in
            let left = came &&& read 1 w 0 in
            write_scalar w (register 0) came;
            write_scalar w exec left;
            w.scc <- is_not_zero left)
    | ("cselect_b32" | "cselect_b64"), _, _, _ ->
        goes (fun w ->
            let chosen k =
              match w.scc with
              | Some c -> read ~k (if c then 1 else 2) w 0
              | None -> unknown
            in
            for k = 0 to count 0 - 1 do
              write_scalar w (register 0 + k) (chosen k)
            done)
    | _, Some f, _, _ ->
        goes (fun w ->
            let part k = f (read ~k 1 w 0) (read ~k 2 w 0) in
            let parts = List.init (count 0) part in
            List.iteri (fun k x -> write_scalar w (register 0 + k) x) parts;
            w.scc <- is_not_zero (List.fold_left ( ||| ) (exactly 0) parts))
    | _, None, Some f, _ ->
        goes (fun w ->
            let a = known (read 1 w 0) and b = known (read 2 w 0) in
            let x = of_known (map2 f a b) in
            write_scalar w (register 0) x;
            match name with
            | "mul_i32" -> ()
            | "add_co_u32" -> w.scc <- map2 (fun a b -> a + b > all) a b
            | "sub_co_u32" -> w.scc <- map2 ( < ) a b
            | _ when String.starts_with ~prefix:"m" name -> w.scc <- None
            | _ -> w.scc <- is_not_zero x)
    | _, None, None, Some f ->
        goes (fun w ->
            write_scalars w (map2 f (read_wide 1 w 0) (read_wide 2 w 0)))
    | _ -> (
        match (String.split_on_char '_' name, shift_wide name) with
        | [ "cmp"; how; dt ], _ ->
            goes (fun w -> w.scc <- Option.map (holds how) (compared dt 0 w 0))
        | _, Some f ->
            goes (fun w ->
                let x = map2 f (read_wide 1 w 0) (known (read 2 w 0)) in
                write_scalars w x;
                w.scc <- Option.map (fun x -> x <> 0L) x)
        | _ -> goes forget)
  in
  (* The sum or the difference of the operands from [n], with the carry of the
     threads of a mask if there is one, and the threads that it carries of. *)
  let carrying f =
    goes (fun w ->
        let came = if last < 4 then exactly 0 else read 4 w 0 in
        let whole lane =
          let carry = Option.map Bool.to_int (bit_of came lane) in
          let ab = map2 f (known (read 2 w lane)) (known (read 3 w lane)) in
          map2 f ab carry
        in
        let sums = Array.init lanes whole in
        write_mask 1 w (fun lane ->
            Option.map (fun x -> x < 0 || x > all) sums.(lane));
        each w (fun lane -> write_vector 0 w lane (of_known sums.(lane))))
  in
  let product of_type =
    goes (fun w ->
        let sum lane =
          let x n = Option.map of_type (known (read n w lane)) in
          let times a b = Int64.(mul (of_int a) (of_int b)) in
          map2 Int64.add (map2 times (x 2) (x 3)) (read_wide 4 w lane)
        in
        let sums = Array.init lanes sum in
        write_mask 1 w (fun _ -> None);
        each w (fun lane -> write_vectors w lane sums.(lane)))
  in
  let lane_wise name =
    let three = if last = 3 then compute_three name else None in
    let two = if last = 2 then compute name else None in
    match (name, compute_bits name, three, two) with
    | "mov_b32", _, _, _ -> gives (read 1)
    | "cndmask_b32", _, _, _ ->
        gives (fun w lane ->
            match bit_of (read 3 w lane) lane with
            | Some c -> read (if c then 2 else 1) w lane
            | None -> unknown)
    | "readfirstlane_b32", _, _, _ ->
        goes (fun w ->
            let running = running w in
            let is_first lane = bit running lane in
            let first = List.find_opt is_first (List.init lanes Fun.id) in
            let lane = Option.value first ~default:0 in
            write_scalar w (register 0) (read 1 w lane))
    | ("add_co_u32" | "add_co_ci_u32"), _, _, _ -> carrying ( + )
    | ("sub_co_u32" | "sub_co_ci_u32"), _, _, _ -> carrying ( - )
    | "mad_co_u64_u32", _, _, _ -> product low
    | "mad_co_i64_i32", _, _, _ -> product signed
    | _, Some f, _, _ -> gives (fun w lane -> f (read 1 w lane) (read 2 w lane))
    | _, _, Some f, _ ->
        gives (fun w lane ->
            let x n = known (read n w lane) in
            of_known (map2 (fun f c -> f c) (map2 f (x 1) (x 2)) (x 3)))
    | _, _, _, Some f ->
        gives (fun w lane ->
            of_known (map2 f (known (read 1 w lane)) (known (read 2 w lane))))
    | _ -> (
        match (String.split_on_char '_' name, shift_wide name) with
        | [ "cmp"; how; (("i32" | "u32" | "i64" | "u64") as dt) ], _ ->
            goes (fun w ->
                write_mask 0 w (fun lane ->
                    Option.map (holds how) (compared dt 1 w lane)))
        | _, Some f ->
            gives_wide (fun w lane ->
                map2 f (read_wide 2 w lane) (known (read 1 w lane)))
        | _ -> goes forget)
  in
  (* The operands of an address: those between the result and the offset of a
     load, and all but the data of a store, whose address comes first if it has
     one. *)
  let loaded_from = List.init (max 0 last) (fun k -> k + 1)
  and data, stored_at =
    if last < 2 then (0, [ last ])
    else (1, 0 :: List.init (last - 1) (fun k -> k + 2))
  in
  let accesses space width =
    let bytes = bytes_of_width width in
    goes (fun w ->
        let writes = row.code.time = Store || past "ds_store_" name <> None in
        each w (fun lane ->
            let at =
              address (if writes then stored_at else loaded_from) w lane
            in
            reach w lane space ~writes at bytes);
        if not writes then forget w)
  in
  (* A thread's own memory, by 4 bytes: what holds fewer is not kept. *)
  let own ~writes width =
    let bytes = bytes_of_width width in
    goes (fun w ->
        each w (fun lane ->
            let at =
              address (if writes then stored_at else loaded_from) w lane
            in
            if at < 0 || at + bytes > kernel.private_segment then
              refuse "%s: %d is outside the thread's own memory" row.name at;
            for k = 0 to ((bytes + 3) / 4) - 1 do
              let place = (lane, (at / 4) + k) in
              if writes then
                Hashtbl.replace w.frame place
                  (if bytes < 4 then unknown else read ~k data w lane)
              else
                write_vector ~k 0 w lane
                  (if bytes < 4 then unknown
                   else
                     Option.value
                       (Hashtbl.find_opt w.frame place)
                       ~default:unknown)
            done))
  in
  (* A load to scalars, of the arguments or of what all threads read. *)
  let to_scalars width =
    let bytes = bytes_of_width width in
    goes (fun w ->
        let at = address loaded_from w 0 in
        let place = at - arguments_at in
        if place >= 0 && place < kernel.kernarg_size then
          for k = 0 to count 0 - 1 do
            let x = of_known (w.argument (place + (4 * k))) in
            let x = if bytes < 4 then unknown else x in
            write_scalar w (register 0 + k) x
          done
        else begin
          if running w = 0 then reach w 0 Global ~writes:false at bytes;
          each w (fun lane -> reach w lane Global ~writes:false at bytes);
          forget w
        end)
  in
  let jumps f w =
    match args.(0) with
    | Label l -> Some (if sure "condition" (f w) then l else next)
    | _ -> refuse "%s goes to no label" row.name
  in
  let none_runs w = Some (running w = 0) in
  match name with
  | "s_endpgm" -> fun _ -> None
  | "s_branch" -> jumps (fun _ -> Some true)
  | "s_cbranch_scc0" -> jumps (fun w -> Option.map not w.scc)
  | "s_cbranch_scc1" -> jumps (fun w -> w.scc)
  | "s_cbranch_execz" -> jumps none_runs
  | "s_cbranch_execnz" -> jumps (fun w -> Option.map not (none_runs w))
  | _ -> (
      let is prefix = past prefix name in
      let first = List.find_map is in
      match row.code.time with
      | Wait | Barrier | Control -> goes ignore
      | Jump -> refuse "%s is no jump known here" row.name
      | Scalar_load -> to_scalars (Option.get (is "s_load_"))
      | Load | Store -> (
          match
            (first [ "global_load_"; "global_store_" ], is "scratch_load_")
          with
          | Some width, _ -> accesses Global width
          | None, Some width -> own ~writes:false width
          | None, None -> own ~writes:true (Option.get (is "scratch_store_")))
      | Shared ->
          accesses Shared (Option.get (first [ "ds_load_"; "ds_store_" ]))
      | Scalar -> scalar (Option.get (is "s_"))
      | Vector ->
          if name = "v_nop" then goes ignore
          else lane_wise (Option.get (is "v_"))
      | Product -> goes forget)

(* Programs *)

let kernel_of prg =
  let open Rig_amd_abi.Code_object in
  match of_string (binary prg) with
  | Error e -> refuse "%s" e
  | Ok obj -> (
      match kernel obj Compiled_text.symbol with
      | Some k -> (k, image obj)
      | None -> refuse "the object has no kernel")

(* The threads of a workgroup, by wave. *)
let rec waves = function
  | [] -> []
  | threads -> List.take lanes threads :: waves (List.drop lanes threads)

let threads ~argument prg =
  let kernel, image = kernel_of prg and read = reader (rows ()) in
  (* A word is read once, when a wave first comes to it. *)
  let words = Hashtbl.create 256 in
  let word at =
    match Hashtbl.find_opt words at with
    | Some word -> word
    | None -> (
        match read image (kernel.entry + at) with
        | None -> refuse "the word at %d is of no row" at
        | Some (row, args) ->
            let placed = function
              | Label l -> Label (l - kernel.entry)
              | arg -> arg
            in
            let next = at + row.code.bytes in
            let word = run kernel row (List.map placed args) ~next in
            Hashtbl.replace words at word;
            word)
  in
  let argument = arguments ~argument ~bytes:kernel.kernarg_size prg in
  let blocks, inside = indices prg in
  if List.length inside > kernel.max_threads then
    refuse "a workgroup of %d threads has registers for %d" (List.length inside)
      kernel.max_threads;
  let wave block own =
    let w =
      {
        started = (1 lsl List.length own) - 1;
        scalars = Array.make 128 unknown;
        scc = None;
        vectors = Array.init 256 (fun _ -> Array.make lanes unknown);
        frame = Hashtbl.create 8;
        argument;
        reached = Array.make lanes [];
      }
    in
    w.scalars.(0) <- exactly arguments_at;
    w.scalars.(1) <- exactly (arguments_at asr 32);
    w.scalars.(ttmp 9) <- exactly block.(0);
    w.scalars.(ttmp 7) <- exactly (block.(1) lor (block.(2) lsl 16));
    w.scalars.(exec) <- exactly w.started;
    List.iteri
      (fun lane index ->
        w.vectors.(0).(lane) <-
          exactly (index.(0) lor (index.(1) lsl 10) lor (index.(2) lsl 20)))
      own;
    follow (fun at -> word at w);
    List.mapi (fun lane _ -> List.rev w.reached.(lane)) own
  in
  List.concat_map
    (fun block -> List.concat_map (wave block) (waves inside))
    blocks
