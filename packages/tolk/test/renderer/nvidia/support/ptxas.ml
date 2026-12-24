(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk

(* Rows

   A row says where the registers of an instruction stand, for each place its
   sources come from. Its other bits, as an immediate or a rounding, are
   operands too, which nothing names: an instruction is of the row whatever they
   are. *)

type kind =
  | General of Nvidia.kind (* as a row of tolk's has it *)
  | Guard
  | Uniform of int (* registers one warp shares, that many in a row *)
  | Uniform_written of int
  | Uniform_flag
  | Uniform_flag_written
  | Uniform_guard
  | Flags (* the predicates whose bits are set *)
  | Flags_written
  | Rest

(* What runs an instruction: as one of tolk's, or a part that runs none. *)
type part =
  | Like of Nvidia.time
  | Pair (* writes two registers with one read of the thread's state *)
  | Compute (* on uniform registers *)
  | Load (* constants into them *)
  | Move (* between them *)
  | Voted
  | Moved (* into them from a thread's, in no fixed time *)

type use =
  | Thread of Nvidia.use
  | Of_pair
  | Left (* a register that a return or an indexed jump reads *)
  | Shared of part
  | Shared_flag of part
  | Shared_guard

type row = (kind, part) Word.row

let word_bits = 128

(* The scheduling of a word starts here, and no row names it. *)
let first_control = 105

(* [operands] and the runs of bits before the scheduling that neither they nor
   [fixed] have. *)
let with_rest fixed operands =
  let taken = Array.make word_bits false in
  let take (at, n) = Array.fill taken at n true in
  List.iter (fun (at, n, _) -> take (at, n)) fixed;
  List.iter (fun o -> List.iter take o.Word.places) operands;
  let rec rest at =
    if at >= first_control then []
    else if taken.(at) then rest (at + 1)
    else
      let rec stop n =
        if at + n < first_control && n < 32 && not taken.(at + n) then
          stop (n + 1)
        else n
      in
      let n = stop 1 in
      { Word.kind = Rest; places = [ (at, n) ] } :: rest (at + n)
  in
  operands @ rest 0

let kind_name _ = "_"

let row mnemonic part opcode ?(fixed = []) ~guard operands : row =
  let fixed = (0, 12, opcode) :: fixed in
  Listing.row ~kind:kind_name mnemonic
    (with_rest fixed ({ Word.kind = guard; places = [ (12, 3) ] } :: operands))
    { Word.bytes = 16; fixed; time = part }

let operand kind places = { Word.kind; places }

(* Nothing here asks for the slot of a source. *)
let reg ?(units = 1) at = operand (General (R (units, 0))) [ (at, 8) ]
let rd ?(units = 1) () = operand (General (Rd units)) [ (16, 8) ]
let flag at = operand (General P) [ (at, 3) ]
let flag_written at = operand (General Pd) [ (at, 3) ]
let uniform ?(units = 1) at = operand (Uniform units) [ (at, 6) ]
let ud ?(units = 1) () = operand (Uniform_written units) [ (16, 6) ]
let uflag at = operand Uniform_flag [ (at, 3) ]
let uflag_written at = operand Uniform_flag_written [ (at, 3) ]

(* The places a source stands at, by the bits 9 to 11 of the opcode: the one of
   two, or of three, that may be no register stands at 32, and the register it
   takes the place of at 64. *)
let second ?units = function
  | 1 -> [ reg ?units 32 ]
  | 6 -> [ uniform ?units 32 ]
  | _ -> []

let as_third ?units = function
  | 1 -> [ reg ?units 32 ]
  | 7 -> [ uniform ?units 32 ]
  | _ -> []

let second_and_third ?units ?third = function
  | 1 -> [ reg ?units 32; reg ?units:third 64 ]
  | 2 | 3 -> [ reg ?units 64 ]
  | 4 | 5 -> [ reg ?units:third 64 ]
  | 6 -> [ uniform ?units 32; reg ?units:third 64 ]
  | _ -> [ reg ?units 64; uniform ?units:third 32 ]

let thread = row ~guard:Guard
let warp = row ~guard:Uniform_guard

let forms ?fixed mnemonic part opcode forms operands =
  List.map
    (fun form ->
      thread mnemonic part ((form lsl 9) lor opcode) ?fixed (operands form))
    forms

let uniform_forms mnemonic part opcode forms operands =
  List.map
    (fun form -> warp mnemonic part ((form lsl 9) lor opcode) (operands form))
    forms

(* The field of three bits that says what a load or a store moves, and its
   registers. *)
let widths = [ (0, 1); (1, 1); (2, 1); (3, 1); (4, 1); (5, 2); (6, 4) ]

let memory mnemonic ?(fixed = []) opcode operands =
  List.map
    (fun (code, units) ->
      thread mnemonic (Like Memory) opcode ~fixed:((73, 3, code) :: fixed)
        (operands units))
    widths

(* An address has a uniform register too where bit 91 is set. *)
let shared mnemonic opcode ~at operands =
  memory mnemonic ~fixed:[ (91, 1, 0) ] opcode operands
  @ memory mnemonic
      ~fixed:[ (91, 1, 1) ]
      opcode
      (fun units -> uniform at :: operands units)

let all = [ 1; 2; 3; 4; 5; 6; 7 ]
let two = [ 1; 4; 5; 6 ]
let third = [ 1; 2; 3; 7 ]

let conversions =
  List.concat_map
    (fun (mnemonic, opcode) ->
      let from form units =
        match form with
        | 1 -> [ reg ~units 32 ]
        | 6 -> [ uniform ~units 32 ]
        | _ -> []
      in
      forms mnemonic (Like Late) opcode two (fun form -> rd () :: from form 1)
      @ List.concat_map
          (fun (into, source, fixed) ->
            forms ~fixed mnemonic (Like Late) (opcode + 12) two (fun form ->
                rd ~units:into () :: from form source))
          [
            (2, 1, [ (75, 2, 3); (84, 2, 2) ]);
            (2, 1, [ (75, 2, 3); (84, 2, 1) ]);
            (2, 1, [ (75, 2, 3); (84, 2, 0) ]);
            (2, 2, [ (75, 2, 3); (84, 2, 3) ]);
            (1, 2, [ (75, 2, 2); (84, 2, 3) ]);
            (1, 2, [ (75, 2, 1); (84, 2, 3) ]);
            (1, 2, [ (75, 2, 0); (84, 2, 3) ]);
          ])
    [ ("f2f", 0x104); ("f2i", 0x105); ("i2f", 0x106); ("frnd", 0x107) ]

let products =
  let product mnemonic opcode ~wide (a, fixed) =
    List.map
      (fun (is_wide, c) ->
        thread mnemonic (Like (Product a)) opcode
          ~fixed:((wide, 1, Bool.to_int is_wide) :: fixed)
          [
            rd ~units:c ();
            reg ~units:a 24;
            reg ~units:(a / 2) 32;
            reg ~units:c 64;
          ])
      [ (false, 2); (true, 4) ]
  in
  (* Bit 83 says factors of 32 bits. *)
  List.concat_map
    (product "hmma" 0x23c ~wide:76)
    [
      (2, [ (75, 1, 0); (83, 1, 0) ]);
      (4, [ (75, 1, 1); (83, 1, 0) ]);
      (4, [ (75, 1, 0); (83, 1, 1) ]);
    ]
  @ List.concat_map
      (product "qmma" 0x27a ~wide:77)
      [ (2, [ (75, 1, 0) ]); (4, [ (75, 1, 1) ]) ]

let rows =
  let a = reg 24 and d = rd () in
  let pair = reg ~units:2 24 and dd = rd ~units:2 () in
  let alu = Like Nvidia.Alu and fma = Like Nvidia.Fma in
  let late = Like Nvidia.Late and jump = Like Nvidia.Jump in
  let control = Like Nvidia.Control in
  let ua = uniform 24 in
  List.concat
    [
      (* Moves and choices *)
      forms "mov" alu 0x002 two (fun f -> d :: second f);
      [
        thread "p2r" alu 0x803 [ d; a; operand Flags [ (32, 7) ] ];
        thread "r2p" alu 0x804 [ a; operand Flags_written [ (32, 7) ] ];
        thread "cs2r" Pair 0x805 ~fixed:[ (80, 1, 1) ] [ dd ];
        thread "cs2r.32" alu 0x805 ~fixed:[ (80, 1, 0) ] [ d ];
        thread "s2r" late 0x919 [ d ];
      ];
      forms "sel" alu 0x007 two (fun f -> (d :: a :: second f) @ [ flag 87 ]);
      forms "fsel" alu 0x008 two (fun f -> (d :: a :: second f) @ [ flag 87 ]);
      forms "fmnmx" alu 0x009 two (fun f -> (d :: a :: second f) @ [ flag 87 ]);
      forms "imnmx" alu 0x017 two (fun f -> (d :: a :: second f) @ [ flag 87 ]);
      forms "fset" alu 0x00a two (fun f -> (d :: a :: second f) @ [ flag 87 ]);
      (* Predicates *)
      forms "fsetp" alu 0x00b two (fun f ->
          (flag_written 81 :: flag_written 84 :: a :: second f) @ [ flag 87 ]);
      forms "isetp" alu 0x00c two (fun f ->
          (flag_written 81 :: flag_written 84 :: a :: second f)
          @ [ flag 87; flag 68 ]);
      (let written = [ flag_written 81; flag_written 84; flag 87; flag 77 ] in
       [
         thread "plop3" alu 0x81c ~fixed:[ (67, 1, 0) ] (flag 68 :: written);
         thread "plop3" alu 0x81c ~fixed:[ (67, 1, 1) ] (uflag 68 :: written);
       ]);
      (* Integers *)
      forms "iadd3" alu 0x010 two (fun f ->
          (d :: flag_written 81 :: flag_written 84 :: a :: second f)
          @ [ reg 64; flag 87; flag 77 ]);
      forms "lea" alu 0x011 two (fun f ->
          (d :: flag_written 81 :: a :: second f) @ [ reg 64; flag 87 ]);
      forms "lop3" alu 0x012 two (fun f ->
          (d :: flag_written 81 :: a :: second f) @ [ reg 64; flag 87 ]);
      forms "iabs" alu 0x013 two (fun f -> d :: second f);
      forms "prmt" alu 0x016 all (fun f -> d :: a :: second_and_third f);
      forms "shf" alu 0x019 all (fun f -> d :: a :: second_and_third f);
      forms "sgxt" alu 0x01a two (fun f -> d :: a :: second f);
      forms "imad" fma 0x024 all (fun f ->
          (d :: flag_written 81 :: a :: second_and_third f) @ [ flag 87 ]);
      forms "imad.wide" (Like Wide) 0x025 all (fun f ->
          (dd :: flag_written 81 :: a :: second_and_third ~third:2 f)
          @ [ flag 87 ]);
      forms "imad.hi" (Like Wide) 0x027 all (fun f ->
          (d :: flag_written 81 :: a :: second_and_third ~third:2 f)
          @ [ flag 87 ]);
      (* Floats *)
      forms "fmul" fma 0x020 two (fun f -> d :: a :: second f);
      forms "fadd" fma 0x021 third (fun f -> d :: a :: as_third f);
      forms "ffma" fma 0x023 all (fun f -> d :: a :: second_and_third f);
      forms "dmul" (Like Double) 0x028 two (fun f ->
          dd :: pair :: second ~units:2 f);
      forms "dadd" (Like Double) 0x029 third (fun f ->
          dd :: pair
          :: (if f = 1 then [ reg ~units:2 64 ] else as_third ~units:2 f));
      forms "dsetp" (Like Double) 0x02a third (fun f ->
          (flag_written 81 :: flag_written 84 :: pair :: as_third ~units:2 f)
          @ [ flag 87 ]);
      forms "dfma" (Like Double) 0x02b all (fun f ->
          dd :: pair :: second_and_third ~units:2 ~third:2 f);
      forms "hadd2.f32" (Like Half_f32) 0x030
        ~fixed:[ (78, 1, 1) ]
        [ 1; 2 ]
        (fun f -> d :: a :: as_third f);
      forms "hadd2" (Like Half) 0x030
        ~fixed:[ (78, 1, 0) ]
        [ 1; 2 ]
        (fun f -> d :: a :: as_third f);
      forms "hfma2" (Like Half) 0x031 [ 1; 2; 4 ] (fun f ->
          d :: a :: second_and_third f);
      forms "hmul2" (Like Half) 0x032 [ 1; 4 ] (fun f -> d :: a :: second f);
      forms "hsetp2" (Like Half_alu) 0x034 [ 1; 2; 4 ] (fun f ->
          (flag_written 81 :: flag_written 84 :: a :: second f) @ [ flag 87 ]);
      products;
      forms "f2fp" alu 0x03e two (fun f -> (d :: a :: second f) @ [ reg 64 ]);
      forms "i2fp" alu 0x045 two (fun f -> d :: second f);
      forms "fchk" late 0x102 two (fun f -> flag_written 81 :: a :: second f);
      forms "mufu" late 0x108 two (fun f -> d :: second f);
      conversions;
      (* Memory *)
      memory "ld" 0x980 (fun units ->
          [ rd ~units (); pair; uniform ~units:2 32 ]);
      memory "ldg" 0x981 (fun units ->
          [ rd ~units (); flag_written 81; pair; uniform ~units:2 32 ]);
      memory "ldc" 0xb82 (fun units -> [ rd ~units (); a ]);
      memory "ldl" 0x983 (fun units -> [ rd ~units (); a ]);
      shared "lds" 0x984 ~at:32 (fun units -> [ rd ~units (); a ]);
      memory "stg" 0x986 (fun units ->
          [ pair; reg ~units 32; uniform ~units:2 64 ]);
      memory "stl" 0x387 (fun units -> [ a; reg ~units 32 ]);
      shared "sts" 0x388 ~at:64 (fun units -> [ a; reg ~units 32 ]);
      shared "sts" 0x988 ~at:64 (fun units -> [ a; reg ~units 32 ]);
      [
        thread "ldgsts" (Like Memory) 0xfae
          [ reg 16; pair; uniform ~units:2 64; flag 87 ];
        thread "ldgdepbar" (Like Commit) 0x9af [];
        thread "depbar" (Like Barrier) 0x91a [];
        thread "bar.sync" (Like Barrier) 0xb1d [];
      ];
      (* Uniform registers *)
      List.map
        (fun (code, units) ->
          warp "uldc" Load 0xab9 ~fixed:[ (73, 3, code) ] [ ud ~units () ])
        widths;
      [
        warp "umov" Move 0x882 [ ud () ];
        warp "umov" Move 0xc82 [ ud (); uniform 32 ];
        warp "voteu" Voted 0x886 [ uflag_written 81; flag 87 ];
        thread "r2ur" Moved 0x3c2 [ ud (); a ];
        thread "s2ur" Moved 0x9c3 [ ud () ];
      ];
      List.concat_map
        (fun (mnemonic, opcode, d, flags) ->
          uniform_forms mnemonic Compute opcode [ 1; 2; 4 ] (fun f ->
              let others =
                match f with
                | 1 -> [ uniform 32; uniform 64 ]
                | _ -> [ uniform 64 ]
              in
              (d :: ua :: others) @ flags))
        [
          ( "uiadd3",
            0x090,
            ud (),
            [ uflag_written 81; uflag_written 84; uflag 87; uflag 77 ] );
          ("ulea", 0x091, ud (), [ uflag_written 81; uflag 87 ]);
          ("ulop3", 0x092, ud (), [ uflag_written 81; uflag 87 ]);
          ("uprmt", 0x096, ud (), []);
          ("ushf", 0x099, ud (), []);
          ("uimad", 0x0a4, ud (), [ uflag_written 81; uflag 87 ]);
        ];
      uniform_forms "uimad.wide" Compute 0x0a5 [ 1; 2; 4 ] (fun f ->
          let others =
            match f with
            | 1 -> [ uniform 32; uniform ~units:2 64 ]
            | 2 -> [ uniform 64 ]
            | _ -> [ uniform ~units:2 64 ]
          in
          (ud ~units:2 () :: ua :: others) @ [ uflag_written 81; uflag 87 ]);
      uniform_forms "usel" Compute 0x087 [ 1; 4 ] (fun f ->
          (ud () :: ua :: (if f = 1 then [ uniform 32 ] else [])) @ [ uflag 87 ]);
      uniform_forms "uisetp" Compute 0x08c [ 1; 4 ] (fun f ->
          uflag_written 81 :: uflag_written 84 :: ua
          :: (if f = 1 then [ uniform 32 ] else [])
          @ [ uflag 87; uflag 68 ]);
      (* Control. The bits that say where each goes are read apart. *)
      [
        thread "nop" alu 0x918 [];
        thread "bsync" control 0x941 [];
        thread "break" control 0x942 [];
        thread "bssy" (Like Sync) 0x945 [];
        thread "warpsync" control 0x948 [];
        thread "bra" jump 0x947 [ flag 87 ];
        thread "call" jump 0x944 [];
        thread "exit" control 0x94d [];
        thread "ret" jump 0x950 [ pair ];
      ];
    ]

(* Times *)

let is_late = function
  | Like (Double | Late | Memory | Commit) | Moved -> true
  | _ -> false

(* The thread's instructions as a uniform register has them, by whether they
   take a fixed time. *)
let reader part = if is_late part then Like Nvidia.Late else Like Nvidia.Alu

(* As Mesa's compiler has them for Ampere and Ada
   (src/nouveau/compiler/nak/sm80_instr_latencies.rs). *)
let uniform_read writer reader =
  match (writer, reader) with
  | Compute, Some (Like (Jump | Control)) -> 10
  | Compute, Some (Like Late) -> 9
  | Compute, Some (Like _) -> 6
  | Compute, Some Compute -> 4
  | Compute, Some Move -> 7
  | Compute, _ -> 12
  | _, Some (Like _ | Compute | Move) -> 2
  | _ -> 5

let uniform_rewritten writer later =
  match (writer, later) with
  | Compute, (Some Moved | None) -> 11
  | Compute, Some (Load | Move | Voted) -> 7
  | _, (Some Moved | None) -> 4
  | _ -> 1

let uniform_flag_read writer reader =
  match (writer, reader) with
  | Voted, Some (Like _ | Compute) -> 1
  | Voted, _ -> 5
  | _, Some Compute -> 4
  | _, Some (Like Alu) -> 6
  | _ -> 11

let need dependence earlier later =
  let like u v = Nvidia.need dependence u (Some v) in
  match (dependence, earlier, later) with
  | _, Thread u, Some (Thread v) -> like u v
  | _, Thread u, Some Of_pair -> like u (Nvidia.Plain Alu)
  | _, Thread u, Some Left -> like u (Nvidia.Plain Late)
  | _, Thread u, _ -> Nvidia.need dependence u None
  | Settle.Read_after_write, Of_pair, later ->
      Settle.Cycles
        (match later with
        | Some (Thread (Plain Late) | Left) -> 4
        | Some (Thread (Plain Memory)) -> 5
        | Some (Thread (Plain (Product _))) | None -> 7
        | _ -> 6)
  | Write_after_write, Of_pair, later ->
      Cycles
        (match later with
        | Some (Thread (Plain (Late | Memory))) | None -> 6
        | Some (Thread (Plain Wide)) -> 4
        | _ -> 2)
  | Write_after_read, (Left | Shared_guard | Shared_flag _), _ -> Cycles 1
  | _, (Shared Moved | Shared_flag Moved), _ -> Finished Nvidia.raised
  | Write_after_read, Shared part, later ->
      Cycles
        (match (part, later) with
        | Compute, (Some (Shared (Load | Move | Voted)) | None) -> 3
        | _ -> 1)
  | Read_after_write, Shared writer, later ->
      let reader = match later with Some (Shared r) -> Some r | _ -> None in
      Cycles (uniform_read writer reader)
  | Write_after_write, Shared writer, later ->
      let later = match later with Some (Shared w) -> Some w | _ -> None in
      Cycles (uniform_rewritten writer later)
  | Read_after_write, Shared_flag writer, later ->
      let reader =
        match later with Some (Shared_flag r) -> Some r | _ -> None
      in
      Cycles (uniform_flag_read writer reader)
  | Write_after_write, Shared_flag writer, later ->
      let is_vote = later = Some (Shared_flag Voted) || later = None in
      Cycles (if writer = Compute && is_vote then 7 else 1)
  | _, (Of_pair | Left | Shared_guard), _ ->
      invalid_arg "a source is written by no instruction"

(* Units *)

(* Past those of tolk's instructions. *)
let uniform_zero = 63
let uniform_register n = 512 + n
let uniform_true = 7
let uniform_predicate n = 576 + n

let units part kind bits =
  let time = match part with Like time -> time | _ -> Alu in
  let shares part = if part = Like Nvidia.Jump then part else reader part in
  let shared_by = match part with Like _ -> shares part | _ -> part in
  let flag n use = if n = 7 then [] else [ (Nvidia.predicate n, use) ] in
  match kind with
  | General (R (n, _) | Rd n) ->
      if bits = Nvidia.zero then []
      else
        let use =
          match (part, kind) with
          | Pair, _ -> Of_pair
          | Moved, _ -> Thread (Plain Late)
          | Like Jump, _ -> Left
          | _ -> Thread (Plain time)
        in
        List.init n (fun i -> (bits + i, use))
  | Guard -> flag bits (Thread Guard)
  | General P ->
      flag bits
        (Thread
           (match time with
           | Alu -> Flag Alu
           | Fma | Wide -> Flag Fma
           | _ -> Guard))
  | General Pd ->
      let time =
        match time with Wide -> Nvidia.Fma | Memory -> Late | time -> time
      in
      flag bits (Thread (Flag time))
  | Flags | Flags_written ->
      let is_set n = bits land (1 lsl n) <> 0 in
      List.filter is_set (List.init 7 Fun.id)
      |> List.concat_map (fun n -> flag n (Thread (Flag Alu)))
  | Uniform n | Uniform_written n ->
      if bits = uniform_zero then []
      else
        List.init n (fun i -> (uniform_register (bits + i), Shared shared_by))
  | Uniform_flag | Uniform_flag_written | Uniform_guard ->
      let use =
        if kind = Uniform_guard then Shared_guard else Shared_flag shared_by
      in
      if bits = uniform_true then [] else [ (uniform_predicate bits, use) ]
  | General _ | Rest -> []

(* A commit of copies and a barrier touch what tolk's do. *)
let order time =
  let is_of (row : Nvidia.row) = row.code.time = time in
  let row = List.find is_of (Nvidia.rows ()) in
  Nvidia.touches (Ins (row, []))

let in_thread units = List.map (fun (unit, use) -> (unit, Thread use)) units

let touches (row : row) bits =
  let part = row.code.time in
  let add (reads, writes) { Word.kind; _ } bits =
    let units = units part kind bits in
    match kind with
    | General (Rd _ | Pd)
    | Uniform_written _ | Uniform_flag_written | Flags_written ->
        (reads, units @ writes)
    | _ -> (units @ reads, writes)
  in
  let reads, writes = Listing.fold_args add ([], []) row bits in
  let order =
    match part with
    | Like ((Barrier | Commit) as time) -> order time
    | _ -> { reads = []; writes = []; closes = false }
  in
  {
    Settle.reads = in_thread order.reads @ reads;
    writes = in_thread order.writes @ writes;
    closes = part = Like Jump;
  }

let all_touched =
  let of_row (row : row) = touches row (List.map (fun _ -> 1) row.operands) in
  List.map of_row rows

let time_name = function
  | Nvidia.Alu -> "alu"
  | Fma -> "fma"
  | Wide -> "wide"
  | Half -> "half"
  | Half_alu -> "half_alu"
  | Half_f32 -> "half_f32"
  | Product n -> Printf.sprintf "product %d" n
  | Double -> "double"
  | Late -> "late"
  | Memory -> "memory"
  | Commit -> "commit"
  | Barrier -> "barrier"
  | Jump -> "jump"
  | Control -> "control"
  | Sync -> "sync"

let part_name = function
  | Like time -> time_name time
  | Pair -> "pair"
  | Compute -> "uniform compute"
  | Load -> "uniform load"
  | Move -> "uniform move"
  | Voted -> "uniform vote"
  | Moved -> "into uniform"

let use_name = function
  | Thread (Plain time) -> time_name time
  | Thread (Flag time) -> "flag of " ^ time_name time
  | Thread Guard -> "guard"
  | Of_pair -> "pair"
  | Left -> "return"
  | Shared part -> "uniform of " ^ part_name part
  | Shared_flag part -> "uniform flag of " ^ part_name part
  | Shared_guard -> "uniform guard"

(* Words *)

type flow = Goes_on | Ends | Jumps of int | Calls of int | Returns | Pads

type word = {
  text : string;
  own : Nvidia.word option;
  touched : use Settle.touched;
  is_guarded : bool;
  flow : flow;
  least : int;
  control : Nvidia.control;
}

let bytes = 16

(* From the next instruction, in fours of bytes. *)
let distance = (34, 48)

let target code at =
  let n = Word.get code ((8 * at) + fst distance, snd distance) in
  let n = if n lsr 47 = 0 then n else n - (1 lsl 48) in
  at + bytes + (4 * n)

(* A guard is a predicate and whether it is inverted. The last predicate is
   true. *)
let guard code at = Word.get code ((8 * at) + 12, 4)
let always_runs = 7
let never_runs = 15

let pad control =
  {
    text = "pad";
    own = None;
    touched = { reads = []; writes = []; closes = false };
    is_guarded = false;
    flow = Pads;
    least = 1;
    control;
  }

let reader () =
  let own = Nvidia.reader (Nvidia.rows ()) and theirs = Word.reader rows in
  fun code at ->
    let control = Nvidia.control code at in
    let word ?own mnemonic text touched time =
      let flow =
        match mnemonic with
        | "exit" -> Ends
        | "bra" -> Jumps (target code at)
        | "call" -> Calls (target code at)
        | "ret" -> Returns
        | "nop" -> Pads
        | _ -> Goes_on
      in
      {
        text;
        own;
        touched;
        is_guarded = guard code at <> always_runs;
        flow;
        least = Nvidia.least time;
        control;
      }
    in
    let read_theirs () =
      let word = Bytes.of_string (String.sub code at bytes) in
      Word.put word (first_control, word_bits - first_control) 0;
      theirs (Bytes.unsafe_to_string word) 0
    in
    match own code at with
    | _ when guard code at = never_runs -> Some (pad control)
    | Some ({ row; args; _ } as own) ->
        let { Settle.reads; writes; closes } =
          Nvidia.touches (Ins (row, args))
        in
        let touched =
          { Settle.reads = in_thread reads; writes = in_thread writes; closes }
        in
        Some (word ~own row.mnemonic (Timing.text own) touched row.code.time)
    | None ->
        let of_theirs ((row : row), bits) =
          let time = match row.code.time with Like t -> t | _ -> Alu in
          word row.mnemonic row.mnemonic (touches row bits) time
        in
        Option.map of_theirs (read_theirs ())
