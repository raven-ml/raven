(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Kernels listed by hand, on a GPU: what one thread's instructions leave for
   the others of its block and of its warp. *)

open Windtrap
open Tolk
open Nvidia
open Listings
open On_gpu

(* Blocks

   Thread [t] of a block copies its 8 bytes of [pairs] to shared memory while it
   goes on, zeros where [t] is even, and shares its word [x.(t)]. It then runs
   [t mod 7 + n] trips, each [sum = 3 * sum + x.((t + trip) mod threads)], kept
   in a frame of 8 words by the trip's number. It writes the next thread's
   copied pair plus the frame's words, word [j] times [j + 1]. *)

let blocks = 5
let threads = 64

let blocks_kernel =
  let thread = r 0 and stack = r 1 and own = r 2 and at = r 3 in
  let address = r 4 and pair = r 6 and x = r 8 and sum = r 9 in
  let trip = r 10 and trips = r 11 and place = r 12 and total = r 13 in
  let param n = i (params_at + (8 * n)) in
  let trips_loop = 0 and trips_end = 1 and frame_loop = 2 in
  let copied = 4 * threads in
  let element bytes param = element address param ~bytes ~n:own ~spare:place in
  let modulo n d x =
    ins "lop3 r, r, imm, r, imm" [ d; x; i (n - 1); rz; i 0xc0 ]
  in
  let words d x base = ins "imad r, r, imm, r" [ d; x; i 4; base ] in
  let lines =
    List.concat
      [
        [
          ins "s2r r, sr" [ thread; i tid ];
          ins "s2r r, sr" [ own; i ctaid ];
          ins "imad r, r, imm, r" [ own; own; i threads; thread ];
          ins "mov r, c[]" [ stack; i 0x28 ];
          ins "iadd3 r, r, imm, r, signs" [ stack; stack; i (-32); rz; i 0 ];
          ins "stl.b128 r, imm, r128" [ stack; i 0; rz ];
          ins "stl.b128 r, imm, r128" [ stack; i 16; rz ];
        ];
        element 8 1;
        [
          ins "lop3 r, r, imm, r, imm" [ place; thread; i 1; rz; i 0xc0 ];
          ins "isetp.u32 p, r, imm, cmp" [ p 0; place; i 1; i 2 ];
          ins "imad r, r, imm, r" [ at; thread; i 8; rz ];
          ins "ldgsts.b64 r, imm, r64, imm, p"
            [ at; i copied; address; i 0; p 0 ];
          ins "ldgdepbar" [];
        ];
        element 4 2;
        [
          ins "ldg.b32 r, r64, imm" [ x; address; i 0 ];
          words at thread rz;
          ins "sts.b32 r, imm, r" [ at; i 0; x ];
          ins "bar.sync" [];
          (* trips = t mod 7 + n: t - 7 * floor (t / 7), for t below 64. *)
          ins "imad r, r, imm, r" [ place; thread; i 37; rz ];
          ins "shf.r.u32.hi r, r, imm, r" [ place; rz; i 8; place ];
          ins "imad r, r, imm, r" [ trips; place; i (-7); thread ];
          ins "iadd3 r, r, c[], r, signs" [ trips; trips; param 3; rz; i 0 ];
          ins "mov r, r" [ sum; rz ];
          ins "mov r, r" [ trip; rz ];
          ins "bssy b, label" [ Register (convergence 0); Label trips_end ];
          Mark trips_loop;
          ins "iadd3 r, r, r, r, signs" [ place; thread; trip; rz; i 0 ];
          modulo threads place place;
          words at place rz;
          ins "lds.b32 r, r, imm" [ x; at; i 0 ];
          ins "imad r, r, imm, r" [ sum; sum; i 3; x ];
          modulo 8 place trip;
          words at place stack;
          ins "stl.b32 r, imm, r" [ at; i 0; sum ];
          ins "iadd3 r, r, imm, r, signs" [ trip; trip; i 1; rz; i 0 ];
          ins "isetp.u32 p, r, r, cmp" [ p 0; trip; trips; i 1 ];
          ins "bra label, when, p" [ Label trips_loop; i 0; p 0 ];
          ins "bsync b" [ Register (convergence 0) ];
          Mark trips_end;
          ins "mov r, r" [ total; rz ];
          ins "mov r, r" [ trip; rz ];
          Mark frame_loop;
          words at trip stack;
          ins "ldl.b32 r, r, imm" [ x; at; i 0 ];
          ins "iadd3 r, r, imm, r, signs" [ trip; trip; i 1; rz; i 0 ];
          ins "imad r, r, r, r" [ total; x; trip; total ];
          ins "isetp.u32 p, r, imm, cmp" [ p 0; trip; i 8; i 1 ];
          ins "bra label, when, p" [ Label frame_loop; i 0; p 0 ];
          ins "iadd3 r, r, imm, r, signs" [ place; thread; i 1; rz; i 0 ];
          modulo threads place place;
          ins "imad r, r, imm, r" [ at; place; i 8; rz ];
          ins "lds.b64 r64, r, imm" [ pair; at; i copied ];
          ins "iadd.co r, p, r, r, signs" [ pair; p 0; pair; total; i 0 ];
          ins "iadd.x r, r, r, p, signs" [ r 7; r 7; rz; p 0; i 0 ];
        ];
        element 8 0;
        [ ins "stg.b64 r64, imm, r64" [ address; i 0; pair ]; ins "exit" [] ];
      ]
  in
  { params = [ 8; 8; 8; 4 ]; stack = 32; shared = 12 * threads; lines }

let block_value ~n pairs xs t =
  let frame = Array.make 8 0 in
  let sum = ref 0 in
  for trip = 0 to (t mod 7) + n - 1 do
    sum := ((3 * !sum) + xs.((t + trip) mod threads)) land 0xffff_ffff;
    frame.(trip mod 8) <- !sum
  done;
  let add (j, total) x = (j + 1, total + (x * (j + 1))) in
  let _, total = Array.fold_left add (0, 0) frame in
  let next = (t + 1) mod threads in
  let pair = if next land 1 = 1 then pairs.(next) else 0L in
  Int64.add pair (Int64.of_int (total land 0xffff_ffff))

let blocks_agree device =
  let d = lazy (device ()) in
  let kernel = lazy (load (Lazy.force d) blocks_kernel) in
  let count = blocks * threads in
  let each_thread gen = Gen.array ~size:(Gen.constant count) gen in
  prop ~count:20 "blocks loop, meet and share memory"
    Gen.(
      triple (int_range 1 20) (each_thread int64)
        (each_thread (int_range 0 0xffff_ffff)))
    (fun (n, pairs, xs) ->
      let d = Lazy.force d in
      let put size set l =
        let b = Bytes.create (size * count) in
        Array.iteri (fun k x -> set b (size * k) x) l;
        buffer d (Bytes.unsafe_to_string b)
      in
      let set32 b at x = Bytes.set_int32_le b at (Int32.of_int x) in
      let out = buffer d (String.make (8 * count) '\xff') in
      let ins = [ put 8 Bytes.set_int64_le pairs; put 4 set32 xs ] in
      let params = String.sub (word64 (Int64.of_int n)) 0 4 in
      let k = Lazy.force kernel in
      let out = List.hd (launch k ~blocks ~threads ~params ~outs:[ out ] ins) in
      let want k =
        let block l = Array.sub l (k / threads * threads) threads in
        block_value ~n (block pairs) (block xs) (k mod threads)
      in
      equal (array int64) (Array.init count want)
        (Array.init count (fun k -> String.get_int64_le out (8 * k))))

(* Products

   The 32 threads of a warp each hold a part of every matrix. Along the axis
   summed, thread [t] has the [t mod 4]-th run of elements that fills a
   register, in the rows [t / 4] and [t / 4 + 8] of the first factor and in the
   column [t / 4] of the second. Where they are 8 runs it has the fourth after
   that too. Of the sum it has the same rows and the [t mod 4]-th pair of
   columns. *)

let warp = 32
let rows = 16
let width = 32

let products =
  [
    ( "hmma.16.8.16.f32.f16 r128, r128, r64, r128",
      16,
      Dtype.Float16,
      Dtype.Float32 );
    ("hmma.16.8.16.f32.bf16 r128, r128, r64, r128", 16, Bfloat16, Float32);
    ("hmma.16.8.16.f16.f16 r64, r128, r64, r64", 16, Float16, Float16);
    ("hmma.16.8.8.f32.f16 r128, r64, r, r128", 8, Float16, Float32);
    ("hmma.16.8.8.f16.f16 r64, r64, r, r64", 8, Float16, Float16);
    ("hmma.16.8.8.f32.tf32 r128, r128, r64, r128", 8, Float32, Float32);
  ]

(* Where thread [t]'s elements stand in matrices of [width] columns, which the
   second factor's rows are. *)
let thread_elements factor length t =
  let line = t / 4 and place = t mod 4 in
  let run n line at = List.init n (fun i -> (line * width) + at + i) in
  let both n at = run n line at @ run n (line + 8) at in
  let n = 4 / Dtype.itemsize factor in
  let starts =
    List.filter (fun at -> at < length) [ n * place; n * (place + 4) ]
  in
  ( List.concat_map (both n) starts,
    List.concat_map (run n line) starts,
    both 2 (2 * place) )

(* Each thread reads three rows of 16 bytes for each product and writes one. *)
let products_kernel =
  let thread = r 0 and size = r 1 and from = r 2 and into = r 4 in
  let element d param bytes = element d param ~bytes ~n:thread ~spare:size in
  let count = List.length products in
  let product n (name, _, _, _) =
    let load d at =
      ins "ldg.b128 r128, r64, imm" [ d; from; i ((48 * n) + at) ]
    in
    [
      load (r 8) 0;
      load (r 12) 16;
      load (r 16) 32;
      ins "mov r, r" [ r 22; rz ];
      ins "mov r, r" [ r 23; rz ];
      ins name [ r 20; r 8; r 12; r 16 ];
      ins "stg.b128 r64, imm, r128" [ into; i (16 * n); r 20 ];
    ]
  in
  {
    params = [ 8; 8 ];
    stack = 0;
    shared = 0;
    lines =
      (ins "s2r r, sr" [ thread; i tid ] :: element into 0 (16 * count))
      @ element from 1 (48 * count)
      @ List.concat (List.mapi product products)
      @ [ ins "exit" [] ];
  }

let to_bits dt x = Bigint.to_int (Dtype.to_bits dt (`Float x))

let of_bits dt bits =
  match Dtype.of_bits dt (Bigint.of_int bits) with
  | `Float x -> x
  | _ -> invalid_arg "a product is of floats"

(* A factor as its core reads it: of a float32, the ten highest bits of the
   fraction. *)
let factor_of dt x =
  let bits = to_bits dt x in
  of_bits dt (if dt = Dtype.Float32 then bits land lnot 0x1fff else bits)

(* What {!Nvidia} says that an entry of [length] products is off by at most, of
   the sum of their magnitudes. *)
let lost length sum =
  let unit = if sum = Dtype.Float16 then 0x1p-14 else 0x1p-24 in
  2. *. float_of_int length *. unit

let least_normal dt =
  let exponent, _ = Dtype.finfo dt in
  Float.ldexp 1. (2 - (1 lsl (exponent - 1)))

let products_agree device =
  let d = lazy (device ()) in
  let kernel = lazy (load (Lazy.force d) products_kernel) in
  let element =
    let open Gen in
    (* Of exponents far apart, so that some sums hide some terms. *)
    let rounded =
      map
        (fun (x, e) -> Float.ldexp x e)
        (pair (float_range (-1.) 1.) (int_range (-6) 4))
    in
    let special = of_list [ nan; infinity; neg_infinity; 0.; -0. ] in
    frequency [ (200, rounded); (1, special) ]
  in
  let matrix element = Gen.array ~size:(Gen.constant (rows * width)) element in
  let any = Gen.triple (matrix element) (matrix element) (matrix element) in
  (* All the products of an entry are alike and smaller than it, so that a core
     that cuts each by itself loses the most. *)
  let alike =
    let open Gen in
    let line = map (fun (x, e) -> Float.ldexp x e) in
    let line = line (pair (float_range 1. 2.) (int_range (-13) 0)) in
    let lines =
      map
        (fun l -> Array.init (rows * width) (fun at -> l.(at / width)))
        (array ~size:(constant rows) line)
    in
    triple lines lines (matrix (float_range 1. 2.))
  in
  prop ~count:40 "a tensor core's products"
    (Gen.one_of [ any; alike ])
    (fun (x, y, z) ->
      let d = Lazy.force d in
      (* 16 bytes of the elements [at] of a matrix, zeros after them. *)
      let row dt m at =
        let b = Bytes.make 16 '\000' in
        let put n at =
          let bits = to_bits dt m.(at) in
          match Dtype.itemsize dt with
          | 1 -> Bytes.set_uint8 b n bits
          | 2 -> Bytes.set_uint16_le b (2 * n) bits
          | _ -> Bytes.set_int32_le b (4 * n) (Int32.of_int bits)
        in
        List.iteri put at;
        Bytes.unsafe_to_string b
      in
      let given t (_, length, factor, sum) =
        let first, second, summed = thread_elements factor length t in
        row factor x first ^ row factor y second ^ row sum z summed
      in
      let of_threads f = List.concat (List.init warp f) in
      let from = of_threads (fun t -> List.map (given t) products) in
      let count = List.length products in
      let out = buffer d (String.make (16 * warp * count) '\xff') in
      let sums =
        List.hd
          (launch (Lazy.force kernel) ~blocks:1 ~threads:warp ~params:""
             ~outs:[ out ]
             [ buffer d (String.concat "" from) ])
      in
      let check t n (name, length, factor, sum) =
        let entry i at =
          let line = at / width and column = at mod width in
          let start = of_bits sum (to_bits sum z.(at)) in
          let add (total, sizes) k =
            let a = factor_of factor x.((line * width) + k)
            and b = factor_of factor y.((column * width) + k) in
            (total +. (a *. b), sizes +. Float.abs (a *. b))
          in
          let want, sizes =
            let sizes = Float.max (Float.abs start) (least_normal sum) in
            List.fold_left add (start, sizes) (List.init length Fun.id)
          in
          let got =
            let at = (16 * ((count * t) + n)) + (Dtype.itemsize sum * i) in
            if sum = Float32 then
              Int32.float_of_bits (String.get_int32_le sums at)
            else of_bits sum (String.get_uint16_le sums at)
          in
          let bound = lost length sum *. sizes in
          let is_near =
            if Float.is_finite want then Float.abs (got -. want) <= bound
            else Float.equal got want
          in
          if not is_near then
            failf "%s: %h is not within %h of %h at %d, %d" name got bound want
              line column
        in
        let _, _, summed = thread_elements factor length t in
        List.iteri entry summed
      in
      for t = 0 to warp - 1 do
        List.iteri (check t) products
      done)

(* Waits

   Instructions over 16 registers and six predicates leave in them what they do
   where each waits in full for those before it. Each thread of a warp starts
   with values of its own. *)

let first = 8
let held = 16
let flags = 6
let row_bytes = 80

(* Each line waits for all before it: nothing is left to wait for at a label,
   and each word then takes 60 cycles, more than the table has, and keeps no
   source. *)
let settle_in_full lines =
  let idle = word ~cycles:15 (ins "nop" []) in
  let slow = function
    | At _ as label -> [ label ]
    | Word w ->
        let { waits; written; read; _ } = w.control in
        let control = { (delay 15) with waits; written; read } in
        [ Word { w with control }; idle; idle; idle ]
  in
  List.mapi (fun n line -> [ Listing.Mark n; line ]) lines
  |> List.concat |> settle |> List.concat_map slow

let held_kernel lines =
  let thread = r 0 and spare = r 1 and from = r 2 and into = r 4 in
  let element d param = element d param ~bytes:row_bytes ~n:thread ~spare in
  let quads f =
    List.init (held / 4) (fun n -> f (r (first + (4 * n))) (16 * n))
  in
  let load d at = ins "ldg.b128 r128, r64, imm" [ d; from; i at ] in
  let store x at = ins "stg.b128 r64, imm, r128" [ into; i at; x ] in
  let set n =
    let x = r (first + n) and y = r (first + n + 1) in
    ins "isetp.u32 p, r, r, cmp" [ p n; x; y; i 1 ]
  in
  let total = r first and bit = r (first + 1) in
  let count n =
    [
      ins "sel r, r, imm, p" [ bit; rz; i (1 lsl n); p n ];
      ins "iadd3 r, r, r, r, signs" [ total; total; bit; rz; i 0 ];
    ]
  in
  {
    params = [ 8; 8; 8 ];
    stack = 0;
    shared = 0;
    lines =
      List.concat
        [
          [ ins "s2r r, sr" [ thread; i tid ] ];
          element into 0;
          element from 1;
          quads load;
          List.init flags set;
          lines;
          quads store;
          [ ins "mov r, r" [ total; rz ] ];
          List.concat (List.init flags count);
          [ ins "stg.b32 r64, imm, r" [ into; i (4 * held); total ] ];
          [ ins "exit" [] ];
        ];
  }

(* What [lines] leave each thread, from the words [given]. Every launch has the
   same buffers, whose addresses the kernel's constants hold. *)
let left d ~out ~from ?settle lines given =
  fill from given;
  let k = load ?settle d (held_kernel lines) in
  let params = word64 0x3c00_4000_3f80_0001L in
  List.hd (launch k ~blocks:1 ~threads:warp ~params ~outs:[ out ] [ from ])

let given_words = warp * row_bytes / 4

let of_words l =
  let b = Bytes.create (4 * given_words) in
  Array.iteri (fun k x -> Bytes.set_int32_le b (4 * k) (Int32.of_int x)) l;
  Bytes.unsafe_to_string b

(* Sources are mostly the registers of their slot, so that words often read
   again what the one before them read. *)
let held_arg ({ Word.kind; _ } as operand) =
  let open Gen in
  let run units =
    map (fun n -> r (first + (n * units))) (int_range 0 ((held / units) - 1))
  in
  let field = int_range 0 ((1 lsl min 16 (Word.width operand)) - 1) in
  match kind with
  | Rd units -> run units
  | R (units, slot) ->
      frequency
        [
          (4, constant (r (first + (4 * slot))));
          (2, run units);
          (1, constant rz);
        ]
  | P | Pd -> map p (int_range 0 (flags - 1))
  | Constant -> constant (i (params_at + 16))
  | Special -> constant (i tid)
  (* Both of the first two negated is no instruction. *)
  | Sum_signs "abc" | Sum_signs "ab" -> map i (int_range 0 2)
  | Signs _ | Sum_signs _ | In_order _ | Bits _ | Compare | When -> map i field
  | Halves -> map i (int_range 0 0xffff)
  | Bd | B | Signed _ | Target -> assert false

let waits_agree device =
  let buffers =
    lazy
      (let d = device () in
       let zeros = String.make (warp * row_bytes) '\000' in
       (d, buffer d zeros, buffer d zeros))
  in
  let agree lines given =
    let d, out, from = Lazy.force buffers in
    let left ?settle () = left d ~out ~from ?settle lines given in
    equal string (left ~settle:settle_in_full ()) (left ())
  in
  let listing =
    let pp ppf (lines, _) = Format.pp_print_string ppf (print (settle lines)) in
    let open Gen in
    let word =
      frequency [ (3, int_range 0 0xffff_ffff); (1, int_range 0 99) ]
    in
    with_pp pp
      (pair
         (list ~size:(int_range 1 60) (drawn_line ~arg:held_arg computing))
         (array ~size:(constant given_words) word))
  in
  let numbers = of_words (Array.init given_words (fun k -> 7 * k)) in
  let stale name lines = test name (fun () -> agree lines numbers) in
  let keeps = ins "imad r, r, r, r" [ r 8; r 16; r 12; r 20 ] in
  (* The predicates hold in every thread of [numbers]. *)
  let skipped args = ins "fmul r, r, r, when, p" (args @ [ i 1; p 0 ]) in
  group "each line leaves what it does where all wait in full"
    [
      prop ~count:200 "drawn lines" listing (fun (lines, given) ->
          let keeps = function
            | Word w -> w.control.kept <> []
            | At _ -> false
          in
          cover "a source is kept" (List.exists keeps (settle lines));
          agree lines (of_words given));
      stale "a source that a tensor core's product reads"
        [
          keeps;
          ins "hmma.16.8.8.f32.f16 r128, r64, r, r128" [ r 20; r 16; r 12; rz ];
          ins "mov r, imm" [ r 12; i 1000 ];
          ins "imad r, r, r, r" [ r 14; r 15; r 12; rz ];
        ];
      stale "a source that a compare of halves reads"
        [
          keeps;
          ins "hsetp2 p, r, r, cmp" [ p 0; r 13; r 12; i 1 ];
          ins "imad r, r, imm, r" [ r 12; r 10; i 1000; rz ];
          ins "imad.wide.u32 r64, r, r, r64" [ r 14; r 10; r 12; rz ];
        ];
      stale "a source that no thread reads next"
        [
          keeps;
          skipped [ r 9; r 17; r 12 ];
          ins "mov r, imm" [ r 12; i 1000 ];
          ins "imad r, r, r, r" [ r 14; r 15; r 12; rz ];
        ];
      stale "a source that no thread reads first"
        [
          skipped [ r 9; r 17; r 12 ];
          ins "imad r, r, r, r" [ r 14; r 15; r 12; rz ];
        ];
      stale "a source that no thread reads twice"
        [
          skipped [ r 9; r 17; r 12 ];
          skipped [ r 10; r 18; r 12 ];
          ins "mov r, imm" [ r 12; i 1000 ];
          ins "imad r, r, r, r" [ r 14; r 15; r 12; rz ];
        ];
      stale "a source that a sum of float64 reads"
        [
          ins "imad.wide.u32 r64, r, r, r64" [ r 8; r 16; r 20; r 12 ];
          ins "dadd r64, r64, r64, signs" [ r 14; r 18; r 12; i 0 ];
          ins "mov r, imm" [ r 12; i 1000 ];
          ins "mov r, imm" [ r 13; i 1001 ];
          ins "imad r, r, r, r" [ r 10; r 11; r 11; r 12 ];
        ];
    ]

let () =
  exit
  @@ run "Nvidia's launches"
       (on_each (fun device ->
            [ blocks_agree device; products_agree device; waits_agree device ]))
