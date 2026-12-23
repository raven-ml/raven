(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Kernels written in AMD's instructions. Without a GPU, their lists are
   checked: the registers after allocation, and the waits once settled. *)

open Windtrap
open Tolk
open Selection_kernels

let renderer =
  lazy
    (Checked.renderer
       (Amd.renderer (Kernel_calls.target_of_string "AMD:AMD:gfx1201")))

(* The program of [k], its waits checked. *)
let compile k =
  let prg = Selection_kernels.compile (Lazy.force renderer) k in
  Amd_waits.check (Amd_waits.read (listing prg));
  prg

let elementwise = elementwise 1024

(* The kernel a device finds in the object of the program of [k]. *)
let loaded sink =
  let prg = compile sink in
  match Ops.arg (List.hd (List.rev (Ops.src prg))) with
  | Ops.Bytes elf ->
      let co = require_ok (Rig_amd_abi.Code_object.of_string elf) in
      equal string "gfx1201" (Rig_amd_abi.Code_object.target co);
      let name = List.hd (Rig_amd_abi.Code_object.kernels co) in
      require_some (Rig_amd_abi.Code_object.kernel co name)
  | _ -> fail "a program without an object"

let is_loaded () =
  let { wave32; kernarg_size; group_segment; private_segment; hidden; _ } :
      Rig_amd_abi.Code_object.kernel =
    loaded elementwise.sink
  in
  equal ~msg:"waves of 32" bool true wave32;
  equal ~msg:"arguments" int 32 kernarg_size;
  equal ~msg:"shared memory" int 0 group_segment;
  equal ~msg:"frame" int 0 private_segment;
  equal ~msg:"implicit arguments" int 0 (List.length hidden)

(* What is added to an address leaves it 64 bits, whatever the elements are. *)
let has_whole_addresses dt =
  let lines = Selection_kernels.lines (listing (compile (first dt).sink)) in
  let addresses =
    List.filter (String.starts_with ~prefix:"s_load_b64 ") lines
  in
  equal int 2 (List.length addresses)

(* Compiles each operation, for one thread, whose values are in scalars where
   they may be, and in lanes of 8, most of whose values are in vectors. *)
let is_checked (c : computation) =
  ignore (compile (one c 1));
  ignore (compile (one ~threads:8 c 4))

(* Products of matrices on each tensor core of the renderer: of whole tiles, and
   of some padded, where the threads of a tile store more or less of it. *)
let tensor_products =
  let of_core n (core : Tc.t) =
    List.map
      (fun sizes -> tensor_product ~core:n sizes core.dtype_in core.dtype_out)
      [ (32, 32, 32); (32, 16, 14); (30, 16, 16); (16, 13, 24) ]
  in
  List.concat (List.mapi of_core (Tc.amd "gfx1201"))

(* A value is in scalars where a group has one thread, and mostly in vectors
   where it has 8: other instructions compute it. *)
let card = Vendor.machine "AMD" ~widths:[ 1; 2; 4; 8; 16 ] ~threads:[ 1; 8 ]
let opposite c = Ops.ne c (Ops.const (`Bool true))

(* The lines on masks of a kernel that chooses by [joined a b], where [a]
   compares float32s and [b] float64s. *)
let mask_lines joined =
  let i = range 1024 in
  let x slot dt = at (buffer slot 1024 dt) i in
  let below slot dt = Ops.lt (x slot dt) (x (slot + 1) dt) in
  let c = joined (below 1 Float32) (below 3 Float64) in
  let v = Ops.where c (x 1 Float32) (x 2 Float32) in
  let store = Ops.store (at (buffer 0 1024 Float32) i) v in
  let is_of_masks line =
    let has prefix = String.starts_with ~prefix (String.trim line) in
    List.exists has [ "v_cmp"; "s_and"; "s_or"; "s_xor" ]
  in
  listing (compile (sink "masks" [ Ops.end_ store [ i ] ]))
  |> String.split_on_char '\n' |> List.filter is_of_masks |> String.concat "\n"

let by_8 x = Ops.alu x Shl [ i32 3 ]

(* The instructions whose names start with one of [prefixes] in what [build]
   makes of [n] elements, of type [dt], that [index] numbers: a thread's own, if
   it is left out. *)
let instructions ?(index = Ops.special (Ops.Int 8) "lidx0") prefixes dt n build
    =
  let element slot dt = at (buffer slot 8 dt) index in
  let x = build (List.init n (fun k -> Ops.load (element (k + 1) dt) [])) in
  let name line = List.hd (String.split_on_char ' ' (String.trim line)) in
  let is_one name =
    List.exists (fun prefix -> String.starts_with ~prefix name) prefixes
  in
  listing (compile (sink "one" [ Ops.store (element 0 (Ops.dtype x)) x ]))
  |> String.split_on_char '\n' |> List.map name |> List.filter is_one

(* Those that add and move left, past the one that makes the index bytes. *)
let sum_lines build =
  let build = function [ a; b; c ] -> build a b c | _ -> assert false in
  List.tl (instructions [ "v_add"; "v_sub"; "v_lshl" ] Dtype.Int32 3 build)

(* The least and the greatest of an integer and another, or a constant that is a
   literal, of a thread's own values, in vectors, and of a group's, in
   scalars. *)
let extrema =
  let ints = Dtype.[ Int8; Uint8; Int16; Uint16; Int32; Uint32 ] in
  let all f = List.concat_map f [ true; false ] in
  let given =
    List.concat_map
      (fun dt ->
        all (fun least ->
            all (fun by_constant ->
                all (fun is_scalar -> [ (dt, least, by_constant, is_scalar) ]))))
      ints
  in
  let named (dt, least, by_constant, is_scalar) =
    Format.asprintf "%s of %a and %s, in %s"
      (if least then "least" else "greatest")
      Dtype.pp dt
      (if by_constant then "a constant" else "another")
      (if is_scalar then "scalars" else "vectors")
  in
  cases "the least or the greatest of integers is one line" ~id:named given
    (fun (dt, least, by_constant, is_scalar) ->
      let build xs =
        let x = List.hd xs in
        let y =
          if by_constant then Ops.const ~dtype:dt (`Int (Bigint.of_int 100))
          else List.nth xs 1
        in
        Ops.where (if least then Ops.lt x y else Ops.lt y x) x y
      in
      let index = if is_scalar then Some (Ops.int 0) else None in
      let made =
        instructions ?index
          [ "v_min"; "v_max"; "v_cmp"; "v_cnd"; "s_min"; "s_max"; "s_c" ]
          dt
          (if by_constant then 1 else 2)
          build
      in
      let line =
        Printf.sprintf "%s_%s32"
          (if least then "min" else "max")
          (if Dtype.is_unsigned dt then "u" else "i")
      in
      equal (list string)
        [ (if is_scalar then "s_" ^ line else "v_" ^ line ^ "_e32") ]
        made)

(* The lines that compute in scalars for a group's least of two integers, read
   by a selection that another comparison makes. *)
let least_chosen () =
  let build = function
    | [ x; y; z; w ] -> Ops.where (Ops.lt z w) (Ops.where (Ops.lt x y) x y) z
    | _ -> assert false
  in
  let computes name =
    let is prefix = String.starts_with ~prefix name in
    not (List.exists is [ "s_load"; "s_wait"; "s_endpgm" ])
  in
  instructions ~index:(Ops.int 0) [ "s_" ] Dtype.Int32 4 build
  |> List.filter computes

(* A test of two numbers, and the comparison that makes it, by whether they are
   floats. *)
let tests =
  let at_most a b = Ops.bitwise_or (Ops.lt a b) (Ops.eq a b) in
  let less = ("less", Ops.lt) and equal_to = ("equal", Ops.eq) in
  let not_ (name, test) = ("not " ^ name, fun a b -> opposite (test a b)) in
  let of_ints =
    [ (less, "lt"); (equal_to, "eq"); (not_ less, "ge"); (not_ equal_to, "ne") ]
  and of_floats =
    let at_most = ("at most", at_most) in
    [
      (less, "lt");
      (equal_to, "eq");
      (at_most, "le");
      (not_ less, "nlt");
      (not_ equal_to, "neq");
      (not_ at_most, "nle");
    ]
  in
  let on tests dts =
    List.concat_map
      (fun dt -> List.map (fun (t, how) -> (dt, t, how)) tests)
      dts
  in
  on of_ints Dtype.[ Int8; Int32; Uint32; Int64; Uint64 ]
  @ on of_floats Dtype.[ Float16; Float32; Float64 ]

let () =
  exit
    (run "Tolk.Amd selected"
       [
         test "a GPU of another generation is refused with Failure" (fun () ->
             raises_match (Exn.failure ~sub:"GPU_RENDERERS") (fun () ->
                 Amd.renderer (Kernel_calls.target_of_string "AMD:AMD:gfx1100")));
         cases "a group starts, however many registers its threads ask for"
           ~id:(fun (threads, held) ->
             Printf.sprintf "%d threads, %d held" threads held)
           [ (128, 300); (320, 190); (512, 200); (1024, 120) ]
           (fun (threads, held) ->
             let entry = loaded (holding ~threads ~held) in
             at_least int ~than:threads entry.max_threads);
         test "a listing" (fun () ->
             expect (listing (compile elementwise.sink))
             @@ __POS_OF__
                  {|
               v_bfe_u32 v0, v0, 0, 10
               s_mov_b32 s2, ttmp9
               s_wait_alu 0xfffe
               s_lshl_b32 s2, s2, 7
               s_wait_alu 0xfffe
               v_lshl_add_u32 v0, v0, 2, s2
               v_lshlrev_b32_e32 v0, 2, v0
               s_load_b64 s[2:3], s[0:1], 8
               s_wait_kmcnt 0
               global_load_b128 v[4:7], v0, s[2:3], offset:0
               s_load_b64 s[2:3], s[0:1], 16
               s_wait_kmcnt 0
               global_load_b128 v[8:11], v0, s[2:3], offset:0
               s_wait_loadcnt 0
               v_mul_f32_e32 v1, v4, v8
               s_load_b64 s[2:3], s[0:1], 24
               s_wait_kmcnt 0
               global_load_b128 v[12:15], v0, s[2:3], offset:0
               s_wait_loadcnt 0
               v_add_f32_e32 v16, v1, v12
               v_mul_f32_e32 v1, v5, v9
               v_add_f32_e32 v17, v1, v13
               v_mul_f32_e32 v1, v6, v10
               v_add_f32_e32 v18, v1, v14
               v_mul_f32_e32 v1, v7, v11
               v_add_f32_e32 v19, v1, v15
               s_load_b64 s[2:3], s[0:1], 0
               s_wait_kmcnt 0
               global_store_b128 v0, v[16:19], s[2:3], offset:0
               s_endpgm
               |});
         test "a listing of an element 2^63 bytes from its base" (fun () ->
             expect (listing (compile half_around))
             @@ __POS_OF__
                  {|
               s_mov_b32 s2, 0
               s_mov_b32 s3, 0x80000000
               s_load_b64 s[4:5], s[0:1], 0
               s_wait_kmcnt 0
               s_add_nc_u64 s[2:3], s[4:5], s[2:3]
               s_load_b64 s[4:5], s[0:1], 8
               s_wait_kmcnt 0
               s_load_b64 s[4:5], s[4:5], 0
               s_wait_kmcnt 0
               s_lshl_b64 s[4:5], s[4:5], 1
               s_add_nc_u64 s[2:3], s[2:3], s[4:5]
               v_mov_b32_e32 v0, 0
               v_mov_b32_e32 v1, 1
               global_store_b16 v0, v1, s[2:3], offset:0
               s_endpgm
             |});
         test "a mask and the opposite of another's are joined in one line"
           (fun () ->
             expect (mask_lines (fun a b -> Ops.alu a And [ opposite b ]))
             @@ __POS_OF__
                  {|
               v_cmp_lt_f32_e64 s5, s6, s4
               v_cmp_lt_f64_e64 s3, s[10:11], s[8:9]
               s_and_not1_b32 s3, s5, s3
               |});
         test "the opposite of a mask and another are joined in one line"
           (fun () ->
             expect (mask_lines (fun a b -> Ops.alu (opposite b) And [ a ]))
             @@ __POS_OF__
                  {|
               v_cmp_lt_f32_e64 s5, s6, s4
               v_cmp_lt_f64_e64 s3, s[10:11], s[8:9]
               s_and_not1_b32 s3, s5, s3
               |});
         cases "a sum of three, or of a shift, is one line"
           ~id:(fun (name, _, _) -> name)
           [
             ("a + b + c", (fun a b c -> Ops.O.(a + b + c)), [ "v_add3_u32" ]);
             ( "c + (a + b)",
               (fun a b c -> Ops.O.(c + (a + b))),
               [ "v_add3_u32" ] );
             ( "a - 3 + b",
               (fun a b _ -> Ops.O.(a - i32 3 + b)),
               [ "v_add3_u32" ] );
             ("8 a + b", (fun a b _ -> Ops.O.(by_8 a + b)), [ "v_lshl_add_u32" ]);
             ("b + 8 a", (fun a b _ -> Ops.O.(b + by_8 a)), [ "v_lshl_add_u32" ]);
             (* Each reader of a shift adds to what it moves, and one of a sum
                adds its terms. *)
             ( "(8 a + b) (8 a + c)",
               (fun a b c -> Ops.O.((by_8 a + b) * (by_8 a + c))),
               [ "v_lshl_add_u32"; "v_lshl_add_u32" ] );
             ( "(a + b + c) (a + b + b)",
               (fun a b c -> Ops.O.((a + b + c) * (a + b + b))),
               [ "v_add3_u32"; "v_add3_u32" ] );
           ]
           (fun (_, build, expected) ->
             equal (list string) expected (sum_lines build));
         extrema;
         (* A least writes over what a comparison leaves in [scc]. *)
         test "a least is taken before the comparison that chooses it"
           (fun () ->
             equal (list string)
               [ "s_min_i32"; "s_cmp_lt_i32"; "s_cselect_b32" ]
               (least_chosen ()));
         cases "a comparison takes one line, as its opposite does"
           ~id:(fun (dt, (name, _), _) ->
             Format.asprintf "%s, of %a" name Dtype.pp dt)
           tests
           (fun (dt, (_, test), how) ->
             let build = function [ a; b ] -> test a b | _ -> assert false in
             let made = instructions [ "v_cmp"; "s_and"; "s_or"; "s_xor" ] in
             let kind =
               if Dtype.is_float dt then "f"
               else if Dtype.is_unsigned dt then "u"
               else "i"
             in
             let width =
               max (Dtype.bitsize dt) (if kind = "f" then 16 else 32)
             in
             equal (list string)
               [ Printf.sprintf "v_cmp_%s_%s%d_e64" how kind width ]
               (made dt 2 build));
         (* [-a * b + c], then [a * b - c]. *)
         test "a multiply-add negates its product, or what it adds" (fun () ->
             let i = range 1024 in
             let x slot = at (buffer slot 1024 Float32) i in
             let neg x = Ops.alu x Neg [] in
             let store slot a c =
               Ops.store
                 (at (buffer slot 1024 Float32) i)
                 (Ops.alu a Mulacc [ x 3; c ])
             in
             let stores =
               Ops.group
                 [ store 0 (neg (x 2)) (x 4); store 1 (x 2) (neg (x 4)) ]
             in
             expect (listing (compile (sink "signs" [ Ops.end_ stores [ i ] ])))
             @@ __POS_OF__
                  {|
               s_mov_b32 s2, ttmp9
               s_wait_alu 0xfffe
               s_ashr_i32 s3, s2, 31
               s_wait_alu 0xfffe
               s_lshl_b64 s[4:5], s[2:3], 2
               s_load_b64 s[6:7], s[0:1], 16
               s_wait_kmcnt 0
               s_wait_alu 0xfffe
               s_add_nc_u64 s[6:7], s[6:7], s[4:5]
               s_load_b32 s3, s[6:7], 0
               s_load_b64 s[6:7], s[0:1], 24
               s_wait_kmcnt 0
               s_wait_alu 0xfffe
               s_add_nc_u64 s[6:7], s[6:7], s[4:5]
               s_load_b32 s6, s[6:7], 0
               s_load_b64 s[8:9], s[0:1], 32
               s_wait_kmcnt 0
               s_add_nc_u64 s[4:5], s[8:9], s[4:5]
               s_load_b32 s4, s[4:5], 0
               s_wait_kmcnt 0
               s_wait_alu 0xfffe
               v_mov_b32_e32 v0, s4
               v_fma_f32 v1, -s3, s6, v0
               s_lshl_b32 s2, s2, 2
               s_wait_alu 0xfffe
               v_mov_b32_e32 v2, s2
               s_load_b64 s[4:5], s[0:1], 0
               s_wait_kmcnt 0
               global_store_b32 v2, v1, s[4:5], offset:0
               v_fma_f32 v0, s3, s6, -v0
               s_load_b64 s[2:3], s[0:1], 8
               s_wait_kmcnt 0
               global_store_b32 v2, v0, s[2:3], offset:0
               s_endpgm
               |});
         (* A load extends the bytes it reads, and what its gate leaves is not
            extended. *)
         test "what a gate leaves of a load is extended once chosen" (fun () ->
             expect (listing (compile (or_most Uint8 11).sink))
             @@ __POS_OF__
                  {|
                       s_mov_b32 s2, ttmp9
                       s_wait_alu 0xfffe
                       s_lshl_b32 s2, s2, 2
                       v_bfe_u32 v0, v0, 0, 10
                       s_wait_alu 0xfffe
                       v_add_nc_u32_e32 v0, s2, v0
                       v_cmp_lt_i32_e64 s2, v0, 11
                       s_mov_b32 s90, exec_lo
                       s_and_b32 vcc_lo, exec_lo, s2
                       s_mov_b32 exec_lo, vcc_lo
                       s_wait_alu 0xf1ff
                       s_cbranch_execz .L0
                       v_lshlrev_b32_e32 v1, 0, v0
                       s_load_b64 s[2:3], s[0:1], 8
                       v_cmp_lt_i32_e64 s4, v0, 9
                       s_and_saveexec_b32 vcc_lo, s4
                       s_wait_kmcnt 0
                       global_load_u8 v1, v1, s[2:3], offset:0
                       s_mov_b32 exec_lo, vcc_lo
                       s_wait_loadcnt 0
                       s_wait_alu 0xf1ff
                       v_cndmask_b32_e64 v1, -1, v1, s4
                       v_bfe_u32 v1, v1, 0, 8
                       v_lshlrev_b32_e32 v0, 2, v0
                       s_load_b64 s[2:3], s[0:1], 0
                       s_wait_kmcnt 0
                       global_store_b32 v0, v1, s[2:3], offset:0
               .L0:
                       s_mov_b32 exec_lo, s90
               .L1:
                       s_endpgm
               |});
         test "a device finds the kernel in its object" is_loaded;
         cases "a buffer's address is 64 bits"
           ~id:(Format.asprintf "%a" Dtype.pp)
           Dtype.[ Uint8; Uint16; Uint32; Float32 ]
           has_whole_addresses;
         group "registers and waits are right"
           [
             cases "of an operation"
               ~id:(fun (c : computation) -> c.name)
               computations is_checked;
             cases "of a kernel"
               ~id:(fun (k : kernel) -> k.name)
               (kernels @ chosen @ folded @ tensor_products)
               (fun k -> ignore (compile k.sink));
             cases "of a launch of programs"
               ~id:(fun (k : kernel) -> k.name)
               launches
               (fun k -> ignore (compile k.sink));
             cases "of threads that leave a loop"
               ~id:(Printf.sprintf "%d values held") [ 1; 300 ] (fun held ->
                 ignore (compile (leaving ~threads:8 ~held)));
           ];
         group "on AMD"
           (Vendor.agrees "AMD" elementwise
            :: Vendor.agrees "AMD" (first Uint32)
            :: Selection_suite.tests card
           @ List.map (Vendor.agrees "AMD") tensor_products
           @ [
               group "launches of programs"
                 (List.map (Vendor.agrees "AMD") launches);
             ]);
       ])
