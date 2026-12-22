(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* NumPy formats. A value saved as npy, and an archive saved as npz, loads as
   itself, bit for bit, over every dtype npy holds, views and the values that
   break codecs; files numpy and other zip writers wrote load as they meant; an
   aligned little-endian array loads over the file's pages and any other into
   memory of its own; a file cut short or corrupted is an [Error] naming it, and
   never anything else. *)

open Windtrap
open Io_support

let save_npy (Nx.P x) = Nx_io.Npy.encode x

(* A file the format describes in the header [dict], as numpy writes it. *)
let npy_file dict data =
  let used = 10 + String.length dict + 1 in
  let dict = dict ^ String.make ((64 - (used mod 64)) mod 64) ' ' ^ "\n" in
  "\x93NUMPY\001\000"
  ^ String.init 2 (fun i ->
      Char.chr ((String.length dict lsr (8 * i)) land 0xff))
  ^ dict ^ data

(* A float32 vector of 2^17 + 3 elements from a drawn start: its data spans many
   pages and ends inside one, where every other drawn value fits in the file's
   first page. *)
let long = (1 lsl 17) + 3

let long_case =
  Gen.map
    (fun start ->
      Case
        ( D.Float32,
          [| long |],
          Array.init long (fun i -> Float.of_int ((start + i) mod 4096) /. 8.),
          Plain ))
    (Gen.int_range 0 4095)

(* Values of every dtype npy holds, and one in nine a long vector. The law draws
   200 cases, so that it misses the long vector with probability 6 10^-11, and
   each kind of value, 1/7 of the others, with probability below 10^-10. *)
let npy_cases =
  Gen.with_pp
    (fun ppf (Case (dt, s, _, view)) ->
      Format.fprintf ppf "%a %a %a" D.pp dt pp_shape s pp_view view)
    (Gen.frequency [ (8, case npy_dtypes); (1, long_case) ])

(* The most axes a layout has: a byte's axis has no room beside them. *)
let most_axes =
  Array.init Nx_array.Layout.max_rank (fun a -> if a < 2 then 2 else 1)

let npy =
  let short () =
    Nx_io.to_string (Nx_io.Npy.encode (Nx.arange Nx.int16 0 5 1))
  in
  let loads name expected () =
    equal packed expected
      (Nx_io_unix.load (fixture name) Nx_io.Npy.decode
      |> Result.error_to_failure)
  in
  group "Npy.decode and Npy.encode"
    [
      prop ~count:200 "a value saved as npy loads as itself, bit for bit"
        ~examples:
          [
            empty_case;
            scalar_case;
            strided_case;
            broadcast_case;
            Case (D.Float32, most_axes, [| 1.; -2.; 3.; 0.5 |], Plain);
          ]
        npy_cases (fun (Case (_, s, _, _) as c) ->
          covers c;
          cover "a value of 2^17 + 3 elements" (s = [| long |]);
          Law.round_trip packed string
            (fun x -> saved ".npy" save_npy x)
            (fun p ->
              Nx_io_unix.load p Nx_io.Npy.decode |> Result.error_to_failure)
            (value c));
      cases "files numpy wrote load" ~id:fst
        [
          ( "fortran.npy",
            loads "fortran.npy"
              (Nx.P (Nx.reshape [| 2; 3 |] (Nx.arange_f Nx.float32 1. 7. 1.)))
          );
          ( "big_endian.npy",
            loads "big_endian.npy"
              (Nx.P (Nx.create Nx.int16 [| 3 |] [| 1; 256; -2 |])) );
          ( "version2.npy",
            loads "version2.npy" (Nx.P (Nx.arange Nx.int32 7 10 1)) );
          ( "version3.npy",
            loads "version3.npy"
              (Nx.P (Nx.create Nx.bool [| 3 |] [| true; false; true |])) );
        ]
        (fun (_, check) -> check ());
      cases
        "an aligned little-endian file loads over its pages, and a big-endian \
         one into memory of its own"
        ~id:fst
        [
          ("C order", ("version2.npy", Over_file));
          ("Fortran order", ("fortran.npy", Over_file));
          ("big-endian", ("big_endian.npy", Own_memory));
        ]
        (fun (_, (name, expected)) ->
          equal memory expected
            (memory_of
               (Nx_io_unix.load (fixture name) Nx_io.Npy.decode
               |> Result.error_to_failure)));
      cases
        "a file in host memory loads its values over its bytes where they are \
         aligned, and into memory of its own otherwise"
        ~id:fst placements (fun (_, (address, offset)) ->
          List.iter
            (fun ((Nx.P x as v), alignment) ->
              let msg = D.name (Nx.dtype x) in
              let b = placed ~address ~offset (Nx_io.to_string (save_npy v)) in
              let loaded =
                Nx_io.Npy.decode ~name:"x.npy" b |> Result.error_to_failure
              in
              equal ~msg packed v loaded;
              equal ~msg memory
                (if aligned_at ~address ~offset alignment then Over_file
                 else Own_memory)
                (memory_of loaded))
            placed_values);
      test
        "a mapped value placed on a set that addresses host memory keeps the \
         file's pages" (fun () ->
          let module M = (val Nx.devices [ Nx_support.memory 0 ]) in
          let x =
            Nx.unpack Nx.int32
              (Nx_io_unix.load (fixture "version2.npy") Nx_io.Npy.decode
              |> Result.error_to_failure)
          in
          equal memory Over_file (memory_of (Nx.P (Nx.place M.on x))));
      test "a big-endian array of the most axes loads" (fun () ->
          let extents =
            String.concat ", "
              (Array.to_list (Array.map string_of_int most_axes))
          in
          let dict =
            "{'descr': '>i2', 'fortran_order': False, 'shape': (" ^ extents
            ^ "), }"
          in
          let path = file (npy_file dict "\000\001\000\002\000\003\xff\xfc") in
          equal packed
            (Nx.P (Nx.create Nx.int16 most_axes [| 1; 2; 3; -4 |]))
            (Nx_io_unix.load path Nx_io.Npy.decode |> Result.error_to_failure));
      test "a complex big-endian element keeps its real part first" (fun () ->
          let data =
            "\x3f\xf0\000\000\000\000\000\000\xc0\000\000\000\000\000\000\000"
          in
          let path =
            file
              (npy_file
                 "{'descr': '>c16', 'fortran_order': False, 'shape': (1,), }"
                 data)
          in
          equal packed
            (Nx.P (Nx.create Nx.complex128 [| 1 |] [| { re = 1.; im = -2. } |]))
            (Nx_io_unix.load path Nx_io.Npy.decode |> Result.error_to_failure));
      (* numpy.lib.format: a header is a Python literal, and Python 2 writes a
         long with a suffix. NumPy reads such files. *)
      cases "a shape of Python 2's longs loads" ~id:fst
        [
          ("one", ("(2L,)", [| 2 |]));
          ("several", ("(1L, 2L)", [| 1; 2 |]));
          ("beside an int", ("(2, 1L)", [| 2; 1 |]));
        ]
        (fun (_, (literal, shape)) ->
          let dict =
            "{'descr': '<i2', 'fortran_order': False, 'shape': " ^ literal
            ^ ", }"
          in
          let path = file (npy_file dict "\001\000\002\000") in
          equal packed
            (Nx.P (Nx.create Nx.int16 shape [| 1; 2 |]))
            (Nx_io_unix.load path Nx_io.Npy.decode |> Result.error_to_failure));
      cases "a file that is no npy file fails, naming it" ~id:fst
        [
          ("a text file", fun () -> "hello, nx\n");
          ("an npz file", fun () -> read (fixture "savez.npz"));
        ]
        (fun (name, contents) -> rejects Nx_io.Npy.decode ~name (contents ()));
      test "a dtype nx lacks fails, naming the file" (fun () ->
          let path = fixture "unicode.npy" in
          fails ~path (fun () -> Nx_io_unix.load path Nx_io.Npy.decode));
      test "a byte past the data, or every proper prefix, fails" (fun () ->
          let whole = short () in
          rejects Nx_io.Npy.decode ~name:"trailing byte" (whole ^ "\000");
          prefixes_fail Nx_io.Npy.decode whole);
      test "any header byte flipped loads or fails" (fun () ->
          flips_load_or_fail Nx_io.Npy.decode ~upto:128 (short ()));
      (* Each header's data is the bytes its dtype and shape would take, so that
         only the header fails. *)
      cases "a malformed header fails, naming the file" ~id:fst
        [
          ( "a field twice",
            ( "{'descr': '<i2', 'descr': '<i2', 'fortran_order': False, \
               'shape': (1,), }",
              "\000\000" ) );
          ( "an unknown field",
            ( "{'descr': '<i2', 'fortran_order': False, 'shape': (1,), 'x': 1, }",
              "\000\000" ) );
          ( "no shape",
            ("{'descr': '<i2', 'fortran_order': False, }", "\000\000") );
          ( "a negative extent",
            ("{'descr': '<i2', 'fortran_order': False, 'shape': (-1,), }", "")
          );
          ( "a byte-order mark on a wide dtype",
            ( "{'descr': '|i2', 'fortran_order': False, 'shape': (1,), }",
              "\000\000" ) );
          ( "33 axes",
            ( "{'descr': '<i2', 'fortran_order': False, 'shape': ("
              ^ String.concat ", " (List.init 33 (fun _ -> "1"))
              ^ "), }",
              "\000\000" ) );
          ( "an extent past 2^53",
            ( "{'descr': '<i2', 'fortran_order': False, 'shape': (0, \
               9007199254740993), }",
              "" ) );
          ( "extents whose product wraps to 0",
            ( "{'descr': '<i2', 'fortran_order': False, 'shape': (4294967296, \
               4294967296), }",
              "" ) );
        ]
        (fun (name, (dict, data)) ->
          rejects Nx_io.Npy.decode ~name (npy_file dict data));
      (* numpy.lib.format, "Format Version 2.0": "The version 2.0 format extends
         the header size to 4 GiB". *)
      test "a version 2.0 header padded past 1 MiB loads" (fun () ->
          let dict =
            "{'descr': '<i2', 'fortran_order': False, 'shape': (2,), }"
          in
          let used = 12 + String.length dict + 1 in
          let n = (1 lsl 20) + 64 - used - 1 in
          let header = dict ^ String.make n ' ' ^ "\n" in
          let path =
            file
              ("\x93NUMPY\002\000"
              ^ String.init 4 (fun i ->
                  Char.chr ((String.length header lsr (8 * i)) land 0xff))
              ^ header ^ "\001\000\002\000")
          in
          equal packed
            (Nx.P (Nx.create Nx.int16 [| 2 |] [| 1; 2 |]))
            (Nx_io_unix.load path Nx_io.Npy.decode |> Result.error_to_failure));
      test "a version 2.0 header length past the file fails as a short file"
        (fun () ->
          rejects ~naming:"the file ends inside its header" Nx_io.Npy.decode
            ~name:"short header"
            ("\x93NUMPY\002\000\xff\xff\xff\xff" ^ String.make 10 ' '));
      cases "a dtype npy lacks is refused, naming the save"
        ~id:(fun (D.Any dt) -> D.name dt)
        D.
          [
            Any Bfloat16;
            Any Float8_e4m3fn;
            Any Float8_e5m2;
            Any Float4_e2m1fn;
            Any Int4;
            Any Uint4;
            Any Bit;
          ]
        (fun (D.Any dt) ->
          invalid ~by:"Nx_io.Npy.encode" (fun () ->
              Nx_io.Npy.encode (Nx.zeros dt [| 2 |]) ignore));
      test "a bit value's refusal names the cast to bool" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"Nx.cast Nx.bool") (fun () ->
              Nx_io.Npy.encode (Nx.zeros Nx.bit [| 8 |]) ignore));
    ]

(* npy from blocks *)

(* Blocks of one dtype and cell, each [k] rows of drawn elements, flipped along
   axis 0 or not. *)
type blocks =
  | Blocks : ('v, 's) D.t * int array * ('v array * int * bool) list -> blocks

let blocks =
  let open Gen in
  (let* (D.Any dt) = of_list npy_dtypes in
   let* cell = array ~size:(int_range 0 2) (int_range 0 3) in
   let numel = Array.fold_left ( * ) 1 cell in
   let* count =
     frequency [ (1, constant 0); (1, constant 1); (3, int_range 2 5) ]
   in
   let+ bs =
     list ~size:(constant count)
       (let* k = int_range 0 4 in
        let* vs = array ~size:(constant (k * numel)) (element dt) in
        let+ flipped = bool in
        (vs, k, flipped))
   in
   Blocks (dt, cell, bs))
  |> with_pp (fun ppf (Blocks (dt, cell, bs)) ->
      Format.fprintf ppf "%a, cell %a, extents [%s]" D.pp dt pp_shape cell
        (String.concat "; " (List.map (fun (_, k, _) -> string_of_int k) bs)))

let block dt cell (vs, k, flipped) =
  let x = Nx.create dt (Array.append [| k |] cell) vs in
  if flipped && k > 0 then Nx.flip ~axes:[ 0 ] x else x

let joined dt cell xs =
  match xs with
  | [] -> Nx.P (Nx.zeros dt (Array.append [| 0 |] cell))
  | xs -> Nx.P (Nx.concatenate ~axis:0 xs)

let by = "Nx_io.Npy.encode_concat"

let concat =
  group "Npy.encode_concat"
    [
      prop "blocks saved as one npy load as their concatenation, mapped" blocks
        (fun (Blocks (dt, cell, bs)) ->
          cover "no block" (bs = []);
          cover "one block" (List.length bs = 1);
          cover "several blocks" (List.length bs > 1);
          cover "a block of no row" (List.exists (fun (_, k, _) -> k = 0) bs);
          cover "a cell of no element" (Array.mem 0 cell);
          let xs = List.map (block dt cell) bs in
          let rows = List.fold_left (fun n (_, k, _) -> n + k) 0 bs in
          let shape = Array.append [| rows |] cell in
          let path = temp_file ~suffix:".npy" () in
          Nx_io_unix.save path
            (Nx_io.Npy.encode_concat dt shape (List.to_seq xs))
          |> Result.error_to_failure;
          let loaded =
            Nx_io_unix.load path Nx_io.Npy.decode |> Result.error_to_failure
          in
          equal packed (joined dt cell xs) loaded;
          equal memory Over_file (memory_of loaded));
      test "mapped blocks join into one file" (fun () ->
          let shard i =
            let rows = Nx.arange Nx.int32 (6 * i) (6 * (i + 1)) 1 in
            saved ".npy" save_npy (Nx.P (Nx.reshape [| 3; 2 |] rows))
          in
          let shards =
            List.init 3 (fun i ->
                Nx.unpack Nx.int32
                  (Nx_io_unix.load (shard i) Nx_io.Npy.decode
                  |> Result.error_to_failure))
          in
          let path = temp_file ~suffix:".npy" () in
          Nx_io_unix.save path
            (Nx_io.Npy.encode_concat Nx.int32 [| 9; 2 |] (List.to_seq shards))
          |> Result.error_to_failure;
          equal packed
            (Nx.P (Nx.reshape [| 9; 2 |] (Nx.arange Nx.int32 0 18 1)))
            (Nx_io_unix.load path Nx_io.Npy.decode |> Result.error_to_failure));
      (* The sink holds the header's width and every block before the one being
         forced, so each block is written before the next is forced. *)
      test "a block is forced once the one before it is written" (fun () ->
          let appended = ref 0 and written = ref [] in
          let rec watched i () =
            if i = 4 then Seq.Nil
            else begin
              written := !appended :: !written;
              Seq.Cons (Nx.full Nx.uint8 [| 1; 64 |] i, watched (i + 1))
            end
          in
          let sink b = appended := !appended + Bigarray.Array1.dim b in
          Nx_io.Npy.encode_concat Nx.uint8 [| 4; 64 |] (watched 0) sink;
          let header = !appended - (4 * 64) in
          equal (list int)
            (List.init 4 (fun i -> header + (64 * i)))
            (List.rev !written));
      test "a block of another cell is refused, and the path is left as it was"
        (fun () ->
          let dir = temp_dir () in
          let path = Filename.concat dir "old" in
          write path "old";
          let zeros s = Nx.zeros Nx.float32 s in
          let xs = [ zeros [| 2; 3 |]; zeros [| 2; 4 |] ] in
          invalid ~by (fun () ->
              Nx_io_unix.save path
                (Nx_io.Npy.encode_concat Nx.float32 [| 4; 3 |] (List.to_seq xs))
              |> Result.error_to_failure);
          equal ~msg:"the file" string "old" (read path);
          equal ~msg:"the directory" (array string) [| "old" |]
            (Sys.readdir dir));
      test
        "what forcing the blocks raises passes on, and the path is left as it \
         was" (fun () ->
          let dir = temp_dir () in
          let path = Filename.concat dir "old" in
          write path "old";
          let blocks () =
            Seq.Cons (Nx.zeros Nx.int8 [| 1 |], fun () -> failwith "no block")
          in
          raises (Failure "no block") (fun () ->
              Nx_io_unix.save path
                (Nx_io.Npy.encode_concat Nx.int8 [| 2 |] blocks));
          equal ~msg:"the file" string "old" (read path);
          equal ~msg:"the directory" (array string) [| "old" |]
            (Sys.readdir dir));
      cases "a dtype or a shape npy cannot hold is refused before it writes"
        ~id:fst
        [
          ("bfloat16", Nx_io.Npy.encode_concat Nx.bfloat16 [| 0 |] Seq.empty);
          ("no axis", Nx_io.Npy.encode_concat Nx.int8 [||] Seq.empty);
          ( "a negative extent",
            Nx_io.Npy.encode_concat Nx.int8 [| 0; -1 |] Seq.empty );
          ( "33 axes",
            Nx_io.Npy.encode_concat Nx.int8 (Array.make 33 1) Seq.empty );
          ( "extents past 2^53",
            Nx_io.Npy.encode_concat Nx.int8
              [| 0; 1 lsl 27; 1 lsl 27 |]
              Seq.empty );
        ]
        (fun (_, encode) -> invalid ~by (fun () -> unwritten encode));
      cases
        "blocks whose rows pass the shape's first extent or end short of \
         it          are refused, and the path is left as it was"
        ~id:fst
        [
          ("past it", ([| 1; 2 |], [ [| 1; 2 |]; [| 1; 2 |] ]));
          ("short of it", ([| 3 |], [ [| 1 |] ]));
          ("no block", ([| 1 |], []));
        ]
        (fun (_, (shape, blocks)) ->
          let dir = temp_dir () in
          let path = Filename.concat dir "old" in
          write path "old";
          let xs = List.map (Nx.zeros Nx.int8) blocks in
          invalid ~by (fun () ->
              Nx_io_unix.save path
                (Nx_io.Npy.encode_concat Nx.int8 shape (List.to_seq xs))
              |> Result.error_to_failure);
          equal ~msg:"the file" string "old" (read path));
    ]

(* npy windows *)

(* An array of [n] rows of a cell, and windows of its rows. *)
type windows =
  | Windows : ('v, 's) D.t * int array * 'v array * (int * int) list -> windows

let windows =
  let open Gen in
  (let* (D.Any dt) = of_list npy_dtypes in
   let* cell = array ~size:(int_range 0 2) (int_range 0 3) in
   let* n = frequency [ (1, constant 0); (4, int_range 1 9) ] in
   let shape = Array.append [| n |] cell in
   let* vs =
     array ~size:(constant (Array.fold_left ( * ) 1 shape)) (element dt)
   in
   let+ ws =
     list
       ~size:(frequency [ (1, constant 0); (5, int_range 1 6) ])
       (let* r = int_range 0 n in
        let+ m = frequency [ (1, constant 0); (4, int_range 0 (n - r)) ] in
        (r, m))
   in
   Windows (dt, shape, vs, ws))
  |> with_pp (fun ppf (Windows (dt, s, _, ws)) ->
      Format.fprintf ppf "%a %a, windows [%s]" D.pp dt pp_shape s
        (String.concat "; "
           (List.map (fun (r, m) -> Printf.sprintf "%d, %d" r m) ws)))

let npy_rows ws =
  Nx_io.Npy.decode_rows
    ~row:(Array.of_list (List.map fst ws))
    ~rows:(Array.of_list (List.map snd ws))

let read_rows path ws = Nx_io_unix.load path (npy_rows ws)
let rows_of path ws = Result.error_to_failure (read_rows path ws)

(* The windows [ws] of [Npy.decode path], sliced and joined. *)
let sliced path ws =
  let (Nx.P x) =
    Nx_io_unix.load path Nx_io.Npy.decode |> Result.error_to_failure
  in
  let s = Nx.shape x in
  let part (r, m) = Nx.slice [ Nx.R (r, r + m) ] x in
  match ws with
  | [] ->
      s.(0) <- 0;
      Nx.P (Nx.zeros (Nx.dtype x) s)
  | ws -> Nx.P (Nx.concatenate ~axis:0 (List.map part ws))

let overlap ws =
  List.exists
    (fun (r, m) ->
      List.exists
        (fun (r', m') -> (r, m) != (r', m') && r < r' + m' && r' < r + m)
        ws)
    ws

let decreasing ws =
  let rec go = function
    | (r, _) :: ((r', _) :: _ as rest) -> r' < r || go rest
    | _ -> false
  in
  go ws

(* A file of [pages] pages of float32 rows of one page each, its data on the
   second page: the header padded to 4096 bytes. *)
let paged pages =
  let dict =
    Printf.sprintf
      "{'descr': '<f4', 'fortran_order': False, 'shape': (%d, 1024), }" pages
  in
  let used = 10 + String.length dict + 1 in
  let dict = dict ^ String.make (4096 - used) ' ' ^ "\n" in
  "\x93NUMPY\001\000"
  ^ String.init 2 (fun i ->
      Char.chr ((String.length dict lsr (8 * i)) land 0xff))
  ^ dict
  ^ pattern (pages * 4096) 3

let rows =
  group "Npy.decode_rows"
    [
      prop
        "windows of a saved value load as the value's rows, sliced and joined, \
         in memory of its own"
        ~examples:[ Windows (D.Int8, [| 2 |], [| 1; 2 |], []) ]
        windows
        (fun (Windows (dt, s, vs, ws)) ->
          cover "no window" (ws = []);
          cover "a window of no row" (List.exists (fun (_, m) -> m = 0) ws);
          cover "overlapping windows" (overlap ws);
          cover "windows out of order" (decreasing ws);
          cover "a cell of no element" (Array.exists (( = ) 0) s);
          cover "a vector" (Array.length s = 1);
          let path = saved ".npy" save_npy (Nx.P (Nx.create dt s vs)) in
          let loaded = rows_of path ws in
          equal packed (sliced path ws) loaded;
          equal memory Own_memory (memory_of loaded));
      cases "files numpy wrote load as their rows" ~id:fst
        [
          ("big-endian", ("big_endian.npy", [ (2, 1); (0, 2); (1, 0) ]));
          ("version 2.0", ("version2.npy", [ (1, 2); (0, 3) ]));
          ("version 3.0", ("version3.npy", [ (2, 1); (2, 1) ]));
        ]
        (fun (_, (name, ws)) ->
          let path = fixture name in
          equal packed (sliced path ws) (rows_of path ws));
      test "a vector in Fortran order loads as its rows" (fun () ->
          let path =
            file
              (npy_file
                 "{'descr': '<i2', 'fortran_order': True, 'shape': (3,), }"
                 "\001\000\002\000\003\000")
          in
          equal packed
            (Nx.P (Nx.create Nx.int16 [| 3 |] [| 3; 1; 2 |]))
            (rows_of path [ (2, 1); (0, 2) ]));
      cases "an array whose rows a window cannot hold fails, naming the file"
        ~id:fst
        [
          ("Fortran order of two axes", fun () -> fixture "fortran.npy");
          ( "no axis",
            fun () ->
              file
                (npy_file
                   "{'descr': '<i2', 'fortran_order': False, 'shape': (), }"
                   "\001\000") );
          ("no file", fun () -> Filename.concat (temp_dir ()) "x.npy");
        ]
        (fun (_, path) ->
          let path = path () in
          fails ~path (fun () -> read_rows path []));
      test "every proper prefix fails" (fun () ->
          let whole =
            read (saved ".npy" save_npy (Nx.P (Nx.arange Nx.int16 0 5 1)))
          in
          prefixes_fail (npy_rows [ (0, 1) ]) whole);
      (let path =
         lazy (saved ".npy" save_npy (Nx.P (Nx.arange Nx.int16 0 5 1)))
       in
       cases "a window outside the array is refused" ~id:fst
         [
           ("a negative row", ([| -1 |], [| 1 |]));
           ("a negative count", ([| 0 |], [| -1 |]));
           ("rows past the last", ([| 3 |], [| 3 |]));
           ("a window of no row past the end", ([| 6 |], [| 0 |]));
           ("counts of another length", ([| 0; 1 |], [| 1 |]));
         ]
         (fun (_, (row, rows)) ->
           invalid ~by:"Nx_io.Npy.decode_rows" (fun () ->
               Nx_io_unix.load (Lazy.force path)
                 (Nx_io.Npy.decode_rows ~row ~rows)
               |> Result.error_to_failure)));
      test "windows of more than 2^53 rows of no element are refused" (fun () ->
          let path =
            file
              (npy_file
                 "{'descr': '<i2', 'fortran_order': False, 'shape': \
                  (9007199254740992, 0), }"
                 "")
          in
          let n = 1 lsl 53 in
          raises_match
            (Exn.invalid_arg
               ~sub:
                 "Nx_io.Npy.decode_rows: the windows hold more than 2^53 rows")
            (fun () ->
              Nx_io_unix.load path
                (Nx_io.Npy.decode_rows ~row:[| 0; 0 |] ~rows:[| n; n |])
              |> Result.error_to_failure));
      test "rows read the file the path names at the call" (fun () ->
          let path = temp_file ~suffix:".npy" () in
          Nx_io_unix.save path (Nx_io.Npy.encode (Nx.arange Nx.int16 0 5 1))
          |> Result.error_to_failure;
          ignore (rows_of path [ (0, 1) ]);
          Nx_io_unix.save path (Nx_io.Npy.encode (Nx.arange Nx.int16 10 13 1))
          |> Result.error_to_failure;
          equal packed
            (Nx.P (Nx.create Nx.int16 [| 2 |] [| 12; 10 |]))
            (rows_of path [ (2, 1); (0, 1) ]));
      test "a window of no row may start at the end" (fun () ->
          let path = saved ".npy" save_npy (Nx.P (Nx.arange Nx.int16 0 5 1)) in
          equal packed
            (Nx.P (Nx.zeros Nx.int16 [| 0 |]))
            (rows_of path [ (5, 0) ]));
      (* Scattered pages of a file the system does not hold: the call brings
         into memory those pages and no other beyond what its header's read
         takes, which a call of no window measures. The file lies in the working
         directory, on the build tree's disk, as a temporary directory may be
         memory, which keeps every page. A file system of blocks larger than a
         page reads more and fails the test. *)
      test "windows of a file not in memory read their pages from storage"
        (fun () ->
          let pages = 320 in
          let path =
            Filename.temp_file ~temp_dir:(Sys.getcwd ()) "nx-io-paged" ".npy"
          in
          Fun.protect ~finally:(fun () -> Sys.remove path) @@ fun () ->
          write path (paged pages);
          let cold ws =
            (match drop_pages path with
            | 0 -> ()
            | -1 ->
                skip ~reason:"only Linux drops a file's pages unprivileged" ()
            | code -> failf "drop_pages: errno %d" code);
            if resident_pages path <> [] then
              skip ~reason:"the system keeps the file in memory" ();
            let x = rows_of path ws in
            (x, resident_pages path)
          in
          let _, header = cold [] in
          (* Rows 4 apart from 1 MiB on, and a window of 3: the gaps of 3 pages
             show any read-ahead. *)
          let ws = List.init 12 (fun j -> (256 + (4 * j), 1)) @ [ (310, 3) ] in
          let x, read = cold ws in
          equal packed (sliced path ws) x;
          (* Row r's bytes lie from 4096 (r + 1), past the header's page. *)
          let page = page_size () in
          let rows (r, n) =
            let first = 4096 * (r + 1) / page in
            let last = ((4096 * (r + 1 + n)) - 1) / page in
            List.init (last - first + 1) (fun k -> first + k)
          in
          equal ~msg:"pages read from storage" (list int)
            (List.sort_uniq compare (header @ List.concat_map rows ws))
            read);
    ]

(* npz *)

let save_npz l = Nx_io.Npz.encode (Archive.of_list l)

(* [xorshift n] is gen/generate.py's noise: the low byte of each of [n] states
   of Marsaglia's xorshift32 from 2463534242. *)
let xorshift n =
  let mask = 0xffff_ffff and x = ref 2463534242 in
  Array.init n (fun _ ->
      x := !x lxor ((!x lsl 13) land mask);
      x := !x lxor (!x lsr 17);
      x := !x lxor ((!x lsl 5) land mask);
      !x land 0xff)

(* [without_zip64_end s] is the archive [s] without its ZIP64 end record and
   locator, as Python's zipfile, and so numpy, writes an archive of 65535
   entries: the classic end record's 16-bit count is then the count itself. *)
let without_zip64_end s =
  let eocd = String.length s - 22 in
  equal ~msg:"the ZIP64 locator" string "PK\006\007"
    (String.sub s (eocd - 20) 4);
  let record = Int64.to_int (String.get_int64_le s (eocd - 12)) in
  String.sub s 0 record ^ String.sub s eocd 22

let one = Nx.P (Nx.zeros Nx.int8 [| 1 |])

(* 70 000 bytes of noise, which DEFLATE does not shrink, and as many zeros,
   which it does. *)
let noise () =
  let s = Random.State.make [| 0x4e58 |] in
  Nx.init Nx.uint8 [| 70_000 |] (fun _ -> Random.State.int s 256)

let zeros () = Nx.zeros Nx.uint8 [| 70_000 |]

(* An npz file of one stored entry, "w", of [noise ()]. *)
let stored_bytes = lazy (Nx_io.to_string (save_npz [ ("w", Nx.P (noise ())) ]))

(* The two CRC-32 fields of a single-entry archive. *)
let crc_offsets s =
  (byte_offset s "PK\007\008" + 4, byte_offset s "PK\001\002" + 16)

(* Zip entries at the 32-bit boundary *)

let le n v = String.init n (fun i -> Char.chr ((v lsr (8 * i)) land 0xff))
let size = 0xffffffff
let name = "big.bin"

(* [archive width] is a file holding the stored entry [name] of [size] zeros and
   its descriptor with sizes of [width] bytes each. Its central record states
   the sizes in a ZIP64 field, as both writers do, and a CRC-32 of 0: no load
   reads the entry, since it is no npy file. *)
let boundary_archive width =
  let path = temp_file ~suffix:".npz" () in
  let fd = Unix.openfile path [ Unix.O_WRONLY; Unix.O_TRUNC ] 0 in
  let write s =
    let n = Unix.write_substring fd s 0 (String.length s) in
    assert (n = String.length s)
  in
  let local =
    "PK\003\004" ^ le 2 20 ^ le 2 0x0008 ^ le 2 0 ^ le 4 0 ^ le 4 0 ^ le 4 0
    ^ le 4 0
    ^ le 2 (String.length name)
    ^ le 2 0 ^ name
  in
  write local;
  let data_end = String.length local + size in
  ignore (Unix.lseek fd data_end Unix.SEEK_SET);
  let descriptor = "PK\007\008" ^ le 4 0 ^ le width size ^ le width size in
  write descriptor;
  let central_offset = data_end + String.length descriptor in
  let extra = le 2 0x0001 ^ le 2 16 ^ le 8 size ^ le 8 size in
  let central =
    "PK\001\002" ^ le 2 45 ^ le 2 45 ^ le 2 0x0008 ^ le 2 0 ^ le 4 0 ^ le 4 0
    ^ le 4 0xffffffff ^ le 4 0xffffffff
    ^ le 2 (String.length name)
    ^ le 2 (String.length extra)
    ^ le 2 0 ^ le 2 0 ^ le 2 0 ^ le 4 0 ^ le 4 0 ^ name ^ extra
  in
  write central;
  let zip64_end = central_offset + String.length central in
  write
    ("PK\006\006" ^ le 8 44 ^ le 2 45 ^ le 2 45 ^ le 4 0 ^ le 4 0 ^ le 8 1
   ^ le 8 1
    ^ le 8 (String.length central)
    ^ le 8 central_offset);
  write ("PK\006\007" ^ le 4 0 ^ le 8 zip64_end ^ le 4 1);
  write
    ("PK\005\006" ^ le 2 0 ^ le 2 0 ^ le 2 1 ^ le 2 1
    ^ le 4 (String.length central)
    ^ le 4 0xffffffff ^ le 2 0);
  Unix.close fd;
  path

(* Whether the temporary directory's file system keeps a file's holes unwritten,
   a byte written 1 MiB into a new file taking less storage than the hole before
   it, and maps its files, an aligned npy file loading over its pages: else a
   load copies the 4 GiB file into memory. *)
let sparse () =
  let path = temp_file () in
  let fd = Unix.openfile path [ Unix.O_WRONLY ] 0 in
  ignore (Unix.lseek fd (1 lsl 20) Unix.SEEK_SET);
  ignore (Unix.write_substring fd "x" 0 1);
  Unix.close fd;
  let n = storage path in
  let mapped =
    memory_of
      (Nx_io_unix.load
         (saved ".npy" save_npy (Nx.P (Nx.zeros Nx.int32 [| 4 |])))
         Nx_io.Npy.decode
      |> Result.error_to_failure)
  in
  n >= 0 && n < 1 lsl 20 && mapped = Over_file

let load_npz =
  group "Npz.decode"
    [
      cases "archives numpy wrote load, deflated or stored" ~id:fst
        [
          ( "archive.npz",
            [
              ("a", Nx.P (Nx.create Nx.float32 [| 1; 2 |] [| 1.5; -2. |]));
              ("b", Nx.P (Nx.arange Nx.int64 3 6 1));
            ] );
          ( "savez.npz",
            [
              ("a", Nx.P (Nx.create Nx.uint16 [| 3 |] [| 1; 2; 65535 |]));
              ("b", Nx.P (Nx.create Nx.bool [| 1; 2 |] [| true; false |]));
            ] );
        ]
        (fun (name, entries) ->
          equal archive (Archive.of_list entries)
            (Nx_io_unix.load (fixture name) Nx_io.Npz.decode
            |> Result.error_to_failure));
      (* The save and each load take about 0.3 s on fudge, nx.io's own cost of
         4.5 us an entry; the comparison takes the names, and every entry's
         bytes in one array. *)
      cases
        "an archive of 65535 entries, the most a 16-bit count holds, or of one \
         more loads as itself"
        ~id:string_of_int [ 65535; 65536 ] (fun count ->
          let names = List.init count string_of_int in
          let a = Archive.of_list (List.map (fun n -> (n, one)) names) in
          let whole = read (saved ".npz" Nx_io.Npz.encode a) in
          let all a =
            Nx.to_array
              (Nx.concatenate ~axis:0
                 (List.map
                    (fun n -> Nx.unpack Nx.int8 (find a n))
                    (Archive.names a)))
          in
          List.iter
            (fun s ->
              let loaded =
                Nx_io_unix.load (file s) Nx_io.Npz.decode
                |> Result.error_to_failure
              in
              equal (list string) (List.sort compare names)
                (Archive.names loaded);
              equal (array int) (Array.make count 0) (all loaded))
            (if count = 65535 then [ whole; without_zip64_end whole ]
             else [ whole ]));
      cases
        "entries of other names than an npy file's are ignored, whatever they \
         hold"
        ~id:fst
        [
          ( "a text file",
            ( "other_names.npz",
              ("w", Nx.P (Nx.create Nx.float64 [| 2 |] [| 1.5; -2. |])) ) );
          ( "a directory and a file compressed with bzip2",
            ( "skipped_entries.npz",
              ("weights/w", Nx.P (Nx.create Nx.int16 [| 2 |] [| 3; -4 |])) ) );
        ]
        (fun (_, (name, entry)) ->
          equal archive
            (Archive.of_list [ entry ])
            (Nx_io_unix.load (fixture name) Nx_io.Npz.decode
            |> Result.error_to_failure));
      test "an entry named .npy alone names no array, and fails naming it"
        (fun () ->
          let path = fixture "suffix_only.npz" in
          fails ~path ~naming:{|".npy"|} (fun () ->
              Nx_io_unix.load path Nx_io.Npz.decode));
      cases "a file that is no npz file fails, naming it" ~id:fst
        [
          ("a text file", fun () -> "hello, nx\n");
          ("an npy file", fun () -> read (fixture "version2.npy"));
          ( "an entry named ._w.npy holding an AppleDouble file",
            fun () -> read (fixture "macosx.npz") );
          ( "an entry of another name whose local name differs from its record",
            fun () ->
              let s = read (fixture "other_names.npz") in
              let b = Bytes.of_string s in
              Bytes.set b (zip_record `Local s "README" + 30) 'X';
              Bytes.to_string b );
        ]
        (fun (name, contents) -> rejects Nx_io.Npz.decode ~name (contents ()));
      test "an entry numpy deflated with a stored block inside loads" (fun () ->
          let path = fixture "stored_block.npz" in
          equal ~msg:"deflated" int 8 (String.get_uint16_le (read path) 8);
          let w = Array.append (Array.make 1024 0) (xorshift 20_000) in
          equal archive
            (Archive.of_list
               [ ("w", Nx.P (Nx.create Nx.uint8 [| Array.length w |] w)) ])
            (Nx_io_unix.load path Nx_io.Npz.decode |> Result.error_to_failure));
      test
        "a deflated entry whose data starts at no multiple of its element size \
         loads" (fun () ->
          equal packed
            (Nx.P (Nx.create Nx.float64 [| 5 |] [| 0.; 1.5; 3.; 4.5; 6. |]))
            (find
               (Nx_io_unix.load (fixture "unaligned.npz") Nx_io.Npz.decode
               |> Result.error_to_failure)
               "w"));
      test "a deflated entry's donation writes in place" (fun () ->
          let n = 70_000 in
          let path =
            saved ".npz" save_npz [ ("w", Nx.P (Nx.zeros Nx.uint8 [| n |])) ]
          in
          equal ~msg:"deflated" int 8 (String.get_uint16_le (read path) 8);
          let load () =
            Nx.unpack Nx.uint8
              (find
                 (Nx_io_unix.load path Nx_io.Npz.decode
                 |> Result.error_to_failure)
                 "w")
          in
          let y, grew = grown Rig.host load (fun x -> Nx.neg (Nx.donate x)) in
          less ~msg:"no memory of the result's size" int ~than:n grew;
          equal (array int) (Array.make n 0) (Nx.to_array y));
      (* An entry of 0xFFFFFFFF bytes whose sizes follow its data, at the size
         where writers disagree on their width: Java writes 8 bytes each from
         that size on, Go 4 up to it, and neither a ZIP64 field in the local
         header. Each archive is a sparse file of 4 GiB, which a file system
         that writes holes would fill, so the test skips there. *)
      cases "an entry of 0xFFFFFFFF bytes with a data descriptor loads" ~id:fst
        [
          ("8-byte sizes, as Java writes", 8); ("4-byte sizes, as Go writes", 4);
        ]
        (fun (_, width) ->
          if not (sparse ()) then
            skip
              ~reason:
                "the temporary directory keeps no sparse file, or maps none"
              ();
          equal (list string) []
            (Archive.names
               (Nx_io_unix.load (boundary_archive width) Nx_io.Npz.decode
               |> Result.error_to_failure)));
      cases "an entry whose checksum does not match fails" ~id:fst
        [
          ("deflated", fun () -> Nx_io.to_string (save_npz [ ("w", one) ]));
          ("stored", fun () -> Lazy.force stored_bytes);
        ]
        (fun (name, contents) ->
          (* The CRC-32 the entry's descriptor and its central record state,
             both flipped, so that they agree with each other. *)
          let s = contents () in
          let crc, central_crc = crc_offsets s in
          rejects ~naming:"CRC-32" Nx_io.Npz.decode ~name
            (flip_byte (flip_byte s crc) central_crc));
      (* The record of b.npy is the data of a.npy, so each entry is well formed
         alone. Records that share bytes would let a small file inflate the same
         data once for each. *)
      test "entries whose records share bytes are refused" (fun () ->
          (* A stored entry's local record and its central one. *)
          let record name ~offset data =
            let n = String.length data in
            let stated =
              le 2 20 ^ le 2 0 ^ le 2 0 ^ le 4 0
              ^ le 4 (Lz.Crc32.string data)
              ^ le 4 n ^ le 4 n
              ^ le 2 (String.length name)
              ^ le 2 0
            in
            ( "PK\003\004" ^ stated ^ name ^ data,
              "PK\001\002" ^ le 2 20 ^ stated ^ String.make 10 '\000'
              ^ le 4 offset ^ name )
          in
          let npy x = Nx_io.to_string (Nx_io.Npy.encode x) in
          let inside, _ =
            record "b.npy" ~offset:0 (npy (Nx.scalar Nx.int8 1))
          in
          let n = String.length inside in
          let bytes =
            Nx.create Nx.uint8 [| n |]
              (Array.init n (fun i -> Char.code inside.[i]))
          in
          let local, a = record "a.npy" ~offset:0 (npy bytes) in
          let stop = String.length local in
          let _, b =
            record "b.npy" ~offset:(stop - n) (npy (Nx.scalar Nx.int8 1))
          in
          rejects ~naming:"overlapping" Nx_io.Npz.decode ~name:"shared bytes"
            (local ^ a ^ b ^ "PK\005\006" ^ le 4 0 ^ le 2 2 ^ le 2 2
            ^ le 4 (String.length (a ^ b))
            ^ le 4 stop ^ le 2 0));
      cases "a stored entry may keep deflate's option flags"
        ~id:(Printf.sprintf "flags 0x%04x") [ 0x0002; 0x0004; 0x0006 ]
        (fun options ->
          (* APPNOTE 4.4.4 defines bits 1 and 2 for some methods and leaves them
             undefined for the others. Info-ZIP keeps those of the level it was
             given on an entry it then stores. *)
          let s = Lazy.force stored_bytes in
          let b = Bytes.of_string s in
          let set at =
            Bytes.set_uint16_le b at (Bytes.get_uint16_le b at lor options)
          in
          set 6;
          set (byte_offset s "PK\001\002" + 8);
          let load s =
            Nx_io.Npz.decode ~name:"npz" (Rig.Buffer.of_string s)
            |> Result.error_to_failure
          in
          equal packed (find (load s) "w") (find (load (Bytes.to_string b)) "w"));
      test "an entry whose stated checksum is 0 loads unchecked" (fun () ->
          let x = Nx.P (Nx.arange Nx.int16 0 5 1) in
          let s = read (saved ".npz" save_npz [ ("w", x) ]) in
          let b = Bytes.of_string s in
          let crc, central_crc = crc_offsets s in
          Bytes.set_int32_le b crc 0l;
          Bytes.set_int32_le b central_crc 0l;
          equal packed x
            (find
               (Nx_io_unix.load (file (Bytes.to_string b)) Nx_io.Npz.decode
               |> Result.error_to_failure)
               "w"));
      test "every proper prefix fails, and any byte flipped loads or fails"
        (fun () ->
          let whole =
            Nx_io.to_string
              (save_npz [ ("a", Nx.P (Nx.arange Nx.int16 0 5 1)); ("b", one) ])
          in
          prefixes_fail Nx_io.Npz.decode whole;
          flips_load_or_fail Nx_io.Npz.decode whole);
      (* APPNOTE 4.4.7: the CRC-32 is of the entry's data, which a stored entry
         holds as it is, and a CRC-32 detects every burst of 32 bits or
         fewer. *)
      prop "a flipped byte of a stored entry's data fails"
        (Gen.int_range 0 max_int) (fun k ->
          let s = Lazy.force stored_bytes in
          (* The data lies after the local record's name and extra field, for
             the size its descriptor states. *)
          let data =
            30 + String.get_uint16_le s 26 + String.get_uint16_le s 28
          in
          let descriptor = byte_offset ~start:data s "PK\007\008" in
          let size = Int64.to_int (String.get_int64_le s (descriptor + 8)) in
          rejects Nx_io.Npz.decode ~name:"flipped byte"
            (flip_byte s (data + (k mod size))));
    ]

(* The bytes of the entries that hold [a], each an npy file. *)
let entries_bytes a =
  List.fold_left
    (fun n (_, Nx.P x) ->
      n + String.length (Nx_io.to_string (Nx_io.Npy.encode x)))
    0 (Archive.to_list a)

let npz_nbytes =
  group "Npz.nbytes"
    [
      cases "nbytes is the bytes of the npy entries, and no other's" ~id:Fun.id
        [ "archive.npz"; "savez.npz"; "other_names.npz"; "skipped_entries.npz" ]
        (fun name ->
          let load f =
            Nx_io_unix.load (fixture name) f |> Result.error_to_failure
          in
          equal int
            (entries_bytes (load Nx_io.Npz.decode))
            (load Nx_io.Npz.nbytes));
      prop "nbytes is the bytes of the entries an archive is saved as"
        ~examples:[ [] ]
        (Gen.with_pp pp_entries (archives npy_dtypes))
        (fun entries ->
          cover "several entries" (List.length entries >= 2);
          let a = archive_of entries in
          let b = Rig.Buffer.of_string (Nx_io.to_string (Nx_io.Npz.encode a)) in
          equal int (entries_bytes a)
            (Nx_io.Npz.nbytes ~name:"npz" b |> Result.error_to_failure));
      test "an entry that states more than deflate can give is refused"
        (fun () ->
          let a = Archive.of_list [ ("w", Nx.P (zeros ())) ] in
          let s = Nx_io.to_string (Nx_io.Npz.encode a) in
          let b = Bytes.of_string s in
          (* The entry's uncompressed size, of 8 bytes, lies 12 bytes after the
             checksum in the descriptor (APPNOTE 4.3.9), and first in the ZIP64
             field that follows the name in the central record (4.3.12 and
             4.5.3), 30 bytes and the name past the checksum. *)
          let crc, central_crc = crc_offsets s in
          let central = central_crc + 30 + String.length "w.npy" + 4 in
          List.iter
            (fun at ->
              equal ~msg:"the size there" int64 (String.get_int64_le s at)
                (Int64.of_int (entries_bytes a));
              Bytes.set_int64_le b at 0x7fff_ffffL)
            [ crc + 12; central ];
          let s = Bytes.to_string b in
          let naming = "more data than its DEFLATE data holds" in
          rejects ~naming Nx_io.Npz.nbytes ~name:"npz" s;
          rejects ~naming Nx_io.Npz.decode ~name:"npz" s);
    ]

let save_npz =
  group "Npz.encode"
    [
      test "an archive of no entry is an end record alone" (fun () ->
          (* APPNOTE 4.3.1: "A ZIP file containing only an 'end of central
             directory record' is considered an empty ZIP file". *)
          equal string
            ("PK\005\006" ^ String.make 18 '\000')
            (Nx_io.to_string (Nx_io.Npz.encode (Archive.of_list []))));
      prop "an archive saved as npz loads as itself" ~examples:[ [] ]
        (Gen.with_pp pp_entries (archives npy_dtypes))
        (fun entries ->
          List.iter (fun (_, c) -> covers c) entries;
          cover "an empty archive" (entries = []);
          cover "several entries" (List.length entries >= 2);
          Law.round_trip archive string
            (saved ".npz" Nx_io.Npz.encode)
            (fun p ->
              Nx_io_unix.load p Nx_io.Npz.decode |> Result.error_to_failure)
            (archive_of entries));
      (* Noise over two stored blocks, a full one of 65535 bytes and up to 16
         KiB more, after a run of zeros, which the encoder codes and which makes
         the entry's first 64 KiB shrink. Each case writes and syncs its file,
         so the entry is no longer than that needs. *)
      prop ~count:20
        "an entry of a run of zeros then noise, saved as npz, loads as itself"
        (Gen.triple
           (Gen.int_range 8_192 16_384)
           (Gen.int_range 65_536 81_920)
           Gen.nat)
        (fun (run, noise, seed) ->
          let random = Random.State.make [| seed |] in
          let b =
            Bigarray.(Array1.create int8_unsigned c_layout) (run + noise)
          in
          for i = 0 to run + noise - 1 do
            b.{i} <- (if i < run then 0 else Random.State.int random 256)
          done;
          let t = Nx.of_bigarray (Bigarray.genarray_of_array1 b) in
          let path = saved ".npz" save_npz [ ("w", Nx.P t) ] in
          equal ~msg:"deflated" int 8 (String.get_uint16_le (read path) 8);
          equal packed (Nx.P t)
            (find
               (Nx_io_unix.load path Nx_io.Npz.decode |> Result.error_to_failure)
               "w"));
      cases "an invalid name is refused" ~id:(Printf.sprintf "%S")
        [ "/w"; "a//b"; "./w"; "a/../b"; "\xff"; "a\\b"; "c:w"; "a\000b"; "w/" ]
        (fun name ->
          invalid ~by:"Nx_io.Npz.encode" (fun () ->
              unwritten (save_npz [ (name, one) ])));
      (* A zip name's length is a 16-bit field (APPNOTE, 4.4.10), and an entry's
         name ends in the 4 bytes of [.npy]. *)
      test "the longest entry name loads, and one byte more is refused"
        (fun () ->
          let longest = String.make 65531 'w' in
          equal (list string) [ longest ]
            (Archive.names
               (Nx_io_unix.load
                  (saved ".npz" save_npz [ (longest, one) ])
                  Nx_io.Npz.decode
               |> Result.error_to_failure));
          invalid ~by:"Nx_io.Npz.encode" (fun () ->
              unwritten (save_npz [ (longest ^ "w", one) ])));
      test "a dtype npy lacks is refused, naming the entry" (fun () ->
          raises_match
            (Exn.invalid_arg ~sub:"Nx_io.Npz.encode: w: npy has no bfloat16")
            (fun () ->
              unwritten
                (save_npz [ ("w", Nx.P (Nx.zeros Nx.bfloat16 [| 1 |])) ])));
      cases
        "an incompressible entry is stored, over the file, and a compressible \
         one deflated, into memory of its own"
        ~id:fst
        [
          ("stored", (noise, 0, Over_file)); ("deflated", (zeros, 8, Own_memory));
        ]
        (fun (_, (make, method_, lies)) ->
          let path = saved ".npz" save_npz [ ("w", Nx.P (make ())) ] in
          (* The compression method of the archive's first entry. *)
          equal ~msg:"method" int method_ (String.get_uint16_le (read path) 8);
          let loaded =
            find
              (Nx_io_unix.load path Nx_io.Npz.decode |> Result.error_to_failure)
              "w"
          in
          equal packed (Nx.P (make ())) loaded;
          equal memory lies (memory_of loaded));
    ]

let () =
  exit (run "nx.io NumPy" [ npy; rows; concat; load_npz; npz_nbytes; save_npz ])
