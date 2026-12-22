(* HDF5 through Nx_io.Hdf5.decode, Nx_io.Hdf5.decode_partial and Nx_io.Hdf5.
   Files come from libhdf5 2.0 through h5py 3.16 (gen/generate.py), each beside
   an npz of every dataset as h5py reads it, an element of a datatype nx lacks
   as its bytes: the expected values. A window is held to a slice of the
   dataset's values, and a partial file to the whole file's reading, as
   nx_io.mli's Partial files section states it. *)

open Windtrap
open Io_support
module H = Nx_io.Hdf5
module P = Nx_io.Partial

let read_hdf5 name = Nx_io_unix.load (fixture name) Nx_io.Hdf5.decode
let hdf5 name = Result.error_to_failure (read_hdf5 name)
let load name = snd (hdf5 name)
let groups name = fst (hdf5 name)

let find ds path =
  match List.find_opt (fun d -> H.path d = path) ds with
  | Some d -> d
  | None -> failf "no dataset %s" path

let dataset file path = find (load file) path

(* The fixtures with an npz of their datasets. *)
let readable =
  [
    "hdf5_layouts";
    "hdf5_filters";
    "hdf5_types";
    "hdf5_links";
    "hdf5_small_k";
    "hdf5_strings";
  ]

(* Paths in the order nx_io.mli states, name by name. *)
let ordered paths =
  List.sort
    (fun a b ->
      compare (String.split_on_char '/' a) (String.split_on_char '/' b))
    paths

(* [path] without its first [/], as the npz names it. *)
let entry path = String.sub path 1 (String.length path - 1)

(* Readings *)

let readings =
  cases "every dataset reads as h5py reads it" ~id:Fun.id readable (fun file ->
      let ds = load (file ^ ".h5") in
      let a =
        Nx_io_unix.load (fixture (file ^ ".npz")) Nx_io.Npz.decode
        |> Result.error_to_failure
      in
      let paths = List.map H.path ds in
      equal (list string) ~msg:"in path order" (ordered paths) paths;
      equal (list string) ~msg:"the datasets" (Nx_io.Archive.names a)
        (List.map entry paths);
      List.iter
        (fun d ->
          equal packed ~msg:(H.path d)
            (Option.get (Nx_io.Archive.find (entry (H.path d)) a))
            (H.values d |> Result.error_to_failure))
        ds)

(* [small d] is whether [d]'s values take at most 1 MiB, so that a damaged
   file's dimensions cannot make a test allocate past it. *)
let small d =
  match H.shape d with
  | Ok dims -> Array.fold_left ( * ) 1 dims <= 1 lsl 17
  | Error _ -> true

(* Windows *)

(* A box of [dims]: whole, of no element, or any, from two draws an axis. *)
let box dims (whole, draws) =
  let r = Array.length dims in
  if whole then (Array.make r 0, Array.copy dims)
  else
    let start =
      Array.init r (fun a -> fst (List.nth draws a) mod (dims.(a) + 1))
    in
    let shape =
      Array.init r (fun a ->
          snd (List.nth draws a) mod (dims.(a) - start.(a) + 1))
    in
    (start, shape)

let draws =
  Gen.pair
    (Gen.frequency [ (1, Gen.constant true); (4, Gen.constant false) ])
    (Gen.list ~size:(Gen.constant 4)
       (Gen.pair (Gen.int_range 0 1000) (Gen.int_range 0 1000)))

let slice (Nx.P x) ~start ~shape =
  let r = Array.length start in
  let ranges = List.init r (fun a -> Nx.R (start.(a), start.(a) + shape.(a))) in
  Nx.P (Nx.copy (Nx.slice ranges x))

let windows =
  (* 400 cases: a box at an edge chunk is drawn in about one in sixteen, missed
     with probability below 10^-10. *)
  prop ~count:400 "a window is a slice of the values"
    (Gen.triple (Gen.of_list readable) (Gen.int_range 0 1000) draws)
    (fun (file, k, b) ->
      let ds = load (file ^ ".h5") in
      let d = List.nth ds (k mod List.length ds) in
      let dims = H.shape d |> Result.error_to_failure in
      let start, shape = box dims b in
      let chunked = H.chunk d |> Result.error_to_failure <> None in
      cover "chunked" chunked;
      cover "an edge chunk"
        (match H.chunk d |> Result.error_to_failure with
        | Some c ->
            Array.exists Fun.id
              (Array.mapi
                 (fun a n ->
                   n > 0
                   && (start.(a) + n) mod c.(a) <> 0
                   && start.(a) + n = dims.(a)
                   && dims.(a) mod c.(a) <> 0)
                 shape)
        | None -> false);
      cover "no element" (Array.exists (( = ) 0) shape);
      equal packed
        (slice (H.values d |> Result.error_to_failure) ~start ~shape)
        (H.window d ~start ~shape |> Result.error_to_failure))

(* Partial files *)

(* The partial file "part" that holds all of [whole], in pieces that start at
   byte 0 and at each of [starts]. *)
let cut whole starts =
  let n = String.length whole in
  let rec from p = function
    | a :: (b :: _ as rest) ->
        from (P.add p ~at:a (String.sub whole a (b - a))) rest
    | _ -> p
  in
  from (P.v ~name:"part" ~length:n) (List.sort_uniq compare (0 :: n :: starts))

let paths = outcomes (pair (list string) (list string))
let named (gs, ds) = (List.map H.Group.path gs, List.map H.path ds)
let windowed = outcomes packed

let map_done f = function
  | Done x -> Done (f x)
  | Lacks rs -> Lacks rs
  | Raised m -> Raised m
  | Refused m -> Refused m

(* A whole file's result, its message as a partial file's. *)
let of_whole r = Result.map_error (fun m -> `Malformed m) r

(* The window of the box [b] draws of [d], as an outcome. *)
let window_of name d b =
  outcome name (fun () ->
      Result.bind
        (of_whole (H.shape d))
        (fun dims ->
          let start, shape = box dims b in
          H.window d ~start ~shape))

(* A drawn partial file: a fixture, maybe with a byte flipped; the bytes held,
   none or all but a few holes; a dataset and a box of it. *)
type drawn = {
  file : string;
  whole : string;
  held : bool array;
  more : (int * int) list;
  k : int;
  b : bool * (int * int) list;
}

let pp_drawn ppf d =
  let holes = Array.fold_left (fun n h -> if h then n else n + 1) 0 d.held in
  Format.fprintf ppf "%s, %d of %d bytes lacking, dataset %d" d.file holes
    (String.length d.whole) d.k

let drawn =
  let open Gen in
  let* file = of_list readable in
  let built = read (fixture (file ^ ".h5")) in
  let n = String.length built in
  let* flip =
    frequency
      [
        (3, constant None);
        (1, map Option.some (int_range 0 (n - 1)));
        (1, map Option.some (int_range 0 (Int.min (n - 1) 3000)));
      ]
  in
  let whole = match flip with None -> built | Some i -> flip_byte built i in
  let range =
    let* at = int_range 0 (n - 1) in
    let+ len = int_range 1 (Int.max 1 (n / 8)) in
    (at, Int.min len (n - at))
  in
  let* held =
    frequency
      [
        (1, constant (Array.make n false));
        ( 4,
          let+ holes = list ~size:(int_range 0 4) range in
          let held = Array.make n true in
          List.iter (fun (at, len) -> Array.fill held at len false) holes;
          held );
      ]
  in
  let* more = list ~size:(int_range 0 3) range in
  let* k = int_range 0 1000 in
  let+ b = draws in
  { file; whole; held; more; k; b }

let drawn = Gen.with_pp pp_drawn drawn

(* The whole file's datasets' paths, and the window of dataset [k]. *)
let whole_of d =
  let path = Io_support.file d.whole in
  let ds =
    outcome path (fun () -> of_whole (Nx_io_unix.load path Nx_io.Hdf5.decode))
  in
  let w =
    match ds with
    | Done (_, (_ :: _ as ds)) ->
        let x = List.nth ds (d.k mod List.length ds) in
        if small x then
          Some
            (outcome path (fun () ->
                 of_whole
                   (Result.bind (H.shape x) (fun dims ->
                        let start, shape = box dims d.b in
                        H.window x ~start ~shape))))
        else None
    | _ -> None
  in
  (map_done named ds, w)

(* [call p], then [call] of [p] given the ranges each call names, until one
   names none, its outcome then and the partial file: each call's ranges are
   bytes of [whole] that [held] lacks, and a second call names them again.
   [rounds] counts the calls. *)
let settle ~rounds ~held whole p call =
  let n = String.length whole in
  let rec loop p =
    incr rounds;
    if !rounds > n + 2 then failf "%d rounds for %d bytes" !rounds n;
    match call p with
    | Lacks rs ->
        check_ranges ~held n rs;
        (match call p with
        | Lacks again ->
            equal ~msg:"the ranges of a second call"
              (list (pair int int))
              rs again
        | _ -> failf "a second call lacked no byte");
        hold held rs;
        loop (fill whole p rs)
    | o -> (o, p)
  in
  loop p

let decode_of p = outcome "part" (fun () -> Nx_io.Hdf5.decode_partial p)

(* A file whose signature is flipped, which raises, held whole: drawn, about one
   case in ten raises. *)
let raising =
  let built = read (fixture "hdf5_layouts.h5") in
  {
    file = "hdf5_layouts";
    whole = flip_byte built 0;
    held = Array.make (String.length built) true;
    more = [];
    k = 0;
    b = (true, List.init 4 (fun _ -> (0, 0)));
  }

let agreement =
  prop ~count:200 ~examples:[ raising ]
    "a partial file reads as its whole file, once it holds the ranges it names"
    drawn (fun d ->
      let held = Array.copy d.held in
      let loaded, window = whole_of d in
      let rounds = ref 0 in
      let loop p call = settle ~rounds ~held d.whole p call in
      let o, p = loop (partial d.whole d.held) decode_of in
      cover "nothing held at first" (Array.for_all not d.held);
      cover "raised" (raised o);
      equal paths loaded (map_done named o);
      let first = !rounds in
      let window_at p =
        match decode_of p with
        | Done (_, ds) ->
            window_of "part" (List.nth ds (d.k mod List.length ds)) d.b
        | o ->
            failf "decoded once, then %a" (Testable.pp paths) (map_done named o)
      in
      let read =
        match (o, window) with
        | Done (_, _ :: _), Some window -> Some (window, fst (loop p window_at))
        | _ -> None
      in
      cover "a window that lacked bytes" (read <> None && !rounds > first + 1);
      Option.iter (fun (window, w) -> equal windowed window w) read)

(* hdf5_filters.h5 held whole but for /lzf's first chunk, 113 bytes from byte
   5550 (hdf5_filters.chunks), and a whole box of /lzf: its structures decode,
   and its window lacks the chunk. Drawn, about one case in 200 does so. *)
let lacking_chunk =
  let built = read (fixture "hdf5_filters.h5") in
  let paths = List.map H.path (load "hdf5_filters.h5") in
  let rec index i = function
    | p :: _ when p = "/lzf" -> i
    | _ :: rest -> index (i + 1) rest
    | [] -> failf "no /lzf"
  in
  {
    file = "hdf5_filters";
    whole = built;
    held = Array.init (String.length built) (fun i -> i < 5550 || i >= 5663);
    more = [];
    k = index 0 paths;
    b = (true, List.init 4 (fun _ -> (0, 0)));
  }

(* Two headers of hdf5_layouts.h5 are damaged, /chunked's at byte 712 and, after
   it in path order, /g's at byte 752. The whole file's walk fails at the first.
   A drawn file has one damaged byte at most. *)
let first_failure =
  test "a failure past a range the file lacks is not reported" (fun () ->
      let built = read (fixture "hdf5_layouts.h5") in
      let whole = flip_byte (flip_byte built 712) 752 in
      let held = Array.init (String.length whole) (fun i -> i <> 712) in
      match Nx_io.Hdf5.decode_partial (partial whole held) with
      | Error (`Missing rs) ->
          let names_712 (at, n) = at <= 712 && 712 < at + n in
          equal bool true (List.exists names_712 rs)
      | Error (`Malformed m) -> failf "%s" m
      | Ok _ -> failf "decoded a file that lacks a byte")

(* The values of the dataset at [path] of [p], or why [p] did not decode. *)
let values_of path p =
  outcome "part" (fun () ->
      Result.bind (Nx_io.Hdf5.decode_partial p) (fun (_, ds) ->
          H.values (find ds path)))

(* hdf5_fletcher_flipped.h5 held whole, at /fletcher, a chunk of which fails its
   checksum: its values raise, as those of about one drawn case in 200 do. *)
let failing_values =
  let file = "hdf5_fletcher_flipped" in
  let whole = read (fixture (file ^ ".h5")) in
  let paths = List.map H.path (load (file ^ ".h5")) in
  let index = List.find_index (String.equal "/fletcher") paths in
  {
    file;
    whole;
    held = Array.make (String.length whole) true;
    more = [];
    k = Option.get index;
    b = (true, List.init 4 (fun _ -> (0, 0)));
  }

let values_agree =
  prop ~count:300 ~examples:[ failing_values ]
    "a partial file's values are its whole file's, or the ranges it lacks, and \
     never depend on those"
    drawn (fun d ->
      let n = String.length d.whole in
      match Nx_io.Hdf5.decode ~name:"part" (Rig.Buffer.of_string d.whole) with
      | Error _ | Ok (_, []) -> ()
      | Ok (_, ds) ->
          let x = List.nth ds (d.k mod List.length ds) in
          if small x then begin
            let path = H.path x and held = Array.copy d.held in
            let rec settle p rounds =
              if rounds > n then failf "%d rounds for %d bytes" rounds n;
              let o = values_of path p in
              (* A file that differs wherever [p] lacks a byte. *)
              let other =
                String.mapi (fun i c -> if held.(i) then c else flip c) d.whole
              in
              equal windowed o (values_of path (partial other held));
              match o with
              | Lacks rs ->
                  check_ranges ~held n rs;
                  hold held rs;
                  settle (fill d.whole p rs) (rounds + 1)
              | o -> (o, rounds)
            in
            let o, rounds = settle (partial d.whole held) 0 in
            cover "values that lacked bytes" (rounds > 0 && not (raised o));
            cover "values of no chunk" (H.chunk x = Ok None && not (raised o));
            cover "a raise" (raised o);
            equal windowed (outcome "part" (fun () -> of_whole (H.values x))) o
          end)

let monotone =
  prop ~count:200 ~examples:[ lacking_chunk ]
    "adding bytes never turns a result into Error" drawn (fun d ->
      let p = partial d.whole d.held in
      let q = fill d.whole p d.more in
      let decoded =
        match decode_of p with Done (_, (_ :: _ as ds)) -> Some ds | _ -> None
      in
      let k ds = d.k mod List.length ds in
      let window =
        match decoded with
        | Some ds when small (List.nth ds (k ds)) ->
            Some (window_of "part" (List.nth ds (k ds)) d.b)
        | _ -> None
      in
      cover "a window, then more bytes"
        (d.more <> [] && match window with Some (Done _) -> true | _ -> false);
      cover "a dataset decoded before its ranges were added"
        (match window with Some (Lacks _) -> true | _ -> false);
      match decoded with
      | None -> ()
      | Some ds -> (
          let ds' =
            match decode_of q with
            | Done (_, ds') -> ds'
            | o ->
                failf "decoded, then %a" (Testable.pp paths) (map_done named o)
          in
          equal (list string) (List.map H.path ds) (List.map H.path ds');
          let old = List.nth ds (k ds) and fresh = List.nth ds' (k ds) in
          match window with
          | Some (Done x) ->
              equal windowed (Done x) (window_of "part" fresh d.b)
          | Some (Lacks rs) ->
              (* The dataset decoded before the ranges were added never reads
                 them. *)
              let q = fill d.whole q rs in
              equal windowed (Lacks rs) (window_of "part" old d.b);
              let fresh =
                match decode_of q with
                | Done (_, ds) -> List.nth ds (k ds)
                | _ -> failf "decoded, then not"
              in
              if window_of "part" fresh d.b = Lacks rs then
                failf "the ranges added, the same ranges again"
          | Some (Raised _ | Refused _) | None -> ()))

(* A fixture's chunks, as the generator lists them: each dataset's path, offset
   in elements, byte and size. *)
let chunks_of file =
  read (fixture (file ^ ".chunks"))
  |> String.split_on_char '\n'
  |> List.filter (( <> ) "")
  |> List.map (fun l ->
      match String.split_on_char '\t' l with
      | [ p; o; at; n ] ->
          let o = List.map int_of_string (String.split_on_char ',' o) in
          (p, Array.of_list o, int_of_string at, int_of_string n)
      | _ -> failf "a line %S" l)

let only_covered =
  prop ~count:200 "a window reads only the chunks its box covers"
    (Gen.triple
       (Gen.of_list
          [ "hdf5_layouts"; "hdf5_filters"; "hdf5_small_k"; "hdf5_strings" ])
       (Gen.int_range 0 1000) draws)
    (fun (file, k, b) ->
      let whole = read (fixture (file ^ ".h5")) in
      let ds =
        List.filter
          (fun d -> H.chunk d |> Result.error_to_failure <> None)
          (load (file ^ ".h5"))
      in
      let d = List.nth ds (k mod List.length ds) in
      let c = Option.get (H.chunk d |> Result.error_to_failure) in
      let start, shape = box (H.shape d |> Result.error_to_failure) b in
      let covers o =
        Array.for_all Fun.id
          (Array.mapi
             (fun a v -> v < start.(a) + shape.(a) && v + c.(a) > start.(a))
             o)
      in
      (* Every byte but those of the chunks the box does not cover. *)
      let held = Array.make (String.length whole) true in
      let dropped = ref 0 in
      List.iter
        (fun (path, o, at, n) ->
          if path = H.path d && not (covers o) then begin
            incr dropped;
            Array.fill held at n false
          end)
        (chunks_of file);
      cover "chunks left out" (!dropped > 0);
      match Nx_io.Hdf5.decode_partial (partial whole held) with
      | Error _ -> failf "the partial file lacked structure"
      | Ok (_, ds') -> (
          match H.window (find ds' (H.path d)) ~start ~shape with
          | Ok x ->
              equal packed
                (slice (H.values d |> Result.error_to_failure) ~start ~shape)
                x
          | Error (`Missing rs) -> failf "%d ranges lacking" (List.length rs)
          | Error (`Malformed m) -> fail m))

(* Bytes patched *)

(* [patched file at s] is [file]'s bytes with [s] written from byte [at], saved
   to a file of its own. *)
let patched file at s =
  let b = Bytes.of_string (read (fixture file)) in
  Bytes.blit_string s 0 b at (String.length s);
  Io_support.file (Bytes.to_string b)

(* The positions of [part] in [s]. *)
let positions s part =
  let n = String.length part in
  List.filter
    (fun i -> String.sub s i n = part)
    (List.init (String.length s - n + 1) Fun.id)

(* The only place [whole] holds the bytes [s]. *)
let only_in whole s =
  match positions whole s with
  | [ at ] -> at
  | ats -> failf "%d places hold the bytes" (List.length ats)

(* The only place the fixture [file] holds the bytes [s]. *)
let only file s = only_in (read (fixture file)) s

(* Rows *)

(* [joined d ws] is the windows [ws], each a first row and a count, of [d]'s
   rows by [H.window], joined along axis 0. *)
let joined d ws =
  let dims = H.shape d |> Result.error_to_failure in
  let window (row, rows) =
    let start = Array.mapi (fun a _ -> if a = 0 then row else 0) dims in
    let shape = Array.mapi (fun a n -> if a = 0 then rows else n) dims in
    H.window d ~start ~shape |> Result.error_to_failure
  in
  match List.map window ((0, 0) :: ws) with
  | Nx.P first :: rest ->
      let dt = Nx.dtype first in
      Nx.P (Nx.concatenate ~axis:0 (first :: List.map (Nx.unpack dt) rest))
  | [] -> assert false

let rows_of d ws =
  H.rows d
    ~row:(Array.of_list (List.map fst ws))
    ~rows:(Array.of_list (List.map snd ws))

(* The datasets of the fixtures that have rows, each with its fixture. *)
let with_rows =
  lazy
    (List.concat_map
       (fun file ->
         List.filter_map
           (fun d ->
             if H.shape d |> Result.error_to_failure = [||] then None
             else Some (file, d))
           (load (file ^ ".h5")))
       readable)

let is_compact (_, d) = H.path d = "/compact"
let is_chunked (_, d) = H.chunk d |> Result.error_to_failure <> None
let is_array (_, d) = H.path d = "/array" || H.path d = "/array_be"

let axes_past (_, d) =
  (match H.values d |> Result.error_to_failure with Nx.P x -> Nx.ndim x) - 1

(* A dataset with rows, drawn so that each layout, an array datatype and rows of
   three axes past the first come often. *)
let rows_dataset =
  let pp ppf (file, d) = Format.fprintf ppf "%s.h5 %s" file (H.path d) in
  let among f =
    let ds = List.filter f (Lazy.force with_rows) in
    Gen.of_list ~pp ds
  in
  let contiguous x = not (is_compact x || is_chunked x) in
  Gen.frequency
    [
      (1, among is_compact);
      (2, among contiguous);
      (3, among is_chunked);
      (1, among is_array);
      (1, among (fun x -> axes_past x = 3));
    ]

(* A window of [n] rows: at the first row, at the last, of no row, or any. *)
let rows_window n (kind, a, b) =
  match kind with
  | (`First | `Last) when n = 0 -> (0, 0)
  | `First -> (0, 1 + (a mod n))
  | `Last ->
      let rows = 1 + (a mod n) in
      (n - rows, rows)
  | `Empty -> (a mod (n + 1), 0)
  | `Any ->
      let row = a mod (n + 1) in
      (row, b mod (n - row + 1))

let window_draws =
  let kind =
    Gen.frequency
      [
        (1, Gen.constant `First);
        (1, Gen.constant `Last);
        (1, Gen.constant `Empty);
        (3, Gen.constant `Any);
      ]
  in
  let pp ppf (kind, a, b) =
    let name =
      match kind with
      | `First -> "first"
      | `Last -> "last"
      | `Empty -> "empty"
      | `Any -> "any"
    in
    Format.fprintf ppf "%s %d %d" name a b
  in
  Gen.list ~size:(Gen.int_range 0 4)
    (Gen.with_pp pp
       (Gen.triple kind (Gen.int_range 0 1000) (Gen.int_range 0 1000)))

let rows_cover n ws =
  let full = List.filter (fun (_, m) -> m > 0) ws in
  let pairs =
    List.concat_map
      (fun (i, a) ->
        List.filter_map
          (fun (j, b) -> if i < j then Some (a, b) else None)
          (List.mapi (fun j w -> (j, w)) full))
      (List.mapi (fun i w -> (i, w)) full)
  in
  cover "no window" (ws = []);
  cover "an empty window" (List.exists (fun (_, m) -> m = 0) ws);
  cover "a window at the first row" (List.exists (fun (r, _) -> r = 0) full);
  cover "a window at the last row" (List.exists (fun (r, m) -> r + m = n) full);
  cover "windows overlapping"
    (List.exists (fun ((r, m), (s, k)) -> r < s + k && s < r + m) pairs);
  cover "windows out of order"
    (List.exists (fun ((r, _), (s, _)) -> r > s) pairs)

let rows_agree =
  prop ~count:300 "rows are the windows of each row range, joined"
    (Gen.pair rows_dataset window_draws) (fun ((file, d), draws) ->
      let n = (H.shape d |> Result.error_to_failure).(0) in
      let ws = List.map (rows_window n) draws in
      cover "compact" (is_compact (file, d));
      cover "contiguous" (not (is_compact (file, d) || is_chunked (file, d)));
      cover "chunked" (is_chunked (file, d));
      cover "an array datatype" (is_array (file, d));
      cover "rows of three axes past the first" (axes_past (file, d) = 3);
      rows_cover n ws;
      match rows_of d ws with
      | Ok x -> equal packed (joined d ws) x
      | Error _ -> failf "a whole file lacked bytes")

(* The chunked datasets of the fixtures that list their chunks. *)
let chunked_rows =
  let pp ppf (file, d) = Format.fprintf ppf "%s.h5 %s" file (H.path d) in
  let listed =
    [ "hdf5_layouts"; "hdf5_filters"; "hdf5_small_k"; "hdf5_strings" ]
  in
  Gen.of_list ~pp
    (List.filter
       (fun (file, d) -> List.mem file listed && is_chunked (file, d))
       (Lazy.force with_rows))

let rows_economy =
  prop ~count:200
    "rows read only the chunks that hold a window's row, and name each chunk \
     missing" (Gen.pair chunked_rows window_draws) (fun ((file, d), draws) ->
      let whole = read (fixture (file ^ ".h5")) in
      let dims = H.shape d |> Result.error_to_failure
      and c = Option.get (H.chunk d |> Result.error_to_failure) in
      let ws = List.map (rows_window dims.(0)) draws in
      let holds o =
        List.exists
          (fun (r, m) -> m > 0 && o.(0) < r + m && o.(0) + c.(0) > r)
          ws
      in
      let mine =
        List.filter (fun (p, _, _, _) -> p = H.path d) (chunks_of file)
      in
      let needed, others = List.partition (fun (_, o, _, _) -> holds o) mine in
      (* Every byte but those of the chunks no window holds a row of. *)
      let held = Array.make (String.length whole) true in
      List.iter (fun (_, _, at, n) -> Array.fill held at n false) others;
      cover "chunks left out" (others <> []);
      cover "a chunk needed" (needed <> []);
      let rows_in held =
        match Nx_io.Hdf5.decode_partial (partial whole held) with
        | Error _ -> failf "the partial file lacked structure"
        | Ok (_, ds) -> rows_of (find ds (H.path d)) ws
      in
      (match rows_in held with
      | Ok x -> equal packed (joined d ws) x
      | Error (`Missing rs) -> failf "%d ranges lacking" (List.length rs)
      | Error (`Malformed m) -> fail m);
      match needed with
      | [] -> ()
      | (_, _, at, n) :: _ ->
          Array.fill held at n false;
          let lacks = function
            | Ok _ -> []
            | Error (`Missing rs) -> rs
            | Error (`Malformed m) -> fail m
          in
          equal (list (pair int int)) [ (at, n) ] (lacks (rows_in held)))

(* Contiguous datasets *)

let pp_box ppf (whole, draws) =
  Format.fprintf ppf "%s [%s]"
    (if whole then "whole" else "box")
    (String.concat "; "
       (List.map (fun (a, b) -> Printf.sprintf "%d, %d" a b) draws))

(* The contiguous datasets of elements, each with its fixture. *)
let contiguous_rows =
  let pp ppf (file, d) = Format.fprintf ppf "%s.h5 %s" file (H.path d) in
  Gen.of_list ~pp
    (List.filter
       (fun ((_, d) as x) ->
         (not (is_compact x || is_chunked x))
         && Array.fold_left ( * ) 1 (H.shape d |> Result.error_to_failure) > 0)
       (Lazy.force with_rows))

(* [structures file path] is [file]'s bytes, a partial file of them that holds
   what Hdf5.decode_partial reads and no element, and its dataset [path]. *)
let structures file path =
  let whole = read (fixture (file ^ ".h5")) in
  let rec decoded p =
    match missing (Nx_io.Hdf5.decode_partial p) with
    | Error rs -> decoded (fill whole p rs)
    | Ok (_, ds) -> (p, find ds path)
  in
  let p, d = decoded (P.v ~name:"part" ~length:(String.length whole)) in
  (whole, p, d)

(* [runs at size spans] is the ranges of [spans], each a first element and a
   count of elements of [size] bytes from byte [at], sorted and merged where
   they touch or overlap. *)
let runs at size spans =
  match at with
  | None -> []
  | Some at ->
      let rs =
        List.sort compare
          (List.filter_map
             (fun (e, n) ->
               if n = 0 then None else Some (at + (e * size), n * size))
             spans)
      in
      List.rev
        (List.fold_left
           (fun acc (a, n) ->
             match acc with
             | (b, m) :: rest when a <= b + m ->
                 (b, Int.max m (a + n - b)) :: rest
             | acc -> (a, n) :: acc)
           [] rs)

(* The byte where [d]'s elements start, read from a partial file of its
   structures alone, or [None] for a block never stored, the size of one, and
   its values in the whole file. *)
let laid_out file d =
  let dims = H.shape d |> Result.error_to_failure in
  let (Nx.P v) =
    H.values (dataset (file ^ ".h5") (H.path d)) |> Result.error_to_failure
  in
  let numel = Array.fold_left ( * ) 1 dims in
  let size = Nx.numel v * Nx_array.Dtype.bytes (Nx.dtype v) 1 / numel in
  match
    missing (H.window d ~start:(Array.map (fun _ -> 0) dims) ~shape:dims)
  with
  | Error [ (at, _) ] -> (Some at, size, Nx.P v)
  | Ok _ -> (None, size, Nx.P v)
  | Error _ -> failf "%s: not one run of elements" (H.path d)

let rows_cases =
  let d path = dataset "hdf5_layouts.h5" path in
  let by = "Nx_io.Hdf5.rows" in
  let refused ~naming f =
    raises_match
      (Exn.invalid_arg ~sub:(by ^ ": " ^ naming))
      (fun () -> ignore (f ()))
  in
  [
    test "no window is of no row" (fun () ->
        match H.rows (d "/chunked/rank3") ~row:[||] ~rows:[||] with
        | Ok x -> equal packed (Nx.P (Nx.zeros Nx.uint16 [| 0; 6; 7 |])) x
        | Error _ -> failf "a whole file lacked bytes");
    test "a dataset of no row takes windows of no row alone" (fun () ->
        (match H.rows (d "/empty") ~row:[| 0 |] ~rows:[| 0 |] with
        | Ok x -> equal packed (Nx.P (Nx.zeros Nx.float32 [| 0; 3 |])) x
        | Error _ -> failf "a whole file lacked bytes");
        refused ~naming:"window 0" (fun () ->
            H.rows (d "/empty") ~row:[| 0 |] ~rows:[| 1 |]));
    test "a scalar dataset has no rows" (fun () ->
        invalid ~by (fun () -> H.rows (d "/scalar") ~row:[| 0 |] ~rows:[| 1 |]));
    test "rows and counts of other lengths" (fun () ->
        invalid ~by (fun () ->
            H.rows (d "/chunked/edges") ~row:[| 0; 1 |] ~rows:[| 1 |]));
    cases "a window outside the rows, naming it" ~id:fst
      [
        ("a negative row", ([| 0; -1 |], [| 1; 1 |]));
        ("a negative count", ([| 0; 1 |], [| 1; -1 |]));
        ("past the last row", ([| 0; 5 |], [| 1; 3 |]));
      ]
      (fun (_, (row, rows)) ->
        refused ~naming:"window 1" (fun () ->
            H.rows (d "/chunked/edges") ~row ~rows));
  ]

(* Strings *)

(* /nullpad's datatype message (FMT3, IV.A.2.d): version 1 and class 3, null
   padding in ASCII, then a size of 8. *)
let nullpad_type = "\x13\x01\x00\x00\x08\x00\x00\x00"

let strings_cases =
  let file = "hdf5_strings.h5" in
  group "Hdf5.strings"
    [
      cases "each cut as its datatype's padding states" ~id:fst
        [
          ("/nullpad", [| "ab"; "abcdefgh"; ""; "a\000b"; " x" |]);
          ("/nullterm", [| "ab"; "abcdefgh"; ""; "a"; " x" |]);
          ("/spacepad", [| "ab"; "abcdefgh"; ""; "a\000b"; " x" |]);
          ("/utf8", [| "λ"; "aνb"; "" |]);
          ("/array", [| "a"; "bc"; "def"; "ghij"; ""; "k" |]);
        ]
        (fun (path, expected) ->
          let d = dataset file path in
          equal (array string) expected
            (H.strings d (H.values d |> Result.error_to_failure)
            |> Result.error_to_failure));
      test "the strings of rows" (fun () ->
          let d = dataset file "/chunked" in
          let row i =
            List.concat_map
              (fun j -> List.init 3 (fun k -> Printf.sprintf "r%dc%d%d" i j k))
              [ 0; 1 ]
          in
          match H.rows d ~row:[| 3; 0 |] ~rows:[| 1; 1 |] with
          | Ok x ->
              equal (array string)
                (Array.of_list (row 3 @ row 0))
                (H.strings d x |> Result.error_to_failure)
          | Error _ -> failf "a whole file lacked bytes");
      cases "a dataset of other elements is refused" ~id:snd
        [
          ("hdf5_layouts.h5", "/f32");
          ("hdf5_types.h5", "/opaque");
          ("hdf5_types.h5", "/compound");
        ]
        (fun (file, path) ->
          let d = dataset file path in
          invalid ~by:"Nx_io.Hdf5.strings" (fun () ->
              H.strings d (H.values d |> Result.error_to_failure)
              |> Result.error_to_failure));
      cases "a padding the format reserves is refused by strings alone"
        ~id:string_of_int [ 3; 9; 15 ] (fun pad ->
          let at = only file nullpad_type in
          let path = patched file (at + 1) (String.make 1 (Char.chr pad)) in
          let d =
            find
              (snd
                 (Nx_io_unix.load path Nx_io.Hdf5.decode
                 |> Result.error_to_failure))
              "/nullpad"
          in
          let x = H.values d |> Result.error_to_failure in
          equal packed
            (H.values (dataset file "/nullpad") |> Result.error_to_failure)
            x;
          fails ~path ~naming:(Printf.sprintf "/nullpad: string padding %d" pad)
            (fun () -> H.strings d x));
      test "a string of no byte is refused" (fun () ->
          let at = only file nullpad_type in
          let path = patched file (at + 4) (le_bytes 4 0) in
          let ds = Nx_io_unix.load path H.decode |> Result.error_to_failure in
          fails ~path ~naming:"/nullpad: datatype: a type of no byte"
            (fun () -> H.values (find (snd ds) "/nullpad")));
      test "bytes of another dtype or last extent are refused" (fun () ->
          let d = dataset file "/nullpad" in
          invalid ~by:"Nx_io.Hdf5.strings" (fun () ->
              H.strings d (Nx.P (Nx.zeros Nx.uint8 [| 5; 4 |]))
              |> Result.error_to_failure);
          invalid ~by:"Nx_io.Hdf5.strings" (fun () ->
              H.strings d (Nx.P (Nx.zeros Nx.int8 [| 5; 8 |]))
              |> Result.error_to_failure);
          invalid ~by:"Nx_io.Hdf5.strings" (fun () ->
              H.strings d (Nx.P (Nx.scalar Nx.uint8 0))
              |> Result.error_to_failure));
    ]

(* The dataset whose attributes the fixture states. *)
let f8 () = dataset "hdf5_types.h5" "/f8"

(* Attribute values compare as their arrays do, or as their strings and
   shapes. *)
let attribute_value : Nx.host H.attribute testable =
  let pp ppf = function
    | H.Array x -> pp_packed ppf (Nx.P x)
    | H.String s -> Format.fprintf ppf "String %S" s
    | H.Strings { shape; strings } ->
        let quoted = Array.to_list (Array.map (Printf.sprintf "%S") strings) in
        Format.fprintf ppf "Strings %a [%s]" pp_shape shape
          (String.concat "; " quoted)
  in
  let equal a b =
    match (a, b) with
    | H.Array x, H.Array y -> same_value (Nx.P x) (Nx.P y)
    | H.String s, H.String t -> s = t
    | H.Strings a, H.Strings b -> a.shape = b.shape && a.strings = b.strings
    | _ -> false
  in
  Testable.make ~pp ~equal

(* A file of the dataset [/x] of 32 axes of one byte, the most a value has,
   whose datatype, [encode]'s unsigned byte, is patched to a string of one byte:
   its bytes ask for one axis more. *)
let most_axes_of_strings () =
  let axes = Array.make Nx_array.Layout.max_rank 1 in
  let x = H.dataset (Nx.zeros Nx.uint8 axes) in
  let whole = Nx_io.to_string (H.encode [ ("x", x) ]) in
  let byte = "\x10\000\000\000\001\000\000\000\000\000\008\000" in
  let b = Bytes.of_string whole in
  Bytes.set b (only_in whole byte) '\x13';
  Io_support.file (Bytes.to_string b)

(* The most bytes a datatype states of an element. *)
let largest = 0xffff_ffff

(* Datatypes (FMT3, IV.A.2.d): an opaque type (class 5) of [largest] bytes, and
   little-endian int64. *)
let opaque = "\x15\000\000\000" ^ le_bytes 4 largest
let int64_le = "\x10\008\000\000" ^ le_bytes 4 8 ^ le_bytes 2 0 ^ le_bytes 2 64

(* [linked dataset] is the dataset of object header [dataset], in a file that
   links it as /x. *)
let linked dataset =
  let file at =
    hdf5_file ~tail:dataset
      [ link_info; (0x06, "\001\000\001x" ^ le_bytes 8 at) ]
  in
  let at = String.length (file 0) - String.length dataset in
  let path = Io_support.file (file at) in
  let _, ds = Nx_io_unix.load path H.decode |> Result.error_to_failure in
  find ds "/x"

(* [never_written datatype ~fill n] is a dataset of [n] elements never written,
   of the fill value of bytes [fill], none for [""], in a file of a few hundred
   bytes. *)
let never_written datatype ~fill n =
  let fill =
    if fill = "" then "\002\002\002\000"
    else "\002\002\002\001" ^ le_bytes 4 (String.length fill) ^ fill
  in
  linked
    (hdf5_header
       [
         (0x01, "\001\001\000\000\000\000\000\000" ^ le_bytes 8 n);
         (0x03, datatype);
         (0x05, fill);
         (0x08, "\003\001" ^ hdf5_undefined ^ le_bytes 8 0);
       ])

(* [little_heap f] is [f ()], which must take less than 1 MB of the OCaml
   heap. *)
let little_heap f =
  let before = Gc.allocated_bytes () in
  let x = f () |> Result.error_to_failure in
  less ~msg:"bytes of the OCaml heap" float_exact ~than:1e6
    (Gc.allocated_bytes () -. before);
  x

let shape_chunk =
  group "Hdf5.shape, chunk and nbytes"
    [
      cases "shape is the dataspace's, [||] for a scalar"
        ~id:(fun (p, _) -> p)
        [
          ("/scalar", [||]);
          ("/empty", [| 0; 3 |]);
          ("/chunked/rank3", [| 5; 6; 7 |]);
          ("/many/d07", [||]);
        ]
        (fun (path, s) ->
          equal (array int) s
            (H.shape (dataset "hdf5_layouts.h5" path) |> Result.error_to_failure));
      cases "chunk is the shape of the chunks, or None"
        ~id:(fun (p, _) -> p)
        [
          ("/chunked/edges", Some [| 3; 4 |]);
          ("/chunked/rank3", Some [| 2; 3; 4 |]);
          ("/f32", None);
          ("/compact", None);
          ("/scalar", None);
        ]
        (fun (path, c) ->
          equal
            (option (array int))
            c
            (H.chunk (dataset "hdf5_layouts.h5" path) |> Result.error_to_failure));
      cases "nbytes is the bytes of the values" ~id:Fun.id readable (fun file ->
          List.iter
            (fun d ->
              let (Nx.P x) = H.values d |> Result.error_to_failure in
              equal int ~msg:(H.path d) (Nx.nbytes x)
                (H.nbytes d |> Result.error_to_failure))
            (load (file ^ ".h5")));
      test "nbytes counts the bytes of an element, and takes no memory for them"
        (fun () ->
          let d = never_written opaque ~fill:"" 3 in
          equal (array int) ~msg:"shape" [| 3 |]
            (H.shape d |> Result.error_to_failure);
          equal int (3 * largest) (little_heap (fun () -> H.nbytes d)));
      cases "shape, chunk and nbytes fail for a dataspace they do not read"
        ~id:fst
        [
          ( "shape of a null dataspace",
            fun () ->
              Result.map ignore (H.shape (dataset "hdf5_refused.h5" "/null")) );
          ( "chunk of a null dataspace",
            fun () ->
              Result.map ignore (H.chunk (dataset "hdf5_refused.h5" "/null")) );
          ( "nbytes of a null dataspace",
            fun () ->
              Result.map ignore (H.nbytes (dataset "hdf5_refused.h5" "/null"))
          );
        ]
        (fun (_, f) -> fails ~path:(fixture "hdf5_refused.h5") f);
      cases "a dataset of more axes than a value has fails, naming its path"
        ~id:fst
        (let ones = Array.make Nx_array.Layout.max_rank 1 in
         let zeros = Array.make Nx_array.Layout.max_rank 0 in
         [
           ("values", fun d -> Result.map ignore (H.values d));
           ( "window",
             fun d -> Result.map ignore (H.window d ~start:zeros ~shape:ones) );
           ( "rows",
             fun d -> Result.map ignore (H.rows d ~row:[| 0 |] ~rows:[| 1 |]) );
         ])
        (fun (_, read) ->
          let path = most_axes_of_strings () in
          let _, ds =
            Nx_io_unix.load path Nx_io.Hdf5.decode |> Result.error_to_failure
          in
          fails ~path ~naming:"/x: " (fun () -> read (find ds "/x")));
    ]

let attributes =
  group "Hdf5.attributes"
    [
      test "attributes are named in the order the header holds them" (fun () ->
          equal (list string)
            [ "scale"; "bands"; "unit"; "name"; "λ" ]
            (H.attributes (f8 ()) |> Result.error_to_failure));
      test "an attribute's value is at its datatype's dtype, or its string"
        (fun () ->
          let is name a =
            equal attribute_value ~msg:name a
              (H.attribute (f8 ()) name |> Result.error_to_failure)
          in
          is "scale" (H.Array (Nx.scalar Nx.float64 0.25));
          is "bands"
            (H.Array (Nx.create Nx.int32 [| 4 |] [| 3l; 1l; 4l; 1l |]));
          is "unit" (H.String "nJy");
          is "name" (H.String "flux");
          is "λ" (H.Array (Nx.scalar Nx.float32 1.5)));
      test "a UTF-8 name, in an attribute message of version 3" (fun () ->
          let i1 = dataset "hdf5_types.h5" "/i1" in
          equal (list string) [ "ν" ]
            (H.attributes i1 |> Result.error_to_failure);
          equal attribute_value
            (H.Array (Nx.scalar Nx.int32 7l))
            (H.attribute i1 "ν" |> Result.error_to_failure));
      (* FMT3, IV.A.2.b: a dataspace message of version 2 is a version, a rank,
         flags and a type, 0 for a scalar, then its dimensions. It is patched
         over the version-1 one of an attribute that [encode] writes, whose
         message then counts 4 bytes for it. *)
      test "a scalar attribute of a version-2 dataspace, of 4 bytes, reads"
        (fun () ->
          let attributes = [ ("k", H.Array (Nx.scalar Nx.int32 7l)) ] in
          let whole = Nx_io.to_string (H.encode ~attributes []) in
          let head = "\001\000\002\000\012\000" in
          let at = only_in whole (head ^ "\008\000k\000") in
          let b = Bytes.of_string whole in
          Bytes.set_uint16_le b (at + 6) 4;
          let space = at + 8 + 8 + 16 in
          equal ~msg:"the dataspace's version" int 1 (Bytes.get_uint8 b space);
          Bytes.set_uint8 b space 2;
          let path = Io_support.file (Bytes.to_string b) in
          let gs, _ =
            Nx_io_unix.load path Nx_io.Hdf5.decode |> Result.error_to_failure
          in
          equal attribute_value
            (H.Array (Nx.scalar Nx.int32 7l))
            (H.Group.attribute (List.hd gs) "k" |> Result.error_to_failure));
      (* FMT3, IV.A.2.d: a complex type's base is a floating-point one. Two
         float32 in an array take the bytes of a complex64. *)
      test "a complex type over an array fails, naming the attribute" (fun () ->
          let float32 =
            "\x11\x20\x1f\000" ^ le_bytes 4 4 ^ le_bytes 2 0 ^ le_bytes 2 32
            ^ "\023\008\000\023" ^ le_bytes 4 127
          in
          let array =
            "\x5a\000\000\000" ^ le_bytes 4 8 ^ "\001" ^ le_bytes 4 2 ^ float32
          in
          let complex = "\x5b\001\000\000" ^ le_bytes 4 8 ^ array in
          let padded s = s ^ String.make (-String.length s land 7) '\000' in
          let name = "k\000" and scalar = "\001" ^ String.make 7 '\000' in
          let attribute =
            "\001\000"
            ^ le_bytes 2 (String.length name)
            ^ le_bytes 2 (String.length complex)
            ^ le_bytes 2 (String.length scalar)
            ^ padded name ^ padded complex ^ scalar ^ String.make 8 '\000'
          in
          let path =
            Io_support.file (hdf5_file [ link_info; (0x0C, attribute) ])
          in
          let gs, _ =
            Nx_io_unix.load path Nx_io.Hdf5.decode |> Result.error_to_failure
          in
          fails ~path ~naming:"/: k: datatype: a complex type" (fun () ->
              H.Group.attribute (List.hd gs) "k"));
      test "an attribute it lacks raises, naming it" (fun () ->
          fails ~path:(fixture "hdf5_types.h5")
            ~naming:"/f8: no attribute named \"nope\"" (fun () ->
              H.attribute (f8 ()) "nope"));
      test "attributes stored in a fractal heap raise, naming the path"
        (fun () ->
          fails ~path:(fixture "hdf5_dense_attrs.h5") ~naming:"/attrs"
            (fun () -> H.attributes (dataset "hdf5_dense_attrs.h5" "/attrs")));
    ]

(* Variable-length strings *)

let vlen = "hdf5_vlen.h5"
let vlen_whole = read (fixture vlen)

(* The address and size of each global heap collection of [s], whose header
   starts with "GCOL" and version 1. *)
let collections s =
  List.map
    (fun at -> (at, Int64.to_int (String.get_int64_le s (at + 8))))
    (positions s "GCOL\001")

(* Elements of variable-length strings, each a length and a heap ID: a
   collection's address and an object's index. *)
let elements es =
  let b = Bytes.create (16 * List.length es) in
  List.iteri
    (fun i (n, at, k) ->
      Bytes.set_int32_le b (16 * i) (Int32.of_int n);
      Bytes.set_int64_le b ((16 * i) + 4) (Int64.of_int at);
      Bytes.set_int32_le b ((16 * i) + 12) (Int32.of_int k))
    es;
  Nx.P
    (Nx.create Nx.uint8
       [| List.length es; 16 |]
       (Array.init (Bytes.length b) (fun i -> Char.code (Bytes.get b i))))

(* /names's "flux" object: the offset of its header, 16 bytes before its
   data, and its index. *)
let flux =
  let at = only vlen "flux" - 16 in
  (at, String.get_uint16_le vlen_whole at)

(* The collection of size 0 that /decoy's bytes are. *)
let decoy =
  match List.filter (fun (_, n) -> n = 0) (collections vlen_whole) with
  | [ (at, _) ] -> at
  | _ -> failf "no decoy"

(* /many's string [i]. *)
let many i =
  String.concat "" (List.init (1 + (i mod 7)) (fun _ -> Printf.sprintf "s%d" i))

let big = String.concat "" (List.init 2000 (Printf.sprintf "%05d"))

(* What the tests read of hdf5_vlen.h5: a dataset's strings, as strings of
   rank 1, or an attribute of a dataset or a group. Of a damaged file that
   lacks the object, it is [None]. *)
type vlen_read =
  | Dataset_strings of string
  | Dataset_attribute of string * string
  | Group_attribute of string * string

let vlen_reads =
  [
    Dataset_strings "/names";
    Dataset_strings "/ascii";
    Dataset_strings "/chunked";
    Dataset_strings "/filled";
    Dataset_strings "/many";
    Dataset_strings "/big";
    Dataset_strings "/array";
    Dataset_attribute ("/names", "unit");
    Group_attribute ("/", "units");
    Group_attribute ("/", "bands");
    Group_attribute ("/", "grid");
    Group_attribute ("/", "codes");
    Group_attribute ("/", "pairs");
    Group_attribute ("/g", "title");
  ]

let vlen_read (gs, ds) r =
  let some r = Result.map Option.some r in
  match r with
  | Dataset_strings path -> (
      match List.find_opt (fun d -> H.path d = path) ds with
      | None -> Ok None
      | Some d ->
          Result.bind (H.values d) (H.strings d)
          |> Result.map (fun strings ->
                 let shape = [| Array.length strings |] in
                 Some (H.Strings { shape; strings })))
  | Dataset_attribute (path, name) -> (
      match List.find_opt (fun d -> H.path d = path) ds with
      | None -> Ok None
      | Some d -> some (H.attribute d name))
  | Group_attribute (path, name) -> (
      match List.find_opt (fun g -> H.Group.path g = path) gs with
      | None -> Ok None
      | Some g -> some (H.Group.attribute g name))

(* hdf5_vlen.h5, maybe with a byte flipped, in its collections or anywhere; the
   bytes held, none or all but a few holes; a read. *)
let vlen_drawn =
  let open Gen in
  let n = String.length vlen_whole in
  let heaps =
    List.filter (fun (_, size) -> size > 0) (collections vlen_whole)
  in
  let* flip =
    frequency
      [
        (3, constant None);
        (1, map Option.some (int_range 0 (n - 1)));
        ( 2,
          let* at, size = of_list heaps in
          map Option.some (int_range at (at + Int.min size 4096 - 1)) );
      ]
  in
  let whole =
    match flip with None -> vlen_whole | Some i -> flip_byte vlen_whole i
  in
  let* held =
    frequency
      [
        (1, constant (Array.make n false));
        ( 3,
          let range =
            let* at = int_range 0 (n - 1) in
            let+ len = int_range 1 (n / 8) in
            (at, Int.min len (n - at))
          in
          let+ holes = list ~size:(int_range 0 4) range in
          let held = Array.make n true in
          List.iter (fun (at, len) -> Array.fill held at len false) holes;
          held );
      ]
  in
  let+ r = of_list vlen_reads in
  (whole, held, r)

(* A file whose collection of /names's strings has its version flipped, which
   the read of the strings refuses, with no byte held. About one drawn case in
   twenty raises. *)
let vlen_raising =
  let at =
    List.fold_left
      (fun last (at, _) -> if at < fst flux then Int.max last at else last)
      0 (collections vlen_whole)
  in
  let held = Array.make (String.length vlen_whole) false in
  (flip_byte vlen_whole (at + 4), held, Dataset_strings "/names")

let vlen_agreement =
  prop ~count:200 ~examples:[ vlen_raising ]
    "strings and attributes of a partial file read as its whole file's, \
     once it holds the ranges they name"
    vlen_drawn (fun (whole, held, r) ->
      let path = Io_support.file whole in
      let expected =
        outcome path (fun () ->
            of_whole
              (Result.bind (Nx_io_unix.load path H.decode) (fun o ->
                   vlen_read o r)))
      in
      let held = Array.copy held in
      let rounds = ref 0 in
      let read p =
        outcome "part" (fun () ->
            Result.bind (H.decode_partial p) (fun o -> vlen_read o r))
      in
      let _, p = settle ~rounds ~held whole (partial whole held) decode_of in
      let decoded = !rounds in
      let o, _ = settle ~rounds ~held whole p read in
      cover "raised" (raised o);
      cover "a read that lacked bytes past the structures"
        (!rounds > decoded + 1);
      equal (outcomes (option attribute_value)) expected o)

let strings_outcome = outcomes (array string)

let vlen_strings =
  group "Hdf5.strings of variable-length strings"
    [
      cases "each is the bytes its length states, from its heap object"
        ~id:fst
        [
          ("/names", [| "a"; "bé"; ""; "flux" |]);
          ("/ascii", [| "x"; "yz" |]);
          ( "/chunked",
            [|
              "r0c0"; "r0c1"; "r1c0"; "r1c1"; ""; ""; ""; ""; "r4c0"; "";
              "r5c0"; "r5c1";
            |] );
          ("/filled", [| "a"; "none"; "none"; "none"; "none" |]);
          ("/many", Array.init 3000 many);
          ("/big", [| "first"; big |]);
          ("/array", [| "a"; "bc"; ""; "déf" |]);
        ]
        (fun (path, expected) ->
          let d = dataset vlen path in
          equal (array string) expected
            (Result.bind (H.values d) (H.strings d)
            |> Result.error_to_failure));
      test "in a file of 4-byte lengths and addresses" (fun () ->
          let d = dataset "hdf5_vlen_sizes.h5" "/names" in
          let (Nx.P x) = H.values d |> Result.error_to_failure in
          equal (array int) [| 3; 12 |] (Nx.shape x);
          equal (array string) [| "a"; "bé"; "" |]
            (H.strings d (Nx.P x) |> Result.error_to_failure));
      test "elements that name one object share one string" (fun () ->
          let d = dataset vlen "/filled" in
          let s =
            Result.bind (H.values d) (H.strings d) |> Result.error_to_failure
          in
          equal bool true (s.(2) == s.(3)));
      test "the strings of rows" (fun () ->
          let d = dataset vlen "/many" in
          match H.rows d ~row:[| 2990 |] ~rows:[| 10 |] with
          | Ok x ->
              equal (array string)
                (Array.init 10 (fun i -> many (2990 + i)))
                (H.strings d x |> Result.error_to_failure)
          | Error _ -> failf "a whole file lacked bytes");
      test "attributes of strings, of every shape and both lengths" (fun () ->
          let g path =
            List.find (fun g -> H.Group.path g = path) (groups vlen)
          in
          let is g name a =
            equal attribute_value ~msg:name a
              (H.Group.attribute g name |> Result.error_to_failure)
          in
          let strings shape strings = H.Strings { shape; strings } in
          is (g "/") "units" (H.String "Jy");
          is (g "/") "bands" (strings [| 3 |] [| "g"; "r"; "é" |]);
          is (g "/") "grid" (strings [| 2; 2 |] [| "a"; ""; "bc"; "d" |]);
          is (g "/") "codes" (strings [| 2 |] [| "ab"; "c" |]);
          is (g "/") "pairs"
            (strings [| 3; 2 |] [| "a"; "bc"; ""; "d"; "e"; "f" |]);
          is (g "/g") "title" (H.String "λ survey");
          equal attribute_value (H.String "count")
            (H.attribute (dataset vlen "/names") "unit"
            |> Result.error_to_failure));
      (* hdf5_vlen_sizes.h5's one datatype message of a variable-length
         string (FMT3, IV.A.2.d): version 1 and class 9, a null-terminated
         string in UTF-8, then its size, of a 4-byte address. *)
      cases "a datatype of a variable-length string the reader lacks is refused"
        ~id:(fun (name, _, _, _) -> name)
        [
          ( "of another size than a length and heap ID",
            4,
            le_bytes 4 16,
            "a variable-length string of 16 bytes, not the 12 of its length \
             and heap ID" );
          ( "of a reserved type",
            1,
            "\x02",
            "variable-length, of type 2, which the format reserves" );
          (* The base's size, bit offset and precision. *)
          ( "of characters of 2 bytes",
            12,
            le_bytes 4 2 ^ le_bytes 2 0 ^ le_bytes 2 16,
            "a variable-length string of characters of 2 bytes" );
        ]
        (fun (_, off, bytes, why) ->
          let file = "hdf5_vlen_sizes.h5" in
          let at = only file "\x19\x01\x01\x00\x0c\x00\x00\x00" in
          let path = patched file (at + off) bytes in
          let ds = Nx_io_unix.load path H.decode |> Result.error_to_failure in
          fails ~path ~naming:("/names: datatype: " ^ why) (fun () ->
              H.values (find (snd ds) "/names")));
      test "a chunk that applies a shuffle of no element size is refused"
        (fun () ->
          fails ~path:(fixture vlen)
            ~naming:"filter 2 (shuffle): applied, stating no element size"
            (fun () -> H.values (dataset vlen "/unmasked")));
      (let heap = fst (List.hd (collections vlen_whole)) in
       let obj, k = flux in
       let collection m =
         Printf.sprintf "/names: the global heap collection at byte %d: %s"
           heap m
       in
       let string3 m =
         Printf.sprintf
           "/names: string 3: the global heap collection at byte %d: %s" heap m
       in
       cases "a damaged collection is an error naming it"
         ~id:(fun (name, _, _, _) -> name)
         [
           ( "a signature not GCOL",
             heap + 3,
             "X",
             collection "no signature GCOL" );
           ( "a version not 1",
             heap + 4,
             "\002",
             collection "version 2; read is 1" );
           ( "a size past the file's end",
             heap + 8,
             le_bytes 8 (1 lsl 40),
             collection
               (Printf.sprintf "of %d bytes, from byte %d of a file of %d"
                  (1 lsl 40) heap
                  (String.length vlen_whole)) );
           ( "no object of the string's index",
             obj,
             le_bytes 2 999,
             string3 (Printf.sprintf "no object %d" k) );
           ( "an object of another size than its string",
             obj + 8,
             le_bytes 8 5,
             string3
               (Printf.sprintf "object %d of 5 bytes for a string of 4" k) );
           ( "an object past its collection's end",
             obj + 8,
             le_bytes 8 5000,
             collection
               (Printf.sprintf
                  "object %d of 5000 bytes ends past the collection's 4096" k)
           );
           ( "two objects of one index",
             obj,
             le_bytes 2 1,
             collection "two objects of index 1" );
         ]
         (fun (_, at, bytes, naming) ->
           let path = patched vlen at bytes in
           let ds = Nx_io_unix.load path H.decode |> Result.error_to_failure in
           let d = find (snd ds) "/names" in
           fails ~path ~naming (fun () ->
               Result.bind (H.values d) (H.strings d))));
      test "a heap ID of no collection, or of one of no object, is an error"
        (fun () ->
          let d = dataset vlen "/names" in
          let naming m f = fails ~path:(fixture vlen) ~naming:m f in
          naming "/names: string 0: 3 bytes at the null heap ID" (fun () ->
              H.strings d (elements [ (3, 0, 1) ]));
          naming "/names: string 0: 3 bytes at the undefined address"
            (fun () -> H.strings d (elements [ (3, -1, 1) ]));
          naming
            (Printf.sprintf
               "/names: the global heap collection at byte %d: past the \
                file's end"
               (1 lsl 40))
            (fun () -> H.strings d (elements [ (3, 1 lsl 40, 1) ]));
          naming
            (Printf.sprintf
               "/names: the global heap collection at byte %d: of 0 bytes"
               decoy)
            (fun () -> H.strings d (elements [ (1, decoy, 1) ])));
      test "a string of length 0 is empty, whatever its heap ID" (fun () ->
          equal (array string) [| ""; "" |]
            (H.strings (dataset vlen "/names")
               (elements [ (0, 0, 0); (0, 1 lsl 40, 7) ])
            |> Result.error_to_failure));
      (* /decoy's bytes are a collection's header, of a size to the file's
         end: with the file's three collections, more bytes than it holds. *)
      test "collections of more bytes in all than the file holds" (fun () ->
          let n = String.length vlen_whole in
          let path = patched vlen (decoy + 8) (le_bytes 8 (n - decoy)) in
          let ds = Nx_io_unix.load path H.decode |> Result.error_to_failure in
          let real = List.filter (fun (at, _) -> at <> decoy) in
          let ids =
            List.map (fun (at, _) -> (1, at, 1)) (real (collections vlen_whole))
          in
          fails ~path
            ~naming:
              (Printf.sprintf
                 "/names: the global heap collection at byte %d: the file's \
                  structures take more than its %d bytes"
                 decoy n)
            (fun () ->
              H.strings (find (snd ds) "/names")
                (elements (ids @ [ (1, decoy, 1) ]))));
      (* /big's long string lies in a collection of 65536 bytes. *)
      test "a collection is read whole: its smallest size, then the rest"
        (fun () ->
          let d = dataset vlen "/big" in
          let x = H.values d |> Result.error_to_failure in
          let x = Nx.to_array (Nx.reshape [| 32 |] (Nx.unpack Nx.uint8 x)) in
          let at =
            let b = Bytes.init 8 (fun i -> Char.chr x.(16 + 4 + i)) in
            Int64.to_int (Bytes.get_int64_le b 0)
          in
          let size = List.assoc at (collections vlen_whole) in
          let held =
            Array.init (String.length vlen_whole) (fun i ->
                i < at || i >= at + size)
          in
          let read p =
            outcome "part" (fun () ->
                Result.bind (H.decode_partial p) (fun (_, ds) ->
                    let d = find ds "/big" in
                    Result.bind (H.values d) (H.strings d)))
          in
          let p = partial vlen_whole held in
          equal strings_outcome (Lacks [ (at, 4096) ]) (read p);
          let p = fill vlen_whole p [ (at, 4096) ] in
          equal strings_outcome (Lacks [ (at + 4096, size - 4096) ]) (read p);
          let p = fill vlen_whole p [ (at + 4096, size - 4096) ] in
          equal strings_outcome (Done [| "first"; big |]) (read p));
      vlen_agreement;
    ]

let values =
  group "Hdf5.values"
    [
      readings;
      test
        "a contiguous dataset in the host's order at an aligned offset is \
         mapped" (fun () ->
          equal memory Over_file
            (memory_of
               (H.values (dataset "hdf5_layouts.h5" "/aligned")
               |> Result.error_to_failure)));
      test "float64 elements at an offset of no multiple of 8 are copied"
        (fun () ->
          let d = dataset "hdf5_layouts.h5" "/f64" in
          equal memory Own_memory
            (memory_of (H.values d |> Result.error_to_failure)));
      test "big-endian elements are swapped into memory of their own" (fun () ->
          let d = dataset "hdf5_layouts.h5" "/i16be" in
          equal memory Own_memory
            (memory_of (H.values d |> Result.error_to_failure));
          equal packed
            (H.values (dataset "hdf5_layouts.h5" "/i16le")
            |> Result.error_to_failure)
            (H.values d |> Result.error_to_failure));
      test "a dataset never written reads as its fill value" (fun () ->
          equal packed
            (Nx.P (Nx.full Nx.float32 [| 5 |] (-1.5)))
            (H.values (dataset "hdf5_layouts.h5" "/unwritten")
            |> Result.error_to_failure));
      test "values never written take their own bytes and little more"
        (fun () ->
          let n = 1 lsl 22 and fill = 0x0102030405060708 in
          let d = never_written int64_le ~fill:(le_bytes 8 fill) n in
          let read () =
            H.values d |> Result.error_to_failure |> Nx.unpack Nx.int64
          in
          let x, held = peak read in
          let x =
            Nx.to_bigarray Bigarray.int64 x |> Bigarray.array1_of_genarray
          in
          let fill = Int64.of_int fill and other = ref 0 in
          for i = 0 to n - 1 do
            if x.{i} <> fill then incr other
          done;
          equal ~msg:"elements" int n (Bigarray.Array1.dim x);
          equal ~msg:"elements that are not the fill value" int 0 !other;
          match held with
          | None -> skip ~reason:"the system does not say what a read held" ()
          | Some held ->
              greater ~msg:"bytes held, the values among them" int ~than:(6 * n)
                held;
              less ~msg:"bytes held" int ~than:(12 * n) held);
      (* FMT3, IV.A.2.f: a fill value message of version 3 is a version and
         flags, then a value where flag 5 is set. netCDF-4 writes the 2 bytes
         alone, in an object header of version 2 (IV.A.1.b), which pads none. *)
      test "a fill value message of version 3 is refused by its version"
        (fun () ->
          let message (kind, data) =
            le_bytes 1 kind ^ le_bytes 2 (String.length data) ^ "\000" ^ data
          in
          let messages =
            String.concat ""
              (List.map message
                 [
                   (0x01, "\002\000\000\000");
                   (0x03, int64_le);
                   (0x05, "\003\010");
                   (0x08, "\003\001" ^ hdf5_undefined ^ le_bytes 8 8);
                 ])
          in
          let header =
            "OHDR\002\000" ^ le_bytes 1 (String.length messages) ^ messages
          in
          let d = linked (header ^ le_bytes 4 (H.lookup3 header)) in
          match H.values d with
          | Ok _ -> fail "decoded"
          | Error m ->
              contains ~sub:"/x: fill value message version 3; read is 2" m);
      test "the values of no element take no memory for one" (fun () ->
          let d = never_written opaque ~fill:"" 0 in
          let (Nx.P x) = little_heap (fun () -> H.values d) in
          equal (array int) [| 0; largest |] (Nx.shape x));
      test "chunks never written read as the fill value, or zeros" (fun () ->
          equal packed
            (Nx.P
               (Nx.create Nx.float32 [| 9 |]
                  [| 0.; 1.; 2.; 3.; 2.5; 2.5; 2.5; 2.5; 2.5 |]))
            (H.values (dataset "hdf5_layouts.h5" "/chunked/fill")
            |> Result.error_to_failure);
          equal packed
            (Nx.P (Nx.create Nx.int16 [| 9 |] [| 0; 0; 0; 0; 1; 2; 3; 4; 0 |]))
            (H.values (dataset "hdf5_layouts.h5" "/chunked/zeros")
            |> Result.error_to_failure));
      (let file = "hdf5_refused.h5" in
       test "the file loads, and its other datasets read" (fun () ->
           equal (list string)
             [
               "/committed";
               "/external";
               "/null";
               "/ok";
               "/reference";
               "/scaleoffset";
               "/two_compressors";
               "/vlen_ints";
             ]
             (List.map H.path (load file));
           equal packed
             (Nx.P (Nx.create Nx.float32 [| 3 |] [| 0.; 1.; 2. |]))
             (H.values (dataset file "/ok") |> Result.error_to_failure)));
      (let file = "hdf5_refused.h5" in
       cases "each names its path and the feature"
         ~id:(fun (p, _) -> p)
         [
           ("/vlen_ints", "/vlen_ints: datatype: variable-length, a sequence");
           ("/reference", "/reference: datatype: a reference");
           ("/committed", "/committed: a committed datatype");
           ("/null", "/null: dataspace: null");
           ("/two_compressors", "/two_compressors: two compressing filters");
           ("/scaleoffset", "/scaleoffset: filter 6 (scaleoffset)");
           ("/external", "/external: storage in external files");
         ]
         (fun (path, naming) ->
           let d = dataset file path in
           fails ~path:(fixture file) ~naming (fun () -> H.values d);
           fails ~path:(fixture file) ~naming (fun () ->
               H.window d ~start:[| 0 |] ~shape:[| 1 |])));
      cases "an unknown message a reader must understand refuses its dataset"
        ~id:(Printf.sprintf "type 0x%02x") [ 0x18; 0x19 ] (fun kind ->
          (* FMT3 IV.A.1.a: bit 7 of a message's flags tells a reader to fail
             where it does not know the message's type, and it may ignore the
             message otherwise. 0x17 is the last type FMT3 defines. The
             attribute's message starts 16 bytes before its name. *)
          let x = Nx.create Nx.int32 [| 2 |] [| 1l; 2l |] in
          let attributes = [ ("mark", H.String "s") ] in
          let whole =
            Nx_io.to_string (H.encode [ ("x", H.dataset ~attributes x) ])
          in
          let values flags =
            let b = Bytes.of_string whole in
            let at = byte_offset whole "mark" - 16 in
            Bytes.set_uint16_le b at kind;
            Bytes.set_uint8 b (at + 4) flags;
            let b = Rig.Buffer.of_string (Bytes.to_string b) in
            let _, ds = H.decode ~name:"f" b |> Result.error_to_failure in
            H.values (List.hd ds)
          in
          equal packed (Nx.P x) (values 0 |> Result.error_to_failure);
          fails ~path:"f" ~naming:"/x: message type" (fun () -> values 0x80));
      (let file = "hdf5_fletcher_flipped.h5" in
       test "a chunk whose byte is flipped raises, naming it" (fun () ->
           fails ~path:(fixture file) ~naming:"/fletcher: chunk at [8], byte "
             (fun () -> H.values (dataset file "/fletcher"));
           fails ~path:(fixture file)
             ~naming:
               "filter 3 (Fletcher-32): the checksum does not match the data"
             (fun () -> H.values (dataset file "/fletcher"))));
      test "checksums in libhdf5's byte order before 1.6.3 read" (fun () ->
          let a =
            Nx_io_unix.load (fixture "hdf5_filters.npz") Nx_io.Npz.decode
            |> Result.error_to_failure
          in
          equal packed
            (Option.get (Nx_io.Archive.find "fletcher" a))
            (H.values (dataset "hdf5_fletcher_reversed.h5" "/fletcher")
            |> Result.error_to_failure));
      test "a shuffle filter of elements of no byte" (fun () ->
          fails ~path:(fixture "hdf5_damaged.h5")
            ~naming:"/s: filter 2 (shuffle) of elements of 0 bytes" (fun () ->
              H.values (dataset "hdf5_damaged.h5" "/s")));
      (* /chunked/zeros' last chunk lies at byte 3715 (hdf5_layouts.chunks); its
         B-tree record's address, 8 bytes, now points past the file's end. *)
      test
        "a chunk past the file's end raises naming the dataset, and the others \
         read" (fun () ->
          let at = only "hdf5_layouts.h5" (le_bytes 8 3715) in
          let path = patched "hdf5_layouts.h5" at (le_bytes 8 (1 lsl 40)) in
          let ds =
            snd
              (Nx_io_unix.load path Nx_io.Hdf5.decode |> Result.error_to_failure)
          in
          fails ~path ~naming:"/chunked/zeros: " (fun () ->
              H.values (find ds "/chunked/zeros"));
          equal packed
            (H.values (dataset "hdf5_layouts.h5" "/chunked/fill")
            |> Result.error_to_failure)
            (H.values (find ds "/chunked/fill") |> Result.error_to_failure));
      (* /deflate's first chunk, 118 bytes from byte 4016 (hdf5_filters.chunks),
         a zlib stream whose Adler-32 a flipped byte breaks (RFC 1950). *)
      test "a deflated chunk whose byte is flipped raises, naming the chunk"
        (fun () ->
          let whole = read (fixture "hdf5_filters.h5") in
          let path = Io_support.file (flip_byte whole (4016 + 60)) in
          let ds =
            snd
              (Nx_io_unix.load path Nx_io.Hdf5.decode |> Result.error_to_failure)
          in
          fails ~path ~naming:"/deflate: chunk at [0; 0]" (fun () ->
              H.values (find ds "/deflate")));
      (* /chunked's chunk B-tree root, "TREE" at byte 17496 of level 3, whose
         keys of rank 1 take 24 bytes: its first child, at byte 17536, now the
         root itself, one level too high. *)
      test "a chunk B-tree node not one level below its parent raises"
        (fun () ->
          let path = patched "hdf5_small_k.h5" 17536 (le_bytes 4 17496) in
          let ds =
            snd
              (Nx_io_unix.load path Nx_io.Hdf5.decode |> Result.error_to_failure)
          in
          fails ~path ~naming:"/chunked: " (fun () ->
              H.values (find ds "/chunked")));
      test
        "values of a partial file's dataset are its whole file's, or the \
         ranges it lacks" (fun () ->
          let whole = read (fixture "hdf5_filters.h5") in
          let decoded held =
            match Nx_io.Hdf5.decode_partial (partial whole held) with
            | Ok (_, ds) -> find ds "/lzf"
            | Error _ -> failf "the partial file lacked structure"
          in
          let d = decoded (Array.make (String.length whole) true) in
          equal packed
            (H.values (dataset "hdf5_filters.h5" "/lzf")
            |> Result.error_to_failure)
            (Result.get_ok (H.values d));
          (* /lzf's first chunk, 113 bytes from byte 5550
             (hdf5_filters.chunks). *)
          let held =
            Array.init (String.length whole) (fun i -> i < 5550 || i >= 5663)
          in
          equal
            (list (pair int int))
            [ (5550, 113) ]
            (match H.values (decoded held) with
            | Error (`Missing rs) -> rs
            | _ -> []));
      test
        "values of a partial file lie over the bytes one add gave, which a \
         donation leaves as they were" (fun () ->
          let p = cut (read (fixture "hdf5_layouts.h5")) [] in
          let aligned () =
            match Nx_io.Hdf5.decode_partial p with
            | Ok (_, ds) -> Result.get_ok (H.values (find ds "/aligned"))
            | Error _ -> failf "the partial file lacked structure"
          in
          let (Nx.P x as v) = aligned () in
          equal ~msg:"shares its memory" bool true (overlap v (aligned ()));
          ignore (Nx.neg (Nx.donate x));
          equal packed
            (H.values (dataset "hdf5_layouts.h5" "/aligned")
            |> Result.error_to_failure)
            (aligned ()));
    ]

(* [window_takes p path box held] asserts that a window of dataset [path] of [p]
   takes, besides its result, [held] bytes of the host's memory: nothing is
   collected meanwhile, so each copy the read made counts. *)
let window_takes p path (start, shape) held =
  let make () =
    match Nx_io.Hdf5.decode_partial p with
    | Ok (_, ds) -> find ds path
    | Error _ -> failf "the partial file lacked structure"
  in
  let window d = Result.get_ok (H.window d ~start ~shape) in
  let Nx.P x, grew = grown Rig.host make window in
  let result = Nx.numel x * Nx_array.Dtype.bytes (Nx.dtype x) 1 in
  let takes n = Rig.allocation Rig.host n in
  at_most int ~than:(takes result + takes held) grew

let window =
  group "Hdf5.window"
    [
      windows;
      test
        "a column of a contiguous dataset held in pieces copies none of the \
         bytes between its rows" (fun () ->
          (* /i16le's six rows of 8 bytes, cut after the third. *)
          let _, _, d = structures "hdf5_layouts" "/i16le" in
          let at, _, _ = laid_out "hdf5_layouts" d in
          let whole = read (fixture "hdf5_layouts.h5") in
          let p = cut whole [ Option.get at + 24 ] in
          window_takes p "/i16le" ([| 0; 1 |], [| 6; 1 |]) 0);
      test
        "a window whose chunks all cross pieces holds one chunk's copy at a \
         time" (fun () ->
          let chunks =
            List.filter
              (fun (path, _, _, _) -> path = "/deflate")
              (chunks_of "hdf5_filters")
          in
          let halves = List.map (fun (_, _, at, n) -> at + (n / 2)) chunks in
          let most =
            List.fold_left (fun m (_, _, _, n) -> Int.max m n) 0 chunks
          in
          let p = cut (read (fixture "hdf5_filters.h5")) halves in
          window_takes p "/deflate" ([| 0; 0 |], [| 20; 30 |]) most);
      cases "a box past an axis's end, or of another rank, is refused" ~id:fst
        [
          ("past the first axis's end", ([| 5; 0 |], [| 3; 1 |]));
          ("of another rank", ([| 0 |], [| 1 |]));
          ("a negative start", ([| -1; 0 |], [| 1; 1 |]));
        ]
        (fun (_, (start, shape)) ->
          let d = dataset "hdf5_layouts.h5" "/chunked/edges" in
          invalid ~by:"Nx_io.Hdf5.window" (fun () -> H.window d ~start ~shape));
      (let file = "hdf5_fletcher_flipped.h5" in
       test "a window beside a chunk that fails its checksum reads" (fun () ->
           let d = dataset file "/fletcher" in
           match H.window d ~start:[| 0 |] ~shape:[| 8 |] with
           | Ok x ->
               let first = Array.init 8 (fun i -> i - 15) in
               equal packed (Nx.P (Nx.create Nx.int16 [| 8 |] first)) x
           | Error _ -> failf "a whole file lacked bytes"));
      only_covered;
      prop ~count:200
        "a window of a contiguous dataset reads the run of each row of its box \
         along its last axis"
        ~examples:
          [
            ( List.find
                (fun (f, d) -> f = "hdf5_layouts" && H.path d = "/f32")
                (Lazy.force with_rows),
              (false, [ (0, 2); (0, 2); (0, 3); (0, 0) ]) );
          ]
        (Gen.pair contiguous_rows (Gen.with_pp pp_box draws))
        (fun ((file, d), b) ->
          let whole, p, d = structures file (H.path d) in
          let at, size, v = laid_out file d in
          let dims = H.shape d |> Result.error_to_failure in
          let start, shape = box dims b in
          let r = Array.length dims in
          let n = Array.fold_left ( * ) 1 shape in
          cover "a box of no element" (n = 0);
          cover "several rows" (r >= 2 && n > shape.(r - 1));
          (* Each row of the box along its last axis, by its first element. *)
          let rows =
            if n = 0 then []
            else
              List.init
                (n / shape.(r - 1))
                (fun k ->
                  let first = ref 0 and k = ref k in
                  for a = r - 1 downto 0 do
                    let i =
                      if a = r - 1 then start.(a)
                      else begin
                        let i = start.(a) + (!k mod shape.(a)) in
                        k := !k / shape.(a);
                        i
                      end
                    in
                    let stride =
                      Array.fold_left ( * ) 1
                        (Array.sub dims (a + 1) (r - a - 1))
                    in
                    first := !first + (i * stride)
                  done;
                  (!first, shape.(r - 1)))
          in
          let expected = runs at size rows in
          match missing (H.window d ~start ~shape) with
          | Ok x ->
              equal ~msg:"ranges read" (list (pair int int)) expected [];
              equal packed (slice v ~start ~shape) x
          | Error rs -> (
              equal ~msg:"ranges read" (list (pair int int)) expected rs;
              match Nx_io.Hdf5.decode_partial (fill whole p rs) with
              | Ok (_, ds) -> (
                  match
                    missing (H.window (find ds (H.path d)) ~start ~shape)
                  with
                  | Ok x -> equal packed (slice v ~start ~shape) x
                  | Error rs -> failf "%d ranges lacking again" (List.length rs)
                  )
              | Error _ -> failf "the partial file lacked structure"));
    ]

let rows =
  group "Hdf5.rows"
    ([
       rows_agree;
       rows_economy;
       prop ~count:200
         "rows of a contiguous dataset read each window's run of bytes"
         (Gen.pair contiguous_rows window_draws) (fun ((file, d), draws) ->
           let whole, p, d = structures file (H.path d) in
           let at, size, _ = laid_out file d in
           let dims = H.shape d |> Result.error_to_failure in
           let cell =
             Array.fold_left ( * ) 1 (Array.sub dims 1 (Array.length dims - 1))
           in
           let ws = List.map (rows_window dims.(0)) draws in
           rows_cover dims.(0) ws;
           let expected =
             runs at size (List.map (fun (r, m) -> (r * cell, m * cell)) ws)
           in
           let rows_in p =
             match Nx_io.Hdf5.decode_partial p with
             | Ok (_, ds) -> missing (rows_of (find ds (H.path d)) ws)
             | Error _ -> failf "the partial file lacked structure"
           in
           let lacked = match rows_in p with Ok _ -> [] | Error rs -> rs in
           equal ~msg:"ranges read" (list (pair int int)) expected lacked;
           match rows_in (fill whole p lacked) with
           | Ok x ->
               equal packed (joined (dataset (file ^ ".h5") (H.path d)) ws) x
           | Error rs -> failf "%d ranges lacking again" (List.length rs));
     ]
    @ rows_cases)

let group_attributes =
  group "Hdf5.Group"
    [
      (let file = "hdf5_links.h5" in
       test "the attributes of groups, the root's included" (fun () ->
           let g path =
             List.find (fun g -> H.Group.path g = path) (groups file)
           in
           equal (list string) [ "title" ]
             (H.Group.attributes (g "/") |> Result.error_to_failure);
           equal attribute_value (H.String "raven")
             (H.Group.attribute (g "/") "title" |> Result.error_to_failure);
           equal attribute_value
             (H.Array (Nx.scalar Nx.int32 3l))
             (H.Group.attribute (g "/a") "n" |> Result.error_to_failure);
           (* A group of a version-2 header, with link messages. *)
           equal attribute_value
             (H.Array (Nx.scalar Nx.int16 (-4)))
             (H.Group.attribute (g "/ordered") "k" |> Result.error_to_failure)));
    ]

let loads =
  group "Hdf5.decode"
    [
      (let file = "hdf5_links.h5" in
       test
         "soft links are followed, and each object read at its least path, \
          name by name" (fun () ->
           (* /a/x is also /a-, /s, /a/r and /ordered/up; /c/e is also /0 and
              /t/e; /ordered/sub/w is also /ordered/rel. *)
           equal (list string)
             [ "/0"; "/a/r"; "/ordered/rel"; "/ordered/y"; "/ordered/z" ]
             (List.map H.path (load file));
           equal (list string)
             [ "/"; "/a"; "/c"; "/ordered"; "/ordered/sub" ]
             (List.map H.Group.path (groups file))));
      test
        "an object reached by several links, a cycle's included, is read once \
         at its least path" (fun () ->
          let paths = List.map H.path (load "hdf5_layouts.h5") in
          equal (list string) [ "/g/h/deep" ]
            (List.filter
               (fun p ->
                 List.mem p [ "/g/h/deep"; "/link" ]
                 || String.starts_with ~prefix:"/soft" p
                 || String.starts_with ~prefix:"/g/h/back" p)
               paths));
      (* FMT3, IV.A.2.g: a link message of version 1 that states its type, 0 a
         hard link and 1 a soft one. The links l0 to l64 all lead to the root,
         by paths that name 2^64 links in all. *)
      test "soft links whose paths name others twice are each followed once"
        (fun () ->
          let link kind name target =
            let n = String.length name in
            (0x06, "\001\008" ^ kind ^ le_bytes 1 n ^ name ^ target)
          in
          let soft name path =
            link "\001" name (le_bytes 2 (String.length path) ^ path)
          in
          let twice k =
            soft (Printf.sprintf "l%d" (k + 1)) (Printf.sprintf "l%d/l%d" k k)
          in
          let messages =
            link_info
            :: link "\000" "self" (le_bytes 8 hdf5_root)
            :: soft "l0" "self" :: List.init 64 twice
          in
          let path = Io_support.file (hdf5_file messages) in
          let gs, ds =
            Nx_io_unix.load path Nx_io.Hdf5.decode |> Result.error_to_failure
          in
          equal (list string) ~msg:"groups" [ "/" ] (List.map H.Group.path gs);
          equal (list string) ~msg:"datasets" [] (List.map H.path ds));
      (* The links /a and /b lead to the group at [below] by one path, whose
         bytes are also that group's name. libhdf5 reads such a file. *)
      test "soft links may share their path's bytes with a name" (fun () ->
          let heap =
            "a\000\000\000\000\000\000\000b\000\000\000\000\000\000\000target\000"
          in
          let table below =
            hdf5_symbols ~at:hdf5_tail heap
              [| (0, `Soft 16); (8, `Soft 16); (16, `Hard below) |]
          in
          let below = hdf5_tail + String.length (snd (table 0)) in
          let table, tail = table below in
          let tail = tail ^ hdf5_header [ link_info ] in
          let path = Io_support.file (hdf5_file ~tail [ table ]) in
          let gs, _ =
            Nx_io_unix.load path Nx_io.Hdf5.decode |> Result.error_to_failure
          in
          equal (list string) [ "/"; "/a" ] (List.map H.Group.path gs));
      cases "of links of one name, a path follows the one libhdf5 opens" ~id:fst
        (* The targets of the links named a, in the file's order, and the paths
           of the groups. libhdf5 2.0.0 opens the first of a header's messages
           and, of a symbol table node's entries, the one its binary search
           meets. A link to the root adds no path. *)
        [
          ("messages, root last", (`Messages, [ `Below; `Root ], [ "/"; "/a" ]));
          ("messages, root first", (`Messages, [ `Root; `Below ], [ "/" ]));
          ("entries, root first", (`Entries, [ `Root; `Below ], [ "/"; "/a" ]));
          ("entries, root last", (`Entries, [ `Below; `Root ], [ "/" ]));
          ("three entries", (`Entries, [ `Root; `Below; `Root ], [ "/"; "/a" ]));
        ]
        (fun (_, (form, targets, paths)) ->
          let file below =
            let at = function `Root -> hdf5_root | `Below -> below in
            match form with
            | `Messages ->
                let link t = (0x06, "\001\000\001a" ^ le_bytes 8 (at t)) in
                hdf5_file (link_info :: List.map link targets)
            | `Entries ->
                let entry t = (0, `Hard (at t)) in
                let table, tail =
                  hdf5_symbols ~at:hdf5_tail "a\000"
                    (Array.of_list (List.map entry targets))
                in
                hdf5_file ~tail [ table ]
          in
          (* The empty group follows the rest, and the superblock states where
             the file ends. *)
          let below = String.length (file 0) in
          let whole = file below ^ hdf5_header [ link_info ] in
          let b = Bytes.of_string whole in
          Bytes.set_int64_le b 40 (Int64.of_int (String.length whole));
          let path = Io_support.file (Bytes.to_string b) in
          let gs, _ =
            Nx_io_unix.load path Nx_io.Hdf5.decode |> Result.error_to_failure
          in
          equal (list string) paths (List.map H.Group.path gs));
      cases "files refused at load, naming the structure" ~id:fst
        [
          ("hdf5_latest.h5", "superblock version 3; read are 0 and 1");
          ("hdf5_extlink.h5", "/g: /g/e: an external link");
          ("hdf5_userblock.h5", "no HDF5 signature at byte 0");
        ]
        (fun (file, naming) ->
          fails ~path:(fixture file) ~naming (fun () -> read_hdf5 file));
      test "a group whose links lie in a fractal heap is refused at load"
        (fun () ->
          fails ~path:(fixture "hdf5_dense_links.h5") ~naming:"/dense"
            (fun () -> read_hdf5 "hdf5_dense_links.h5"));
      (let file = "hdf5_links.h5" in
       test "a version-2 header whose byte is flipped fails its checksum"
         (fun () ->
           let whole = read (fixture file) in
           let at = byte_offset whole "OHDR" in
           let path = Io_support.file (flip_byte whole (at + 12)) in
           fails ~path ~naming:"fails its checksum" (fun () ->
               Nx_io_unix.load path Nx_io.Hdf5.decode)));
      cases
        "lookup3, the checksum of version-2 headers, gives hashlittle's values"
        ~id:(fun (k, i, _) -> Printf.sprintf "%S from %d" k i)
        [
          (* lookup3.c, driver5: "c = hashlittle("Four score and seven years
             ago", 30, 0); ... 17770551", and "/* cd628161 */" for an initial
             value of 1; the empty key's hash is its initial value plus
             0xdeadbeef. *)
          ("", 0, 0xdeadbeef);
          ("Four score and seven years ago", 0, 0x17770551);
          ("Four score and seven years ago", 1, 0xcd628161);
        ]
        (fun (key, init, hash) -> equal int hash (H.lookup3 ~init key));
      test "every proper prefix of a file fails to load" (fun () ->
          prefixes_fail Nx_io.Hdf5.decode (read (fixture "hdf5_refused.h5")));
      test "a byte of the first 3 KiB flipped loads, reads or fails" (fun () ->
          let whole = read (fixture "hdf5_filters.h5") in
          flips_load_or_fail ~upto:3072
            (fun ~name b ->
              match Nx_io.Hdf5.decode ~name b with
              | Error _ as e -> e
              | Ok (_, ds) ->
                  List.iter
                    (fun d ->
                      if small d then ignore (H.values d);
                      ignore (H.attributes d))
                    ds;
                  Ok ())
            whole);
      (* hdf5_small_k.h5's addresses are 4 bytes. Its group B-tree's root,
         "TREE" at byte 312 of level 2 (FMT3 III.A.1), holds its first child's
         address after its signature, type, level, entry count, two siblings and
         first key: at byte 332, now the root's own. *)
      test "a group B-tree that comes back to a node fails, naming it"
        (fun () ->
          let path = patched "hdf5_small_k.h5" 332 (le_bytes 4 312) in
          fails ~path ~naming:"byte 312" (fun () ->
              Nx_io_unix.load path Nx_io.Hdf5.decode));
    ]

(* Writing *)

(* A tree to write: each dataset its drawn case, which states what the law
   covers, and its chunks. *)
type tree = Dataset of case * int array option | Group of node list

and node = {
  name : string;
  tree : tree;
  attributes : (string * Nx.host H.attribute) list;
}

let written_dtypes = D.Any D.Bfloat16 :: npy_dtypes
let member_names = [ "a"; "b"; "x y"; "m.0"; "é"; "日本" ]
let attribute_names = [ "units"; "scale"; "ν" ]

(* Up to [n] of [names], each once, in a drawn order. *)
let some_of n names =
  let open Gen in
  let* sub = subsequence names in
  let+ order = permutation sub in
  List.filteri (fun i _ -> i < n) order

(* The values of [gs], drawn in turn. *)
let rec all = function
  | [] -> Gen.constant []
  | g :: gs ->
      let open Gen in
      let* x = g in
      let+ xs = all gs in
      x :: xs

let attribute =
  let words = [ ""; "Jy"; "é unit" ] in
  let open Gen in
  frequency
    [
      ( 2,
        map
          (fun c ->
            let (Nx.P x) = value c in
            H.Array x)
          (drawn_cases ~rank:2 written_dtypes) );
      (1, map (fun s -> H.String s) (of_list words));
      ( 1,
        let* shape = of_list [ [| 0 |]; [| 1 |]; [| 3 |]; [| 2; 2 |] ] in
        let n = Array.fold_left ( * ) 1 shape in
        let+ strings = all (List.init n (fun _ -> of_list words)) in
        H.Strings { shape; strings = Array.of_list strings } );
    ]

let attribute_lists =
  let open Gen in
  let* names = some_of 2 attribute_names in
  all (List.map (fun n -> map (fun a -> (n, a)) attribute) names)

(* Chunks for an array of [shape], where it can have them. *)
let chunk shape =
  let open Gen in
  let extents = Array.to_list (Array.map (fun n -> int_range 1 n) shape) in
  if shape = [||] || Array.mem 0 shape then constant None
  else
    frequency
      [
        (1, constant None);
        (2, map (fun c -> Some (Array.of_list c)) (all extents));
      ]

let rec tree depth =
  let open Gen in
  let dataset =
    let* c = drawn_cases ~rank:3 written_dtypes in
    let (Nx.P x) = value c in
    let+ chunk = chunk (Nx.shape x) in
    Dataset (c, chunk)
  in
  let group =
    let* names = some_of 3 member_names in
    let node name =
      let* tree = tree (depth - 1) in
      let+ attributes = attribute_lists in
      { name; tree; attributes }
    in
    let+ nodes = all (List.map node names) in
    Group nodes
  in
  if depth = 0 then dataset else frequency [ (1, dataset); (1, group) ]

let rec pp_tree ppf = function
  | Dataset (Case (dt, s, _, view), chunk) ->
      Format.fprintf ppf "%a %a %a" D.pp dt pp_shape s pp_view view;
      Option.iter (Format.fprintf ppf " in chunks %a" pp_shape) chunk
  | Group nodes ->
      let pp_node ppf n = Format.fprintf ppf "%s: %a" n.name pp_tree n.tree in
      Format.fprintf ppf "{%a}"
        (Format.pp_print_list
           ~pp_sep:(fun ppf () -> Format.pp_print_string ppf "; ")
           pp_node)
        nodes

(* A root's members and attributes. *)
let roots =
  let open Gen in
  let* t = tree 2 in
  let* attributes = attribute_lists in
  match t with
  | Group nodes -> constant (nodes, attributes)
  | Dataset _ ->
      let+ name = of_list member_names in
      ([ { name; tree = t; attributes = [] } ], attributes)

let roots = Gen.with_pp (fun ppf (nodes, _) -> pp_tree ppf (Group nodes)) roots

let rec members nodes =
  let node n =
    match n.tree with
    | Dataset (c, chunk) ->
        let (Nx.P x) = value c in
        H.dataset ?chunk ~attributes:n.attributes x
    | Group nodes -> H.group ~attributes:n.attributes (members nodes)
  in
  List.map (fun n -> (n.name, node n)) nodes

(* The groups, each a path and attributes, and the datasets, each a path,
   attributes and a node's tree, of the tree [t] at [path]. *)
let rec objects ~path ~attributes t (gs, ds) =
  match t with
  | Group nodes ->
      let under n = if path = "/" then "/" ^ n else path ^ "/" ^ n in
      List.fold_left
        (fun acc n ->
          objects ~path:(under n.name) ~attributes:n.attributes n.tree acc)
        ((path, attributes) :: gs, ds)
        nodes
  | Dataset _ -> (gs, (path, attributes, t) :: ds)

let same_attributes path names_of attribute expected =
  equal (list string) ~msg:path (List.map fst expected)
    (names_of () |> Result.error_to_failure);
  List.iter
    (fun (n, a) ->
      equal attribute_value ~msg:n a (attribute n |> Result.error_to_failure))
    expected

(* [l] in the order of its elements' paths, [path] of each. *)
let in_order path l =
  let key x = String.split_on_char '/' (path x) in
  List.sort (fun a b -> compare (key a) (key b)) l

let round_trip =
  prop "a tree saved loads as itself" roots (fun (nodes, attributes) ->
      let gs, ds = objects ~path:"/" ~attributes (Group nodes) ([], []) in
      let gs = in_order fst gs and ds = in_order (fun (p, _, _) -> p) ds in
      let chunked = function Dataset (_, c) -> c <> None | Group _ -> false in
      List.iter (function _, _, Dataset (c, _) -> covers c | _ -> ()) ds;
      cover "a chunked dataset" (List.exists (fun (_, _, t) -> chunked t) ds);
      cover "a group in a group" (List.length gs > 2);
      cover "a group's attribute" (List.exists (fun (_, a) -> a <> []) gs);
      cover "a dataset's attribute"
        (List.exists (fun (_, a, _) -> a <> []) ds);
      let path = saved ".h5" (H.encode ~attributes) (members nodes) in
      let read_gs, read_ds =
        Nx_io_unix.load path H.decode |> Result.error_to_failure
      in
      equal (list string) ~msg:"groups" (List.map fst gs)
        (List.map H.Group.path read_gs);
      equal (list string) ~msg:"datasets"
        (List.map (fun (p, _, _) -> p) ds)
        (List.map H.path read_ds);
      List.iter2
        (fun (p, attributes) g ->
          same_attributes p
            (fun () -> H.Group.attributes g)
            (H.Group.attribute g) attributes)
        gs read_gs;
      List.iter2
        (fun (p, attributes, t) d ->
          same_attributes p
            (fun () -> H.attributes d)
            (H.attribute d) attributes;
          match t with
          | Dataset (c, chunk) ->
              let (Nx.P x) = value c in
              equal packed ~msg:p (Nx.P (Nx.copy x))
                (H.values d |> Result.error_to_failure);
              equal (option (array int)) ~msg:p chunk
                (H.chunk d |> Result.error_to_failure)
          | Group _ -> ())
        ds read_ds)

let refusals =
  let x = Nx.zeros Nx.float32 [| 2; 3 |] in
  let d = H.dataset x in
  let at path m = Printf.sprintf "Nx_io.Hdf5.encode: %s: %s" path m in
  let root m = at "/" m and w m = at "/w" m in
  let string s = [ ("u", H.String s) ] in
  let strings shape strings = [ ("u", H.Strings { shape; strings }) ] in
  [
    ("an empty name", ([ ("", d) ], [], root "the member \"\" is empty"));
    ("the name .", ([ (".", d) ], [], root "the member \".\" is ."));
    ( "a / in a name",
      ([ ("a/b", d) ], [], root "the member \"a/b\" holds a /") );
    ( "a name not UTF-8",
      ([ ("\xff", d) ], [], root "the member \"\\255\" is not UTF-8") );
    ( "a NUL in a name",
      ([ ("a\000", d) ], [], root "the member \"a\\000\" holds a NUL byte") );
    ( "two members of one name",
      ( [ ("a", d); ("b", d); ("a", d) ],
        [],
        root "two members are named \"a\"" ) );
    ( "a member's name in a group",
      ([ ("g", H.group [ ("", d) ]) ], [], at "/g" "the member \"\" is empty")
    );
    ( "an empty attribute name",
      ( [ ("x", H.dataset ~attributes:[ ("", H.String "u") ] x) ],
        [],
        at "/x" "the attribute \"\" is empty" ) );
    ( "two attributes of one name",
      ([], string "a" @ string "b", root "two attributes are named \"u\"") );
    ( "a NUL in a string",
      ( [],
        string "J\000y",
        root "the attribute \"u\"'s string holds a NUL byte" ) );
    ( "a string not UTF-8",
      ([], string "\xff", root "the attribute \"u\"'s string is not UTF-8") );
    ( "strings of a scalar's shape",
      ( [],
        strings [||] [| "a" |],
        root
          "the attribute \"u\": strings of shape []; a scalar string is a \
           String" ) );
    ( "strings fewer than their shape holds",
      ( [],
        strings [| 2; 2 |] [| "a"; "b"; "c" |],
        root "the attribute \"u\": 3 strings for shape [2; 2]" ) );
    ( "strings of a negative extent",
      ( [],
        strings [| -1; -1 |] [| "a" |],
        root
          "the attribute \"u\": shape [-1; -1] has a negative extent at axis \
           0" ) );
    ( "a NUL in one of strings",
      ( [],
        strings [| 2 |] [| "a"; "b\000" |],
        root "the attribute \"u\"'s string 1 holds a NUL byte" ) );
    ( "a dtype HDF5 lacks",
      ( [ ("w", H.dataset (Nx.zeros Nx.int4 [| 2 |])) ],
        [],
        w "HDF5 has no int4" ) );
    ( "an attribute of a dtype HDF5 lacks",
      ( [],
        [ ("u", H.Array (Nx.zeros Nx.float8_e4m3fn [| 2 |])) ],
        root "HDF5 has no float8_e4m3fn" ) );
    ( "chunks of another rank",
      ( [ ("w", H.dataset ~chunk:[| 2 |] x) ],
        [],
        w "chunks of shape [2] for an array of shape [2; 3]" ) );
    ( "chunks past an extent",
      ( [ ("w", H.dataset ~chunk:[| 2; 4 |] x) ],
        [],
        w "chunks of shape [2; 4] for an array of shape [2; 3]" ) );
    ( "chunks of no element",
      ( [ ("w", H.dataset ~chunk:[| 0; 3 |] x) ],
        [],
        w "chunks of shape [0; 3] for an array of shape [2; 3]" ) );
    ( "a chunked scalar",
      ( [ ("w", H.dataset ~chunk:[||] (Nx.scalar Nx.float32 1.)) ],
        [],
        w "chunks of shape [] for an array of shape []" ) );
    (* A broadcast view: 2^32 bytes it does not hold. *)
    ( "chunks of 2^32 bytes",
      ( [
          ( "w",
            H.dataset ~chunk:[| 65536; 65536 |]
              (Nx.broadcast_to [| 65536; 65536 |] (Nx.scalar Nx.uint8 0)) );
        ],
        [],
        w "chunks of 4294967296 bytes; HDF5 stores at most 4294967295" ) );
    (* 65487 bytes of int8 make a message of 65535 bytes, past the 65528 a
       message's size counts with its padding. *)
    ( "an attribute past a message's padded size",
      ( [],
        [ ("a", H.Array (Nx.zeros Nx.int8 [| 65487 |])) ],
        root
          "the attribute \"a\" takes 65535 bytes, over the 65528 of a \
           message; store it as a dataset" ) );
    (* 4093 strings, an element of 16 bytes each, make a message of 65544
       bytes. *)
    ( "strings past a message's padded size",
      ( [],
        strings [| 4093 |] (Array.make 4093 ""),
        root
          "the attribute \"u\" takes 65544 bytes, over the 65528 of a \
           message; split it across attributes" ) );
    ( "more attributes than a header's messages",
      ( [],
        List.init 65535 (fun i -> (string_of_int i, H.String "")),
        root "65535 attributes, over the 65534 an object header holds" ) );
    ( "more attributes than a chunked dataset's header holds",
      ( [
          ( "w",
            H.dataset ~chunk:[| 1; 3 |]
              ~attributes:
                (List.init 65531 (fun i -> (string_of_int i, H.String "")))
              x );
        ],
        [],
        w "65531 attributes, over the 65530 an object header holds" ) );
  ]

(* [n] bytes of noise, which deflate does not shrink. *)
let noise n =
  let s = Random.State.make [| n |] in
  Nx.create Nx.uint8 [| n |] (Array.init n (fun _ -> Random.State.int s 256))

let writes =
  group "Hdf5.encode"
    [
      round_trip;
      cases "a tree it cannot write is refused before it writes" ~id:fst
        refusals (fun (_, (members, attributes, m)) ->
          raises (Invalid_argument m) (fun () ->
              unwritten (H.encode ~attributes members)));
      (* 300 links fill 38 symbol table nodes, past the 32 children of a
         B-tree node, and 1000 elements in chunks of 3 make 334 chunks, past
         the 64 of a chunk B-tree's node: both trees have two levels. *)
      test "a group of 300 members and a dataset of 334 chunks load as written"
        (fun () ->
          let m i = Nx.arange Nx.int32 0 (i + 1) 1 in
          let name i = Printf.sprintf "m%03d" i in
          let long = Nx.arange Nx.int16 0 1000 1 in
          let members = List.init 300 (fun i -> (name i, H.dataset (m i))) in
          let ds =
            Nx_io_unix.load
              (saved ".h5" H.encode
                 [
                   ("g", H.group members);
                   ("long", H.dataset ~chunk:[| 3 |] long);
                 ])
              H.decode
            |> Result.error_to_failure |> snd
          in
          equal int ~msg:"datasets" 301 (List.length ds);
          for i = 0 to 299 do
            equal packed (Nx.P (m i))
              (H.values (find ds ("/g/" ^ name i)) |> Result.error_to_failure)
          done;
          equal packed (Nx.P long)
            (H.values (find ds "/long") |> Result.error_to_failure));
      test "a chunk deflate does not shrink lies in the file as it is"
        (fun () ->
          let x = noise 4096 in
          let file =
            Nx_io.to_string (H.encode [ ("x", H.dataset ~chunk:[| 4096 |] x) ])
          in
          let chunk =
            String.of_seq (Seq.map Char.chr (Array.to_seq (bytes x)))
          in
          contains ~msg:"the chunk's bytes in the file" ~sub:chunk file);
      (* 65480 bytes of int8 make a message of 65528 bytes, the most a
         message's size counts. *)
      test "an attribute of the most bytes a message holds loads as written"
        (fun () ->
          let a = Nx.full Nx.int8 [| 65480 |] 7 in
          let ds =
            Nx_io_unix.load
              (saved ".h5" H.encode
                 [
                   ( "x",
                     H.dataset ~attributes:[ ("a", H.Array a) ]
                       (Nx.zeros Nx.int8 [| 3 |]) );
                 ])
              H.decode
            |> Result.error_to_failure |> snd
          in
          equal attribute_value (H.Array a)
            (H.attribute (find ds "/x") "a" |> Result.error_to_failure));
      (* A string of [n] bytes leaves [free] of a collection's 4096: 8, fewer
         than the free space's header, are zeros, and 16 its header of index
         0 and size 16, its own. *)
      cases "a collection's free space is its object 0, but a tail of 8 bytes"
        ~id:(fun (n, _) -> string_of_int n)
        [
          (4056, String.make 8 '\000');
          (4048, String.make 8 '\000' ^ le_bytes 8 16);
        ]
        (fun (n, tail) ->
          let a = H.String (String.make n 'x') in
          let path = saved ".h5" (H.encode ~attributes:[ ("a", a) ]) [] in
          let whole = read path in
          let at = only_in whole "GCOL\001" in
          let k = String.length tail in
          equal string tail (String.sub whole (at + 4096 - k) k);
          let gs, _ =
            Nx_io_unix.load path H.decode |> Result.error_to_failure
          in
          equal attribute_value a
            (H.Group.attribute (List.hd gs) "a" |> Result.error_to_failure));
      (* 3000 strings take more than a collection's 65536 bytes. *)
      test "strings of several global heap collections load as written"
        (fun () ->
          let a =
            H.Strings
              {
                shape = [| 3; 1000 |];
                strings = Array.init 3000 (Printf.sprintf "w%d");
              }
          in
          let path = saved ".h5" (H.encode ~attributes:[ ("a", a) ]) [] in
          let whole = read path in
          equal int 2 (List.length (positions whole "GCOL\001"));
          let gs, _ =
            Nx_io_unix.load path H.decode |> Result.error_to_failure
          in
          equal attribute_value a
            (H.Group.attribute (List.hd gs) "a" |> Result.error_to_failure));
      test "a contiguous dataset loads over the file's pages" (fun () ->
          let x = Nx.create Nx.float64 [| 3 |] [| 1.5; -0.; Float.nan |] in
          let ds =
            Nx_io_unix.load
              (saved ".h5"
                 (H.encode ~attributes:[ ("u", H.String "odd") ])
                 [ ("a", H.dataset (noise 3)); ("x", H.dataset x) ])
              H.decode
            |> Result.error_to_failure |> snd
          in
          equal memory Over_file
            (memory_of (H.values (find ds "/x") |> Result.error_to_failure)));
    ]

let decodes =
  group "Hdf5.decode_partial"
    [ agreement; values_agree; first_failure; monotone ]

let () =
  exit
    (run "nx.io HDF5"
       [
         shape_chunk;
         attributes;
         values;
         window;
         rows;
         strings_cases;
         vlen_strings;
         group_attributes;
         loads;
         decodes;
         writes;
       ])
