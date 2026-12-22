(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let memories =
  Array.init 4 (fun k ->
      Result.get_ok (Rig.software (Printf.sprintf "m%d" k)))

let memory k = memories.(k)

let checked (module K : Nx_kernel.S) : (module Nx_kernel.S) =
  (module Nx_checked.Make (K))

let devices ?kernels ds =
  match kernels with
  | Some k -> Nx.devices ~kernels:(checked k) ds
  | None when List.for_all Rig.runs_on_host ds ->
      Nx.devices ~kernels:(checked (module Nx_cpu)) ds
  | None -> Nx.devices ds

module Counting = struct
  include Nx_cpu

  let name = "nx.test"
  let count = Atomic.make 0
  let computed = Atomic.make 0
  let calls () = Atomic.get count
  let multiplied = Atomic.make 0
  let positions () = Atomic.get computed
  let products () = Atomic.get multiplied

  let reset () =
    Atomic.set count 0;
    Atomic.set computed 0;
    Atomic.set multiplied 0

  let size shape = Iarray.fold_left ( * ) 1 shape

  let loop (Nx_array.Any dst) = Nx_array.Layout.numel (Nx_array.layout dst)

  let map p ~dsts loads =
    Atomic.incr count;
    ignore (Atomic.fetch_and_add computed (loop (Iarray.get dsts 0)));
    Nx_cpu.map p ~dsts loads

  let reduce p ~shape ~axes rs ~dsts loads =
    Atomic.incr count;
    ignore (Atomic.fetch_and_add computed (size shape));
    Nx_cpu.reduce p ~shape ~axes rs ~dsts loads

  let scan ?carry p ~axis r ~dsts loads =
    Atomic.incr count;
    ignore (Atomic.fetch_and_add computed (loop (Iarray.get dsts 0)));
    Nx_cpu.scan ?carry p ~axis r ~dsts loads

  let gather ~axis ~dst idx x =
    Atomic.incr count;
    Nx_cpu.gather ~axis ~dst idx x

  let gather_ranges ~dst ~starts ~ends x =
    Atomic.incr count;
    Nx_cpu.gather_ranges ~dst ~starts ~ends x

  let scatter c ~unique ~axis ~dst ~into idx u =
    Atomic.incr count;
    Nx_cpu.scatter c ~unique ~axis ~dst ~into idx u

  let sort ~axis ~descending ~values ~positions x =
    Atomic.incr count;
    Nx_cpu.sort ~axis ~descending ~values ~positions x

  let unique ~ids ~first ~counts ~count:k keys =
    Atomic.incr count;
    Nx_cpu.unique ~ids ~first ~counts ~count:k keys

  let assemble ~fill ~dst pieces =
    Atomic.incr count;
    Nx_cpu.assemble ~fill ~dst pieces

  let fold p ~dst x =
    Atomic.incr count;
    Nx_cpu.fold p ~dst x

  let contract ~batch ~contracting ~segments ~acc ~dst ~init
      (a : Nx_kernel.operand) b =
    Atomic.incr count;
    let (Nx_array.Any x) = a.array in
    let s = Nx_array.Layout.shape (Nx_array.layout x) in
    let k =
      Iarray.fold_left (fun k (i, _) -> k * Iarray.get s i) 1 contracting
    in
    ignore (Atomic.fetch_and_add multiplied (loop (Nx_array.Any dst) * k));
    Nx_cpu.contract ~batch ~contracting ~segments ~acc ~dst ~init a b
end

module Declining = struct
  include Nx_cpu

  let name = "nx.test"

  let map p ~dsts loads =
    match Nx_kernel.Prog.single p with
    | Some (Const _ | Op2 (Binary Add, _, _)) -> Nx_array.Declined
    | Some _ | None -> Nx_cpu.map p ~dsts loads
end

(* nx.cpu's one-node maps of a cast and of a sum. *)
let cast ~dst x = Nx_kernels_support.map1 (module Nx_cpu) Cast ~dst x

let sum ~dst x y =
  Nx_kernels_support.map2 (module Nx_cpu) (Binary Add) ~dst x y

module Blocked = struct
  include Nx_cpu

  let name = "nx.blocks"
  let block = 4096
  let shape x = Nx_array.Layout.shape (Nx_array.layout x)

  let ok what = function
    | Nx_array.Done -> ()
    | _ -> failwith ("nx.blocks: nx.cpu refused a " ^ what)

  (* [x]'s elements [lo, hi) along [axis]. *)
  let slice axis lo hi x =
    let r =
      Array.map
        (fun n -> { Nx_array.Move.start = 0; count = n; step = 1 })
        (Iarray.to_array (shape x))
    in
    r.(axis) <- { start = lo; count = hi - lo; step = 1 };
    Option.get (Nx_array.move (Slice (Iarray.of_array r)) x)

  (* A scaled or segmented contraction goes to nx.cpu whole. *)
  let contract ~batch ~contracting ~segments ~acc ~dst ~init
      (oa : Nx_kernel.operand) (ob : Nx_kernel.operand) =
    if Iarray.length contracting > 1 then
      failwith "nx.blocks: a contraction over several pairs";
    let (Nx_array.Any a) = oa.array in
    let (Nx_array.Any b) = ob.array in
    let k =
      Iarray.fold_left
        (fun k (i, _) -> k * Iarray.get (shape a) i)
        1 contracting
    in
    let whole =
      k = 0 || Option.is_some segments || Option.is_some oa.scale
      || Option.is_some ob.scale
    in
    if whole then
      Nx_cpu.contract ~batch ~contracting ~segments ~acc ~dst ~init oa ob
    else begin
      let ia, ib = Iarray.get contracting 0 in
      let (Nx_array.Dtype.Any ad) = acc in
      let fresh () = Nx_array.create (Nx_array.device dst) ad (shape dst) in
      let part i =
        let lo = i * block and hi = Int.min k ((i + 1) * block) in
        let y = fresh () in
        ok "contraction"
          (Nx_cpu.contract ~batch ~contracting ~segments:None
             ~acc ~dst:y ~init:None
             { array = Nx_array.Any (slice ia lo hi a); scale = None }
             { array = Nx_array.Any (slice ib lo hi b); scale = None });
        y
      in
      let add x y =
        let z = fresh () in
        ok "sum" (sum ~dst:z x y);
        z
      in
      let parts = Array.init (((k - 1) / block) + 1) part in
      let n = Array.length parts in
      let init =
        Option.map
          (fun i ->
            let z = fresh () in
            ok "cast" (cast ~dst:z i);
            z)
          init
      in
      let from i = add i parts.(0) in
      let s = ref (Option.fold ~none:parts.(0) ~some:from init) in
      for i = 1 to n - 1 do
        s := add !s parts.(i)
      done;
      cast ~dst !s
    end
end

(* NaN bits *)

(* The bytes of [dt]'s floats, or of its parts, and their exponent and
   fraction widths, where a NaN has a quiet bit to set or clear:
   float8_e4m3fn's one NaN of each sign has every fraction bit set, and
   float4_e2m1fn has none. *)
let fields (type v s) (dt : (v, s) Nx_array.Dtype.t) =
  match dt with
  | Float64 | Complex128 -> Some (8, 11, 52)
  | Float32 | Complex64 -> Some (4, 8, 23)
  | Float16 -> Some (2, 5, 10)
  | Bfloat16 -> Some (2, 8, 7)
  | Float8_e5m2 -> Some (1, 5, 2)
  | _ -> None

(* [a], C-contiguous, with [f frac v] for the bits [v] of each float or part
   that is a NaN, [frac] its fraction's width. *)
let map_nans f (type v s) (a : (v, s) Nx_array.t) : (v, s) Nx_array.t =
  let a = Nx_array.copy a in
  let dt = Nx_array.dtype a in
  match fields dt with
  | None -> a
  | Some (w, exp, frac) ->
      let b = Nx_array.to_array (Option.get (Nx_array.bitcast Uint8 a)) in
      let ones = Int64.(sub (shift_left 1L exp) 1L) in
      for p = 0 to (Array.length b / w) - 1 do
        let v = ref 0L in
        for j = w - 1 downto 0 do
          v := Int64.(logor (shift_left !v 8) (of_int b.((p * w) + j)))
        done;
        let field = Int64.(logand (shift_right_logical !v frac) ones) in
        let fraction = Int64.(logand !v (sub (shift_left 1L frac) 1L)) in
        if field = ones && fraction <> 0L then begin
          let v = f frac !v in
          for j = 0 to w - 1 do
            b.((p * w) + j) <-
              Int64.to_int (Int64.shift_right_logical v (8 * j)) land 0xFF
          done
        end
      done;
      let bytes = String.init (Array.length b) (fun i -> Char.chr b.(i)) in
      Nx_array.v dt
        (Nx_array.Layout.contiguous (Nx_array.Layout.shape (Nx_array.layout a)))
        (Rig.Buffer.of_string (if bytes = "" then "\000" else bytes))

let quiet_bit frac = Int64.shift_left 1L (frac - 1)

let signalled a =
  map_nans
    (fun frac v ->
      let q = quiet_bit frac in
      if Int64.(logand v (sub q 1L)) = 0L then v
      else Int64.(logand v (lognot q)))
    a

let quieted a = map_nans (fun frac v -> Int64.logor v (quiet_bit frac)) a

let signalling (type v s) (dt : (v, s) Nx_array.Dtype.t) s (data : v array) =
  Nx.Repr.of_array Nx.Host.v
    (signalled (Nx_array.of_array dt (Iarray.of_array s) data))

let signals (type v s) (dt : (v, s) Nx_array.Dtype.t) (data : v array) =
  match Nx_array.Dtype.kind dt with
  | (Float | Complex) when Nx_array.Dtype.bits dt >= 8 ->
      let bytes a = Nx_array.to_array (Option.get (Nx_array.bitcast Uint8 a)) in
      let a = signalled (Nx_array.of_array dt [| Array.length data |] data) in
      bytes a <> bytes (quieted a)
  | _ -> false

(* Allocation *)

let words f =
  ignore (f ());
  let n = 1000 in
  let before = Gc.minor_words () in
  for _ = 1 to n do
    ignore (Sys.opaque_identity (f ()))
  done;
  (Gc.minor_words () -. before) /. Float.of_int n

(* Backtraces *)

let raised_in f =
  let recording = Printexc.backtrace_status () in
  Printexc.record_backtrace true;
  Fun.protect ~finally:(fun () -> Printexc.record_backtrace recording)
  @@ fun () ->
  match f () with
  | _ -> "no exception"
  | exception _ -> (
      let bt = Printexc.get_raw_backtrace () in
      match Printexc.backtrace_slots bt with
      | None | Some [||] -> "no backtrace"
      | Some slots -> (
          match Printexc.Slot.location slots.(0) with
          | Some l -> Filename.basename l.filename
          | None -> "no location"))

(* Witnesses and indices *)

let pp_ints ppf a =
  Format.fprintf ppf "[%s]"
    (String.concat "; " (Array.to_list (Array.map string_of_int a)))

let index s k =
  let idx = Array.make (Array.length s) 0 and k = ref k in
  for a = Array.length s - 1 downto 0 do
    idx.(a) <- !k mod s.(a);
    k := !k / s.(a)
  done;
  idx

let placement () =
  Windtrap.Testable.make ~pp:Nx.Placement.pp ~equal:Nx.Placement.equal

(* Remedies *)

(* [m]'s text between [left] and the next [right] past it, and the rest. *)
let between m ~from left right =
  let find sub i =
    let n = String.length sub and l = String.length m in
    let rec go i =
      if i + n > l then None
      else if String.sub m i n = sub then Some i
      else go (i + 1)
    in
    go i
  in
  match find left from with
  | None -> None
  | Some i -> (
      let start = i + String.length left in
      match find right start with
      | None -> None
      | Some j -> Some (String.sub m start (j - start), j))

(* How a remedy writes the argument [name]: an operand by its letter. *)
let written name =
  match Scanf.sscanf_opt name "operand %d%!" Fun.id with
  | None -> name
  | Some 0 -> "x"
  | Some 1 -> "y"
  | Some 2 -> "z"
  | Some k -> Printf.sprintf "x%d" k

let remedied ~by ~candidates args run =
  let at = ref args in
  let tried = ref [] in
  let fmt p = Format.asprintf "%a" Nx.Placement.pp p in
  let rec go () =
    let get name = List.assoc name !at in
    match run get with
    | y -> y
    | exception (Invalid_argument m as e) -> (
        let prefix = by ^ ": " in
        let parsed =
          if not (String.starts_with ~prefix m) then None
          else
            let from = String.length prefix in
            match between m ~from "" " lies at " with
            | None -> None
            | Some (name, i) -> (
                match
                  ( between m ~from:i " lies at " " and is read at ",
                    (* The placing function is [Nx.place] or another
                       library's, as [Nx_quant.place]. *)
                    between m ~from:i " and is read at " "; Nx" )
                with
                | Some (p, _), Some (q, _)
                  when String.ends_with ~suffix:(") " ^ written name) m ->
                    Some (name, p, q)
                | _ -> None)
        in
        match parsed with
        | None -> raise e
        | Some (name, p, q) ->
            let fail what = Windtrap.failf "%s, in %S" what m in
            if not (List.mem_assoc name args) then fail "not an argument";
            if p <> fmt (get name) then fail "not where it lies";
            if List.mem (name, q) !tried then fail "a refusal repeated";
            tried := (name, q) :: !tried;
            let read =
              match List.find_opt (fun c -> fmt c = q) (candidates name) with
              | Some c when q <> p -> c
              | Some _ | None -> fail "no other placement reads so"
            in
            at := (name, read) :: List.remove_assoc name !at;
            go ())
  in
  go ()

let same_float a b =
  (Float.is_nan a && Float.is_nan b)
  || Int64.equal (Int64.bits_of_float a) (Int64.bits_of_float b)

let same (type v s) (dt : (v, s) Nx_array.Dtype.t) (a : v) (b : v) =
  match Nx_array.Dtype.kind dt with
  | Float -> same_float a b
  | Complex -> same_float a.Complex.re b.Complex.re && same_float a.im b.im
  | Signed | Unsigned | Boolean -> a = b

let elements dt =
  Windtrap.Testable.make
    ~pp:(fun ppf l ->
      Format.fprintf ppf "[@[%a@]]"
        (Format.pp_print_list
           ~pp_sep:(fun ppf () -> Format.fprintf ppf ";@ ")
           (Nx_array.Dtype.pp_value dt))
        l)
    ~equal:(fun a b ->
      List.length a = List.length b && List.for_all2 (same dt) a b)

let equal_elements dt a b =
  Windtrap.equal (elements dt) (Array.to_list a) (Array.to_list b)

(* Bits to place *)

module A = Nx_array
module D = Nx_array.Dtype
module M = Nx_array.Move

type bits = Bits : ('v, 's) A.t -> bits

let wide = List.filter (fun (D.Any dt) -> D.bits dt >= 8) D.all

(* A fresh host array of [dt] of shape [s] over [bytes], [Dtype.bytes] of
   one element per index of [s]: the bytes as uint8 elements, widened. *)
let over_bytes dt s bytes =
  let w = D.bits dt / 8 in
  let shape = if w = 1 then s else Array.append s [| w |] in
  let u = A.of_array D.Uint8 (Iarray.of_array shape) bytes in
  Option.get (A.bitcast dt u)

(* A bool's byte holds 0 or 1. *)
let drawn (type v s) (dt : (v, s) D.t) s : (v, s, Nx.host) Nx.t Windtrap.Gen.t =
  let open Windtrap.Gen in
  let n = Array.fold_left ( * ) 1 s in
  let+ data = string_of ~size:(constant (D.bytes dt n)) char in
  let data =
    match dt with
    | D.Bool -> String.map (fun c -> Char.chr (Char.code c land 1)) data
    | _ -> data
  in
  Nx.Repr.of_array Nx.Host.v
    (A.v dt
       (A.Layout.contiguous (Iarray.of_array s))
       (Rig.Buffer.of_string (if data = "" then "\000" else data)))

type view = Plain | Transposed | Flipped | Strided | Broadcast | Windowed

let pp_view ppf v =
  Format.pp_print_string ppf
    (match v with
    | Plain -> "plain"
    | Transposed -> "transposed"
    | Flipped -> "flipped"
    | Strided -> "strided"
    | Broadcast -> "broadcast"
    | Windowed -> "windowed")

(* The base shape whose view [v] has shape [[r; c]], and the view. *)
let view_of v r c =
  let range start count step = { M.start; count; step } in
  match v with
  | Plain -> ([| r; c |], None)
  | Transposed -> ([| c; r |], Some (M.Permute [| 1; 0 |]))
  | Flipped ->
      let back d = range (d - 1) d (-1) in
      ([| r; c |], Some (M.Slice [| back r; back c |]))
  | Strided ->
      ([| r; (2 * c) + 1 |], Some (M.Slice [| range 0 r 1; range 1 c 2 |]))
  | Broadcast -> ([| 1; c |], Some (M.Broadcast [| r; c |]))
  | Windowed when c = 0 -> ([| r; c |], None)
  | Windowed ->
      ( [| r + c - 1 |],
        Some (M.Window [| { M.axis = 0; size = c; step = 1; dilation = 1 } |]) )

let extent = Windtrap.Gen.of_list [ 0; 1; 2; 3; 5 ]

(* Arrays of [dtypes], of shape [[r; c]] drawn from [shapes], in every
   view. *)
let drawn_bits dtypes shapes =
  let open Windtrap.Gen in
  let* (D.Any dt) = of_list ~pp:(fun ppf (D.Any dt) -> D.pp ppf dt) dtypes in
  let* v =
    of_list ~pp:pp_view
      [ Plain; Transposed; Flipped; Strided; Broadcast; Windowed ]
  in
  let* r, c = shapes in
  let s, m = view_of v r c in
  let n = Array.fold_left ( * ) 1 s * (D.bits dt / 8) in
  (* The bytes come from a drawn seed, so that drawing and shrinking a large
     array costs one draw. *)
  let+ seed = int in
  let rs = Random.State.make [| seed |] in
  let a = over_bytes dt s (Array.init n (fun _ -> Random.State.int rs 256)) in
  let a = match m with None -> a | Some m -> Option.get (A.move m a) in
  Bits a

let pp_bits ppf (Bits a) =
  Format.fprintf ppf "%a %a" D.pp (A.dtype a) A.Layout.pp (A.layout a)

(* The large shape, 64 KiB or more at 4 bytes an element. *)
let large = Windtrap.Gen.constant ((128, 130) : int * int)

let bits =
  Windtrap.Gen.(
    (* Independent extents alone give a singleton only once in 25 small shapes.
       Read laws need one even on a short run. *)
    let shapes =
      frequency [ (5, pair extent extent); (1, constant (1, 1)); (2, large) ]
    in
    with_pp pp_bits (drawn_bits wide shapes))

let large_bits =
  let at_least_4 (D.Any dt) = D.bits dt >= 32 in
  Windtrap.Gen.with_pp pp_bits (drawn_bits (List.filter at_least_4 wide) large)

let bytes (type v s) (a : (v, s) A.t) =
  let c = A.copy a in
  let u = Option.get (A.bitcast D.Uint8 c) in
  A.to_array u

(* Laid-out values *)

type layout =
  | C_order
  | At_offset
  | Reversed
  | Axes_reversed
  | Every_other
  | One_broadcast

let pp_layout ppf l =
  Format.pp_print_string ppf
    (match l with
    | C_order -> "C order"
    | At_offset -> "C order at an offset"
    | Reversed -> "reversed"
    | Axes_reversed -> "axes reversed"
    | Every_other -> "every other"
    | One_broadcast -> "one broadcast")

let layouts =
  Windtrap.Gen.of_list ~pp:pp_layout
    [ C_order; At_offset; Reversed; Axes_reversed; Every_other; One_broadcast ]

let position s idx =
  let k = ref 0 in
  Array.iteri (fun a i -> k := (!k * s.(a)) + i) idx;
  !k

(* [data] of shape [s] in C order, as an array laid out as [l]: a base array and
   the movement that makes the view of it. *)
let laid_array (type v s) l (dt : (v, s) D.t) s (data : v array) : (v, s) A.t =
  let r = Array.length s and n = Array.length data in
  let base shape d = A.of_array dt (Iarray.of_array shape) d in
  let view m a = Option.get (A.move m a) in
  let range start count step = { M.start; count; step } in
  match l with
  | _ when n = 0 -> base s data
  | C_order -> base s data
  | At_offset ->
      let flat = base [| n + 1 |] (Array.append [| data.(0) |] data) in
      view
        (M.Reshape (Iarray.of_array s))
        (view (M.Slice [| range 1 n 1 |]) flat)
  | Reversed ->
      let back d = range (d - 1) d (-1) in
      let reversed = Array.init n (fun k -> data.(n - 1 - k)) in
      view (M.Slice (Iarray.of_array (Array.map back s))) (base s reversed)
  | Axes_reversed ->
      let rev = Array.init r (fun i -> r - 1 - i) in
      let t = Array.map (fun a -> s.(a)) rev in
      let at k = data.(position s (Array.map (fun a -> (index t k).(a)) rev)) in
      view (M.Permute (Iarray.of_array rev)) (base t (Array.init n at))
  | Every_other when r = 0 -> base s data
  | Every_other ->
      let d = s.(r - 1) in
      let wide = Array.copy s in
      wide.(r - 1) <- (2 * d) + 1;
      let at k =
        let i = index wide k in
        let j = i.(r - 1) in
        if j mod 2 = 1 then begin
          i.(r - 1) <- j / 2;
          data.(position s i)
        end
        else data.(0)
      in
      let ranges =
        Array.mapi (fun a e -> if a = r - 1 then range 1 d 2 else range 0 e 1) s
      in
      view
        (M.Slice (Iarray.of_array ranges))
        (base wide (Array.init (Array.fold_left ( * ) 1 wide) at))
  | One_broadcast ->
      view (M.Broadcast (Iarray.of_array s)) (base [||] [| data.(0) |])

let laid l dt s data =
  if Array.length data <> Array.fold_left ( * ) 1 s then
    invalid_arg "Nx_support.laid: data and shape differ in length";
  let a = laid_array l dt s data in
  let reads =
    match l with
    | One_broadcast when Array.length data > 0 ->
        Array.map (fun _ -> data.(0)) data
    | _ -> data
  in
  (Nx.Repr.of_array Nx.Host.v a, reads)

(* Distances in floats *)

let gap = Nx_array_support.gap
let complex_gap = Nx_array_support.complex_gap

let ulps (type s) (dt : (float, s) D.t) r v =
  let rank_of =
    match dt with
    | D.Float32 ->
        fun x ->
          Nx_array_support.float_rank ~width:32
            (Int64.logand (Int64.of_int32 (Int32.bits_of_float x)) 0xffff_ffffL)
    | D.Float64 ->
        fun x -> Nx_array_support.float_rank ~width:64 (Int64.bits_of_float x)
    | _ -> invalid_arg ("Nx_support.ulps: " ^ D.name dt)
  in
  if Float.is_nan r || Float.is_nan v then
    if Float.is_nan r && Float.is_nan v then 0. else Float.infinity
  else
    let a = rank_of r and b = rank_of v in
    (* Ranks of one sign subtract exactly; of two, their difference can pass
       [max_int], and its float, exact below [2^53], is the count. *)
    let nonnegative x = Int64.compare x 0L >= 0 in
    if nonnegative a = nonnegative b then
      Int64.to_float (Int64.abs (Int64.sub a b))
    else Float.abs (Int64.to_float a -. Int64.to_float b)

let ulp (type s) (dt : (float, s) D.t) x =
  let f = D.float_format dt in
  let emin = snd (Float.frexp f.min_normal) - 1 in
  let _, e = Float.frexp x in
  let e = if x = 0. then emin else Int.max (e - 1) emin in
  Float.ldexp 1. (e - f.fraction_bits)

(* Goldens *)

type row = { args : float array; value : float; overflow : bool; extra : float }

(* A golden's first line past its comments names its columns: the dtype, the
   arguments, [f] and maybe one more. *)
let parse_golden (type s) file lines (dt : (float, s) D.t) =
  let short =
    match dt with
    | D.Float32 -> "f32"
    | D.Float64 -> "f64"
    | _ -> invalid_arg ("Nx_support.golden: " ^ D.name dt)
  in
  let table l = l <> "" && not (String.starts_with ~prefix:"#" l) in
  let header, lines =
    match List.filter table lines with
    | [] -> failwith (file ^ ": no header")
    | header :: lines -> (header, lines)
  in
  let columns = String.split_on_char '\t' header in
  let extra = List.nth columns (List.length columns - 1) <> "f" in
  let n = List.length columns - if extra then 3 else 2 in
  let cell = function
    | "overflow" -> Float.infinity
    | "-overflow" -> Float.neg_infinity
    | c -> float_of_string c
  in
  let row line =
    match String.split_on_char '\t' line with
    | d :: cells when d = short ->
        let cells = Array.of_list cells in
        let overflow =
          match cells.(n) with "overflow" | "-overflow" -> true | _ -> false
        in
        let cells = Array.map cell cells in
        Some
          {
            args = Array.sub cells 0 n;
            value = cells.(n);
            overflow;
            extra = (if extra then cells.(n + 1) else Float.nan);
          }
    | _ -> None
  in
  match List.filter_map row lines with
  | [] -> failwith (Printf.sprintf "%s: no %s row" file short)
  | rows -> rows

let read_golden file dt =
  let path = Filename.concat (Filename.dirname Sys.executable_name) file in
  parse_golden file (In_channel.with_open_bin path In_channel.input_lines) dt

let golden name dt =
  if name = "log10" then
    parse_golden "log10.golden" (String.split_on_char '\n' Log10_golden.text) dt
  else read_golden (Filename.concat "golden/special" (name ^ ".golden")) dt
