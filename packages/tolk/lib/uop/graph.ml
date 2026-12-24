let strf = Printf.sprintf
let fail fmt = Printf.ksprintf failwith fmt

(* Values *)

(* A value of the format: what an argument or a tag is written as. *)
type value =
  | None_
  | Bool of bool
  | Int of Bigint.t
  | Float of float
  | Invalid
  | Str of string
  | Bytes of string
  | Name of string * string  (** A prefix and a name: [dtypes] and [half]. *)
  | Node of Ops.t
  | Tuple of value list
  | Record of string * (string * value) list

let rec equal_value v0 v1 =
  match (v0, v1) with
  | Float f0, Float f1 ->
      Int64.equal (Int64.bits_of_float f0) (Int64.bits_of_float f1)
  | Node u0, Node u1 -> Ops.equal u0 u1
  | Tuple l0, Tuple l1 -> List.equal equal_value l0 l1
  | Record (n0, f0), Record (n1, f1) ->
      String.equal n0 n1
      && List.equal
           (fun (k0, v0) (k1, v1) -> String.equal k0 k1 && equal_value v0 v1)
           f0 f1
  | Int z0, Int z1 -> Bigint.equal z0 z1
  | None_, None_ | Invalid, Invalid -> true
  | Bool b0, Bool b1 -> Bool.equal b0 b1
  | Str s0, Str s1 | Bytes s0, Bytes s1 -> String.equal s0 s1
  | Name (p0, n0), Name (p1, n1) -> String.equal p0 p1 && String.equal n0 n1
  | _ -> false

let kind = function
  | None_ -> "None"
  | Bool _ -> "a boolean"
  | Int _ -> "an integer"
  | Float _ -> "a float"
  | Invalid -> "Invalid"
  | Str _ -> "a string"
  | Bytes _ -> "bytes"
  | Name (p, n) -> p ^ "." ^ n
  | Node _ -> "a node"
  | Tuple _ -> "a tuple"
  | Record (n, _) -> "a " ^ n

let expected what v = fail "expected %s, found %s" what (kind v)

(* Printing *)

(* Writes [s] to [b] between quotes, escaping quotes, backslashes and
   characters outside printable ASCII. *)
let add_quoted b s =
  Buffer.add_char b '"';
  let escape = function
    | ('"' | '\\') as c ->
        Buffer.add_char b '\\';
        Buffer.add_char b c
    | '\n' -> Buffer.add_string b "\\n"
    | '\t' -> Buffer.add_string b "\\t"
    | ' ' .. '~' as c -> Buffer.add_char b c
    | c -> Buffer.add_string b (strf "\\x%02x" (Char.code c))
  in
  String.iter escape s;
  Buffer.add_char b '"'

(* Writes each of [l] to [b] with [add], separated by commas. *)
let add_list b add l =
  List.iteri
    (fun i x ->
      if i > 0 then Buffer.add_string b ", ";
      add x)
    l

(* Writes [v] to [b], each node as its index. *)
let rec add_value b index = function
  | None_ -> Buffer.add_string b "None"
  | Bool x -> Buffer.add_string b (if x then "True" else "False")
  | Int z -> Buffer.add_string b (Bigint.to_string z)
  | Float f
    when Float.is_nan f
         && not (Int64.equal (Int64.bits_of_float f) 0x7FF8_0000_0000_0000L) ->
      Buffer.add_string b (strf "nan(0x%016Lx)" (Int64.bits_of_float f))
  | Float f ->
      Buffer.add_string b (Format.asprintf "%a" Dtype.pp_const (`Float f))
  | Invalid -> Buffer.add_string b "Invalid"
  | Str s -> add_quoted b s
  | Bytes s ->
      Buffer.add_char b 'b';
      add_quoted b s
  | Name (p, n) ->
      Buffer.add_string b p;
      Buffer.add_char b '.';
      Buffer.add_string b n
  | Node u ->
      Buffer.add_char b '%';
      Buffer.add_string b (string_of_int (index u))
  | Tuple [ v ] ->
      Buffer.add_char b '(';
      add_value b index v;
      Buffer.add_string b ",)"
  | Tuple l ->
      Buffer.add_char b '(';
      add_list b (add_value b index) l;
      Buffer.add_char b ')'
  | Record (n, fields) ->
      let add_field (k, v) =
        Buffer.add_string b k;
        Buffer.add_char b '=';
        add_value b index v
      in
      Buffer.add_string b n;
      Buffer.add_char b '(';
      add_list b add_field fields;
      Buffer.add_char b ')'

(* Parsing *)

(* A cursor over [text] from [pos] up to [stop], one line of a graph: lines are
   read in place, without copying them out of the text. *)
type cursor = { text : string; mutable pos : int; stop : int }

(* The character at the cursor, or ['\000'] past its end: the format writes
   none ([add_quoted] escapes it), so no value reads it as its own. *)
let peek c = if c.pos < c.stop then String.unsafe_get c.text c.pos else '\000'
let advance c = c.pos <- c.pos + 1

(* Whether [text] holds [s]'s characters from [i] on at [pos + i]. *)
let rec same text pos s i =
  i >= String.length s
  || (String.unsafe_get text (pos + i) = s.[i] && same text pos s (i + 1))

(* Whether the text at the cursor starts with [s]. *)
let at c s = c.pos + String.length s <= c.stop && same c.text c.pos s 0

let expect c s =
  if at c s then c.pos <- c.pos + String.length s
  else fail "expected %S at column %d" s (c.pos + 1)

(* The characters at the cursor that [ok] accepts. [ok] rejects ['\000'], which
   [peek] gives past the end. *)
let take_while c ok =
  let start = c.pos in
  while ok (peek c) do
    advance c
  done;
  String.sub c.text start (c.pos - start)

let is_digit = function '0' .. '9' -> true | _ -> false

let is_ident = function
  | 'a' .. 'z' | 'A' .. 'Z' | '0' .. '9' | '_' -> true
  | _ -> false

(* The natural number written at the cursor in decimal, of at most 18 digits,
   which an [int] holds. *)
let natural c =
  let start = c.pos and n = ref 0 in
  while is_digit (peek c) do
    n := (!n * 10) + Char.code (peek c) - Char.code '0';
    advance c
  done;
  if c.pos = start || c.pos - start > 18 then
    fail "expected a number at column %d" (start + 1);
  !n

(* The string written at the cursor between quotes, its escapes undone. *)
let string c =
  expect c "\"";
  let b = Buffer.create 16 in
  let rec loop () =
    if c.pos >= c.stop then fail "unterminated string";
    match peek c with
    | '"' -> advance c
    | '\\' ->
        advance c;
        (match peek c with
        | ('"' | '\\') as ch -> Buffer.add_char b ch
        | 'n' -> Buffer.add_char b '\n'
        | 't' -> Buffer.add_char b '\t'
        | 'x' when c.pos + 2 < c.stop -> (
            let hex = String.sub c.text (c.pos + 1) 2 in
            match int_of_string_opt ("0x" ^ hex) with
            | Some n ->
                Buffer.add_char b (Char.chr n);
                c.pos <- c.pos + 2
            | None -> fail "bad escape \\x%s" hex)
        | _ -> fail "bad escape at column %d" (c.pos + 1));
        advance c;
        loop ()
    | ch ->
        Buffer.add_char b ch;
        advance c;
        loop ()
  in
  loop ();
  Buffer.contents b

(* The number written at the cursor: a float if it holds a point, an exponent,
   [inf] or [nan], else an integer of any size. *)
let number c =
  let sign =
    if peek c = '-' then (
      advance c;
      "-")
    else ""
  in
  let numeric = function
    | '0' .. '9' | '.' | 'e' | 'E' | '+' | '-' -> true
    | _ -> false
  in
  let digits =
    match take_while c numeric with "" -> take_while c is_ident | d -> d
  in
  let text = sign ^ digits in
  if
    String.exists
      (function '.' | 'e' | 'E' | 'i' | 'n' -> true | _ -> false)
      digits
  then
    match float_of_string_opt text with
    | Some f -> Float f
    | None -> fail "bad number %s" text
  else
    match Bigint.of_string text with
    | z -> Int z
    | exception Invalid_argument _ -> fail "bad number %s" text

(* [items ~close c item] reads the items of a list separated by commas, after
   its opening bracket, up to and including [close]. *)
let rec items ~close c item =
  if peek c = close then (
    advance c;
    [])
  else
    let x = item c in
    match peek c with
    | ch when ch = close ->
        advance c;
        [ x ]
    | ',' ->
        advance c;
        if peek c = ' ' then advance c;
        x :: items ~close c item
    | _ -> fail "expected ',' or '%c' at column %d" close (c.pos + 1)

let rec parse nodes c =
  match peek c with
  | '"' -> Str (string c)
  | '%' ->
      advance c;
      Node (nodes (natural c))
  | '(' ->
      advance c;
      Tuple (items ~close:')' c (parse nodes))
  | '-' | '0' .. '9' -> number c
  | 'b' when at c "b\"" ->
      advance c;
      Bytes (string c)
  | 'a' .. 'z' | 'A' .. 'Z' -> (
      let id = take_while c is_ident in
      match (id, peek c) with
      | "None", _ -> None_
      | "True", _ -> Bool true
      | "False", _ -> Bool false
      | "Invalid", _ -> Invalid
      | "nan", '(' ->
          advance c;
          let bits = take_while c is_ident in
          expect c ")";
          Float (Int64.float_of_bits (Int64.of_string bits))
      | ("inf" | "nan"), _ -> Float (float_of_string id)
      | _, '.' ->
          advance c;
          Name (id, take_while c is_ident)
      | _, '(' ->
          advance c;
          let field c =
            let k = take_while c is_ident in
            expect c "=";
            (k, parse nodes c)
          in
          Record (id, items ~close:')' c field)
      | _ -> fail "unknown name %s" id)
  | _ -> fail "expected a value at column %d" (c.pos + 1)

(* Codecs *)

(* A codec writes an OCaml value as a value of the format and reads it back. *)
type 'a codec = { write : 'a -> value; read : value -> 'a }

let int =
  let read = function
    | Int z when Bigint.fits_int z -> Bigint.to_int z
    | v -> expected "an integer" v
  in
  { write = (fun n -> Int (Bigint.of_int n)); read }

let bool =
  {
    write = (fun b -> Bool b);
    read = (function Bool b -> b | v -> expected "a boolean" v);
  }

let str =
  {
    write = (fun s -> Str s);
    read = (function Str s -> s | v -> expected "a string" v);
  }

let bytes =
  {
    write = (fun s -> Bytes s);
    read = (function Bytes s -> s | v -> expected "bytes" v);
  }

let node =
  {
    write = (fun u -> Node u);
    read = (function Node u -> u | v -> expected "a node" v);
  }

let list c =
  let read = function
    | Tuple l -> List.map c.read l
    | v -> expected "a tuple" v
  in
  { write = (fun l -> Tuple (List.map c.write l)); read }

let pair c0 c1 =
  let read = function
    | Tuple [ a; b ] -> (c0.read a, c1.read b)
    | v -> expected "a pair" v
  in
  { write = (fun (a, b) -> Tuple [ c0.write a; c1.write b ]); read }

let triple c0 c1 c2 =
  let read = function
    | Tuple [ a; b; c ] -> (c0.read a, c1.read b, c2.read c)
    | v -> expected "a triple" v
  in
  {
    write = (fun (a, b, c) -> Tuple [ c0.write a; c1.write b; c2.write c ]);
    read;
  }

let option c =
  let read = function None_ -> None | v -> Some (c.read v) in
  { write = (function None -> None_ | Some x -> c.write x); read }

(* [map c ~into ~from] writes [x] as [c] writes [from x], and reads [into] of
   what [c] reads. *)
let map c ~into ~from =
  { write = (fun x -> c.write (from x)); read = (fun v -> into (c.read v)) }

(* A name written after its prefix, such as [dtypes.f16], [name] giving the
   part after it, and read back with [of_string]. *)
let named prefix name of_string =
  let write x = Name (prefix, name x) in
  let read = function
    | Name (p, n) when String.equal p prefix -> (
        match of_string n with Ok x -> x | Error e -> failwith e)
    | v -> expected (prefix ^ ".<NAME>") v
  in
  { write; read }

let dtype = named "dtypes" Dtype.name Dtype.of_string
let op = named "Ops" Op.name Op.of_string

let axis_type = named "AxisType" Ops.Axis_type.name Ops.Axis_type.of_string

(* A range's argument is written as its axis type followed by its identity. *)
let range_arg : (Ops.Axis_type.t * int list) codec =
  let write (t, ids) = Tuple (axis_type.write t :: List.map int.write ids) in
  let read = function
    | Tuple (t :: ids) -> (axis_type.read t, List.map int.read ids)
    | v -> expected "a range" v
  in
  { write; read }

let addr_space =
  named "AddrSpace" Dtype.addr_space_name Dtype.addr_space_of_string

let dvalue : Dtype.value codec =
  let read = function
    | Bool b -> `Bool b
    | Int z -> `Int z
    | Float f -> `Float f
    | v -> expected "a constant" v
  in
  {
    write =
      (function `Bool b -> Bool b | `Int z -> Int z | `Float f -> Float f);
    read;
  }

let const : Dtype.const codec =
  let read = function
    | Invalid -> `Invalid
    | v -> (dvalue.read v :> Dtype.const)
  in
  {
    write =
      (function `Invalid -> Invalid | #Dtype.value as v -> dvalue.write v);
    read;
  }

let device : Ops.device codec =
  let read = function Str s -> s | v -> expected "a device" v in
  { write = (fun s -> Str s); read }

let sint =
  let read = function Node u -> Ops.Sym u | v -> Ops.Int (int.read v) in
  { write = (function Ops.Int n -> int.write n | Sym u -> Node u); read }

(* Records *)

(* A record is described once, field by field in declaration order, and the
   description both writes and reads it. A field with a default is left out when
   it holds it. *)
type ('r, 'dec) fields = {
  name : string;
  names : string list;
  read_fields : (string -> value option) -> 'dec;
  write_fields : ('r -> (string * value) option) list;
}

let record name dec =
  { name; names = []; read_fields = (fun _ -> dec); write_fields = [] }

let field k ?default c get r =
  let read lookup =
    let dec = r.read_fields lookup in
    match (lookup k, default) with
    | Some v, _ -> dec (c.read v)
    | None, Some d -> dec d
    | None, None -> fail "%s needs its field %s" r.name k
  in
  let write x =
    let v = c.write (get x) in
    match default with
    | Some d when equal_value v (c.write d) -> None
    | _ -> Some (k, v)
  in
  {
    r with
    names = k :: r.names;
    read_fields = read;
    write_fields = write :: r.write_fields;
  }

let finish r =
  let write x =
    Record (r.name, List.filter_map (fun w -> w x) (List.rev r.write_fields))
  in
  let read = function
    | Record (n, fs) when String.equal n r.name ->
        let check (k, _) =
          if not (List.mem k r.names) then fail "%s has no field %s" r.name k
        in
        List.iter check fs;
        r.read_fields (fun k -> List.assoc_opt k fs)
    | v -> expected ("a " ^ r.name) v
  in
  { write; read }

(* Arguments *)

let param_arg : Ops.param_arg codec =
  let make slot dtype vmin_vmax name addrspace device volatile bound phase align
      : Ops.param_arg =
    {
      slot;
      dtype;
      vmin_vmax;
      name;
      addrspace;
      device;
      volatile;
      bound;
      phase;
      align;
    }
  in
  let get (f : Ops.param_arg -> _) = f in
  record "ParamArg" make
  |> field "slot" int (get (fun p -> p.slot))
  |> field "dtype" dtype (get (fun p -> p.dtype))
  |> field "vmin_vmax" ~default:None
       (option (pair dvalue dvalue))
       (get (fun p -> p.vmin_vmax))
  |> field "name" ~default:None (option str) (get (fun p -> p.name))
  |> field "addrspace" ~default:Dtype.Global addr_space
       (get (fun p -> p.addrspace))
  |> field "device" ~default:None (option device) (get (fun p -> p.device))
  |> field "volatile" ~default:false bool (get (fun p -> p.volatile))
  |> field "val" ~default:None (option dvalue) (get (fun p -> p.bound))
  |> field "phase" ~default:0 int (get (fun p -> p.phase))
  |> field "align" ~default:16 int (get (fun p -> p.align))
  |> finish

(* An optimisation is written with its operation, its axis and an argument whose
   shape depends on the operation. A split's target is written as the axis type
   of the axis it makes. *)
let opt : Opt.t codec =
  let ints = list int in
  let target =
    let from : Opt.target -> Ops.Axis_type.t = function
      | Global -> Global
      | Upcast -> Upcast
      | Local -> Local
    in
    let into : Ops.Axis_type.t -> Opt.target = function
      | Global -> Global
      | Upcast -> Upcast
      | Local -> Local
      | t ->
          fail "a split cannot make an axis of type %s"
            (Format.asprintf "%a" Ops.Axis_type.pp t)
    in
    map axis_type ~into ~from
  in
  let write (o : Opt.t) =
    let name, axis, arg =
      match o with
      | Tc t -> ("TC", t.axis, ints.write [ t.tc_select; t.tc_opt; t.use_tc ])
      | Split s ->
          let top = if s.top then [ Bool true ] else [] in
          ( "SPLIT",
            s.axis,
            Tuple (int.write s.amount :: target.write s.target :: top) )
      | Padto p -> ("PADTO", p.axis, int.write p.amount)
      | Swap s -> ("SWAP", s.axis, int.write s.with_axis)
    in
    Record
      ( "Opt",
        [
          ("op", Name ("OptOps", name)); ("axis", int.write axis); ("arg", arg);
        ] )
  in
  let split_opt axis amount t top : Opt.t =
    Split { axis; amount = int.read amount; target = target.read t; top }
  in
  let read v : Opt.t =
    match v with
    | Record
        ("Opt", [ ("op", Name ("OptOps", name)); ("axis", axis); ("arg", arg) ])
      -> (
        let axis = int.read axis in
        match (name, arg) with
        | "TC", Tuple [ s; o; u ] ->
            Tc
              {
                axis;
                tc_select = int.read s;
                tc_opt = int.read o;
                use_tc = int.read u;
              }
        | "SPLIT", Tuple [ amount; t ] -> split_opt axis amount t false
        | "SPLIT", Tuple [ amount; t; top ] ->
            split_opt axis amount t (bool.read top)
        | "PADTO", amount -> Padto { axis; amount = int.read amount }
        | "SWAP", other -> Swap { axis; with_axis = int.read other }
        | _ -> expected "an optimisation" v)
    | v -> expected "an Opt" v
  in
  { write; read }

let estimates : Ops.estimates codec =
  let make ops lds mem : Ops.estimates = { ops; lds; mem } in
  let get (f : Ops.estimates -> _) = f in
  record "Estimates" make
  |> field "ops" ~default:(Ops.Int 0) sint (get (fun e -> e.ops))
  |> field "lds" ~default:(Ops.Int 0) sint (get (fun e -> e.lds))
  |> field "mem" ~default:(Ops.Int 0) sint (get (fun e -> e.mem))
  |> finish

(* A split kernel's range is written as its iterations and bounds. *)
let split : Ops.split codec =
  map (triple sint int int)
    ~into:(fun (iterations, lo, hi) : Ops.split -> { iterations; lo; hi })
    ~from:(fun (s : Ops.split) -> (s.iterations, s.lo, s.hi))

let kernel_info : Ops.kernel_info codec =
  let make name applied_opts opts_to_apply estimates beam optimized kernel split
      row : Ops.kernel_info =
    {
      name;
      applied_opts;
      opts_to_apply;
      estimates;
      beam;
      optimized;
      kernel;
      split;
      row;
    }
  in
  let get (f : Ops.kernel_info -> _) = f in
  record "KernelInfo" make
  |> field "name" ~default:"test" str (get (fun k -> k.name))
  |> field "applied_opts" ~default:[] (list opt) (get (fun k -> k.applied_opts))
  |> field "opts_to_apply" ~default:None
       (option (list opt))
       (get (fun k -> k.opts_to_apply))
  |> field "estimates" ~default:None (option estimates)
       (get (fun k -> k.estimates))
  |> field "beam" ~default:0 int (get (fun k -> k.beam))
  |> field "optimized" ~default:false bool (get (fun k -> k.optimized))
  |> field "kernel" ~default:true bool (get (fun k -> k.kernel))
  |> field "split" ~default:None (option split) (get (fun k -> k.split))
  |> field "row" ~default:false bool (get (fun k -> k.row))
  |> finish

let target : Helpers.Target.t codec =
  let make device renderer arch interface indices props : Helpers.Target.t =
    { device; renderer; arch; interface; indices; props }
  in
  let get (f : Helpers.Target.t -> _) = f in
  record "Target" make
  |> field "device" ~default:"" str (get (fun t -> t.device))
  |> field "renderer" ~default:"" str (get (fun t -> t.renderer))
  |> field "arch" ~default:"" str (get (fun t -> t.arch))
  |> field "interface" ~default:"" str (get (fun t -> t.interface))
  |> field "indices" ~default:"" str (get (fun t -> t.indices))
  |> field "props" ~default:"" str (get (fun t -> t.props))
  |> finish

let program_info : Ops.program_info codec =
  let make global_size local_size params globals outs ins target :
      Ops.program_info =
    { global_size; local_size; params; globals; outs; ins; target }
  in
  let get (f : Ops.program_info -> _) = f in
  let size = [ Ops.Int 1; Int 1; Int 1 ] in
  record "ProgramInfo" make
  |> field "global_size" ~default:size (list sint)
       (get (fun p -> p.global_size))
  |> field "local_size" ~default:size (list sint) (get (fun p -> p.local_size))
  |> field "params" ~default:[] (list node) (get (fun p -> p.params))
  |> field "globals" ~default:[] (list int) (get (fun p -> p.globals))
  |> field "outs" ~default:[] (list int) (get (fun p -> p.outs))
  |> field "ins" ~default:[] (list int) (get (fun p -> p.ins))
  |> field "target" ~default:Helpers.Target.empty target
       (get (fun p -> p.target))
  |> finish

let stage_opts : Ops.stage_opts codec =
  let make device addrspace removable broadcast : Ops.stage_opts =
    let keep : Ops.keep =
      match (removable, broadcast) with
      | false, false -> Whole
      | false, true -> fail "a broadcast stage is removable"
      | true, true -> Broadcast
      | true, false -> Removable
    in
    { device; addrspace; keep }
  in
  let get (f : Ops.stage_opts -> _) = f in
  record "StageOpts" make
  |> field "device" (option device) (get (fun s -> s.device))
  |> field "addrspace" ~default:Dtype.Global addr_space
       (get (fun s -> s.addrspace))
  |> field "removable" ~default:false bool
       (get (fun s -> s.keep = Removable || s.keep = Broadcast))
  |> field "broadcast" ~default:false bool (get (fun s -> s.keep = Broadcast))
  |> finish

(* A call that precompiles its backward pass differentiates, which tolk does
   not, so the field is written and read only as its default. *)
let call_info : Ops.call_info codec =
  let make precompile () inline makes frees write : Ops.call_info =
    { precompile; inline; makes; frees; write }
  in
  let get (f : Ops.call_info -> _) = f in
  let no_backward =
    let read = function
      | Bool false -> ()
      | _ -> failwith "a call that precompiles its backward pass differentiates"
    in
    { write = (fun () -> Bool false); read }
  in
  record "CallInfo" make
  |> field "precompile" ~default:false bool (get (fun c -> c.precompile))
  |> field "precompile_backward" ~default:() no_backward (fun _ -> ())
  |> field "inline" ~default:false bool (get (fun c -> c.inline))
  |> field "makes" ~default:[] (list int) (get (fun c -> c.makes))
  |> field "frees" ~default:[] (list int) (get (fun c -> c.frees))
  |> field "write" ~default:[] (list (pair int int)) (get (fun c -> c.write))
  |> finish

let native : Ops.native codec =
  let make code fmt ins writes : Ops.native =
    let code : Ops.code =
      match (code, fmt, ins) with
      | None, _, false -> Address
      | Some code, true, false -> Format code
      | Some code, false, true -> Instruction code
      | Some code, false, false -> Symbol code
      | None, _, true | Some _, true, true ->
          fail "an instruction is a name of its own"
    in
    { code; writes }
  in
  let code (n : Ops.native) =
    match n.code with
    | Symbol c | Instruction c | Format c -> Some c
    | Address -> None
  in
  let fmt (n : Ops.native) =
    match n.code with
    | Format _ -> true
    | Symbol _ | Instruction _ | Address -> false
  in
  let ins (n : Ops.native) =
    match n.code with
    | Instruction _ -> true
    | Symbol _ | Format _ | Address -> false
  in
  record "NativeInfo" make
  |> field "code" (option str) code
  |> field "fmt" ~default:false bool fmt
  |> field "ins" ~default:false bool ins
  |> field "writes" ~default:None
       (option (list int))
       (fun (n : Ops.native) -> n.writes)
  |> finish

let wmma : Ops.wmma codec =
  let axes = list (pair range_arg int) in
  let dims = triple int int int and upcast = option (triple axes axes axes) in
  let write (w : Ops.wmma) =
    Tuple
      [
        dims.write w.dims;
        dtype.write w.dtype_in;
        int.write w.threads;
        upcast.write w.upcast_axes;
      ]
  in
  let read : value -> Ops.wmma = function
    | Tuple [ d; t; n; u ] ->
        {
          dims = dims.read d;
          dtype_in = dtype.read t;
          threads = int.read n;
          upcast_axes = upcast.read u;
        }
    | v -> expected "a tensor core argument" v
  in
  { write; read }

(* Raised for an argument that an operation does not take. *)
exception Untaken

(* The argument each operation takes, if any. What writes a graph and what reads
   it both go by this, so an argument that is written reads back. *)
let argument : Op.t -> Ops.arg codec =
  let arg c (into : _ -> Ops.arg) (from : Ops.arg -> _ option) =
    let write a =
      match from a with Some x -> c.write x | None -> raise_notrace Untaken
    in
    { write; read = (fun v -> into (c.read v)) }
  in
  let const =
    arg const (fun c -> Const c) (function Const c -> Some c | _ -> None)
  and dtype =
    arg dtype (fun d -> Dtype d) (function Dtype d -> Some d | _ -> None)
  and param =
    arg param_arg (fun p -> Param p) (function Param p -> Some p | _ -> None)
  and range =
    arg range_arg
      (fun (axis_type, axis_id) -> Range { axis_type; axis_id })
      (function Range r -> Some (r.axis_type, r.axis_id) | _ -> None)
  and reduce =
    arg (pair op int)
      (fun (op, num_axes) -> Reduce { op; num_axes })
      (function Reduce r -> Some (r.op, r.num_axes) | _ -> None)
  and device =
    arg device (fun d -> Device d) (function Device d -> Some d | _ -> None)
  and string =
    arg str (fun s -> String s) (function String s -> Some s | _ -> None)
  and native =
    arg native (fun n -> Native n) (function Native n -> Some n | _ -> None)
  and bytes =
    arg bytes (fun s -> Bytes s) (function Bytes s -> Some s | _ -> None)
  and stage =
    arg stage_opts (fun s -> Stage s) (function Stage s -> Some s | _ -> None)
  and kernel =
    arg kernel_info
      (fun k -> Kernel k)
      (function Kernel k -> Some k | _ -> None)
  and program =
    arg program_info
      (fun p -> Program p)
      (function Program p -> Some p | _ -> None)
  and call =
    arg call_info (fun c -> Call c) (function Call c -> Some c | _ -> None)
  and wmma =
    arg wmma (fun w -> Wmma w) (function Wmma w -> Some w | _ -> None)
  and disjoint =
    arg bool
      (function
        | true -> Disjoint
        | false -> fail "an after's argument states its stores are disjoint")
      (function Disjoint -> Some true | _ -> None)
  and none =
    let untaken _ = raise_notrace Untaken in
    { write = untaken; read = untaken }
  in
  function
  | Const -> const
  | Cast | Bitcast -> dtype
  | Param | Refparam | Buffer | Alloc | Extern -> param
  | Range | Noop -> range
  | Reduce -> reduce
  | Copy -> device
  | Special | Source | Load | Store | Linear -> string
  | Native -> native
  | Binary -> bytes
  | Stage -> stage
  | Sink -> kernel
  | Program -> program
  | Call -> call
  | Wmma -> wmma
  | After -> disjoint
  | _ -> none

let arg_value u =
  match Ops.arg u with
  | No_arg -> None
  | a -> (
      match (argument (Ops.op u)).write a with
      | v -> Some v
      | exception Untaken ->
          invalid_arg
            (Format.asprintf "Graph.to_string: %a does not take the argument %a"
               Op.pp (Ops.op u) Ops.pp_arg a))

let arg_of o v =
  match (argument o).read v with
  | a -> a
  | exception Untaken ->
      fail "%s takes no argument" (Format.asprintf "%a" Op.pp o)

(* Graphs *)

(* The nodes [u]'s argument holds, in the order it is written. *)
let arg_nodes u =
  let rec nodes acc = function
    | Node u -> u :: acc
    | Tuple l -> List.fold_left nodes acc l
    | Record (_, fields) ->
        List.fold_left (fun acc (_, v) -> nodes acc v) acc fields
    | _ -> acc
  in
  match arg_value u with None -> [] | Some v -> List.rev (nodes [] v)

(* Sources come before the nodes of the argument, each list in order, so that a
   graph whose arguments hold no node is in {!Ops.toposort} order. *)
let toposort sink =
  let index = Ops.Tbl.create 256
  and order = ref []
  and stack = Stack.create () in
  Stack.push (sink, false) stack;
  while not (Stack.is_empty stack) do
    let u, visited = Stack.pop stack in
    if not (Ops.Tbl.mem index u) then
      if visited then (
        Ops.Tbl.add index u (Ops.Tbl.length index);
        order := u :: !order)
      else (
        Stack.push (u, true) stack;
        let children = Ops.src u @ arg_nodes u in
        List.iter (fun v -> Stack.push (v, false) stack) (List.rev children))
  done;
  (index, List.rev !order)

let to_string sink =
  let index, order = toposort sink in
  let index = Ops.Tbl.find index in
  let b = Buffer.create 4096 in
  let add_index u = Buffer.add_string b (string_of_int (index u)) in
  let line u =
    add_index u;
    Buffer.add_char b ' ';
    add_value b index (op.write (Ops.op u));
    Buffer.add_char b ' ';
    add_value b index (dtype.write (Ops.dtype u));
    Buffer.add_string b " [";
    add_list b add_index (Ops.src u);
    Buffer.add_char b ']';
    Option.iter
      (fun v ->
        Buffer.add_char b ' ';
        add_value b index v)
      (arg_value u);
    Buffer.add_char b '\n'
  in
  List.iter line order;
  Buffer.contents b

(* The node of line [i], read at [c], where [nodes] gives the node of an
   earlier line by its index. *)
let node_line nodes i c =
  let word codec =
    let v = codec.read (parse nodes c) in
    expect c " ";
    v
  in
  let index = natural c in
  expect c " ";
  if index <> i then fail "index %d is not the line's position %d" index i;
  let o = word op in
  let written = word dtype in
  expect c "[";
  let src = items ~close:']' c (fun c -> nodes (natural c)) in
  let arg =
    if c.pos < c.stop then (
      expect c " ";
      arg_of o (parse nodes c))
    else No_arg
  in
  if c.pos <> c.stop then fail "unexpected text at column %d" (c.pos + 1);
  let u = Ops.v ~src ~arg o in
  let text dt = Format.asprintf "%a" Dtype.pp dt in
  if not (Dtype.equal (Ops.dtype u) written) then
    fail "the node's data type is %s, not the written %s"
      (text (Ops.dtype u))
      (text written);
  u

(* The cursors over the lines of [text], each without its newline; a last
   newline ends the last line. *)
let lines text =
  let n = String.length text in
  let rec from pos acc =
    if pos >= n then List.rev acc
    else
      let stop =
        match String.index_from_opt text pos '\n' with Some e -> e | None -> n
      in
      from (stop + 1) ({ text; pos; stop } :: acc)
  in
  from 0 []

let of_string text =
  let lines = lines text in
  if lines = [] then failwith "the graph has no node";
  (* The nodes read so far: line [i] may name only these. *)
  let nodes = Dynarray.create () in
  let node j =
    if j < Dynarray.length nodes then Dynarray.get nodes j
    else fail "node %d is not an earlier line" j
  in
  List.iteri
    (fun i c ->
      match node_line node i c with
      | u -> Dynarray.add_last nodes u
      | exception (Failure e | Invalid_argument e) -> fail "node %d: %s" i e)
    lines;
  (* The graph's numbers are taken: a number {!Ops.unique_num} hands out later
     must not name one of its slots or ranges, or new storage would be the
     graph's, and a new loop one of its loops. [max_int] leaves no such
     number. *)
  let taken = ref (-1) in
  let take i n =
    if n = max_int then fail "node %d: slot or axis %d leaves no number" i n;
    taken := max !taken n
  in
  Dynarray.iteri
    (fun i u ->
      match Ops.arg u with
      | Param p -> take i p.slot
      | Range r -> List.iter (take i) r.axis_id
      | _ -> ())
    nodes;
  Ops.take_unique !taken;
  Dynarray.get_last nodes

(* Disk *)

let cached ~table ~key make =
  Helpers.Diskcache.cached ~table ~key ~read:of_string ~write:to_string make
