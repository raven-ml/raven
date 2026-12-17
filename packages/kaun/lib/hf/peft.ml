(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Archive = Nx_io.Archive
module Lora = Kaun.Lora
module Path = Nx.Ptree.Path

type 'c adapter = ((float, 'c, Nx.host) Nx.t, Nx.host) Lora.t

type 'c t = {
  scale : Lora.scale;
  dropout : float;
  tied : bool;
  base_model : string option;
  revision : string option;
  linear : (string * 'c adapter) list;
  embedding : (string * 'c adapter) list;
  base : Nx.host Archive.t;
}

type target =
  | Linear of string
  | Embedding of string
  | Tied of { embedding : string; head : string }

let config_file = "adapter_config.json"
let weights_file = "adapter_model.safetensors"
let pickle_file = "adapter_model.bin"

(* What PEFT's [LoraConfig] gives a config that lacks the key. *)
let default_lora_alpha = 8.
let default_r = 8

(* Each entry's name starts with it: PEFT names an adapter's parameters from the
   model that wraps the base model. *)
let prefix = "base_model.model."
let linear_a = ".lora_A.weight"
let linear_b = ".lora_B.weight"
let embedding_a = ".lora_embedding_A"
let embedding_b = ".lora_embedding_B"
let base_layer = ".base_layer."
let failf by fmt = Format.kasprintf (fun m -> failwith (by ^ ": " ^ m)) fmt

let invalidf by fmt =
  Format.kasprintf (fun m -> invalid_arg (by ^ ": " ^ m)) fmt

(* Numbers in messages, to six significant digits and in the same text on every
   system: [%g] calls C's printf, which writes 5e+038 under mingw-w64. *)
let pp_number = Nx.Dtype.pp_value ~digits:6 Nx.float64

(* A path as it starts a message, the root as nothing. *)
let at path = match Path.to_string path with "" -> "" | p -> p ^ ": "

(* Dtypes *)

(* The float dtypes a factor and a weight are read at, [Nx_io.Archive.float]'s:
   an 8-bit float's scales are other entries. *)
let four (type v s) (dt : (v, s) Nx.dtype) =
  match dt with
  | Nx.Dtype.Float64 | Float32 | Float16 | Bfloat16 -> true
  | _ -> false

let four_names = "float16, bfloat16, float32 or float64"

(* Whether [x] and [y] have one shape and the same elements, floats by their
   bits: a NaN is itself, and [-0.] is not [+0.]. *)
let same (type v s) (x : (v, s, Nx.host) Nx.t) (y : (v, s, Nx.host) Nx.t) =
  let equal x y = Nx.item [] (Nx.array_equal x y) in
  let bits : type w r. (w, r) Nx.dtype -> bool =
   fun dt -> equal (Nx.bitcast dt x) (Nx.bitcast dt y)
  in
  match Nx.dtype x with
  | Nx.Dtype.Float64 -> bits Nx.int64
  | Float32 -> bits Nx.int32
  | Float16 -> bits Nx.uint16
  | Bfloat16 -> bits Nx.uint16
  | Float8_e4m3fn -> bits Nx.uint8
  | Float8_e5m2 -> bits Nx.uint8
  | Float4_e2m1fn -> bits Nx.uint4
  | _ -> equal x y

(* Whether [x] and [y] have one dtype, one shape and the same elements. *)
let same_entry (type v s w r) (x : (v, s, Nx.host) Nx.t)
    (y : (w, r, Nx.host) Nx.t) =
  match Nx.Dtype.equal_witness (Nx.dtype x) (Nx.dtype y) with
  | Some Type.Equal -> same x y
  | None -> false

(* Whether [a] and [b] are [[| r; n |]] and [[| m; r |]], [r >= 1]. *)
let shaped a b =
  Nx.ndim a = 2 && Nx.ndim b = 2 && Nx.dim 0 a = Nx.dim 1 b && Nx.dim 0 a >= 1

(* Entries *)

(* What an entry holds: a factor of a module, or a module's parameter. *)
type entry =
  | Linear_a of string
  | Linear_b of string
  | Embedding_a of string
  | Embedding_b of string
  | Base of string * string
  | Other

(* [s] without [suffix], if something comes before it. *)
let strip ~suffix s =
  let n = String.length s - String.length suffix in
  if n > 0 && String.ends_with ~suffix s then Some (String.sub s 0 n) else None

(* The last position of [sub] in [s]. *)
let rfind ~sub s =
  let n = String.length sub in
  let rec go i =
    if i < 0 then None else if String.sub s i n = sub then Some i else go (i - 1)
  in
  go (String.length s - n)

(* A module's parameter: a name without a dot, so that [M.P] splits at its last
   dot. *)
let base_entry name =
  match rfind ~sub:base_layer name with
  | None | Some 0 -> Other
  | Some i ->
      let p = i + String.length base_layer in
      let parameter = String.sub name p (String.length name - p) in
      if parameter = "" || String.contains parameter '.' then Other
      else Base (String.sub name 0 i, parameter)

(* What the entry [name], less its prefix, holds. The factors come first, so a
   module may be named as a base layer is. *)
let entry name =
  let factor (suffix, v) = Option.map v (strip ~suffix name) in
  let factors =
    [
      (linear_a, fun m -> Linear_a m);
      (linear_b, fun m -> Linear_b m);
      (embedding_a, fun m -> Embedding_a m);
      (embedding_b, fun m -> Embedding_b m);
    ]
  in
  match List.find_map factor factors with
  | Some e -> e
  | None -> base_entry name

(* The config *)

let json_text (v : Jsont.json) =
  match Jsont_bytesrw.encode_string ~format:Jsont.Minify Jsont.json v with
  | Ok s -> s
  | Error e -> e

(* Keys whose value changes nothing a loaded adapter computes: the layout of a
   base weight and the task, the keys that chose the modules, and those that act
   while the adapters are made or trained. ["megatron_core"] and
   ["qalora_group_size"] have defaults that are not off. *)
let unread =
  [
    "fan_in_fan_out";
    "task_type";
    "target_modules";
    "exclude_modules";
    "layers_to_transform";
    "layers_pattern";
    "inference_mode";
    "peft_version";
    "auto_mapping";
    "runtime_config";
    "megatron_core";
    "qalora_group_size";
    "eva_config";
    "corda_config";
    "astra_config";
    "lora_ga_config";
  ]

(* Keys [read_config] reads, ["r"] and ["rank_pattern"] under
   ["ensure_weight_tying"] alone. *)
let read =
  [
    "peft_type";
    "lora_alpha";
    "use_rslora";
    "lora_dropout";
    "ensure_weight_tying";
    "base_model_name_or_path";
    "revision";
    "bias";
    "init_lora_weights";
    "r";
    "rank_pattern";
  ]

(* Keys that switch on a variant of LoRA, whose meaning is not [w + s b a]. *)
let variants =
  [
    "alpha_pattern";
    "loftq_config";
    "use_dora";
    "lora_bias";
    "use_qalora";
    "modules_to_save";
    "trainable_token_indices";
    "target_parameters";
    "layer_replication";
    "megatron_config";
    "alora_invocation_tokens";
    "arrow_config";
    "velora_config";
    "monteclora_config";
    "kasa_config";
    "use_bdlora";
  ]

(* The initialisations that leave the base model's weights as they are. *)
let inits = [ "gaussian"; "eva"; "orthogonal"; "mica"; "nora" ]

(* The value PEFT gives a key that is not set. *)
let off : Jsont.json -> bool = function
  | Jsont.Null _ | Jsont.Bool (false, _) -> true
  | Jsont.Object ([], _) | Jsont.Array ([], _) -> true
  | _ -> false

(* The characters with a meaning in a regular expression. *)
let operators = "\\.^$*+?()[]{}|"

(* The pattern that matches [name] alone, as PEFT matches a module's name
   against a key of ["rank_pattern"]. *)
let pattern name =
  let b = Buffer.create (String.length name + 8) in
  Buffer.add_char b '^';
  String.iter
    (fun c ->
      if String.contains operators c then Buffer.add_char b '\\';
      Buffer.add_char b c)
    name;
  Buffer.add_char b '$';
  Buffer.contents b

(* The name [p] matches alone, if [p] is such a pattern. *)
let of_pattern p =
  let n = String.length p in
  if n < 2 || p.[0] <> '^' || p.[n - 1] <> '$' then None
  else
    let b = Buffer.create n in
    let rec go i =
      if i >= n - 1 then Some (Buffer.contents b)
      else if
        p.[i] = '\\' && i + 1 < n - 1 && String.contains operators p.[i + 1]
      then (
        Buffer.add_char b p.[i + 1];
        go (i + 2))
      else if String.contains operators p.[i] then None
      else (
        Buffer.add_char b p.[i];
        go (i + 1))
    in
    go 1

(* A key of ["rank_pattern"] as PEFT matches it to a module's name [m]: the
   first key [k] for which Python's [re.match(rf"(.*\.)?({k})$", m)] holds.
   [Name n] is a key [of_pattern] reads, which matches [n]. [Last k] is a key
   without operators, which matches [k] and every name that ends in a dot and
   [k]. So it is for names and keys without a newline, the only ones [load]
   reads: Python's [$] also matches before a final newline, and its [.] matches
   no newline. *)
type key = Name of string | Last of string

let matches m = function
  | Name n -> String.equal m n
  | Last k -> String.equal m k || String.ends_with ~suffix:("." ^ k) m

(* The first key that [mems] gives twice. Python's [json] keeps the last value
   of such a key. *)
let twice mems =
  let seen = Hashtbl.create 16 in
  List.find_map
    (fun ((key, _), _) ->
      if Hashtbl.mem seen key then Some key
      else (
        Hashtbl.add seen key ();
        None))
    mems

(* What a config says. [rank] is the rank it gives a module, read under
   ["ensure_weight_tying"] alone. *)
type config = {
  scale : Lora.scale;
  dropout : float;
  tied : bool;
  base_model : string option;
  revision : string option;
  rank : (string -> int) option;
}

let read_config ~by file =
  let refuse key fmt = failf by ("%s: %s: " ^^ fmt) file key in
  let text =
    try In_channel.with_open_bin file In_channel.input_all
    with Sys_error m -> failf by "%s" m
  in
  let mems =
    match Jsont_bytesrw.decode_string Jsont.json text with
    | Ok (Jsont.Object (mems, _)) -> mems
    | Ok _ | Error _ -> failf by "%s: not a JSON object" file
  in
  Option.iter (fun key -> refuse key "given twice") (twice mems);
  let find key = Option.map snd (Jsont.Json.find_mem key mems) in
  let wrong key v kind = refuse key "%s, %s expected" (json_text v) kind in
  let number key ~default =
    match find key with
    | None -> default
    | Some (Jsont.Number (x, _)) -> x
    | Some v -> wrong key v "a number"
  in
  let bool key =
    match find key with
    | None -> false
    | Some (Jsont.Bool (b, _)) -> b
    | Some v -> wrong key v "a boolean"
  in
  let string key =
    match find key with
    | None | Some (Jsont.Null _) -> None
    | Some (Jsont.String (s, _)) -> Some s
    | Some v -> wrong key v "a string or null"
  in
  let integer key = function
    | Jsont.Number (x, _) when Float.is_integer x -> int_of_float x
    | v -> wrong key v "an integer"
  in
  (match find "peft_type" with
  | None -> failf by "%s: no peft_type" file
  | Some (Jsont.String ("LORA", _)) -> ()
  | Some v -> refuse "peft_type" "%s, only \"LORA\" is read" (json_text v));
  let alpha = number "lora_alpha" ~default:default_lora_alpha in
  let scale = if bool "use_rslora" then Lora.Rs_alpha alpha else Alpha alpha in
  let dropout = number "lora_dropout" ~default:0. in
  let tied = bool "ensure_weight_tying" in
  let base_model = string "base_model_name_or_path" in
  let revision = string "revision" in
  let variant key v =
    refuse key "%s, a variant this module does not load" (json_text v)
  in
  (match find "bias" with
  | None | Some (Jsont.String ("none", _)) -> ()
  | Some v -> variant "bias" v);
  (match find "init_lora_weights" with
  | None | Some (Jsont.Bool _) -> ()
  | Some (Jsont.String (s, _)) when List.mem s inits -> ()
  | Some (Jsont.String _ as v) ->
      refuse "init_lora_weights"
        "%s, an initialisation that rewrites the base model" (json_text v)
  | Some v -> wrong "init_lora_weights" v "a boolean or a string");
  (* A key PEFT added after this module was written says which PEFT wrote it. *)
  let version =
    match find "peft_version" with
    | Some (Jsont.String (v, _)) -> ", written by PEFT " ^ v
    | _ -> ""
  in
  let check ((key, _), v) =
    if List.mem key read || List.mem key unread || off v then ()
    else if List.mem key variants then variant key v
    else
      refuse key "%s, a key this module does not know%s" (json_text v) version
  in
  List.iter check mems;
  if not tied then { scale; dropout; tied; base_model; revision; rank = None }
  else
    let r = match find "r" with None -> default_r | Some v -> integer "r" v in
    let patterns =
      match find "rank_pattern" with
      | None -> []
      | Some (Jsont.Object (mems, _)) -> mems
      | Some v -> wrong "rank_pattern" v "an object"
    in
    let quoted p = json_text (Jsont.Json.string p) in
    Option.iter
      (fun p -> refuse "rank_pattern" "%s: given twice" (quoted p))
      (twice patterns);
    let keyed ((p, _), v) =
      if String.contains p '\n' then
        refuse "rank_pattern" "%s, a key that holds a newline" (quoted p);
      let key =
        if not (String.exists (fun c -> String.contains operators c) p) then
          Last p
        else
          match of_pattern p with
          | Some name -> Name name
          | None ->
              refuse "rank_pattern"
                "%s, a pattern with an operator that is not ^, a module's name \
                 with its operators escaped, and $, which ensure_weight_tying \
                 needs"
                (quoted p)
      in
      (p, key, integer "rank_pattern" v)
    in
    let keys = List.map keyed patterns in
    (* PEFT takes the first key that matches; one of another rank after it is
       refused, so that the keys' order carries no meaning. *)
    let rank m =
      match List.filter (fun (_, key, _) -> matches m key) keys with
      | [] -> r
      | (p, _, rank) :: rest -> (
          match List.find_opt (fun (_, _, r') -> r' <> rank) rest with
          | None -> rank
          | Some (p', _, r') ->
              refuse "rank_pattern" "%s and %s match %s with ranks %d and %d"
                (quoted p) (quoted p') m rank r')
    in
    { scale; dropout; tied; base_model; revision; rank = Some rank }

(* Files *)

type factors = {
  mutable la : string option;
  mutable lb : string option;
  mutable ea : string option;
  mutable eb : string option;
}

let by_name (a, _) (b, _) = String.compare a b

(* The state dict that PEFT saved by [torch.save] before it wrote
   SafeTensors. *)
let decode_pickle ~name b =
  match Result.map Nx_io.Pytorch.tensors (Nx_io.Pytorch.decode ~name b) with
  | r -> r
  | exception Failure m -> Error (name ^ ": " ^ m)

let load (type c) (dt : (float, c) Nx.dtype) dir : c t =
  let by = "Kaun_hf.Peft.load" in
  if not (four dt) then
    invalidf by "dtype %s is not %s" (Nx.Dtype.name dt) four_names;
  let config_path = Filename.concat dir config_file in
  if not (Sys.file_exists config_path) then failf by "%s: no %s" dir config_file;
  let safetensors = Filename.concat dir weights_file in
  let pickle = Filename.concat dir pickle_file in
  (* PEFT reads the SafeTensors file of a directory that holds both. *)
  let file, decode =
    if Sys.file_exists safetensors then (safetensors, Nx_io.Safetensors.decode)
    else if Sys.file_exists pickle then (pickle, decode_pickle)
    else failf by "%s: no %s or %s" dir weights_file pickle_file
  in
  let config = read_config ~by config_path in
  let archive =
    match Nx_io_unix.load file decode with
    | Ok a -> a
    | Error m -> failf by "%s" m
  in
  let modules = Hashtbl.create 16 and bases = ref [] in
  let factors m =
    match Hashtbl.find_opt modules m with
    | Some f -> f
    | None ->
        let f = { la = None; lb = None; ea = None; eb = None } in
        Hashtbl.add modules m f;
        f
  in
  let note (name, x) =
    if not (String.starts_with ~prefix name) then
      failf by "%s: %s: no %S prefix" file name prefix;
    let n = String.length prefix in
    match entry (String.sub name n (String.length name - n)) with
    | Linear_a m -> (factors m).la <- Some name
    | Linear_b m -> (factors m).lb <- Some name
    | Embedding_a m -> (factors m).ea <- Some name
    | Embedding_b m -> (factors m).eb <- Some name
    | Base (m, p) -> bases := (m, p, name, x) :: !bases
    | Other -> failf by "%s: %s: not an entry of a low-rank adapter" file name
  in
  List.iter note (Archive.to_list archive);
  if Hashtbl.length modules = 0 then failf by "%s: no factors" file;
  (* The file's two factors of [m], [[| r; n |]] and [[| m; r |]] as it stores
     them, at [dt]. *)
  let pair m a b =
    let read name =
      match Archive.find name archive with
      | Some (Nx.P x) when not (four (Nx.dtype x)) ->
          failf by "%s: %s: dtype %s is not %s" file name
            (Nx.Dtype.name (Nx.dtype x))
            four_names
      | _ -> (
          try Archive.float dt name archive with Failure e -> failf by "%s" e)
    in
    let a = read a and b = read b in
    if not (shaped a b) then
      failf by "%s: %s%s: factors %a and %a are not [r; n] and [m; r], r >= 1"
        file prefix m Nx.pp_shape (Nx.shape a) Nx.pp_shape (Nx.shape b);
    Option.iter
      (fun rank ->
        let r = rank m in
        if r <> Nx.dim 0 a then
          failf by
            "%s: %s: the config gives rank %d and the factors have rank %d, \
             under ensure_weight_tying"
            config_path m r (Nx.dim 0 a))
      config.rank;
    (a, b)
  in
  let missing name m suffix =
    failf by "%s: %s: no %s%s%s" file name prefix m suffix
  in
  let adapter m f (linear, embedding) =
    (* PEFT matches such a name to rank_pattern's keys apart from the rest. *)
    if String.contains m '\n' then
      failf by "%s: %S: a module name that holds a newline" file (prefix ^ m);
    match f with
    | { la = Some a; lb = Some b; ea = None; eb = None } ->
        let a, b = pair m a b in
        ((m, { Lora.a; b }) :: linear, embedding)
    | { la = None; lb = None; ea = Some a; eb = Some b } ->
        (* PEFT's factors of a table are those of its transpose. *)
        let a, b = pair m a b in
        ( linear,
          (m, { Lora.a = Nx.transpose b; b = Nx.transpose a }) :: embedding )
    | { la = Some a; lb = None; _ } -> missing a m linear_b
    | { la = None; lb = Some b; _ } -> missing b m linear_a
    | { ea = Some a; eb = None; _ } -> missing a m embedding_b
    | { ea = None; eb = Some b; _ } -> missing b m embedding_a
    | _ ->
        failf by "%s: %s%s: both a linear and an embedding adapter" file prefix
          m
  in
  (* In name order, so that a file refused for two modules names the same one on
     every run. *)
  let named = Hashtbl.fold (fun m f acc -> (m, f) :: acc) modules [] in
  let linear, embedding =
    List.fold_left
      (fun acc (m, f) -> adapter m f acc)
      ([], []) (List.sort by_name named)
  in
  let base (m, p, name, x) =
    if not (Hashtbl.mem modules m) then
      failf by "%s: %s: a parameter of a module without factors" file name;
    (m ^ "." ^ p, x)
  in
  {
    scale = config.scale;
    dropout = config.dropout;
    tied = config.tied;
    base_model = config.base_model;
    revision = config.revision;
    linear = List.rev linear;
    embedding = List.rev embedding;
    base = Archive.of_list (List.rev_map base !bases);
  }

(* JSON as PEFT writes its config: two spaces a level. A number is the shortest
   decimal that reads as it, the same digits on every system. *)
type out =
  | Null
  | Bool of bool
  | Number of float
  | String of string
  | List of out list
  | Object of (string * out) list

(* The digits of a float64's shortest decimal are at most 17. *)
let max_digits = 17

let rec write_json b indent v =
  let add = Buffer.add_string b in
  let line n = add ("\n" ^ String.make n ' ') in
  let items opening closing item l =
    add opening;
    List.iteri
      (fun i v ->
        if i > 0 then add ",";
        line (indent + 2);
        item v)
      l;
    if l <> [] then line indent;
    add closing
  in
  match v with
  | Null -> add "null"
  | Bool v -> add (string_of_bool v)
  | Number x ->
      add
        (Format.asprintf "%a"
           (Nx.Dtype.pp_value ~digits:max_digits Nx.float64)
           x)
  | String s -> add (json_text (Jsont.Json.string s))
  | List l -> items "[" "]" (write_json b (indent + 2)) l
  | Object mems ->
      let mem (key, v) =
        add (json_text (Jsont.Json.string key) ^ ": ");
        write_json b (indent + 2) v
      in
      items "{" "}" mem mems

(* The rank of most of [ranks], the lowest such. *)
let common ranks =
  let count r = List.length (List.filter (( = ) r) ranks) in
  let better r best =
    count r > count best || (count r = count best && r < best)
  in
  List.fold_left
    (fun best r -> if better r best then r else best)
    (List.hd ranks) ranks

let rec write_all fd s off n =
  if n > 0 then
    let k = Unix.write_substring fd s off n in
    write_all fd s (off + k) (n - k)

let save (type c) dir (t : c t) =
  let by = "Kaun_hf.Peft.save" in
  let modules = t.linear @ t.embedding in
  let utf_8 what s =
    if not (String.is_valid_utf_8 s) then
      invalidf by "%s %S is not UTF-8" what s
  in
  if List.is_empty modules then invalidf by "no module";
  let seen = Hashtbl.create 16 in
  let check kind (m, (l : c adapter)) =
    if m = "" then invalidf by "an empty module name";
    if String.contains m '\n' then
      invalidf by "the module name %S holds a newline" m;
    utf_8 "the module name" m;
    (match Hashtbl.find_opt seen m with
    | Some k when k = kind -> invalidf by "%s: twice" m
    | Some _ -> invalidf by "%s: in both lists" m
    | None -> Hashtbl.add seen m kind);
    if not (shaped l.a l.b) then
      invalidf by "%s: factors %a and %a are not [r; n] and [m; r], r >= 1" m
        Nx.pp_shape (Nx.shape l.a) Nx.pp_shape (Nx.shape l.b);
    if not (four (Nx.dtype l.a)) then
      invalidf by "dtype %s is not %s" (Nx.Dtype.name (Nx.dtype l.a)) four_names
  in
  List.iter (check `Linear) t.linear;
  List.iter (check `Embedding) t.embedding;
  let (Alpha alpha | Rs_alpha alpha) = t.scale in
  if not (Float.is_finite alpha) then
    invalidf by "scale %a is not finite" pp_number alpha;
  if not (t.dropout >= 0. && t.dropout < 1.) then
    invalidf by "dropout %a is outside [0; 1)" pp_number t.dropout;
  Option.iter (utf_8 "base_model") t.base_model;
  Option.iter (utf_8 "revision") t.revision;
  let base (name, w) =
    utf_8 "the base entry" name;
    let m, p =
      match String.rindex_opt name '.' with
      | Some i ->
          ( String.sub name 0 i,
            String.sub name (i + 1) (String.length name - i - 1) )
      | None -> ("", name)
    in
    if not (Hashtbl.mem seen m) then
      invalidf by "%s: an entry of base whose module has no adapter" name;
    let stored = m ^ base_layer ^ p in
    if entry stored <> Base (m, p) then
      invalidf by "%s: an entry of base whose name load reads otherwise" name;
    (prefix ^ stored, w)
  in
  let bases = List.map base (Archive.to_list t.base) in
  let linear (m, (l : c adapter)) =
    [ (prefix ^ m ^ linear_a, Nx.P l.a); (prefix ^ m ^ linear_b, Nx.P l.b) ]
  in
  (* PEFT's factors of a table are those of its transpose. *)
  let embedding (m, (l : c adapter)) =
    [
      (prefix ^ m ^ embedding_a, Nx.P (Nx.transpose l.b));
      (prefix ^ m ^ embedding_b, Nx.P (Nx.transpose l.a));
    ]
  in
  let entries =
    List.concat_map linear t.linear
    @ List.concat_map embedding t.embedding
    @ bases
  in
  let ranks =
    List.sort by_name
      (List.map (fun (m, (l : c adapter)) -> (m, Nx.dim 0 l.a)) modules)
  in
  let r = common (List.map snd ranks) in
  let string = function None -> Null | Some s -> String s in
  let config =
    Object
      [
        ("base_model_name_or_path", string t.base_model);
        ("bias", String "none");
        ("ensure_weight_tying", Bool t.tied);
        ("inference_mode", Bool true);
        ("lora_alpha", Number alpha);
        ("lora_dropout", Number t.dropout);
        ("peft_type", String "LORA");
        ("r", Number (float_of_int r));
        ( "rank_pattern",
          Object
            (List.filter_map
               (fun (m, rank) ->
                 if rank = r then None
                 else Some (pattern m, Number (float_of_int rank)))
               ranks) );
        ("revision", string t.revision);
        ("target_modules", List (List.map (fun (m, _) -> String m) ranks));
        ("task_type", Null);
        ( "use_rslora",
          Bool (match t.scale with Rs_alpha _ -> true | Alpha _ -> false) );
      ]
  in
  let text =
    let b = Buffer.create 1024 in
    write_json b 0 config;
    Buffer.contents b
  in
  let config_path = Filename.concat dir config_file in
  (* [f ()], its failures to write as a [Failure] that names [path]. *)
  let writing path f =
    try f () with
    | Unix.Unix_error (e, _, _) -> failf by "%s: %s" path (Unix.error_message e)
    | Sys_error m | Failure m -> failf by "%s" m
  in
  let weights_path = Filename.concat dir weights_file in
  (* The config is written beside [config_path] and renamed over it. A refused
     rename keeps the [which] config, as Nx_io keeps new factors. *)
  let write_config which text =
    let tmp, oc =
      Filename.open_temp_file ~mode:[ Open_binary ] ~perms:0o644 ~temp_dir:dir
        ("." ^ config_file ^ ".")
        ".tmp"
    in
    match
      Fun.protect
        ~finally:(fun () -> close_out_noerr oc)
        (fun () ->
          write_all (Unix.descr_of_out_channel oc) text 0 (String.length text);
          close_out oc)
    with
    | exception e ->
        (try Sys.remove tmp with Sys_error _ -> ());
        raise e
    | () -> (
        try Unix.rename tmp config_path
        with Unix.Unix_error (e, _, _) ->
          failwith
            (Printf.sprintf
               "%s: cannot be replaced (%s); the %s config is kept as %s"
               config_path (Unix.error_message e) which tmp))
  in
  writing dir (fun () -> Kaun_download.mkdir_p dir);
  let old =
    writing config_path (fun () ->
        if not (Sys.file_exists config_path) then None
        else Some (In_channel.with_open_bin config_path In_channel.input_all))
  in
  (* The config goes, the factors are replaced, and the config comes back.
     Between the two the directory holds none, so no load reads new factors at
     the old scale or old factors at the new one. Nx_io replaces the factors in
     one step, also where a loaded record maps them, so a failure leaves the old
     ones beside which the old config goes back. Nx_io refuses a dtype before it
     writes. *)
  writing config_path (fun () ->
      Option.iter (fun _ -> Sys.remove config_path) old);
  (try
     writing weights_path (fun () ->
         try
           Nx_io_unix.save weights_path
             (Nx_io.Safetensors.encode
                ~metadata:[ ("format", "pt") ]
                (Archive.of_list entries))
           |> Result.error_to_failure
         with Invalid_argument m -> invalidf by "%s" m)
   with e -> (
     let restored =
       match old with
       | None -> Ok ()
       | Some text -> (
           match write_config "old" text with
           | () -> Ok ()
           | exception Unix.Unix_error (err, _, _) ->
               Error (config_path ^ ": " ^ Unix.error_message err)
           | exception (Sys_error m | Failure m) -> Error m)
     in
     match restored with
     | Ok () -> raise e
     | Error r ->
         let m =
           match e with
           | Failure m | Invalid_argument m -> m
           | e -> Printexc.to_string e
         in
         failwith
           (Printf.sprintf
              "%s; the old config cannot be written back (%s): %s holds no %s" m
              r dir config_file)));
  writing config_path (fun () -> write_config "new" text)

(* Models *)

let kind_of_linear = "a linear adapter, an embedding asked for"
let kind_of_embedding = "an embedding adapter, a linear layer asked for"

(* The adapter [t] holds for a table that [embedding] and [head] name. [by] and
   [at] start a refusal. *)
let tied ~by ~at ~embedding ~head (t : _ t) =
  if List.mem_assoc embedding t.linear then
    failf by "%s%s: %s" at embedding kind_of_linear;
  if List.mem_assoc head t.embedding then
    failf by "%s%s: %s" at head kind_of_embedding;
  let one_side m other =
    failf by "%s%s has an adapter and %s has none: one side of a tied table" at
      m other
  in
  (* PEFT loads both entries into the one table and computes with one of them,
     which need not be the table's entry a model is built from. *)
  let weight m = Archive.find (m ^ ".weight") t.base in
  (match (weight embedding, weight head) with
  | Some (Nx.P e), Some (Nx.P h) when not (same_entry e h) ->
      failf by
        "%s%s.weight and %s.weight: base holds two different weights of one \
         tied table"
        at embedding head
  | _ -> ());
  match
    (List.assoc_opt embedding t.embedding, List.assoc_opt head t.linear)
  with
  | None, None -> None
  | Some _, None -> one_side embedding head
  | None, Some _ -> one_side head embedding
  | Some e, Some h ->
      if same e.Lora.a h.Lora.a && same e.b h.b then Some e
      else
        failf by "%s%s and %s hold different adapters of one tied table" at
          embedding head

let tied_adapter ~embedding ~head t =
  tied ~by:"Kaun_hf.Peft.tied_adapter" ~at:"" ~embedding ~head t

(* Notes that [path] names the module [m], which no other path may name. *)
let name ~by named path m =
  match Hashtbl.find_opt named m with
  | Some other ->
      invalidf by "%snames %s, as %s does" (at path) m (Path.to_string other)
  | None -> Hashtbl.add named m path

(* The adapter of [t] at each of [model]'s parameters, in walk order, with the
   module whose entry holds the matrix: [Some (m, l)] where [targets] names a
   module of [t], [m] being a [Tied] target's table. It checks every module rule
   of [to_adapters]; [check] sees each adapter found with its parameter. *)
let lay (type a c d) ~by (module M : Nx.Ptree.S) ~targets (t : c t)
    ~(check : Path.t -> a -> string * c adapter -> unit) (model : (a, d) M.t) =
  let named = Hashtbl.create 16 in
  let name = name ~by named in
  let find path m ~mine ~other ~kind =
    name path m;
    if List.mem_assoc m other then failf by "%s%s: %s" (at path) m kind;
    Option.map (fun l -> (m, l)) (List.assoc_opt m mine)
  in
  let adapter path w =
    let found =
      match targets path with
      | None -> None
      | Some (Linear m) ->
          find path m ~mine:t.linear ~other:t.embedding ~kind:kind_of_embedding
      | Some (Embedding m) ->
          find path m ~mine:t.embedding ~other:t.linear ~kind:kind_of_linear
      | Some (Tied { embedding; head }) ->
          name path embedding;
          name path head;
          Option.map
            (fun l -> (embedding, l))
            (tied ~by ~at:(at path) ~embedding ~head t)
    in
    Option.iter (check path w) found;
    found
  in
  let found =
    Nx.Ptree.Payload.fold
      (module M)
      (fun path w acc -> adapter path w :: acc)
      model []
  in
  let unnamed (m, _) = if Hashtbl.mem named m then None else Some m in
  (match
     List.sort String.compare (List.filter_map unnamed (t.linear @ t.embedding))
   with
  | [] -> ()
  | m :: _ as all ->
      failf by "%s: an adapter that no parameter of the model names (1 of %d)" m
        (List.length all));
  List.rev found

let to_adapters (type b c d) (module M : Nx.Ptree.S) ~targets (t : c t)
    (model : ((float, b, d) Nx.t, d) M.t) :
    (((float, c, d) Nx.t, d) Lora.t option, d) M.t =
  let by = "Kaun_hf.Peft.to_adapters" in
  (* A file whose factors do not fit the model's matrix is refused by module
     before any factor is placed. A value that is no matrix is left to
     [Lora.place]. *)
  let check path w (m, (l : c adapter)) =
    if
      Nx.ndim w = 2
      && not
           (shaped l.a l.b
           && Nx.dim 1 l.a = Nx.dim 1 w
           && Nx.dim 0 l.b = Nx.dim 0 w)
    then
      failf by "%s%s: factors %a and %a, the matrix is %a" (at path) m
        Nx.pp_shape (Nx.shape l.a) Nx.pp_shape (Nx.shape l.b) Nx.pp_shape
        (Nx.shape w)
  in
  (* [Lora.place]'s refusals, named by their path. *)
  let place path w (_, l) =
    try Lora.place ~matrix:w l
    with Invalid_argument m -> invalidf by "%s%s" (at path) m
  in
  let found =
    Queue.of_seq (List.to_seq (lay ~by (module M) ~targets t ~check model))
  in
  Nx.Ptree.Payload.map
    (module M)
    (fun path w -> Option.map (place path w) (Queue.pop found))
    model

let no_base = Archive.of_list []

let empty ~scale =
  {
    scale;
    dropout = 0.;
    tied = false;
    base_model = None;
    revision = None;
    linear = [];
    embedding = [];
    base = no_base;
  }

let of_adapters (type c d) (module M : Nx.Ptree.S) ~targets (t : _ t)
    (adapters : (((float, c, d) Nx.t, d) Lora.t option, d) M.t) : c t =
  let by = "Kaun_hf.Peft.of_adapters" in
  let named = Hashtbl.create 16 in
  let name = name ~by named in
  let host (l : ((float, c, d) Nx.t, d) Lora.t) : c adapter =
    { Lora.a = Nx.place Nx.Host.on l.a; b = Nx.place Nx.Host.on l.b }
  in
  let add path l ((linear, embedding, tied) as held) =
    match (l, targets path) with
    | None, _ -> held
    | Some _, None ->
        invalidf by "%san adapter where targets names no module" (at path)
    | Some l, Some (Linear m) ->
        name path m;
        ((m, host l) :: linear, embedding, tied)
    | Some l, Some (Embedding m) ->
        name path m;
        (linear, (m, host l) :: embedding, tied)
    | Some l, Some (Tied { embedding = e; head }) ->
        name path e;
        name path head;
        let l = host l in
        ((head, l) :: linear, (e, l) :: embedding, true)
  in
  let linear, embedding, tied =
    Nx.Ptree.Payload.fold (module M) add adapters ([], [], false)
  in
  {
    scale = t.scale;
    dropout = t.dropout;
    tied;
    base_model = t.base_model;
    revision = t.revision;
    linear = List.sort by_name linear;
    embedding = List.sort by_name embedding;
    base = t.base;
  }

(* Refuses [t.base]'s entry [name] where the checkpoint's, [w], has another
   shape, as a resized table. *)
let same_shape ~by (t : _ t) name (Nx.P w) =
  match Archive.find name t.base with
  | Some (Nx.P b) when Nx.shape b <> Nx.shape w ->
      failf by "%s: shape %a in base, %a in the checkpoint" name Nx.pp_shape
        (Nx.shape b) Nx.pp_shape (Nx.shape w)
  | _ -> ()

(* [t.base]'s entry [name], if it holds one, in the place of the checkpoint's
   [w], at [w]'s dtype, as PEFT puts it back at the model's. *)
let based ~by (t : _ t) name (Nx.P w as entry) =
  same_shape ~by t name entry;
  match Archive.find name t.base with
  | None -> entry
  | Some (Nx.P b) -> Nx.P (Nx.cast (Nx.dtype w) b)

let with_base t a =
  let by = "Kaun_hf.Peft.with_base" in
  let replaced (name, w) = (name, based ~by t name w) in
  (* An entry the checkpoint lacks is a tied head's, which to_adapters checks
     against the table. *)
  let added (name, _) = Option.is_none (Archive.find name a) in
  Archive.of_list
    (List.map replaced (Archive.to_list a)
    @ List.filter added (Archive.to_list t.base))

(* Merging a checkpoint *)

let adapter_of (t : _ t) m =
  match List.assoc_opt m t.linear with
  | Some _ as l -> l
  | None -> List.assoc_opt m t.embedding

(* The adapter of the entry [name], a module's weight. *)
let weight_adapter t name =
  Option.bind (strip ~suffix:".weight" name) (adapter_of t)

let merge (type c) (t : c t) name (Nx.P w) =
  let by = "Kaun_hf.Peft.merge" in
  (match Archive.find name t.base with
  | Some (Nx.P held)
    when Nx.shape held <> Nx.shape w || not (same w (Nx.cast (Nx.dtype w) held))
    ->
      failf by "%s: other elements than the adapters' file holds for it" name
  | _ -> ());
  match weight_adapter t name with
  | None -> None
  | Some l -> (
      let merged : type b. (float, b, Nx.host) Nx.t -> Nx.host Nx.packed =
       fun w -> Nx.P (Lora.merge ~scale:t.scale l w)
      in
      match Nx.dtype w with
      | Nx.Dtype.Float64 -> Some (merged w)
      | Float32 -> Some (merged w)
      | Float16 -> Some (merged w)
      | Bfloat16 -> Some (merged w)
      | dt ->
          failf by "%s: dtype %s is not %s" name (Nx.Dtype.name dt) four_names)

(* What [merge t name w] refuses, read from [w]'s header: [w]'s dtype, then the
   factors' fit and the multiplier, as [Lora.merge] checks them. [Lora.place]
   checks the fit, and [Lora.apply] at an empty input the multiplier. *)
let mergeable ~by (t : _ t) name (Nx.P w) =
  let check : type b. (float, b, Nx.host) Nx.t -> _ adapter -> unit =
   fun w l ->
    try
      ignore (Lora.place ~matrix:w l);
      let empty = Nx.zeros (Nx.dtype l.a) [| 0; Nx.dim 1 l.a |] in
      ignore (Lora.apply ~scale:t.scale l empty)
    with Invalid_argument m -> invalidf by "%s: %s" name m
  in
  match weight_adapter t name with
  | None -> ()
  | Some l -> (
      match Nx.dtype w with
      | Nx.Dtype.Float64 -> check w l
      | Float32 -> check w l
      | Float16 -> check w l
      | Bfloat16 -> check w l
      | dt ->
          failf by "%s: dtype %s is not %s" name (Nx.Dtype.name dt) four_names)

(* Whether the directory [dir] is [file]'s, by device and inode. *)
let holds dir file =
  match (Unix.stat dir, Unix.stat (Filename.dirname file)) with
  | d, f -> d.st_dev = f.st_dev && d.st_ino = f.st_ino
  | exception Unix.Unix_error _ -> false

let merge_files (module M : Nx.Ptree.S) ~targets t model files dir =
  let by = "Kaun_hf.Peft.merge_files" in
  let found = lay ~by (module M) ~targets t ~check:(fun _ _ _ -> ()) model in
  let seen = Hashtbl.create 8 in
  (* Names are compared with ASCII case ignored: a file system that ignores
     case, as Windows' and macOS's do by default, writes two names that differ
     only in case to one file of [dir]. *)
  let file f =
    let name = Filename.basename f in
    (match Hashtbl.find_opt seen (String.lowercase_ascii name) with
    | Some n when n = name -> invalidf by "%s: two files of this name" name
    | Some n ->
        invalidf by "%s, %s: two file names that differ only in case" n name
    | None -> Hashtbl.add seen (String.lowercase_ascii name) name);
    if holds dir f then invalidf by "%s: the directory of %s" dir f
  in
  List.iter file files;
  (* The metadata too is read here: [Safetensors.decode_metadata] refuses a key
     given twice, which [Safetensors.decode] accepts. *)
  let read f =
    ( f,
      Nx_io_unix.load f Nx_io.Safetensors.decode |> Result.error_to_failure,
      Nx_io_unix.load f Nx_io.Safetensors.decode_metadata
      |> Result.error_to_failure )
  in
  let archives = List.map read files in
  let held name =
    List.exists (fun (_, a, _) -> Option.is_some (Archive.find name a)) archives
  in
  let needed = List.filter_map (Option.map fst) found in
  List.iter
    (fun m ->
      if not (held (m ^ ".weight")) then
        failf by "%s: no entry %s.weight in the files" m m)
    (List.sort_uniq String.compare needed);
  (* Each entry as the write gives it to [merge], from the headers alone: a
     [t.base] entry at the file's dtype. *)
  let check (name, entry) =
    same_shape ~by t name entry;
    mergeable ~by t name entry
  in
  List.iter (fun (_, a, _) -> List.iter check (Archive.to_list a)) archives;
  (try Kaun_download.mkdir_p dir with
  | Unix.Unix_error (e, _, _) -> failf by "%s: %s" dir (Unix.error_message e)
  | Failure m -> failf by "%s: %s" dir m);
  let write (f, a, metadata) =
    let entry (name, w) =
      let w = based ~by t name w in
      (name, Option.value ~default:w (merge t name w))
    in
    Nx_io_unix.save
      (Filename.concat dir (Filename.basename f))
      (Nx_io.Safetensors.encode ~metadata
         (Archive.of_list (List.map entry (Archive.to_list a))))
    |> Result.error_to_failure
  in
  List.iter write archives
