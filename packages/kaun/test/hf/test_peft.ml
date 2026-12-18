(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Nothing here runs PEFT. golden/peft holds what PEFT 0.22.0 wrote and what it
   computed, and what Kaun_hf.Peft.save wrote that PEFT then loaded:
   gen/adapters.py says what each file is and how it was checked. *)

open Windtrap
open Kaun
module Archive = Nx_io.Archive
module Peft = Kaun_hf.Peft
module T = Nx.Ptree

let f32 = Nx.float32
let f64 = Nx.float64

type dtype = Dtype : (float, 'c) Nx.dtype -> dtype

(* The dtypes a factor is read at. *)
let dtypes = Nx.[ Dtype float64; Dtype float32; Dtype float16; Dtype bfloat16 ]
let four_names = "float16, bfloat16, float32 or float64"

(* Files *)

let config_file = "adapter_config.json"
let weights_file = "adapter_model.safetensors"
let pickle_file = "adapter_model.bin"
let ( // ) = Filename.concat

(* The tests run where dune copied the goldens. *)
let golden = Sys.getcwd () // "golden" // "peft"
let read path = In_channel.with_open_bin path In_channel.input_all

let write path s =
  Out_channel.with_open_bin path (fun oc -> Out_channel.output_string oc s)

let listing dir = List.sort compare (Array.to_list (Sys.readdir dir))

let json text =
  match Jsont_bytesrw.decode_string Jsont.json text with
  | Ok v -> v
  | Error e -> failf "%s: %s" text e

let members text =
  match json text with
  | Jsont.Object (mems, _) -> mems
  | _ -> failf "%s: not an object" text

let json_text v =
  match Jsont_bytesrw.encode_string ~format:Jsont.Minify Jsont.json v with
  | Ok s -> s
  | Error e -> failf "%s" e

(* The golden directory [name] in a fresh directory, with [key] of its config
   set to the JSON [value], or removed. *)
let edited name edits =
  let dir = temp_dir () in
  write (dir // weights_file) (read (golden // name // weights_file));
  let edit mems (key, value) =
    let mems = Jsont.Json.remove_mem key mems in
    match value with
    | None -> mems
    | Some v -> mems @ [ Jsont.Json.(mem (name key) (json v)) ]
  in
  let mems =
    List.fold_left edit (members (read (golden // name // config_file))) edits
  in
  write (dir // config_file) (json_text (Jsont.Json.object' mems));
  dir

(* The golden directory [name] in a fresh directory, its config's text with the
   members [text] added at its end. *)
let appended name text =
  let dir = temp_dir () in
  write (dir // weights_file) (read (golden // name // weights_file));
  let config = String.trim (read (golden // name // config_file)) in
  let body = String.sub config 0 (String.length config - 1) in
  write (dir // config_file) (body ^ ", " ^ text ^ "}");
  dir

(* Values *)

let floats t = Nx.to_array (Nx.cast f64 t)
let of_floats dt shape xs = Nx.cast dt (Nx.create f64 shape xs)
let size = Array.fold_left ( * ) 1

(* A tensor as its shape and its elements' bits. *)
let value = pair (array int) (array float_exact)
let value_of t = (Nx.shape t, floats t)

(* An entry as its dtype's name and its value. *)
let entry = pair string value
let entry_of (Nx.P x) = (Nx.Dtype.name (Nx.dtype x), value_of x)
let entries = list (pair string entry)

let entries_of a =
  List.map (fun (name, x) -> (name, entry_of x)) (Archive.to_list a)

let adapters = list (pair string (pair entry entry))

let adapters_of l =
  List.map
    (fun (m, (l : _ Lora.t)) -> (m, (entry_of (Nx.P l.a), entry_of (Nx.P l.b))))
    l

let pp_scale ppf = function
  | Lora.Alpha a -> Format.fprintf ppf "Alpha %h" a
  | Lora.Rs_alpha a -> Format.fprintf ppf "Rs_alpha %h" a

(* A scale by its number's bits. *)
let scale =
  let bits = Int64.bits_of_float in
  Testable.make ~pp:pp_scale ~equal:(fun x y ->
      match (x, y) with
      | Lora.Alpha a, Lora.Alpha b | Lora.Rs_alpha a, Lora.Rs_alpha b ->
          bits a = bits b
      | _ -> false)

let by_name l = List.sort (fun (a, _) (b, _) -> String.compare a b) l

(* [actual] is [expected], field by field, floats by their bits. *)
let same_record ?(msg = "") (expected : _ Peft.t) (actual : _ Peft.t) =
  let field name = if msg = "" then name else msg ^ ": " ^ name in
  equal ~msg:(field "scale") scale expected.scale actual.scale;
  equal ~msg:(field "dropout") float_exact expected.dropout actual.dropout;
  equal ~msg:(field "tied") bool expected.tied actual.tied;
  equal ~msg:(field "base_model") (option string) expected.base_model
    actual.base_model;
  equal ~msg:(field "revision") (option string) expected.revision
    actual.revision;
  equal ~msg:(field "linear") adapters
    (adapters_of expected.linear)
    (adapters_of actual.linear);
  equal ~msg:(field "embedding") adapters
    (adapters_of expected.embedding)
    (adapters_of actual.embedding);
  equal ~msg:(field "base") entries (entries_of expected.base)
    (entries_of actual.base)

(* Small values that every dtype here holds: multiples of 1/8 from [from]. *)
let ramp dt ?(from = -4) shape =
  of_floats dt shape
    (Array.init (size shape) (fun i -> float_of_int (from + i) /. 8.))

let adapter dt ?(from = -4) ~rank ~outputs ~inputs () =
  {
    Lora.a = ramp dt ~from [| rank; inputs |];
    b = ramp dt ~from:(from + 3) [| outputs; rank |];
  }

let no_base = Archive.of_list []

(* A record of [linear] and [embedding] with the fields [Peft.of_adapters] gives
   the others. *)
let record ?(scale = Lora.Alpha 2.) ?(tied = false) ?(base = no_base)
    ?(linear = []) ?(embedding = []) () =
  {
    Peft.scale;
    dropout = 0.;
    tied;
    base_model = None;
    revision = None;
    linear;
    embedding;
    base;
  }

(* A call by name, and the exception it raises. *)
type refusal = Refusal : string * exn * (unit -> 'a) -> refusal

let refusals title rows =
  cases
    ~id:(fun (Refusal (name, _, _)) -> name)
    title rows
    (fun (Refusal (_, e, call)) -> raises e call)

let invalid name by message call =
  Refusal (name, Invalid_argument (by ^ ": " ^ message), call)

let failure name by message call =
  Refusal (name, Failure (by ^ ": " ^ message), call)

(* The tiny model

   gen/adapters.py's: logits = head (h + down (tanh (up h))), h = tok ids. The
   head is the token table read as a linear weight, or a layer of its own. *)

module Tiny = struct
  type ('a, 'd) t = {
    tok : ('a, 'd) Embedding.t;
    up : ('a, 'd) Linear.t;
    down : ('a, 'd) Linear.t;
    head : ('a, 'd) Linear.t option;
  }

  let walk c { tok; up; down; head } =
    let open T.Walk in
    let tok = field c "tok" Embedding.walk tok in
    let up = field c "up" Linear.walk up in
    let down = field c "down" Linear.walk down in
    let head = field c "head" (option Linear.walk) head in
    { tok; up; down; head }

  let apply p ids =
    let h = Embedding.apply p.tok ids in
    let h = Nx.add h (Linear.apply p.down (Nx.tanh (Linear.apply p.up h))) in
    match p.head with
    | Some head -> Linear.apply head h
    | None -> Linear.apply { Linear.w = p.tok.Embedding.table; b = None } h
end

(* The modules the base checkpoint gives the tiny model's parameters. *)
let targets ~tied path =
  match T.Path.to_string path with
  | "tok.table" when tied ->
      Some (Peft.Tied { embedding = "embed_tokens"; head = "lm_head" })
  | "tok.table" -> Some (Peft.Embedding "embed_tokens")
  | "up.w" -> Some (Peft.Linear "blocks.0.up")
  | "down.w" -> Some (Peft.Linear "blocks.0.down")
  | "head.w" -> Some (Peft.Linear "lm_head")
  | _ -> None

(* The tiny model of a checkpoint's entries, at [dt]. *)
let tiny dt ~tied entries =
  let get name = Archive.float dt name entries in
  {
    Tiny.tok = { Embedding.table = get "embed_tokens.weight" };
    up =
      { Linear.w = get "blocks.0.up.weight"; b = Some (get "blocks.0.up.bias") };
    down = { Linear.w = get "blocks.0.down.weight"; b = None };
    head =
      (if tied then None else Some { Linear.w = get "lm_head.weight"; b = None });
  }

(* The golden checkpoint at float64, with [base]'s entries in the place of its
   entries of the same names. *)
let checkpoint ~tied base =
  let file = if tied then "base.safetensors" else "base_untied.safetensors" in
  let stored =
    Nx_io_unix.load (golden // file) Nx_io.Safetensors.decode
    |> Result.error_to_failure
  in
  let entry name =
    let from = if Archive.find name base = None then stored else base in
    (name, Nx.P (Archive.float f64 name from))
  in
  Archive.of_list (List.map entry (Archive.names stored))

(* The extents of a small model, and that model of zeros at [dt]. *)
let vocab, dim, wide = (5, 3, 4)

let zeros_tiny dt ~tied =
  {
    Tiny.tok = { Embedding.table = Nx.zeros dt [| vocab; dim |] };
    up =
      {
        Linear.w = Nx.zeros dt [| wide; dim |];
        b = Some (Nx.zeros dt [| wide |]);
      };
    down = { Linear.w = Nx.zeros dt [| dim; wide |]; b = None };
    head =
      (if tied then None
       else Some { Linear.w = Nx.zeros dt [| vocab; dim |]; b = None });
  }

(* The adapters of a structure as each parameter's path and factors. *)
let laid = list (pair string (option (pair entry entry)))

let laid_of (module M : T.S) adapters =
  List.rev
    (T.Payload.fold
       (module M)
       (fun path l acc ->
         let l =
           Option.map
             (fun (l : _ Lora.t) -> (entry_of (Nx.P l.a), entry_of (Nx.P l.b)))
             l
         in
         (T.Path.to_string path, l) :: acc)
       adapters [])

(* load *)

(* The file's entry [name], as it stores it. *)
let stored name archive = entry_of (Option.get (Archive.find name archive))

(* An entry of a matrix, transposed. *)
let transposed (dt, (shape, xs)) =
  let rows = shape.(0) and columns = shape.(1) in
  let at i = xs.((i mod rows * columns) + (i / rows)) in
  (dt, ([| columns; rows |], Array.init (rows * columns) at))

let prefix = "base_model.model."

(* What the format gives the record of a file: a linear module's factors are its
   two entries, and a table's are the transposes of the other two. *)
let linear_of file m =
  ( m,
    ( stored (prefix ^ m ^ ".lora_A.weight") file,
      stored (prefix ^ m ^ ".lora_B.weight") file ) )

let embedding_of file m =
  ( m,
    ( transposed (stored (prefix ^ m ^ ".lora_embedding_B") file),
      transposed (stored (prefix ^ m ^ ".lora_embedding_A") file) ) )

let base_of file m =
  (m ^ ".weight", stored (prefix ^ m ^ ".base_layer.weight") file)

let load_tied () =
  let dir = golden // "tied" in
  let file =
    Nx_io_unix.load (dir // weights_file) Nx_io.Safetensors.decode
    |> Result.error_to_failure
  in
  let t = Peft.load f32 dir in
  equal ~msg:"scale" scale (Lora.Rs_alpha 3.) t.scale;
  equal ~msg:"dropout" float_exact 0.1 t.dropout;
  equal ~msg:"tied" bool true t.tied;
  equal ~msg:"base_model" (option string) None t.base_model;
  equal ~msg:"revision" (option string) None t.revision;
  equal ~msg:"linear" adapters
    (List.map (linear_of file) [ "blocks.0.down"; "blocks.0.up"; "lm_head" ])
    (adapters_of t.linear);
  equal ~msg:"embedding" adapters
    [ embedding_of file "embed_tokens" ]
    (adapters_of t.embedding);
  equal ~msg:"base" entries
    (List.map (base_of file) [ "embed_tokens"; "lm_head" ])
    (entries_of t.base);
  equal ~msg:"ranks" (list int) [ 3; 2; 2 ]
    (List.map (fun (_, (l : _ Lora.t)) -> Nx.dim 0 l.a) t.linear)

let check_untied dir =
  let file =
    Nx_io_unix.load
      (golden // "untied" // weights_file)
      Nx_io.Safetensors.decode
    |> Result.error_to_failure
  in
  let t = Peft.load f32 dir in
  equal ~msg:"scale" scale (Lora.Alpha 4.) t.scale;
  equal ~msg:"dropout" float_exact 0. t.dropout;
  equal ~msg:"tied" bool false t.tied;
  equal ~msg:"linear" adapters
    (List.map (linear_of file) [ "blocks.0.up"; "lm_head" ])
    (adapters_of t.linear);
  equal ~msg:"embedding" adapters
    [ embedding_of file "embed_tokens" ]
    (adapters_of t.embedding);
  equal ~msg:"base" entries
    (List.map (base_of file) [ "embed_tokens"; "lm_head" ])
    (entries_of t.base);
  equal ~msg:"ranks" (list int) [ 1; 2 ]
    (List.map (fun (_, (l : _ Lora.t)) -> Nx.dim 0 l.a) t.linear)

let load_untied () = check_untied (golden // "untied")
let load_pickle () = check_untied (golden // "untied_pickle")

(* As PEFT reads a directory that holds both files. *)
let load_both () =
  let dir = edited "untied" [] in
  write (dir // pickle_file) "not a checkpoint";
  check_untied dir

(* A factor at another dtype than the file's is the entry's cast. *)
let load_dtypes =
  cases "load gives each factor at the dtype asked for, the entry's cast"
    ~id:(fun (Dtype dt) -> Nx.Dtype.name dt)
    dtypes
    (fun (Dtype dt) ->
      let dir = golden // "tied" in
      let stored = Peft.load f32 dir and t = Peft.load dt dir in
      let cast l =
        List.map
          (fun (m, (l : _ Lora.t)) ->
            (m, { Lora.a = Nx.cast dt l.a; b = Nx.cast dt l.b }))
          l
      in
      same_record
        {
          stored with
          linear = cast stored.linear;
          embedding = cast stored.embedding;
        }
        t)

let by_load = "Kaun_hf.Peft.load"

(* What a config's key makes of a directory: the record of the golden it edits,
   or a refusal that names the key. *)
type outcome = Loads | Refused of string

let config_rows =
  let variant = ", a variant this module does not load" in
  let unknown = ", a key this module does not know, written by PEFT 0.22.0" in
  let on key value =
    ( key ^ " " ^ value,
      "untied",
      [ (key, Some value) ],
      Refused (key ^ ": " ^ value ^ variant) )
  in
  let off key =
    List.map
      (fun value -> (key ^ " " ^ value, "untied", [ (key, Some value) ], Loads))
      [ "null"; "false"; "{}"; "[]" ]
  in
  let wrong key value kind =
    ( key ^ " " ^ value,
      "untied",
      [ (key, Some value) ],
      Refused (Printf.sprintf "%s: %s, %s expected" key value kind) )
  in
  let init value =
    ( "init_lora_weights " ^ value,
      "untied",
      [ ("init_lora_weights", Some value) ],
      Refused
        ("init_lora_weights: " ^ value
       ^ ", an initialisation that rewrites the base model") )
  in
  let loads key value =
    (key ^ " " ^ value, "untied", [ (key, Some value) ], Loads)
  in
  let pattern =
    ", a pattern with an operator that is not ^, a module's name with its \
     operators escaped, and $, which ensure_weight_tying needs"
  in
  let rank m config factors =
    Refused
      (Printf.sprintf
         "%s: the config gives rank %d and the factors have rank %d, under \
          ensure_weight_tying"
         m config factors)
  in
  let two_keys k k' m r r' =
    Refused
      (Printf.sprintf "rank_pattern: %s and %s match %s with ranks %d and %d" k
         k' m r r')
  in
  let tied_patterns name patterns outcome =
    ("tied, " ^ name, "tied", [ ("rank_pattern", Some patterns) ], outcome)
  in
  [
    ("no peft_type", "untied", [ ("peft_type", None) ], Refused "no peft_type");
    ( "peft_type LOHA",
      "untied",
      [ ("peft_type", Some {|"LOHA"|}) ],
      Refused {|peft_type: "LOHA", only "LORA" is read|} );
    ( "peft_type null",
      "untied",
      [ ("peft_type", Some "null") ],
      Refused {|peft_type: null, only "LORA" is read|} );
    on "bias" {|"all"|};
    on "bias" {|"lora_only"|};
    on "bias" "null";
    init {|"pissa"|};
    init {|"pissa_niter_4"|};
    init {|"olora"|};
    init {|"loftq"|};
    init {|"corda"|};
    init {|"astra"|};
    init {|"lora_ga"|};
    wrong "init_lora_weights" "3" "a boolean or a string";
    on "use_dora" "true";
    on "alpha_pattern" {|{"up":4}|};
    on "loftq_config" {|{"loftq_bits":4}|};
    on "lora_bias" "true";
    on "use_qalora" "true";
    on "modules_to_save" {|["lm_head"]|};
    on "trainable_token_indices" "[1,2]";
    on "target_parameters" {|["w"]|};
    on "layer_replication" "[[0,1]]";
    on "megatron_config" {|{"hidden_size":6}|};
    on "alora_invocation_tokens" "[1]";
    on "arrow_config" {|{"top_k":3}|};
    on "velora_config" {|{"rank":1}|};
    on "monteclora_config" {|{"n":2}|};
    on "kasa_config" {|{"k":1}|};
    on "use_bdlora" {|{"n":2}|};
    ( "an unknown key",
      "untied",
      [ ("use_new_thing", Some "1") ],
      Refused ("use_new_thing: 1" ^ unknown) );
    ( "an unknown key of a config without peft_version",
      "untied",
      [ ("peft_version", None); ("use_new_thing", Some {|"x"|}) ],
      Refused {|use_new_thing: "x", a key this module does not know|} );
    wrong "lora_alpha" {|"16"|} "a number";
    wrong "lora_alpha" "null" "a number";
    wrong "lora_dropout" "[]" "a number";
    wrong "use_rslora" "1" "a boolean";
    wrong "ensure_weight_tying" {|"yes"|} "a boolean";
    wrong "base_model_name_or_path" "3" "a string or null";
    wrong "revision" "false" "a string or null";
    ( "tied, r that is no integer",
      "tied",
      [ ("r", Some "2.5") ],
      Refused "r: 2.5, an integer expected" );
    ( "tied, rank_pattern that is no object",
      "tied",
      [ ("rank_pattern", Some "[]") ],
      Refused "rank_pattern: [], an object expected" );
    ( "tied, a rank that is no integer",
      "tied",
      [ ("rank_pattern", Some {|{"^lm_head$":"2"}|}) ],
      Refused {|rank_pattern: "2", an integer expected|} );
    tied_patterns "a key without operators, a name's last part" {|{"down":3}|}
      Loads;
    ( "tied, keys without operators, whole names and a last part",
      "tied",
      [
        ("r", Some "3");
        ("rank_pattern", Some {|{"embed_tokens":2,"lm_head":2,"up":2}|});
      ],
      Loads );
    tied_patterns "a key without operators, of another rank" {|{"down":2}|}
      (rank "blocks.0.down" 2 3);
    tied_patterns "a key without operators that ends a name's last part"
      {|{"own":3}|} (rank "blocks.0.down" 2 3);
    tied_patterns "a key without operators, a name's first part"
      {|{"blocks":3}|} (rank "blocks.0.down" 2 3);
    tied_patterns "two keys of one module, two ranks"
      {|{"down":3,"^blocks\\.0\\.down$":2}|}
      (two_keys {|"down"|} {|"^blocks\\.0\\.down$"|} "blocks.0.down" 3 2);
    tied_patterns "two keys of one module, one rank"
      {|{"down":3,"^blocks\\.0\\.down$":3}|} Loads;
    tied_patterns "a key with an alternation" {|{"down|up":3}|}
      (Refused ({|rank_pattern: "down|up"|} ^ pattern));
    tied_patterns "a key with a newline" {|{"down\n":3}|}
      (Refused {|rank_pattern: "down\n", a key that holds a newline|});
    tied_patterns "a pattern with a newline" {|{"^blocks\\.0\\.down\n$":3}|}
      (Refused
         {|rank_pattern: "^blocks\\.0\\.down\n$", a key that holds a newline|});
    tied_patterns "a pattern with an unescaped operator"
      {|{"^blocks.0.down$":3}|}
      (Refused ({|rank_pattern: "^blocks.0.down$"|} ^ pattern));
    tied_patterns "a pattern that ends in an escape" {|{"^down\\$":3}|}
      (Refused ({|rank_pattern: "^down\\$"|} ^ pattern));
    ("tied, another r", "tied", [ ("r", Some "4") ], rank "blocks.0.up" 4 2);
    ("tied, no r", "tied", [ ("r", None) ], rank "blocks.0.up" 8 2);
    ( "tied, no rank_pattern",
      "tied",
      [ ("rank_pattern", None) ],
      rank "blocks.0.down" 2 3 );
    ( "tied, a pattern for the head",
      "tied",
      [ ("rank_pattern", Some {|{"^blocks\\.0\\.down$":3,"^lm_head$":4}|}) ],
      rank "lm_head" 4 2 );
    ( "tied, every rank by its pattern",
      "tied",
      [
        ("r", Some "64");
        ( "rank_pattern",
          Some
            {|{"^blocks\\.0\\.down$":3,"^blocks\\.0\\.up$":2,"^embed_tokens$":2,"^lm_head$":2}|}
        );
      ],
      Loads );
    ("untied, another r", "untied", [ ("r", Some "64") ], Loads);
    ("untied, no r", "untied", [ ("r", None) ], Loads);
    ( "untied, an unanchored pattern of another rank",
      "untied",
      [ ("rank_pattern", Some {|{"up":7}|}) ],
      Loads );
    loads "fan_in_fan_out" "true";
    loads "task_type" {|"CAUSAL_LM"|};
    loads "inference_mode" "false";
    loads "init_lora_weights" "false";
    loads "init_lora_weights" {|"gaussian"|};
    loads "init_lora_weights" {|"eva"|};
    loads "init_lora_weights" {|"orthogonal"|};
    loads "init_lora_weights" {|"mica"|};
    loads "init_lora_weights" {|"nora"|};
    loads "target_modules" {|"up|embed_tokens|lm_head"|};
    loads "exclude_modules" {|["down"]|};
    loads "layers_to_transform" "[0]";
    loads "layers_pattern" {|"blocks"|};
    loads "megatron_core" {|"megatron.core"|};
    loads "qalora_group_size" "16";
    loads "eva_config" {|{"rho":2}|};
    loads "corda_config" {|{"cache_file":"corda.pt"}|};
    loads "astra_config" {|{"cache_file":"astra.pt"}|};
    loads "lora_ga_config" {|{"direction":"ArB2r"}|};
    loads "runtime_config" {|{"ephemeral_gpu_offload":true}|};
  ]
  @ List.concat_map off
      [ "use_dora"; "alpha_pattern"; "modules_to_save"; "use_new_thing" ]

let load_config_keys =
  cases "load reads a config's keys or refuses, naming the key"
    ~id:(fun (name, _, _, _) -> name)
    config_rows
    (fun (_, name, edits, outcome) ->
      let dir = edited name edits in
      match outcome with
      | Loads ->
          same_record (Peft.load f32 (golden // name)) (Peft.load f32 dir)
      | Refused message ->
          raises
            (Failure
               (Printf.sprintf "%s: %s: %s" by_load (dir // config_file) message))
            (fun () -> Peft.load f32 dir))

(* Keys with a default: a config without them reads as PEFT reads it. *)
let load_defaults () =
  let dir =
    edited "untied"
      [
        ("lora_alpha", None);
        ("use_rslora", None);
        ("lora_dropout", None);
        ("ensure_weight_tying", None);
        ("base_model_name_or_path", None);
        ("revision", None);
        ("bias", None);
        ("init_lora_weights", None);
      ]
  in
  let t = Peft.load f32 dir in
  same_record { (Peft.load f32 (golden // "untied")) with scale = Alpha 8. } t

let load_fields () =
  let dir =
    edited "untied"
      [
        ("lora_alpha", Some "0.3");
        ("use_rslora", Some "true");
        ("lora_dropout", Some "0.05");
        ("base_model_name_or_path", Some {|"meta-llama/Llama-3.2-1B"|});
        ("revision", Some {|"v1"|});
      ]
  in
  let t = Peft.load f32 dir in
  same_record
    {
      (Peft.load f32 (golden // "untied")) with
      scale = Rs_alpha 0.3;
      dropout = 0.05;
      base_model = Some "meta-llama/Llama-3.2-1B";
      revision = Some "v1";
    }
    t

(* PEFT gives the tied head of the first two the rank 8 of the config's [r],
   over factors of rank 2, and [blocks.0.up] of the third the rank of the first
   key that matches it: gen/adapters.py checks its multipliers. *)
let load_tied_refusals =
  let head =
    "lm_head: the config gives rank 8 and the factors have rank 2, under \
     ensure_weight_tying"
  in
  cases "load refuses a tied file whose module PEFT scales by another rank"
    ~id:fst
    [
      ("tied_head_rank", head);
      ("tied_pattern", head);
      ( "tied_two_keys",
        {|rank_pattern: "up" and "^blocks\\.0\\.up$" match blocks.0.up with ranks 3 and 1|}
      );
    ]
    (fun (name, message) ->
      let dir = golden // name in
      raises
        (Failure
           (Printf.sprintf "%s: %s: %s" by_load (dir // config_file) message))
        (fun () -> Peft.load f32 dir))

(* PEFT reads the config with Python's json, which keeps a key's last value. *)
let load_duplicates =
  let row name golden text message = (name, golden, text, message) in
  cases "load refuses a config that gives a key twice, naming the key"
    ~id:(fun (name, _, _, _) -> name)
    [
      row "lora_alpha" "untied" {|"lora_alpha": 32|} "lora_alpha: given twice";
      row "peft_type" "untied" {|"peft_type": "LOHA"|} "peft_type: given twice";
      row "bias" "untied" {|"bias": "all"|} "bias: given twice";
      row "ensure_weight_tying" "untied" {|"ensure_weight_tying": true|}
        "ensure_weight_tying: given twice";
      row "a key off both times" "untied" {|"use_dora": false|}
        "use_dora: given twice";
      row "a key that is not read" "untied" {|"task_type": null|}
        "task_type: given twice";
      row "rank_pattern" "tied" {|"rank_pattern": {}|}
        "rank_pattern: given twice";
    ]
    (fun (_, golden, text, message) ->
      let dir = appended golden text in
      raises
        (Failure
           (Printf.sprintf "%s: %s: %s" by_load (dir // config_file) message))
        (fun () -> Peft.load f32 dir))

(* Under ensure_weight_tying load reads rank_pattern's keys. *)
let load_duplicate_patterns =
  let pattern = {|"^blocks\\.0\\.down$"|} in
  cases "load refuses a rank_pattern that gives a pattern twice"
    ~id:(fun (name, _, _) -> name)
    [
      ( "tied",
        [ ("ensure_weight_tying", Some "true") ],
        Refused ("rank_pattern: " ^ pattern ^ ": given twice") );
      ("not tied", [ ("ensure_weight_tying", Some "false") ], Loads);
    ]
    (fun (_, edits, outcome) ->
      let dir =
        edited "tied"
          (( "rank_pattern",
             Some (Printf.sprintf "{%s: 3, %s: 3}" pattern pattern) )
          :: edits)
      in
      match outcome with
      | Loads ->
          same_record
            { (Peft.load f32 (golden // "tied")) with tied = false }
            (Peft.load f32 dir)
      | Refused message ->
          raises
            (Failure
               (Printf.sprintf "%s: %s: %s" by_load (dir // config_file) message))
            (fun () -> Peft.load f32 dir))

(* A directory whose file holds [entries], with a config that refuses
   nothing. *)
let with_entries entries =
  let dir = temp_dir () in
  write (dir // config_file) {|{"peft_type": "LORA"}|};
  Nx_io_unix.save (dir // weights_file)
    (Nx_io.Safetensors.encode (Archive.of_list entries))
  |> Result.error_to_failure;
  dir

let zeros shape = Nx.P (Nx.zeros f32 shape)
let x_a = (prefix ^ "x.lora_A.weight", zeros [| 2; 4 |])
let x_b = (prefix ^ "x.lora_B.weight", zeros [| 3; 2 |])

let entry_rows =
  let p = prefix in
  let factors a b =
    Printf.sprintf "%sx: factors %s and %s are not [r; n] and [m; r], r >= 1" p
      a b
  in
  [
    ( "no prefix",
      [ x_a; x_b; ("y.lora_A.weight", zeros [| 2; 4 |]) ],
      {|y.lora_A.weight: no "base_model.model." prefix|} );
    ( "a DoRA magnitude",
      [ x_a; x_b; (p ^ "x.lora_magnitude_vector", zeros [| 3 |]) ],
      p ^ "x.lora_magnitude_vector: not an entry of a low-rank adapter" );
    ( "a factor's bias",
      [ x_a; x_b; (p ^ "x.lora_B.bias", zeros [| 3 |]) ],
      p ^ "x.lora_B.bias: not an entry of a low-rank adapter" );
    ( "a parameter of a parameter",
      [ x_a; x_b; (p ^ "x.base_layer.a.b", zeros [| 3 |]) ],
      p ^ "x.base_layer.a.b: not an entry of a low-rank adapter" );
    ( "a factor of no module",
      [ x_a; x_b; (p ^ ".lora_A.weight", zeros [| 2; 4 |]) ],
      p ^ ".lora_A.weight: not an entry of a low-rank adapter" );
    ( "lora_A alone",
      [ x_a ],
      Printf.sprintf "%sx.lora_A.weight: no %sx.lora_B.weight" p p );
    ( "lora_B alone",
      [ x_b ],
      Printf.sprintf "%sx.lora_B.weight: no %sx.lora_A.weight" p p );
    ( "lora_embedding_A alone",
      [ (p ^ "x.lora_embedding_A", zeros [| 2; 5 |]) ],
      Printf.sprintf "%sx.lora_embedding_A: no %sx.lora_embedding_B" p p );
    ( "lora_embedding_B alone",
      [ (p ^ "x.lora_embedding_B", zeros [| 3; 2 |]) ],
      Printf.sprintf "%sx.lora_embedding_B: no %sx.lora_embedding_A" p p );
    ( "factors of both kinds",
      [
        x_a;
        x_b;
        (p ^ "x.lora_embedding_A", zeros [| 2; 5 |]);
        (p ^ "x.lora_embedding_B", zeros [| 3; 2 |]);
      ],
      p ^ "x: both a linear and an embedding adapter" );
    ( "a convolution's factors",
      [
        (p ^ "x.lora_A.weight", zeros [| 2; 4; 3; 3 |]);
        (p ^ "x.lora_B.weight", zeros [| 3; 2; 1; 1 |]);
      ],
      factors "[2; 4; 3; 3]" "[3; 2; 1; 1]" );
    ( "factors of two ranks",
      [ x_a; (p ^ "x.lora_B.weight", zeros [| 3; 3 |]) ],
      factors "[2; 4]" "[3; 3]" );
    ( "factors of rank 0",
      [
        (p ^ "x.lora_A.weight", zeros [| 0; 4 |]);
        (p ^ "x.lora_B.weight", zeros [| 3; 0 |]);
      ],
      factors "[0; 4]" "[3; 0]" );
    ( "a table's factors of two ranks",
      [
        (p ^ "x.lora_embedding_A", zeros [| 2; 5 |]);
        (p ^ "x.lora_embedding_B", zeros [| 3; 1 |]);
      ],
      factors "[2; 5]" "[3; 1]" );
    ( "an int32 factor",
      [ x_a; (p ^ "x.lora_B.weight", Nx.P (Nx.zeros Nx.int32 [| 3; 2 |])) ],
      Printf.sprintf "%sx.lora_B.weight: dtype int32 is not %s" p four_names );
    ( "an 8-bit float factor",
      [
        (p ^ "x.lora_A.weight", Nx.P (Nx.zeros Nx.float8_e5m2 [| 2; 4 |])); x_b;
      ],
      Printf.sprintf "%sx.lora_A.weight: dtype float8_e5m2 is not %s" p
        four_names );
    ( "a parameter of a module without factors",
      [ x_a; x_b; (p ^ "y.base_layer.weight", zeros [| 3; 4 |]) ],
      p ^ "y.base_layer.weight: a parameter of a module without factors" );
    ( "no factors",
      [ (p ^ "y.base_layer.weight", zeros [| 3; 4 |]) ],
      "no factors" );
  ]

let load_entries =
  cases "load refuses an entry that is no factor of a low-rank adapter"
    ~id:(fun (name, _, _) -> name)
    entry_rows
    (fun (_, entries, message) ->
      let dir = with_entries entries in
      raises
        (Failure
           (Printf.sprintf "%s: %s: %s" by_load (dir // weights_file) message))
        (fun () -> Peft.load f32 dir))

(* A module may be named as an entry's suffix is: the last suffix says what an
   entry holds. *)
let load_names () =
  let p = prefix in
  let m = "x.base_layer.y.lora_A.weight" in
  let dir =
    with_entries
      [
        (p ^ m ^ ".lora_A.weight", zeros [| 2; 4 |]);
        (p ^ m ^ ".lora_B.weight", zeros [| 3; 2 |]);
        (p ^ m ^ ".base_layer.bias", zeros [| 3 |]);
      ]
  in
  let t = Peft.load f32 dir in
  equal ~msg:"linear" (list string) [ m ] (List.map fst t.linear);
  equal ~msg:"base" (list string) [ m ^ ".bias" ] (Archive.names t.base)

(* Python's [$] also matches before a final newline, and its [.] matches no
   newline: PEFT gives "b.up\n" the rank 3 of the key "up", and "a\nb.up" the
   config's 2. load refuses both names, first in name order, so that a key
   matches a name as the format states. *)
let load_newlines () =
  let factors m r =
    [
      (prefix ^ m ^ ".lora_A.weight", zeros [| r; 4 |]);
      (prefix ^ m ^ ".lora_B.weight", zeros [| 3; r |]);
    ]
  in
  let dir = with_entries (factors "b.up\n" 3 @ factors "a\nb.up" 2) in
  write (dir // config_file)
    {|{"peft_type": "LORA", "ensure_weight_tying": true, "r": 2, "rank_pattern": {"up": 3}}|};
  raises
    (Failure
       (Printf.sprintf "%s: %s: %S: a module name that holds a newline" by_load
          (dir // weights_file) (prefix ^ "a\nb.up")))
    (fun () -> Peft.load f32 dir)

let load_files =
  let config = {|{"peft_type": "LORA"}|} in
  let dir files =
    let dir = temp_dir () in
    List.iter (fun (name, text) -> write (dir // name) text) files;
    dir
  in
  let row name files message = (name, files, fun dir -> dir ^ message) in
  let in_config name files message =
    (name, files, fun dir -> (dir // config_file) ^ message)
  in
  cases "load refuses a directory without its two files"
    ~id:(fun (n, _, _) -> n)
    [
      row "an empty directory" [] ": no adapter_config.json";
      row "no config" [ (weights_file, "") ] ": no adapter_config.json";
      row "no factors"
        [ (config_file, config) ]
        ": no adapter_model.safetensors or adapter_model.bin";
      in_config "a config that is no object"
        [ (config_file, "[]"); (weights_file, "") ]
        ": not a JSON object";
      in_config "a config that is not JSON"
        [ (config_file, {|{"peft_type": |}); (weights_file, "") ]
        ": not a JSON object";
    ]
    (fun (_, files, message) ->
      let dir = dir files in
      raises
        (Failure (by_load ^ ": " ^ message dir))
        (fun () -> Peft.load f32 dir))

(* A checkpoint of PyTorch's legacy format that holds one object, [m.C()]. *)
let object_checkpoint =
  "\x80\x02\x8a\x0a\x6c\xfc\x9c\x46\xf9\x20\x6a\xa8\x50\x19."
  ^ "\x80\x02M\xe9\x03." ^ "\x80\x02}." ^ "\x80\x02cm\nC\n)R." ^ "\x80\x02]."

(* A file of another format, or a pickle of no state dict, fails as Nx_io does,
   under load's name. *)
let load_bad_file =
  cases "load fails on a bad file of factors" ~id:fst
    [
      ("SafeTensors", (weights_file, "not safetensors"));
      ("a pickle", (pickle_file, "not a checkpoint"));
      ("an object", (pickle_file, object_checkpoint));
    ]
    (fun (_, (name, text)) ->
      let dir = temp_dir () in
      write (dir // config_file) {|{"peft_type": "LORA"}|};
      write (dir // name) text;
      raises_match
        (Exn.failure ~sub:(Printf.sprintf "%s: %s: " by_load (dir // name)))
        (fun () -> Peft.load f32 dir))

let load_refuses_dtype =
  cases "load raises Invalid_argument for a dtype it does not read"
    ~id:(fun (Dtype dt) -> Nx.Dtype.name dt)
    Nx.[ Dtype float8_e4m3fn; Dtype float8_e5m2; Dtype float4_e2m1fn ]
    (fun (Dtype dt) ->
      raises
        (Invalid_argument
           (Printf.sprintf "%s: dtype %s is not %s" by_load (Nx.Dtype.name dt)
              four_names))
        (fun () -> Peft.load dt (golden // "tied")))

(* save *)

type any = Any : (float, 'c) Nx.dtype * 'c Peft.t -> any

(* Mostly [± m 2^e], and now and then a zero of either sign, NaN, an infinity or
   any float. A dtype without one of them holds what [Nx.cast] makes of it. *)
let element =
  let open Gen in
  let finite =
    let+ negative = bool
    and+ m = of_list [ 1.; 3. ]
    and+ e = int_range (-2) 2 in
    (if negative then -.m else m) *. Float.ldexp 1. e
  in
  frequency
    [
      (24, finite);
      (2, of_list [ 0.; -0. ]);
      (1, of_list [ nan; infinity; neg_infinity ]);
      (1, any_float);
    ]

let tensor dt shape =
  Gen.map (of_floats dt shape)
    (Gen.array ~size:(Gen.constant (size shape)) element)

(* An adapter of a matrix [[| outputs; inputs |]], either extent now and then
   0. *)
let any_adapter dt =
  let open Gen in
  let extent = frequency [ (1, constant 0); (9, int_range 1 3) ] in
  let* rank = int_range 1 3 and+ outputs = extent and+ inputs = extent in
  let+ a = tensor dt [| rank; inputs |]
  and+ b = tensor dt [| outputs; rank |] in
  { Lora.a; b }

(* Names with every operator of a regular expression, with the suffixes of
   entries inside them, and outside ASCII. *)
let module_names =
  [
    "m";
    "model.layers.0.self_attn.q_proj";
    "a+b";
    "w[0]";
    "(p)|q";
    "c\\d";
    "e^f$";
    "g*h?";
    "{k}";
    "x.lora_A.weight";
    "y.base_layer.z";
    "tok.lora_embedding_A";
    "\xc3\xa9t\xc3\xa9";
    "s p";
  ]

let operators = "\\.^$*+?()[]{}|"
let has_operator m = String.exists (String.contains operators) m

let alphas =
  [
    1.; 16.; 0.1; 1. /. 3.; -3.; 0.; -0.; 1e-7; 1e22; 4.9e-324; Float.max_float;
  ]

let strings = [ "raven/tiny"; "main"; ""; "a \"q\" \\ \xc3\xa9\n" ]

let any_record =
  let open Gen in
  let* (Dtype dt) = of_list dtypes in
  let* all = permutation module_names and+ count = int_range 1 4 in
  let names = List.filteri (fun i _ -> i < count) all in
  let* kinds = list ~size:(constant (List.length names)) bool in
  let* ls = list ~size:(constant (List.length names)) (any_adapter dt) in
  let modules = List.combine names (List.combine kinds ls) in
  let of_kind k =
    List.filter_map
      (fun (m, (kind, l)) -> if kind = k then Some (m, l) else None)
      modules
  in
  let base_entry m =
    let* kept = of_list [ None; None; Some "weight"; Some "bias" ] in
    match kept with
    | None -> constant []
    | Some p ->
        let+ x =
          one_of
            [
              map (fun x -> Nx.P x) (tensor dt [| 2; 2 |]);
              map (fun x -> Nx.P x) (tensor f32 [| 3 |]);
              constant (Nx.P (Nx.create Nx.int64 [| 2 |] [| 7L; -1L |]));
            ]
        in
        [ (m ^ "." ^ p, x) ]
  in
  let rec bases = function
    | [] -> constant []
    | m :: rest ->
        let+ e = base_entry m and+ rest = bases rest in
        e @ rest
  in
  let+ rs = bool
  and+ alpha = of_list alphas
  and+ dropout = of_list [ 0.; 0.1; 0.5; Float.pred 1. ]
  and+ tied = bool
  and+ base_model = option (of_list strings)
  and+ revision = option (of_list strings)
  and+ base = bases names in
  Any
    ( dt,
      {
        Peft.scale = (if rs then Rs_alpha alpha else Alpha alpha);
        dropout;
        tied;
        base_model;
        revision;
        linear = of_kind true;
        embedding = of_kind false;
        base = Archive.of_list base;
      } )

let pp_any ppf (Any (dt, t)) =
  let names l = String.concat ", " (List.map (Printf.sprintf "%S") l) in
  let shapes l =
    String.concat ", "
      (List.map
         (fun (m, (l : _ Lora.t)) ->
           Format.asprintf "%S %a %a" m Nx.pp_shape (Nx.shape l.a) Nx.pp_shape
             (Nx.shape l.b))
         l)
  in
  Format.fprintf ppf
    "@[<v>%s, %a, dropout %h, tied %b@,linear %s@,embedding %s@,base %s@]"
    (Nx.Dtype.name dt) pp_scale t.scale t.dropout t.tied (shapes t.linear)
    (shapes t.embedding)
    (names (Archive.names t.base))

let rank_of (_, (l : _ Lora.t)) = Nx.dim 0 l.a

let save_round_trip =
  prop "load gives back the record save wrote, its modules in name order"
    (Gen.with_pp pp_any any_record) (fun (Any (dt, t)) ->
      let modules = t.linear @ t.embedding in
      let special (_, (l : _ Lora.t)) =
        Array.exists Float.is_nan (floats l.a)
        || Array.exists Float.is_nan (floats l.b)
      in
      let empty (_, (l : _ Lora.t)) =
        size (Nx.shape l.a) = 0 || size (Nx.shape l.b) = 0
      in
      List.iter
        (fun (Dtype d) -> cover (Nx.Dtype.name d) (Nx.Dtype.equal d dt))
        dtypes;
      cover "tied" t.tied;
      cover "not tied" (not t.tied);
      cover "linear and embedding modules" (t.linear <> [] && t.embedding <> []);
      cover "a name with an operator"
        (List.exists (fun (m, _) -> has_operator m) modules);
      cover "modules of two ranks"
        (List.exists (fun m -> rank_of m <> rank_of (List.hd modules)) modules);
      cover "a NaN" (List.exists special modules);
      cover "a factor without elements" (List.exists empty modules);
      cover "a base entry" (Archive.names t.base <> []);
      (* A directory that does not exist, which save makes. *)
      let dir = temp_dir () // "adapters" // "r1" in
      Peft.save dir t;
      equal ~msg:"files" (list string)
        [ config_file; weights_file ]
        (listing dir);
      same_record
        { t with linear = by_name t.linear; embedding = by_name t.embedding }
        (Peft.load dt dir))

(* What the format gives a record's entries: a table's factors go transposed,
   and a base entry under its module's base layer. *)
let save_entries () =
  let linear = adapter f32 ~rank:2 ~outputs:3 ~inputs:4 () in
  let table = adapter f32 ~from:1 ~rank:1 ~outputs:5 ~inputs:2 () in
  let weight = ramp f32 [| 5; 2 |] and bias = ramp Nx.float16 [| 3 |] in
  let t =
    record
      ~linear:[ ("layers.0.q", linear) ]
      ~embedding:[ ("tok", table) ]
      ~base:
        (Archive.of_list
           [ ("tok.weight", Nx.P weight); ("layers.0.q.bias", Nx.P bias) ])
      ()
  in
  let dir = temp_dir () in
  Peft.save dir t;
  let path = dir // weights_file in
  let p = prefix in
  equal ~msg:"entries" entries
    (List.sort compare
       [
         (p ^ "layers.0.q.lora_A.weight", entry_of (Nx.P linear.a));
         (p ^ "layers.0.q.lora_B.weight", entry_of (Nx.P linear.b));
         (p ^ "layers.0.q.base_layer.bias", entry_of (Nx.P bias));
         (p ^ "tok.lora_embedding_A", entry_of (Nx.P (Nx.transpose table.b)));
         (p ^ "tok.lora_embedding_B", entry_of (Nx.P (Nx.transpose table.a)));
         (p ^ "tok.base_layer.weight", entry_of (Nx.P weight));
       ])
    (entries_of
       (Nx_io_unix.load path Nx_io.Safetensors.decode |> Result.error_to_failure));
  equal ~msg:"metadata"
    (list (pair string string))
    [ ("format", "pt") ]
    (Nx_io_unix.load path Nx_io.Safetensors.decode_metadata
    |> Result.error_to_failure)

(* The config of the record that is the golden raven/tied: the keys load reads,
   then what PEFT needs to rebuild the layers. [r] is the rank of two modules of
   four, and the two others have a pattern each. The layout and the order of the
   keys are a baseline: the format promises neither. *)
let save_config () =
  let (Peft_records.Record t) = Peft_records.tied in
  let dir = temp_dir () in
  Peft.save dir t;
  expect (read (dir // config_file))
  @@ __POS_OF__
       {|
    {
      "base_model_name_or_path": "raven/tiny",
      "bias": "none",
      "ensure_weight_tying": true,
      "inference_mode": true,
      "lora_alpha": 2.5,
      "lora_dropout": 0.25,
      "peft_type": "LORA",
      "r": 2,
      "rank_pattern": {
        "^blocks\\.0\\.down$": 3,
        "^blocks\\.0\\.up$": 1
      },
      "revision": "main",
      "target_modules": [
        "blocks.0.down",
        "blocks.0.up",
        "embed_tokens",
        "lm_head"
      ],
      "task_type": null,
      "use_rslora": false
    }
  |}

(* gen/adapters.py loaded these bytes in PEFT. *)
let save_goldens =
  cases "save writes the bytes PEFT was given" ~id:fst Peft_records.all
    (fun (name, Peft_records.Record t) ->
      let dir = temp_dir () in
      Peft.save dir t;
      List.iter
        (fun file ->
          equal ~msg:file string
            (read (golden // "raven" // name // file))
            (read (dir // file)))
        [ config_file; weights_file ])

(* [r] and [rank_pattern] of the config save writes for modules of [ranks]. *)
let save_ranks =
  let config ranks =
    let linear =
      List.mapi
        (fun i rank ->
          (Printf.sprintf "m%d" i, adapter f32 ~rank ~outputs:2 ~inputs:2 ()))
        ranks
    in
    let dir = temp_dir () in
    Peft.save dir (record ~linear ());
    let mems = members (read (dir // config_file)) in
    let find key =
      json_text (snd (Option.get (Jsont.Json.find_mem key mems)))
    in
    (find "r", find "rank_pattern")
  in
  cases "save writes the rank of most modules as r, the lowest such"
    ~id:(fun (ranks, _, _) -> String.concat " " (List.map string_of_int ranks))
    [
      ([ 4 ], "4", "{}");
      ([ 2; 1 ], "1", {|{"^m0$":2}|});
      ([ 1; 2; 2 ], "2", {|{"^m0$":1}|});
      ([ 3; 3; 2; 2; 1 ], "2", {|{"^m0$":3,"^m1$":3,"^m4$":1}|});
      ([ 16; 16; 16 ], "16", "{}");
    ]
    (fun (ranks, r, patterns) ->
      equal (pair string string) (r, patterns) (config ranks))

let by_save = "Kaun_hf.Peft.save"

let save_refuses =
  let fits = adapter f32 ~rank:2 ~outputs:3 ~inputs:4 () in
  let zeros dt a b = { Lora.a = Nx.zeros dt a; b = Nx.zeros dt b } in
  let one = record ~linear:[ ("m", fits) ] () in
  let base name = Archive.of_list [ (name, Nx.P (Nx.zeros f32 [| 3 |])) ] in
  let base_of dt =
    Archive.of_list [ ("m.weight", Nx.P (Nx.zeros dt [| 3 |])) ]
  in
  let lacks dt =
    Printf.sprintf
      "Nx_io.Safetensors.encode: base_model.model.m.base_layer.weight: \
       SafeTensors has no %s"
      (Nx.Dtype.name dt)
  in
  (* A directory that holds a record: a refusal leaves it as it is, and the
     record loads from it. *)
  let refuse name message t =
    invalid name by_save message (fun () ->
        let dir = temp_dir () in
        Peft.save dir one;
        let held = List.map (fun f -> (f, read (dir // f))) (listing dir) in
        Fun.protect
          ~finally:(fun () ->
            equal ~msg:"the directory"
              (list (pair string string))
              held
              (List.map (fun f -> (f, read (dir // f))) (listing dir));
            same_record ~msg:"the record" one (Peft.load f32 dir))
          (fun () -> Peft.save dir t))
  in
  refusals "save raises before it changes the directory"
    [
      refuse "no module" "no module" (record ());
      refuse "an empty name" "an empty module name"
        (record ~linear:[ ("", fits) ] ());
      refuse "a module in both lists" "m: in both lists"
        (record ~linear:[ ("m", fits) ] ~embedding:[ ("m", fits) ] ());
      refuse "a linear module twice" "m: twice"
        (record ~linear:[ ("m", fits); ("n", fits); ("m", fits) ] ());
      refuse "an embedding module twice" "m: twice"
        (record ~embedding:[ ("m", fits); ("m", fits) ] ());
      refuse "factors of two ranks"
        "m: factors [2; 4] and [3; 3] are not [r; n] and [m; r], r >= 1"
        (record ~linear:[ ("m", zeros f32 [| 2; 4 |] [| 3; 3 |]) ] ());
      refuse "factors of rank 0"
        "m: factors [0; 4] and [3; 0] are not [r; n] and [m; r], r >= 1"
        (record ~embedding:[ ("m", zeros f32 [| 0; 4 |] [| 3; 0 |]) ] ());
      refuse "factors that are no matrices"
        "m: factors [2; 4; 1] and [3; 2] are not [r; n] and [m; r], r >= 1"
        (record ~linear:[ ("m", zeros f32 [| 2; 4; 1 |] [| 3; 2 |]) ] ());
      refuse "an 8-bit float dtype"
        ("dtype float8_e5m2 is not " ^ four_names)
        (record
           ~linear:[ ("m", zeros Nx.float8_e5m2 [| 2; 4 |] [| 3; 2 |]) ]
           ());
      refuse "a scale that is NaN" "scale nan is not finite"
        { one with scale = Alpha nan };
      refuse "a scale that is infinite" "scale inf is not finite"
        { one with scale = Rs_alpha infinity };
      refuse "a dropout of 1" "dropout 1 is outside [0; 1)"
        { one with dropout = 1. };
      refuse "a negative dropout" "dropout -0.1 is outside [0; 1)"
        { one with dropout = -0.1 };
      refuse "a dropout that is NaN" "dropout nan is outside [0; 1)"
        { one with dropout = nan };
      refuse "a name that is not UTF-8" {|the module name "a\255" is not UTF-8|}
        (record ~linear:[ ("a\xff", fits) ] ());
      refuse "a name with a newline" {|the module name "a\n" holds a newline|}
        (record ~embedding:[ ("a\n", fits) ] ());
      refuse "a base_model that is not UTF-8" {|base_model "\192" is not UTF-8|}
        { one with base_model = Some "\xc0" };
      refuse "a revision that is not UTF-8" {|revision "\192" is not UTF-8|}
        { one with revision = Some "\xc0" };
      refuse "a base entry of another module"
        "n.weight: an entry of base whose module has no adapter"
        { one with base = base "n.weight" };
      refuse "a base entry of no module"
        "weight: an entry of base whose module has no adapter"
        { one with base = base "weight" };
      refuse "a base entry named as a factor"
        "m.lora_embedding_A: an entry of base whose name load reads otherwise"
        { one with base = base "m.lora_embedding_A" };
      refuse "a base entry without a parameter"
        "m.: an entry of base whose name load reads otherwise"
        (record ~linear:[ ("m", fits) ] ~base:(base "m.") ());
      refuse "a base entry that is not UTF-8"
        {|the base entry "m.w\255" is not UTF-8|}
        { one with base = base "m.w\xff" };
      refuse "a uint4 base entry" (lacks Nx.uint4)
        { one with base = base_of Nx.uint4 };
      refuse "a float4_e2m1fn base entry" (lacks Nx.float4_e2m1fn)
        { one with base = base_of Nx.float4_e2m1fn };
      refuse "a complex128 base entry" (lacks Nx.complex128)
        { one with base = base_of Nx.complex128 };
    ]

let save_replaces () =
  let dir = temp_dir () in
  let first =
    record ~scale:(Lora.Alpha 16.)
      ~linear:[ ("m", adapter f32 ~rank:2 ~outputs:3 ~inputs:4 ()) ]
      ()
  in
  let second =
    record ~scale:(Lora.Rs_alpha 1.)
      ~embedding:[ ("e", adapter f32 ~rank:1 ~outputs:5 ~inputs:2 ()) ]
      ()
  in
  Peft.save dir first;
  Peft.save dir second;
  equal ~msg:"files" (list string) [ config_file; weights_file ] (listing dir);
  same_record second (Peft.load f32 dir)

(* [path] as a directory that is not empty, which no file can replace. *)
let blocked path =
  Sys.mkdir path 0o755;
  write (path // "held") ""

let first_record =
  record ~linear:[ ("m", adapter f32 ~rank:2 ~outputs:3 ~inputs:4 ()) ] ()

let second_record =
  record ~scale:(Lora.Rs_alpha 1.)
    ~embedding:[ ("e", adapter f32 ~rank:1 ~outputs:5 ~inputs:2 ()) ]
    ()

(* The factors cannot replace the old ones. Reinstating the config must preserve
   even content the loader would not understand. *)
let save_fails_factors () =
  let dir = temp_dir () in
  Peft.save dir first_record;
  let config = "an earlier config" in
  write (dir // config_file) config;
  Sys.remove (dir // weights_file);
  blocked (dir // weights_file);
  raises_match
    (fun e -> Exn.failure ~sub:(by_save ^ ": ") e)
    (fun () -> Peft.save dir second_record);
  equal ~msg:"the config" string config (read (dir // config_file));
  equal ~msg:"the factors" (list string) [ "held" ]
    (listing (dir // weights_file))

let save_blocked_config () =
  let dir = temp_dir () in
  Peft.save dir first_record;
  let weights = read (dir // weights_file) in
  Sys.remove (dir // config_file);
  blocked (dir // config_file);
  raises_match (Exn.failure ~sub:config_file) (fun () ->
      Peft.save dir second_record);
  equal string weights (read (dir // weights_file));
  equal (list string) [ "held" ] (listing (dir // config_file));
  equal (list string) [ config_file; weights_file ] (listing dir)

(* A save in a child whose files may not grow. Even restoring the old config by
   writing its bytes would fail. *)
let save_full () =
  if Sys.win32 then skip ~reason:"sh and ulimit are POSIX's" ();
  let dir = temp_dir () in
  Peft.save dir first_record;
  let script = {|trap "" XFSZ; ulimit -f 0; exec ./save_restore.exe "$1"|} in
  let ic =
    Unix.open_process_args_in "/bin/sh" [| "sh"; "-c"; script; "sh"; dir |]
  in
  let message = In_channel.input_all ic in
  (match Unix.close_process_in ic with
  | WEXITED 0 -> ()
  | _ -> failf "the child: %s" message);
  equal ~msg:"the directory" (list string)
    [ config_file; weights_file ]
    (listing dir);
  same_record first_record (Peft.load f32 dir);
  equal ~msg:"the failure" string
    (Printf.sprintf "%s: %s: %s" by_save (dir // weights_file)
       (Unix.error_message EFBIG))
    message

(* A record loaded from a directory reads its factors where the file is mapped.
   A save over the directory replaces the file, and the record keeps reading the
   old one. *)
let save_over_loaded () =
  let dir = temp_dir () in
  Peft.save dir first_record;
  let loaded = Peft.load f32 dir in
  Peft.save dir second_record;
  same_record ~msg:"the new record" second_record (Peft.load f32 dir);
  same_record ~msg:"the loaded record" first_record loaded

let save_no_directory () =
  let file = temp_file () in
  let t =
    record ~linear:[ ("m", adapter f32 ~rank:2 ~outputs:3 ~inputs:4 ()) ] ()
  in
  raises_match
    (fun e -> Exn.failure ~sub:(by_save ^ ": ") e)
    (fun () -> Peft.save (file // "adapters") t)

(* tied_adapter *)

let by_tied = "Kaun_hf.Peft.tied_adapter"

(* A table's adapter whose first element of [a] is [x]. *)
let table_adapter ?(rank = 2) x =
  let l = adapter f32 ~rank ~outputs:vocab ~inputs:dim () in
  let a = floats l.a in
  a.(0) <- x;
  { l with a = of_floats f32 [| rank; dim |] a }

(* A record's modules "e" and "h", and the adapter of the table they share or
   the refusal, less the name of the function and the path. *)
let tied_rows =
  let l = table_adapter 0.5 in
  let xs = Array.init (vocab * dim) float_of_int in
  let table ?(dt = Dtype f32) xs =
    let (Dtype dt) = dt in
    Nx.P (of_floats dt [| vocab; dim |] xs)
  in
  let other = Array.mapi (fun i x -> if i = 4 then -.x else x) xs in
  let held e h =
    record
      ~linear:[ ("h", l) ]
      ~embedding:[ ("e", l) ]
      ~base:(Archive.of_list [ ("e.weight", e); ("h.weight", h) ])
      ()
  in
  let differ =
    "e.weight and h.weight: base holds two different weights of one tied table"
  in
  [
    ("equal base weights", held (table xs) (table xs), Ok (Some l));
    ( "the table's base weight alone",
      record
        ~linear:[ ("h", l) ]
        ~embedding:[ ("e", l) ]
        ~base:(Archive.of_list [ ("e.weight", table xs) ])
        (),
      Ok (Some l) );
    ( "base weights that differ in one element",
      held (table xs) (table other),
      Error differ );
    ( "base weights of two dtypes",
      held (table xs) (table ~dt:(Dtype f64) xs),
      Error differ );
    ( "base weights of two shapes",
      held (table xs) (Nx.P (of_floats f32 [| dim; vocab |] xs)),
      Error differ );
    ("neither", record (), Ok None);
    ( "equal adapters",
      record ~linear:[ ("h", l) ] ~embedding:[ ("e", l) ] (),
      Ok (Some l) );
    ( "equal adapters in a record that is not tied",
      record ~tied:false
        ~linear:[ ("h", table_adapter 0.5) ]
        ~embedding:[ ("e", l) ]
        (),
      Ok (Some l) );
    ( "equal adapters with a NaN",
      record
        ~linear:[ ("h", table_adapter nan) ]
        ~embedding:[ ("e", table_adapter nan) ]
        (),
      Ok (Some (table_adapter nan)) );
    ( "adapters that differ in one element",
      record ~linear:[ ("h", table_adapter 0.25) ] ~embedding:[ ("e", l) ] (),
      Error "e and h hold different adapters of one tied table" );
    ( "adapters that differ in a zero's sign",
      record
        ~linear:[ ("h", table_adapter (-0.)) ]
        ~embedding:[ ("e", table_adapter 0.) ]
        (),
      Error "e and h hold different adapters of one tied table" );
    ( "adapters of two ranks",
      record
        ~linear:[ ("h", table_adapter ~rank:1 0.5) ]
        ~embedding:[ ("e", l) ]
        (),
      Error "e and h hold different adapters of one tied table" );
    ( "the table alone",
      record ~embedding:[ ("e", l) ] (),
      Error "e has an adapter and h has none: one side of a tied table" );
    ( "the head alone",
      record ~linear:[ ("h", l) ] (),
      Error "h has an adapter and e has none: one side of a tied table" );
    ( "a linear adapter for the table",
      record ~linear:[ ("e", l); ("h", l) ] (),
      Error "e: a linear adapter, an embedding asked for" );
    ( "an embedding adapter for the head",
      record ~embedding:[ ("e", l); ("h", l) ] (),
      Error "h: an embedding adapter, a linear layer asked for" );
  ]

let found = option (pair entry entry)

let found_of l =
  Option.map
    (fun (l : _ Lora.t) -> (entry_of (Nx.P l.a), entry_of (Nx.P l.b)))
    l

let tied_adapter =
  cases "tied_adapter is the one adapter of a table and its head, or raises"
    ~id:(fun (name, _, _) -> name)
    tied_rows
    (fun (_, t, outcome) ->
      let call () = Peft.tied_adapter ~embedding:"e" ~head:"h" t in
      match outcome with
      | Ok l -> equal found (found_of l) (found_of (call ()))
      | Error message -> raises (Failure (by_tied ^ ": " ^ message)) call)

(* to_adapters *)

let by_to = "Kaun_hf.Peft.to_adapters"

(* The same rule at a [Tied] target, naming the path. *)
let to_adapters_tied =
  let targets path =
    match T.Path.to_string path with
    | "tok.table" -> Some (Peft.Tied { embedding = "e"; head = "h" })
    | _ -> None
  in
  cases "to_adapters gives a Tied target tied_adapter's adapter, or raises"
    ~id:(fun (name, _, _) -> name)
    tied_rows
    (fun (_, t, outcome) ->
      let call () =
        Peft.to_adapters (module Tiny) ~targets t (zeros_tiny f32 ~tied:true)
      in
      match outcome with
      | Ok l ->
          equal laid
            [
              ("tok.table", found_of l);
              ("up.w", None);
              ("up.b", None);
              ("down.w", None);
            ]
            (laid_of (module Tiny) (call ()))
      | Error message ->
          raises (Failure (by_to ^ ": tok.table: " ^ message)) call)

(* PEFT's logits and raven's come from one float64 model, whose weights float32
   holds, by sums in two orders and two implementations of tanh: they differ by
   a few of float64's roundings of logits below 8, some 1e-15. A wrong
   multiplier or a factor read transposed moves a logit by more than 1e-2. *)
let logits_tolerance = 1e-11

let distance xs ys =
  let d = ref 0. in
  Array.iteri (fun i x -> d := Float.max !d (Float.abs (x -. ys.(i)))) xs;
  !d

let forwards =
  cases "an adapted model computes the logits PEFT computed" ~id:fst
    [ ("tied", true); ("tied_bare", true); ("untied", false) ]
    (fun (name, tied) ->
      let t = Peft.load f64 (golden // name) in
      let expected =
        Nx_io_unix.load
          (golden // "expected.safetensors")
          Nx_io.Safetensors.decode
        |> Result.error_to_failure
      in
      let ids = Archive.tensor Nx.int64 "ids" expected in
      let want = floats (Archive.tensor f64 name expected) in
      let close = array (float logits_tolerance) in
      let entries = checkpoint ~tied t.base in
      let model = tiny f64 ~tied entries in
      let logits model = floats (Tiny.apply model ids) in
      (* The adapters change the logits, so the agreement says something. *)
      greater ~msg:"what the adapters change" float_exact ~than:0.01
        (distance want (logits model));
      let adapters =
        Peft.to_adapters (module Tiny) ~targets:(targets ~tied) t model
      in
      let adapted = Lora.adapted (module Tiny) ~scale:t.scale model adapters in
      equal ~msg:"the adapted model" close want (logits adapted);
      equal ~msg:"its merged model" close want
        (logits (Lora.merged (module Tiny) adapted));
      (* The checkpoint with each adapted entry merged: a tied table once, which
         tied_adapter allows. *)
      if tied then
        is_some ~msg:"the table's one adapter"
          (Peft.tied_adapter ~embedding:"embed_tokens" ~head:"lm_head" t);
      let merge (name, w) =
        (name, Option.value (Peft.merge t name w) ~default:w)
      in
      let merged = Archive.of_list (List.map merge (Archive.to_list entries)) in
      equal ~msg:"the merged checkpoint" close want
        (logits (tiny f64 ~tied merged)))

(* The record of raven/tied carries a token table: a model built from the
   checkpoint's own is another model, which merge refuses to export. *)
let forwards_base () =
  let (Peft_records.Record t) = Peft_records.tied in
  let name = "embed_tokens.weight" in
  let stored =
    Nx_io_unix.load (golden // "base.safetensors") Nx_io.Safetensors.decode
    |> Result.error_to_failure
  in
  raises
    (Failure
       "Kaun_hf.Peft.merge: embed_tokens.weight: other elements than the \
        adapters' file holds for it") (fun () ->
      Peft.merge t name (Option.get (Archive.find name stored)));
  is_some ~msg:"the file's table"
    (Peft.merge t name (Option.get (Archive.find name t.base)))

(* Device sets: the host, two software devices, and four on a mesh of axes [x]
   and [y], for a matrix cut along both of its axes. *)

type 'd set = {
  on : 'd Nx.Placement.t;
  split : axis:int -> 'd Nx.Placement.t;
  grid : 'd Nx.Mesh.t option;
}

type any_set = Set : 'd set -> any_set

let host =
  Set { on = Nx.Host.on; split = (fun ~axis:_ -> Nx.Host.on); grid = None }

let software names =
  let rigs = List.map (fun n -> Result.get_ok (Rig.software n)) names in
  let (module D) = Nx.devices rigs in
  let grid =
    match rigs with
    | [ _; _; _; _ ] -> Some (Nx.Mesh.v D.v [ ("x", 2); ("y", 2) ])
    | _ -> None
  in
  Set { on = D.on; split = D.split; grid }

let two = lazy (software [ "kaun-peft-0"; "kaun-peft-1" ])

let four =
  lazy
    (software
       [ "kaun-peft-q0"; "kaun-peft-q1"; "kaun-peft-q2"; "kaun-peft-q3" ])

type where = Host | Whole | Outputs | Inputs | Both

let where_name = function
  | Host -> "the host"
  | Whole -> "two devices, whole"
  | Outputs -> "two devices, cut along outputs"
  | Inputs -> "two devices, cut along inputs"
  | Both -> "four devices, cut along both axes"

(* A witness for placements of one set: each set has its own brand. *)
let placement () =
  Testable.make ~pp:Nx.Placement.pp ~equal:(fun a b -> Nx.Placement.equal a b)

let closed y = Nx.place (Nx.Placement.closed (Nx.placement y)) y
let on_host y = entry_of (Nx.P (Nx.place Nx.Host.on (closed y)))

(* One linear layer's weight is the module "m". *)
let layer_targets path =
  match T.Path.to_string path with "w" -> Some (Peft.Linear "m") | _ -> None

let layer_ranks rank path =
  match T.Path.to_string path with "w" -> Some rank | _ -> None

(* An adapter with a NaN and a negative zero. *)
let odd_adapter dt ~rank ~outputs ~inputs =
  let l = adapter dt ~rank ~outputs ~inputs () in
  let a = floats l.a and b = floats l.b in
  a.(1) <- nan;
  b.(0) <- -0.;
  {
    Lora.a = of_floats dt [| rank; inputs |] a;
    b = of_floats dt [| outputs; rank |] b;
  }

let on_devices =
  cases
    "to_adapters lays an adapter where Lora.make lays one, and of_adapters \
     brings it back, bit for bit"
    ~id:where_name [ Host; Whole; Outputs; Inputs; Both ] (fun where ->
      let (Set d) =
        match where with
        | Host -> host
        | Whole | Outputs | Inputs -> Lazy.force two
        | Both -> Lazy.force four
      in
      let w_at =
        match where with
        | Host | Whole -> d.on
        | Outputs -> d.split ~axis:0
        | Inputs -> d.split ~axis:1
        | Both ->
            Nx.Placement.mesh (Option.get d.grid) [ (0, [ "x" ]); (1, [ "y" ]) ]
      in
      let layer =
        { Linear.w = Nx.place w_at (Nx.zeros Nx.bfloat16 [| 4; 6 |]); b = None }
      in
      let l = odd_adapter f32 ~rank:2 ~outputs:4 ~inputs:6 in
      let t = record ~scale:(Lora.Rs_alpha 3.) ~linear:[ ("m", l) ] () in
      let key = Nx.Rng.place d.on (Nx.Rng.key 0) in
      let made =
        Lora.make (module Linear) ~key ~ranks:(layer_ranks 2) f32 layer
      in
      let laid =
        Peft.to_adapters (module Linear) ~targets:layer_targets t layer
      in
      let made = Option.get made.w and placed = Option.get laid.w in
      equal ~msg:"where a lies" (placement ()) (Nx.placement made.a)
        (Nx.placement placed.a);
      equal ~msg:"where b lies" (placement ()) (Nx.placement made.b)
        (Nx.placement placed.b);
      equal ~msg:"a" entry (entry_of (Nx.P l.a)) (on_host placed.a);
      equal ~msg:"b" entry (entry_of (Nx.P l.b)) (on_host placed.b);
      ignore (Lora.adapted (module Linear) ~scale:t.scale layer laid);
      same_record ~msg:"of_adapters" t
        (Peft.of_adapters (module Linear) ~targets:layer_targets t laid);
      (* Factors cut along their rank axes come to the host whole. *)
      let cut =
        {
          Lora.a = Nx.place (d.split ~axis:0) l.a;
          b = Nx.place (d.split ~axis:1) l.b;
        }
      in
      same_record ~msg:"of_adapters, factors cut along their ranks" t
        (Peft.of_adapters
           (module Linear)
           ~targets:layer_targets t
           { Linear.w = Some cut; b = None }))

(* A record for the tiny model of zeros: its modules and their adapters. *)
let tiny_record ?(up = (1, wide, dim)) ?(extra = []) ?(embedding = []) () =
  let rank, outputs, inputs = up in
  record
    ~linear:(("blocks.0.up", adapter f32 ~rank ~outputs ~inputs ()) :: extra)
    ~embedding ()

let to_adapters_absent () =
  let t = tiny_record () in
  let model = zeros_tiny f32 ~tied:false in
  equal laid
    [
      ("tok.table", None);
      ("up.w", found_of (List.assoc_opt "blocks.0.up" t.linear));
      ("up.b", None);
      ("down.w", None);
      ("head.w", None);
    ]
    (laid_of
       (module Tiny)
       (Peft.to_adapters (module Tiny) ~targets:(targets ~tied:false) t model))

let to_adapters_refuses =
  let lay ?(targets = targets ~tied:false) t () =
    Peft.to_adapters (module Tiny) ~targets t (zeros_tiny f32 ~tied:false)
  in
  let lay_f64 t () =
    Peft.to_adapters
      (module Tiny)
      ~targets:(targets ~tied:false) t
      (zeros_tiny f64 ~tied:false)
  in
  let fits = adapter f32 ~rank:1 ~outputs:wide ~inputs:dim () in
  let both path =
    match T.Path.to_string path with
    | "up.w" | "down.w" -> Some (Peft.Linear "blocks.0.up")
    | _ -> None
  in
  let both_tied path =
    match T.Path.to_string path with
    | "tok.table" -> Some (Peft.Tied { embedding = "e"; head = "blocks.0.up" })
    | "up.w" -> Some (Peft.Linear "blocks.0.up")
    | _ -> None
  in
  let at_bias path =
    match T.Path.to_string path with
    | "up.b" -> Some (Peft.Linear "blocks.0.up")
    | _ -> None
  in
  let nowhere _ = None in
  refusals "to_adapters raises, naming the path or the module"
    [
      invalid "two paths that name one module" by_to
        "down.w: names blocks.0.up, as up.w does"
        (lay ~targets:both (tiny_record ()));
      invalid "a path that names a tied head's module" by_to
        "up.w: names blocks.0.up, as tok.table does"
        (lay ~targets:both_tied
           (record
              ~linear:[ ("blocks.0.up", table_adapter 0.5) ]
              ~embedding:[ ("e", table_adapter 0.5) ]
              ()));
      failure "an embedding adapter at a linear target" by_to
        "up.w: blocks.0.up: an embedding adapter, a linear layer asked for"
        (lay (record ~embedding:[ ("blocks.0.up", fits) ] ()));
      failure "a linear adapter at an embedding target" by_to
        "tok.table: embed_tokens: a linear adapter, an embedding asked for"
        (lay (record ~linear:[ ("embed_tokens", fits) ] ()));
      failure "factors of another matrix" by_to
        "up.w: blocks.0.up: factors [1; 4] and [3; 1], the matrix is [4; 3]"
        (lay (tiny_record ~up:(1, dim, wide) ()));
      failure "factors of two ranks" by_to
        "up.w: blocks.0.up: factors [2; 3] and [4; 1], the matrix is [4; 3]"
        (lay
           (record
              ~linear:
                [
                  ( "blocks.0.up",
                    {
                      Lora.a = Nx.zeros f32 [| 2; dim |];
                      b = Nx.zeros f32 [| wide; 1 |];
                    } );
                ]
              ()));
      invalid "a target that is no matrix" by_to
        "up.b: Lora.place: an adapter of a value of shape [4], which is no \
         matrix"
        (lay ~targets:at_bias (tiny_record ~up:(1, wide, 1) ()));
      invalid "a matrix that is not exact into the factors" by_to
        "up.w: Lora.place: float64 is not exact into the adapter's float32"
        (lay_f64 (tiny_record ()));
      failure "a module that no target names" by_to
        "blocks.0.up: an adapter that no parameter of the model names (1 of 1)"
        (lay ~targets:nowhere (tiny_record ()));
      failure "two modules that no target names" by_to
        "blocks.0.up: an adapter that no parameter of the model names (1 of 2)"
        (lay ~targets:nowhere (tiny_record ~embedding:[ ("z", fits) ] ()));
      failure "a module the model lacks" by_to
        "layers.9.q: an adapter that no parameter of the model names (1 of 1)"
        (lay (tiny_record ~extra:[ ("layers.9.q", fits) ] ()));
    ]

(* of_adapters *)

let by_of = "Kaun_hf.Peft.of_adapters"

(* A record for the tiny model of zeros at some dtype, tied or not, each matrix
   with an adapter or without. *)
type tiny_case =
  | Tiny_case : (float, 'c) Nx.dtype * bool * 'c Peft.t -> tiny_case

let tiny_case =
  let open Gen in
  let* (Dtype dt) = of_list dtypes and+ tied = bool in
  let factors ~outputs ~inputs =
    let* rank = int_range 1 3 in
    let+ a = tensor dt [| rank; inputs |]
    and+ b = tensor dt [| outputs; rank |] in
    { Lora.a; b }
  in
  let some name l =
    frequency [ (1, constant None); (2, map (fun l -> Some (name, l)) l) ]
  in
  let+ table = some "embed_tokens" (factors ~outputs:vocab ~inputs:dim)
  and+ up = some "blocks.0.up" (factors ~outputs:wide ~inputs:dim)
  and+ down = some "blocks.0.down" (factors ~outputs:dim ~inputs:wide)
  and+ head = some "lm_head" (factors ~outputs:vocab ~inputs:dim)
  and+ rs = bool
  and+ alpha = of_list alphas in
  (* A tied head has the table's adapter, and one of its own otherwise. *)
  let head =
    if tied then Option.map (fun (_, l) -> ("lm_head", l)) table else head
  in
  Tiny_case
    ( dt,
      tied,
      record
        ~scale:(if rs then Lora.Rs_alpha alpha else Lora.Alpha alpha)
        ~tied:(tied && table <> None)
        ~linear:(List.filter_map Fun.id [ down; up; head ])
        ~embedding:(Option.to_list table) () )

let of_adapters_law =
  prop
    "of_adapters holds the adapters to_adapters laid, under their modules in \
     name order"
    (Gen.with_pp
       (fun ppf (Tiny_case (dt, tied, t)) ->
         Format.fprintf ppf "model tied %b, %a" tied pp_any (Any (dt, t)))
       tiny_case)
    (fun (Tiny_case (dt, tied, t)) ->
      List.iter
        (fun (Dtype d) -> cover (Nx.Dtype.name d) (Nx.Dtype.equal d dt))
        dtypes;
      cover "a tied table with an adapter" t.tied;
      cover "a tied table without one" (tied && not t.tied);
      cover "a head of its own with an adapter"
        ((not tied) && List.mem_assoc "lm_head" t.linear);
      let model = zeros_tiny dt ~tied and targets = targets ~tied in
      let laid_out = Peft.to_adapters (module Tiny) ~targets t model in
      let held = Peft.of_adapters (module Tiny) ~targets t laid_out in
      same_record t held;
      equal ~msg:"laid again" laid
        (laid_of (module Tiny) laid_out)
        (laid_of
           (module Tiny)
           (Peft.to_adapters (module Tiny) ~targets held model)))

let of_adapters_refuses =
  let l = adapter f32 ~rank:1 ~outputs:wide ~inputs:dim () in
  let none =
    {
      Tiny.tok = { Embedding.table = None };
      up = { Linear.w = None; b = Some None };
      down = { Linear.w = None; b = None };
      head = None;
    }
  in
  let at_up = { none with up = { Linear.w = Some l; b = Some None } } in
  let at_both = { at_up with down = { Linear.w = Some l; b = None } } in
  let at_table = { at_up with tok = { Embedding.table = Some l } } in
  let hold ~targets adapters () =
    Peft.of_adapters
      (module Tiny)
      ~targets
      (Peft.empty ~scale:(Lora.Alpha 1.))
      adapters
  in
  let one path =
    match T.Path.to_string path with
    | "up.w" | "down.w" -> Some (Peft.Linear "m")
    | _ -> None
  in
  let tied_to_up path =
    match T.Path.to_string path with
    | "tok.table" -> Some (Peft.Tied { embedding = "e"; head = "m" })
    | "up.w" -> Some (Peft.Linear "m")
    | _ -> None
  in
  refusals "of_adapters raises, naming the path"
    [
      invalid "an adapter where targets names no module" by_of
        "up.w: an adapter where targets names no module"
        (hold ~targets:(fun _ -> None) at_up);
      invalid "two adapters under one module" by_of
        "down.w: names m, as up.w does"
        (hold ~targets:one at_both);
      invalid "an adapter under a tied head's module" by_of
        "up.w: names m, as tok.table does"
        (hold ~targets:tied_to_up at_table);
    ]

(* Two paths may name one module where one of them has no adapter. *)
let of_adapters_shared () =
  let l = adapter f32 ~rank:1 ~outputs:wide ~inputs:dim () in
  let adapters =
    {
      Tiny.tok = { Embedding.table = None };
      up = { Linear.w = Some l; b = Some None };
      down = { Linear.w = None; b = None };
      head = None;
    }
  in
  let targets path =
    match T.Path.to_string path with
    | "up.w" | "down.w" -> Some (Peft.Linear "m")
    | _ -> None
  in
  same_record
    (record ~scale:(Lora.Alpha 1.) ~linear:[ ("m", l) ] ())
    (Peft.of_adapters
       (module Tiny)
       ~targets
       (Peft.empty ~scale:(Lora.Alpha 1.))
       adapters)

(* The model of zeros has no adapter, tied or not. *)
let of_adapters_none () =
  let none tied =
    Peft.to_adapters
      (module Tiny)
      ~targets:(targets ~tied) (record ()) (zeros_tiny f32 ~tied)
  in
  List.iter
    (fun tied ->
      same_record
        (record ~scale:(Lora.Rs_alpha 2.) ())
        (Peft.of_adapters
           (module Tiny)
           ~targets:(targets ~tied)
           (Peft.empty ~scale:(Lora.Rs_alpha 2.))
           (none tied)))
    [ true; false ]

(* merge *)

let by_merge = "Kaun_hf.Peft.merge"

(* A weight's dtype and the factors', the first exact into the second. *)
type pair = Pair : (float, 'b) Nx.dtype * (float, 'c) Nx.dtype -> pair

let pairs =
  List.concat_map
    (fun (Dtype w) ->
      List.filter_map
        (fun (Dtype l) ->
          if Nx.Dtype.exact w l then Some (Pair (w, l)) else None)
        dtypes)
    dtypes

let merge_agrees =
  cases "merge is Lora.merge of the module's adapter, at the entry's dtype"
    ~id:(fun (Pair (w, l)) ->
      Printf.sprintf "%s entry, %s factors" (Nx.Dtype.name w) (Nx.Dtype.name l))
    pairs
    (fun (Pair (wt, lt)) ->
      let linear = adapter lt ~rank:2 ~outputs:3 ~inputs:4 () in
      let table = adapter lt ~from:(-2) ~rank:1 ~outputs:5 ~inputs:2 () in
      let t =
        record ~scale:(Lora.Rs_alpha 3.)
          ~linear:[ ("layers.0.q", linear) ]
          ~embedding:[ ("tok", table) ]
          ()
      in
      let check name l w =
        equal ~msg:name (option entry)
          (Some (entry_of (Nx.P (Lora.merge ~scale:t.scale l w))))
          (Option.map entry_of (Peft.merge t name (Nx.P w)))
      in
      check "layers.0.q.weight" linear (ramp wt ~from:1 [| 3; 4 |]);
      check "tok.weight" table (ramp wt ~from:2 [| 5; 2 |]))

let one_module =
  record ~linear:[ ("m", adapter f32 ~rank:2 ~outputs:3 ~inputs:4 ()) ] ()

let merge_other_names =
  cases "merge is None for an entry that is no module's weight"
    ~id:(Printf.sprintf "%S")
    [ "m.bias"; "n.weight"; "m"; "m.weight.weight"; ".weight"; "weight"; "" ]
    (fun name ->
      is_none ~msg:name
        (Option.map entry_of
           (Peft.merge one_module name (Nx.P (Nx.zeros f32 [| 3; 4 |])))))

let merge_refuses =
  let merge ?(t = one_module) name w () = Peft.merge t name w in
  let held dt xs =
    {
      one_module with
      base = Archive.of_list [ ("m.weight", Nx.P (of_floats dt [| 3; 4 |] xs)) ];
    }
  in
  let w = Array.init 12 float_of_int in
  let other = Array.mapi (fun i x -> if i = 7 then x +. 1. else x) w in
  let differs =
    "m.weight: other elements than the adapters' file holds for it"
  in
  refusals "merge raises, naming the entry"
    [
      failure "an int32 weight" by_merge
        ("m.weight: dtype int32 is not " ^ four_names)
        (merge "m.weight" (Nx.P (Nx.zeros Nx.int32 [| 3; 4 |])));
      failure "an 8-bit float weight" by_merge
        ("m.weight: dtype float8_e4m3fn is not " ^ four_names)
        (merge "m.weight" (Nx.P (Nx.zeros Nx.float8_e4m3fn [| 3; 4 |])));
      failure "a weight the file holds with another element" by_merge differs
        (merge ~t:(held f32 w) "m.weight"
           (Nx.P (of_floats f32 [| 3; 4 |] other)));
      failure "a weight the file holds with a zero of the other sign" by_merge
        differs
        (merge
           ~t:(held f32 (Array.make 12 0.))
           "m.weight"
           (Nx.P (of_floats f32 [| 3; 4 |] (Array.make 12 (-0.)))));
      failure "a weight the file holds at another shape" by_merge differs
        (merge ~t:(held f32 w) "m.weight" (Nx.P (of_floats f32 [| 4; 3 |] w)));
      failure "an entry that is no weight, held with another element" by_merge
        "m.bias: other elements than the adapters' file holds for it"
        (merge
           ~t:
             {
               one_module with
               base =
                 Archive.of_list [ ("m.bias", Nx.P (Nx.zeros f32 [| 3 |])) ];
             }
           "m.bias"
           (Nx.P (Nx.ones f32 [| 3 |])));
    ]

(* The file's entry is compared cast to the weight's dtype, as with_base gives
   it, a NaN equal to itself. *)
let merge_held () =
  let xs = Array.init 12 (fun i -> if i = 5 then nan else float_of_int i) in
  let t dt xs =
    {
      one_module with
      base = Archive.of_list [ ("m.weight", Nx.P (of_floats dt [| 3; 4 |] xs)) ];
    }
  in
  is_some ~msg:"the same dtype"
    (Peft.merge (t f32 xs) "m.weight" (Nx.P (of_floats f32 [| 3; 4 |] xs)));
  is_some ~msg:"a float16 weight, held as float32"
    (Peft.merge (t f32 xs) "m.weight"
       (Nx.P (of_floats Nx.float16 [| 3; 4 |] xs)));
  (* A third rounds into float16, so the weight is the cast of the file's entry,
     and the file's entry is not the cast of the weight. *)
  let third = Array.make 12 (1. /. 3.) in
  let held = t f32 third in
  is_some ~msg:"a float16 weight that with_base gives from a float32 entry"
    (Peft.merge held "m.weight"
       (Option.get
          (Archive.find "m.weight"
             (Peft.with_base held
                (Archive.of_list
                   [ ("m.weight", Nx.P (Nx.zeros Nx.float16 [| 3; 4 |])) ])))));
  let bias =
    {
      one_module with
      base = Archive.of_list [ ("m.bias", Nx.P (Nx.ones f32 [| 3 |])) ];
    }
  in
  is_none ~msg:"an entry that is no weight, held as it is"
    (Option.map entry_of
       (Peft.merge bias "m.bias" (Nx.P (Nx.ones f32 [| 3 |]))))

let merge_as_lora =
  cases "merge raises Invalid_argument as Lora.merge does" ~id:fst
    [
      ("a weight the factors do not fit", Nx.P (Nx.zeros f32 [| 4; 3 |]));
      ("a weight that is no matrix", Nx.P (Nx.zeros f32 [| 12 |]));
      ("a float64 weight and float32 factors", Nx.P (Nx.zeros f64 [| 3; 4 |]));
    ]
    (fun (_, w) ->
      raises_match
        (fun e -> Exn.invalid_arg ~sub:"Lora.merge: " e)
        (fun () -> Peft.merge one_module "m.weight" w))

(* with_base *)

let by_with = "Kaun_hf.Peft.with_base"

let stored_checkpoint ~tied =
  Nx_io_unix.load
    (golden // if tied then "base.safetensors" else "base_untied.safetensors")
    Nx_io.Safetensors.decode
  |> Result.error_to_failure

(* PEFT's adapter of the tied model carries a base weight of the table and one
   of the head, and the tied checkpoint stores the table alone. *)
let with_base_tied () =
  let t = Peft.load f32 (golden // "tied") in
  let a = stored_checkpoint ~tied:true in
  is_none ~msg:"the checkpoint's head" (Archive.find "lm_head.weight" a);
  let entry name =
    let from =
      if Option.is_some (Archive.find name t.base) then t.base else a
    in
    (name, stored name from)
  in
  equal entries
    (List.map entry
       (List.sort_uniq String.compare (Archive.names a @ Archive.names t.base)))
    (entries_of (Peft.with_base t a))

let with_base_dtypes =
  cases "with_base casts each entry of base to the checkpoint entry's dtype"
    ~id:(fun (Dtype dt) -> Nx.Dtype.name dt)
    dtypes
    (fun (Dtype dt) ->
      (* A third rounds in each dtype but float64. *)
      let third = of_floats f32 [| 2; 3 |] (Array.make 6 (1. /. 3.)) in
      let bias = Nx.P (Nx.ones dt [| 2 |]) in
      let t =
        record
          ~base:
            (Archive.of_list
               [ ("h.weight", Nx.P third); ("m.weight", Nx.P third) ])
          ()
      in
      let a =
        Archive.of_list
          [ ("m.bias", bias); ("m.weight", Nx.P (Nx.zeros dt [| 2; 3 |])) ]
      in
      equal entries
        [
          ("h.weight", entry_of (Nx.P third));
          ("m.bias", entry_of bias);
          ("m.weight", entry_of (Nx.P (Nx.cast dt third)));
        ]
        (entries_of (Peft.with_base t a)))

let with_base_refuses () =
  let t =
    record
      ~base:(Archive.of_list [ ("m.weight", Nx.P (Nx.zeros f32 [| 2; 3 |])) ])
      ()
  in
  raises
    (Failure
       (by_with ^ ": m.weight: shape [2; 3] in base, [3; 2] in the checkpoint"))
    (fun () ->
      Peft.with_base t
        (Archive.of_list
           [ ("m.weight", Nx.P (Nx.zeros Nx.float16 [| 3; 2 |])) ]))

(* of_adapters, after training *)

(* A record that load read, laid on its model, its adapters trained and held
   again: every field but the factors is the file's. *)
let of_adapters_keeps () =
  let t = Peft.load f32 (golden // "raven" // "tied") in
  is_some ~msg:"the fixture's base_model" t.base_model;
  is_some ~msg:"the fixture's revision" t.revision;
  not_equal ~msg:"the fixture's dropout" float_exact 0. t.dropout;
  not_equal ~msg:"the fixture's base" (list string) [] (Archive.names t.base);
  let targets = targets ~tied:true in
  let model =
    tiny f32 ~tied:true (Peft.with_base t (stored_checkpoint ~tied:true))
  in
  let adapters_s =
    T.(nest (module Tiny) (option (instantiate (module Lora))))
  in
  let trained =
    T.map adapters_s
      (fun _ x -> Nx.add x x)
      (Peft.to_adapters (module Tiny) ~targets t model)
  in
  let doubled =
    List.map (fun (m, (l : _ Lora.t)) ->
        (m, { Lora.a = Nx.mul_s l.a 2.; b = Nx.mul_s l.b 2. }))
  in
  let expected =
    { t with linear = doubled t.linear; embedding = doubled t.embedding }
  in
  let written = Peft.of_adapters (module Tiny) ~targets t trained in
  same_record ~msg:"held" expected written;
  let dir = temp_dir () in
  Peft.save dir written;
  same_record ~msg:"saved and loaded" expected (Peft.load f32 dir)

(* merge_files *)

let by_files = "Kaun_hf.Peft.merge_files"

(* The golden checkpoint at [dt] in two files of a fresh directory, its block in
   the first and the rest in the second, each with its own metadata. *)
let split_checkpoint ~tied dt =
  let dir = temp_dir () in
  let stored = stored_checkpoint ~tied in
  let entry name = (name, Nx.P (Archive.float dt name stored)) in
  let block, rest =
    List.partition (String.starts_with ~prefix:"blocks.") (Archive.names stored)
  in
  List.map
    (fun (file, names, metadata) ->
      let path = dir // file in
      Nx_io_unix.save path
        (Nx_io.Safetensors.encode ~metadata
           (Archive.of_list (List.map entry names)))
      |> Result.error_to_failure;
      path)
    [
      ("model-00001-of-00002.safetensors", block, [ ("format", "pt") ]);
      ( "model-00002-of-00002.safetensors",
        rest,
        [ ("format", "pt"); ("part", "2") ] );
    ]

(* The entries of [file] merged: each as with_base gives it, an adapted module's
   weight as Lora.merge merges it. *)
let merged_entries (type c) (dt : (float, c) Nx.dtype) (t : _ Peft.t) file =
  let a =
    Peft.with_base t
      (Nx_io_unix.load file Nx_io.Safetensors.decode |> Result.error_to_failure)
  in
  let adapter name =
    if not (String.ends_with ~suffix:".weight" name) then None
    else
      let m =
        String.sub name 0 (String.length name - String.length ".weight")
      in
      List.assoc_opt m (t.linear @ t.embedding)
  in
  let merged name =
    let w = Archive.float dt name a in
    match adapter name with
    | Some l -> (name, entry_of (Nx.P (Lora.merge ~scale:t.scale l w)))
    | None -> (name, entry_of (Nx.P w))
  in
  List.map merged
    (Archive.names
       (Nx_io_unix.load file Nx_io.Safetensors.decode |> Result.error_to_failure))

let params_of m =
  List.rev
    (T.Payload.fold
       (module Tiny)
       (fun path x acc -> (T.Path.to_string path, entry_of (Nx.P x)) :: acc)
       m [])

let out dir file = dir // Filename.basename file

let merge_files_law =
  cases "merge_files writes each entry as Lora.merge merges with_base's"
    ~id:(fun (name, _, Dtype dt) -> name ^ ", " ^ Nx.Dtype.name dt)
    [
      ("tied", true, Dtype f32);
      ("tied", true, Dtype Nx.bfloat16);
      ("untied", false, Dtype Nx.float16);
      ("untied", false, Dtype f64);
    ]
    (fun (name, tied, Dtype dt) ->
      let t = Peft.load f64 (golden // name) in
      let files = split_checkpoint ~tied dt in
      let dir = temp_dir () // "merged" in
      let targets = targets ~tied in
      (* The model's paths alone are read: a model of other extents serves. *)
      Peft.merge_files (module Tiny) ~targets t (zeros_tiny f32 ~tied) files dir;
      equal ~msg:"the files" (list string)
        (List.map Filename.basename files)
        (listing dir);
      List.iter
        (fun file ->
          let base = Filename.basename file in
          equal ~msg:(base ^ "'s metadata")
            (list (pair string string))
            (Nx_io_unix.load file Nx_io.Safetensors.decode_metadata
            |> Result.error_to_failure)
            (Nx_io_unix.load (out dir file) Nx_io.Safetensors.decode_metadata
            |> Result.error_to_failure);
          equal ~msg:base entries (merged_entries dt t file)
            (entries_of
               (Nx_io_unix.load (out dir file) Nx_io.Safetensors.decode
               |> Result.error_to_failure)))
        files;
      (* The merging section's law: the model read from the merged files is the
         merged adapted model, bit for bit. *)
      let union fs =
        Archive.union
          (List.map
             (fun f ->
               Nx_io_unix.load f Nx_io.Safetensors.decode
               |> Result.error_to_failure)
             fs)
      in
      let m = tiny dt ~tied (Peft.with_base t (union files)) in
      let adapted =
        Lora.adapted
          (module Tiny)
          ~scale:t.scale m
          (Peft.to_adapters (module Tiny) ~targets t m)
      in
      equal ~msg:"the merged model"
        (list (pair string entry))
        (params_of (Lora.merged (module Tiny) adapted))
        (params_of (tiny dt ~tied (union (List.map (out dir) files)))))

(* A tied model whose checkpoint stores the head's weight too, and a file that
   adapts the table alone. Merging the table would change the head, which PEFT's
   model reads without the adapter. *)
let merge_files_tied_table () =
  let t =
    record
      ~embedding:
        [ ("embed_tokens", adapter f32 ~rank:2 ~outputs:11 ~inputs:6 ()) ]
      ()
  in
  let files = split_checkpoint ~tied:false f32 in
  is_some ~msg:"the checkpoint's head"
    (Archive.find "lm_head.weight"
       (Nx_io_unix.load (List.nth files 1) Nx_io.Safetensors.decode
       |> Result.error_to_failure));
  let dir = temp_dir () // "merged" in
  raises
    (Failure
       (by_files
      ^ ": tok.table: embed_tokens has an adapter and lm_head has none: one \
         side of a tied table"))
    (fun () ->
      Peft.merge_files
        (module Tiny)
        ~targets:(targets ~tied:true) t
        (zeros_tiny f32 ~tied:true)
        files dir);
  equal ~msg:"dir exists" bool false (Sys.file_exists dir)

let merge_files_refuses =
  let up = adapter f32 ~rank:1 ~outputs:8 ~inputs:6 () in
  let table = adapter f32 ~rank:2 ~outputs:11 ~inputs:6 () in
  let head = adapter f32 ~rank:1 ~outputs:11 ~inputs:6 () in
  let merge ?(tied = false) ?(targets = targets ~tied) ?(dt = Dtype f32) ?files
      t dir =
    let (Dtype dt) = dt in
    let files =
      match files with Some f -> f () | None -> split_checkpoint ~tied dt
    in
    Peft.merge_files (module Tiny) ~targets t (zeros_tiny f32 ~tied) files dir
  in
  let both path =
    match T.Path.to_string path with
    | "up.w" | "down.w" -> Some (Peft.Linear "blocks.0.up")
    | _ -> None
  in
  (* The block's file, and one whose head is an 8-bit float. *)
  let float8_head () =
    let dir = temp_dir () in
    let second = dir // "model-00002-of-00002.safetensors" in
    Nx_io_unix.save second
      (Nx_io.Safetensors.encode
         (Archive.of_list
            [
              ("embed_tokens.weight", Nx.P (Nx.zeros f32 [| 11; 6 |]));
              ("lm_head.weight", Nx.P (Nx.zeros Nx.float8_e4m3fn [| 11; 6 |]));
            ]))
    |> Result.error_to_failure;
    [ List.hd (split_checkpoint ~tied:false f32); second ]
  in
  (* Two files of one name, in two directories. *)
  let twice () =
    let first = List.hd (split_checkpoint ~tied:false f32) in
    let other = temp_dir () // Filename.basename first in
    Nx_io_unix.save other
      (Nx_io.Safetensors.encode
         (Nx_io_unix.load first Nx_io.Safetensors.decode
         |> Result.error_to_failure))
    |> Result.error_to_failure;
    split_checkpoint ~tied:false f32 @ [ other ]
  in
  (* Two files whose names differ only in case. *)
  let cased () =
    let first = List.hd (split_checkpoint ~tied:false f32) in
    let other =
      temp_dir () // String.uppercase_ascii (Filename.basename first)
    in
    Nx_io_unix.save other
      (Nx_io.Safetensors.encode
         (Nx_io_unix.load first Nx_io.Safetensors.decode
         |> Result.error_to_failure))
    |> Result.error_to_failure;
    split_checkpoint ~tied:false f32 @ [ other ]
  in
  let row name exn call = (name, exn, call) in
  cases "merge_files raises before it writes a file, and makes no directory"
    ~id:(fun (name, _, _) -> name)
    [
      row "a module whose weight no file holds"
        (Failure (by_files ^ ": lm_head: no entry lm_head.weight in the files"))
        (merge
           ~files:(fun () -> split_checkpoint ~tied:true f32)
           (record ~linear:[ ("lm_head", head) ] ()));
      row "a tied table whose weight no file holds"
        (Failure
           (by_files
          ^ ": embed_tokens: no entry embed_tokens.weight in the files"))
        (merge ~tied:true
           ~files:(fun () -> [ List.hd (split_checkpoint ~tied:true f32) ])
           (record
              ~linear:[ ("lm_head", table) ]
              ~embedding:[ ("embed_tokens", table) ]
              ()));
      row "a module that no target names"
        (Failure
           (by_files
          ^ ": layers.9.q: an adapter that no parameter of the model names (1 \
             of 1)"))
        (merge (record ~linear:[ ("layers.9.q", up) ] ()));
      row "a linear adapter at an embedding target"
        (Failure
           (by_files
          ^ ": tok.table: embed_tokens: a linear adapter, an embedding asked \
             for"))
        (merge (record ~linear:[ ("embed_tokens", table) ] ()));
      row "two paths that name one module"
        (Invalid_argument
           (by_files ^ ": down.w: names blocks.0.up, as up.w does"))
        (merge ~targets:both (record ~linear:[ ("blocks.0.up", up) ] ()));
      row "an entry of base at another shape"
        (Failure
           (by_files
          ^ ": embed_tokens.weight: shape [6; 11] in base, [11; 6] in the \
             checkpoint"))
        (merge
           (record
              ~linear:[ ("blocks.0.up", up) ]
              ~base:
                (Archive.of_list
                   [ ("embed_tokens.weight", Nx.P (Nx.zeros f32 [| 6; 11 |])) ])
              ()));
      row "an 8-bit float weight in the second file"
        (Failure
           (by_files ^ ": lm_head.weight: dtype float8_e4m3fn is not "
          ^ four_names))
        (fun dir ->
          merge ~files:float8_head (record ~linear:[ ("lm_head", head) ] ()) dir);
      row "factors that do not fit the weight"
        (Invalid_argument
           (by_files
          ^ ": blocks.0.up.weight: Lora.place: factors a [1; 8] and b [6; 1] \
             are not [r; 6] and [8; r], as the matrix [8; 6] takes"))
        (merge
           (record
              ~linear:
                [ ("blocks.0.up", adapter f32 ~rank:1 ~outputs:6 ~inputs:8 ()) ]
              ()));
      row "a float64 weight and float32 factors"
        (Invalid_argument
           (by_files
          ^ ": blocks.0.up.weight: Lora.place: float64 is not exact into the \
             adapter's float32"))
        (merge ~dt:(Dtype f64) (record ~linear:[ ("blocks.0.up", up) ] ()));
      row "two files of one name"
        (Invalid_argument
           (by_files
          ^ ": model-00001-of-00002.safetensors: two files of this name"))
        (fun dir ->
          merge ~files:twice (record ~linear:[ ("blocks.0.up", up) ] ()) dir);
      row "two file names that differ only in case"
        (Invalid_argument
           (by_files
          ^ ": model-00001-of-00002.safetensors, \
             MODEL-00001-OF-00002.SAFETENSORS: two file names that differ only \
             in case"))
        (fun dir ->
          merge ~files:cased (record ~linear:[ ("blocks.0.up", up) ] ()) dir);
      (* 1e39 / 1 is finite as a float and past float32's largest. *)
      row "a multiplier not finite at the factors' dtype"
        (Invalid_argument
           (by_files
          ^ ": blocks.0.up.weight: Lora.apply: multiplier 1e+39 is not finite \
             in the adapter's float32"))
        (merge
           (record ~scale:(Lora.Alpha 1e39) ~linear:[ ("blocks.0.up", up) ] ()));
    ]
    (fun (_, exn, call) ->
      let dir = temp_dir () // "merged" in
      raises exn (fun () -> call dir);
      equal ~msg:"dir exists" bool false (Sys.file_exists dir))

(* A second file whose metadata gives a key twice, written by hand: the header's
   length, the header, then the zero bytes of two [11; 6] float32 arrays. *)
let metadata_twice dir =
  let header =
    {|{"__metadata__":{"part":"2","part":"3"},|}
    ^ {|"embed_tokens.weight":{"dtype":"F32","shape":[11,6],"data_offsets":[0,264]},|}
    ^ {|"lm_head.weight":{"dtype":"F32","shape":[11,6],"data_offsets":[264,528]}}|}
  in
  let length = Bytes.create 8 in
  Bytes.set_int64_le length 0 (Int64.of_int (String.length header));
  let path = dir // "model-00002-of-00002.safetensors" in
  write path (Bytes.to_string length ^ header ^ String.make 528 '\000');
  path

let merge_files_metadata_twice () =
  let first = List.hd (split_checkpoint ~tied:false f32) in
  let files = [ first; metadata_twice (temp_dir ()) ] in
  let dir = temp_dir () // "merged" in
  raises_match
    (fun e -> Exn.failure ~sub:"part" e)
    (fun () ->
      Peft.merge_files
        (module Tiny)
        ~targets:(targets ~tied:false)
        (record
           ~linear:
             [ ("blocks.0.up", adapter f32 ~rank:1 ~outputs:8 ~inputs:6 ()) ]
           ())
        (zeros_tiny f32 ~tied:false)
        files dir);
  equal ~msg:"dir exists" bool false (Sys.file_exists dir)

(* Base entries that differ from the checkpoint's: one under an adapter and the
   head, which no adapter targets. Each is written from base. *)
let merge_files_base () =
  let up = adapter f32 ~rank:1 ~outputs:8 ~inputs:6 () in
  let up_w = Nx.full f32 [| 8; 6 |] 0.25
  and head = Nx.full f32 [| 11; 6 |] 0.5 in
  let t =
    record
      ~linear:[ ("blocks.0.up", up) ]
      ~base:
        (Archive.of_list
           [ ("blocks.0.up.weight", Nx.P up_w); ("lm_head.weight", Nx.P head) ])
      ()
  in
  let files = split_checkpoint ~tied:false f32 in
  let stored =
    Archive.union
      (List.map
         (fun f ->
           Nx_io_unix.load f Nx_io.Safetensors.decode |> Result.error_to_failure)
         files)
  in
  let differs name x =
    not_equal
      ~msg:(name ^ " in the checkpoint")
      entry (entry_of (Nx.P x))
      (entry_of (Nx.P (Archive.float f32 name stored)))
  in
  differs "blocks.0.up.weight" up_w;
  differs "lm_head.weight" head;
  let dir = temp_dir () // "merged" in
  Peft.merge_files
    (module Tiny)
    ~targets:(targets ~tied:false) t
    (zeros_tiny f32 ~tied:false)
    files dir;
  let merged =
    Archive.union
      (List.map
         (fun f ->
           Nx_io_unix.load (out dir f) Nx_io.Safetensors.decode
           |> Result.error_to_failure)
         files)
  in
  let written name = entry_of (Nx.P (Archive.float f32 name merged)) in
  equal ~msg:"the adapted entry" entry
    (entry_of (Nx.P (Lora.merge ~scale:t.scale up up_w)))
    (written "blocks.0.up.weight");
  equal ~msg:"the head" entry (entry_of (Nx.P head)) (written "lm_head.weight")

let merge_files_own_directory () =
  let files = split_checkpoint ~tied:false f32 in
  let dir = Filename.dirname (List.hd files) in
  let before = listing dir in
  raises
    (Invalid_argument
       (Printf.sprintf "%s: %s: the directory of %s" by_files dir
          (List.hd files)))
    (fun () ->
      Peft.merge_files
        (module Tiny)
        ~targets:(targets ~tied:false)
        (record
           ~linear:
             [ ("blocks.0.up", adapter f32 ~rank:1 ~outputs:8 ~inputs:6 ()) ]
           ())
        (zeros_tiny f32 ~tied:false)
        files dir);
  equal ~msg:"the directory" (list string) before (listing dir)

(* The second file's path is a directory that is not empty, which no file can
   replace. *)
let merge_files_fails_partway () =
  let t = Peft.load f32 (golden // "tied") in
  let files = split_checkpoint ~tied:true f32 in
  let first = List.hd files and second = List.nth files 1 in
  let dir = temp_dir () in
  blocked (out dir second);
  raises_match
    (fun e -> Exn.failure e)
    (fun () ->
      Peft.merge_files
        (module Tiny)
        ~targets:(targets ~tied:true) t
        (zeros_tiny f32 ~tied:true)
        files dir);
  equal ~msg:"the first file" entries
    (merged_entries f32 t first)
    (entries_of
       (Nx_io_unix.load (out dir first) Nx_io.Safetensors.decode
       |> Result.error_to_failure));
  equal ~msg:"the second file's path" (list string) [ "held" ]
    (listing (out dir second));
  equal ~msg:"dir, but the failed write's temporary file" (list string)
    (List.map Filename.basename files)
    (List.filter
       (fun n -> not (String.ends_with ~suffix:".tmp" n))
       (listing dir))

let () =
  exit
    (run "kaun hf peft"
       [
         group "load"
           [
             test "reads PEFT's adapter of a tied model" load_tied;
             test "reads PEFT's adapter of a model with a head of its own"
               load_untied;
             test "reads the same adapter saved as a PyTorch checkpoint"
               load_pickle;
             test "reads the SafeTensors file of a directory with both"
               load_both;
             load_dtypes;
             load_config_keys;
             test "reads a config without the keys that have a default"
               load_defaults;
             test "reads the scale, the rate and the base model" load_fields;
             load_tied_refusals;
             load_duplicates;
             load_duplicate_patterns;
             load_entries;
             test "reads a module named as an entry's suffix" load_names;
             test "refuses a module name that holds a newline" load_newlines;
             load_files;
             load_bad_file;
             load_refuses_dtype;
           ];
         group "save"
           [
             save_round_trip;
             test "names the entries as the format states" save_entries;
             test "writes the config PEFT rebuilds the layers from" save_config;
             save_goldens;
             save_ranks;
             save_refuses;
             test "replaces the directory's two files" save_replaces;
             test "restores the old config when the factors cannot be replaced"
               save_fails_factors;
             test "leaves the factors in place if the config cannot move"
               save_blocked_config;
             test "keeps the previous adapters readable when writes fail"
               save_full;
             test "replaces the files of a record that is still in use"
               save_over_loaded;
             test "raises Failure when the directory cannot be made"
               save_no_directory;
           ];
         group "tied_adapter" [ tied_adapter ];
         group "to_adapters"
           [
             forwards;
             test "holds a model built without the file's base entries apart"
               forwards_base;
             to_adapters_tied;
             test "is None where the file has no adapter" to_adapters_absent;
             on_devices;
             to_adapters_refuses;
           ];
         group "of_adapters"
           [
             of_adapters_law;
             of_adapters_refuses;
             test "takes two paths of one module, one without an adapter"
               of_adapters_shared;
             test "is the record without modules for a model without adapters"
               of_adapters_none;
             test "keeps every field but the factors of the record it is given"
               of_adapters_keeps;
           ];
         group "with_base"
           [
             test
               "adds the head of a tied model that the checkpoint does not \
                store"
               with_base_tied;
             with_base_dtypes;
             test "raises Failure on an entry of another shape"
               with_base_refuses;
           ];
         group "merge"
           [
             merge_agrees;
             merge_other_names;
             merge_refuses;
             test "compares an entry the file holds cast to the weight's dtype"
               merge_held;
             merge_as_lora;
           ];
         group "merge_files"
           [
             merge_files_law;
             test
               "writes base's entries where they differ from the checkpoint's"
               merge_files_base;
             test
               "raises for a tied table adapted alone where the checkpoint \
                stores the head"
               merge_files_tied_table;
             merge_files_refuses;
             test
               "raises Failure before it writes for a metadata key given twice"
               merge_files_metadata_twice;
             test "raises Invalid_argument for the files' own directory"
               merge_files_own_directory;
             test
               "leaves the files written before a failed write, each complete"
               merge_files_fails_partway;
           ];
       ])
