(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Error messages *)

let err_offline repo_id file =
  Printf.sprintf "Not cached (offline): %s/%s" repo_id file

let err_unresolved repo_id revision =
  Printf.sprintf "Not cached (offline): the commit of %s at %s" repo_id revision

let err_bad_ref path = Printf.sprintf "%s: holds no commit" path
let err_no_commit url = Printf.sprintf "%s: answered no commit" url

let err_no_safetensors repo_id =
  Printf.sprintf "No safetensors found for %s" repo_id

let err_missing_tensor repo_id name shard =
  Printf.sprintf "%s: tensor %S missing in shard %s" repo_id name shard

let err_bad_weight_map path =
  Printf.sprintf "%s: missing or malformed weight_map" path

let err_no_file path = Printf.sprintf "%s: no such file of the checkpoint" path

let err_bad_shard path name shard =
  Printf.sprintf "%s: the shard %S of %S is not a plain file name" path shard
    name

(* Cache directory *)

(* The user's home: [HOME] on Unix, [USERPROFILE] on Windows. *)
let home () =
  match (Sys.getenv_opt "HOME", Sys.getenv_opt "USERPROFILE") with
  | Some d, _ when d <> "" -> d
  | _, Some d when d <> "" -> d
  | _ -> failwith "no home directory: set HOME, or RAVEN_CACHE_ROOT"

(* [dir] under raven's cache root. *)
let raven_cache dir =
  match Sys.getenv_opt "RAVEN_CACHE_ROOT" with
  | Some d when d <> "" -> Filename.concat d dir
  | _ ->
      let xdg =
        match Sys.getenv_opt "XDG_CACHE_HOME" with
        | Some d when d <> "" -> d
        | _ -> Filename.concat (home ()) ".cache"
      in
      Filename.concat (Filename.concat xdg "raven") dir

let default_cache_dir () = raven_cache "huggingface"

let sanitize_repo_id repo_id =
  String.map (fun c -> if c = '/' then '-' else c) repo_id

let repo_dir ?cache_dir repo_id =
  let cache_dir =
    match cache_dir with Some d -> d | None -> default_cache_dir ()
  in
  Filename.concat cache_dir (sanitize_repo_id repo_id)

let cache_path ?cache_dir ~commit ~file repo_id =
  Filename.concat (Filename.concat (repo_dir ?cache_dir repo_id) commit) file

(* The directory of a repository's refs, each a name's commit. *)
let refs = "refs"

(* A full commit hash, as the Hub names a commit. *)
let is_commit s =
  String.length s = 40
  && String.for_all (function '0' .. '9' | 'a' .. 'f' -> true | _ -> false) s

(* [name] as one path segment, of a URL or a file: each byte other than a
   letter, a digit, [-], [_], [~] or a [.] after the first written [%XX], so
   ["refs/pr/1"] is ["refs%2Fpr%2F1"] and [".."] is ["%2E."]. *)
let segment name =
  let b = Buffer.create (String.length name) in
  String.iteri
    (fun i c ->
      match c with
      | 'A' .. 'Z' | 'a' .. 'z' | '0' .. '9' | '-' | '_' | '~' ->
          Buffer.add_char b c
      | '.' when i > 0 -> Buffer.add_char b c
      | c -> Printf.bprintf b "%%%02X" (Char.code c))
    name;
  Buffer.contents b

let ref_path ?cache_dir ~revision repo_id =
  Filename.concat
    (Filename.concat (repo_dir ?cache_dir repo_id) refs)
    (segment revision)

(* Filesystem *)

let rec rm_rf path =
  if Sys.is_directory path then begin
    Array.iter (fun e -> rm_rf (Filename.concat path e)) (Sys.readdir path);
    Unix.rmdir path
  end
  else Sys.remove path

let clear_cache ?cache_dir ?repo_id () =
  let cache_dir =
    match cache_dir with Some d -> d | None -> default_cache_dir ()
  in
  let path =
    match repo_id with Some id -> repo_dir ~cache_dir id | None -> cache_dir
  in
  if Sys.file_exists path then (
    try rm_rf path
    with Sys_error _ | Unix.Unix_error _ ->
      Gc.full_major ();
      if Sys.file_exists path then rm_rf path)

(* Downloading *)

(* The longest token whose header line, ["Authorization: Bearer "], the token
   and a newline, fits the headers Kaun_download.file sends. *)
let max_token_bytes =
  Kaun_download.max_header_bytes - String.length "Authorization: Bearer \n"

(* The headers that send [token], else [HF_TOKEN], refused for [by]. *)
let auth_headers ~by token =
  let token =
    match token with Some _ as t -> t | None -> Sys.getenv_opt "HF_TOKEN"
  in
  match token with
  | Some t when String.exists (fun c -> c = '\r' || c = '\n' || c = '\000') t ->
      invalid_arg (by ^ ": the token holds a CR, an LF or a NUL")
  | Some t when String.length t > max_token_bytes ->
      Printf.ksprintf invalid_arg "%s: the token is longer than %d bytes" by
        max_token_bytes
  | Some t -> [ ("Authorization", "Bearer " ^ t) ]
  | None -> []

let check_revision ~by revision =
  if revision = "" then invalid_arg (by ^ ": the revision is empty")

(* A FIFO in place of a ref or JSON file must not wait for a writer. *)
let read_file path =
  try
    In_channel.with_open_gen [ Open_rdonly; Open_binary; Open_nonblock ] 0 path
      (fun ic ->
        let fd = Unix.descr_of_in_channel ic in
        if (Unix.LargeFile.fstat fd).st_kind <> Unix.S_REG then
          failwith (path ^ ": not a regular file");
        In_channel.input_all ic)
  with
  | Sys_error msg -> failwith (path ^ ": " ^ msg)
  | Unix.Unix_error (e, _, _) -> failwith (path ^ ": " ^ Unix.error_message e)

let read_ref path =
  let commit = String.trim (read_file path) in
  if not (is_commit commit) then failwith (err_bad_ref path);
  commit

(* The commit in the Hub's answer at [url], of a revision of a model. *)
let fetch_commit ~headers url =
  let dir = Filename.temp_dir "kaun_hf" "" in
  let answer = Filename.concat dir "revision.json" in
  let remove () =
    (try Sys.remove answer with Sys_error _ -> ());
    try Sys.rmdir dir with Sys_error _ -> ()
  in
  Fun.protect ~finally:remove @@ fun () ->
  Kaun_download.file ~headers ~url answer;
  match Jsont_bytesrw.decode_string Jsont.json (read_file answer) with
  | Ok (Jsont.Object (mems, _)) -> (
      match Jsont.Json.find_mem "sha" mems with
      | Some (_, Jsont.String (sha, _)) when is_commit sha -> sha
      | _ -> failwith (err_no_commit url))
  | Ok _ -> failwith (err_no_commit url)
  | Error e -> failwith (url ^ ": " ^ e)

(* Whether [link] failed because the filesystem makes no hard links: [EPERM] on
   Linux (man 2 link), [EOPNOTSUPP] or [ENOSYS] elsewhere. On Windows,
   CreateHardLink fails with ERROR_INVALID_FUNCTION on FAT, which OCaml reads as
   [EINVAL], and ERROR_NOT_SUPPORTED, 50, which it leaves unmapped. *)
let no_hard_links : Unix.error -> bool = function
  | EPERM | EOPNOTSUPP | ENOSYS -> true
  | EINVAL | EUNKNOWNERR -50 -> Sys.win32
  | _ -> false

(* Publishes [commit] as the ref at [path], unless a ref is there already, and
   is the ref's commit: a name's first resolution wins over a later one, made by
   another process after its branch moved. A link fails where its name is taken;
   a rename would replace the ref. *)
let publish_ref path commit =
  let dir = Filename.dirname path in
  Kaun_download.mkdir_p dir;
  let tmp, oc =
    Filename.open_temp_file ~mode:[ Open_binary ] ~perms:0o644 ~temp_dir:dir
      (Filename.basename path ^ ".")
      ".tmp"
  in
  let cleanup () =
    close_out_noerr oc;
    try Sys.remove tmp with Sys_error _ -> ()
  in
  Fun.protect ~finally:cleanup @@ fun () ->
  output_string oc commit;
  close_out oc;
  let fail e = failwith (path ^ ": " ^ Unix.error_message e) in
  match Unix.link tmp path with
  | () -> commit
  | exception Unix.Unix_error (Unix.EEXIST, _, _) -> read_ref path
  | exception Unix.Unix_error (e, _, _) when no_hard_links e -> (
      (* Without hard links the ref is renamed into place, which replaces one
         published meanwhile: there the last resolution wins. *)
      match Unix.rename tmp path with
      | () -> commit
      | exception Unix.Unix_error (e, _, _) -> fail e)
  | exception Unix.Unix_error (e, _, _) -> fail e

(* [revision]'s commit, refused for [by]. *)
let resolve ~by ?token ?cache_dir ~offline ~revision repo_id =
  check_revision ~by revision;
  let path = ref_path ?cache_dir ~revision repo_id in
  if is_commit revision then revision
  else if Sys.file_exists path then read_ref path
  else if offline then failwith (err_unresolved repo_id revision)
  else
    let headers = auth_headers ~by token in
    let url =
      Printf.sprintf "https://huggingface.co/api/models/%s/revision/%s" repo_id
        (segment revision)
    in
    publish_ref path (fetch_commit ~headers url)

let resolve_revision ?token ?cache_dir ?(offline = false) ?(revision = "main")
    repo_id =
  resolve ~by:"Kaun_hf.resolve_revision" ?token ?cache_dir ~offline ~revision
    repo_id

(* Where the files of a revision are: its commit's directory, or, offline, the
   directory [cache_dir/repo/name] of a name with no ref. *)
type source = Commit of string | Kept of string

let source ~by ?token ?cache_dir ~offline ~revision repo_id =
  check_revision ~by revision;
  let kept = Filename.concat (repo_dir ?cache_dir repo_id) revision in
  let unresolved () =
    (not (is_commit revision))
    && not (Sys.file_exists (ref_path ?cache_dir ~revision repo_id))
  in
  if
    offline && revision <> refs && unresolved () && Sys.file_exists kept
    && Sys.is_directory kept
  then Kept kept
  else Commit (resolve ~by ?token ?cache_dir ~offline ~revision repo_id)

(* The files of a repository at a revision, resolved once so that they all come
   from one commit: [local file] is where [file] is cached, [fetch file] its
   path once fetched. *)
type files = { local : string -> string; fetch : string -> string }

let files ~by ?token ?cache_dir ?(offline = false) ?(revision = "main") repo_id
    =
  let source = source ~by ?token ?cache_dir ~offline ~revision repo_id in
  let local file =
    match source with
    | Commit commit -> cache_path ?cache_dir ~commit ~file repo_id
    | Kept dir -> Filename.concat dir file
  in
  let fetch file =
    let path = local file in
    if Sys.file_exists path then path
    else
      match source with
      | Kept _ -> failwith (err_offline repo_id file)
      | Commit _ when offline -> failwith (err_offline repo_id file)
      | Commit commit ->
          let headers = auth_headers ~by token in
          let url =
            Printf.sprintf "https://huggingface.co/%s/resolve/%s/%s" repo_id
              commit file
          in
          Kaun_download.file ~headers ~url path;
          path
  in
  { local; fetch }

let download_file ?token ?cache_dir ?offline ?revision ~file repo_id =
  (files ~by:"Kaun_hf.download_file" ?token ?cache_dir ?offline ?revision
     repo_id)
    .fetch
    file

(* Downloading by digest *)

let is_sha256 s =
  String.length s = 64
  && String.for_all
       (function '0' .. '9' | 'a' .. 'f' | 'A' .. 'F' -> true | _ -> false)
       s

(* The last segment of [url]'s path, before any query or fragment. *)
let url_name url =
  let rest =
    match String.index_from_opt url 0 ':' with
    | Some i
      when i + 2 < String.length url && url.[i + 1] = '/' && url.[i + 2] = '/'
      ->
        String.sub url (i + 3) (String.length url - i - 3)
    | _ -> url
  in
  let rest =
    match String.index_opt rest '?', String.index_opt rest '#' with
    | Some i, Some j -> String.sub rest 0 (min i j)
    | Some i, None | None, Some i -> String.sub rest 0 i
    | None, None -> rest
  in
  match String.rindex_opt rest '/' with
  | Some i ->
      let name = String.sub rest (i + 1) (String.length rest - i - 1) in
      if name = "" || name = "." || name = ".." || String.contains name '\\'
      then None
      else Some name
  | None -> None

let download_url ?cache_dir ?(offline = false) ~sha256 url =
  if not (is_sha256 sha256) then
    Printf.ksprintf invalid_arg
      "Kaun_hf.download_url: %S is not 64 hexadecimal digits" sha256;
  let name =
    match url_name url with
    | Some name -> name
    | None ->
        Printf.ksprintf invalid_arg "Kaun_hf.download_url: %s names no file"
          url
  in
  let sha256 = String.lowercase_ascii sha256 in
  let cache_dir =
    match cache_dir with Some d -> d | None -> raven_cache "sha256"
  in
  let local = Filename.concat (Filename.concat cache_dir sha256) name in
  if Sys.file_exists local then local
  else if offline then
    failwith (Printf.sprintf "Not cached (offline): %s" url)
  else begin
    Kaun_download.file ~sha256 ~url local;
    local
  end

(* JSON *)

let read_json_file path =
  match Jsont_bytesrw.decode_string Jsont.json (read_file path) with
  | Ok v -> v
  | Error e -> failwith e

let load_config ?token ?cache_dir ?offline ?revision repo_id =
  read_json_file
    (download_file ?token ?cache_dir ?offline ?revision ~file:"config.json"
       repo_id)

(* Rotary schedules *)

(* The types whose schedule depends on the context the model was trained at. *)
let scaled_types = [ "llama3"; "yarn"; "longrope" ]

let rope_parameters config =
  let fail m = failwith ("config.json: " ^ m) in
  let mems =
    match config with Jsont.Object (m, _) -> m | _ -> fail "not an object"
  in
  let find name m = Option.map snd (Jsont.Json.find_mem name m) in
  let group name =
    match find name mems with
    | None | Some (Jsont.Null _) -> None
    | Some (Jsont.Object (m, _)) -> Some m
    | Some _ -> fail (name ^ " is not an object")
  in
  let name, params =
    match group "rope_scaling" with
    | Some (_ :: _ as m) -> ("rope_scaling", m)
    | Some [] | None ->
        ("rope_parameters", Option.value (group "rope_parameters") ~default:[])
  in
  (* A class with layer types may nest a group per type, which it fills
     itself. *)
  List.iter
    (function
      | (n, _), Jsont.Object _ ->
          fail
            (Printf.sprintf "%s.%s: a schedule per layer type, not read" name n)
      | _ -> ())
    params;
  let set name v m =
    List.filter (fun ((n, _), _) -> n <> name) m @ [ (Jsont.Json.name name, v) ]
  in
  (* [name] as [m] has it, else [v] where there is one. *)
  let default name v m =
    match (find name m, v) with
    | Some _, _ | None, None -> m
    | None, Some v -> set name v m
  in
  let params =
    params
    |> default "rope_type"
         (Some
            (Option.value (find "type" params)
               ~default:(Jsont.Json.string "default")))
    |> default "rope_theta" (find "rope_theta" mems)
    |> default "partial_rotary_factor" (find "partial_rotary_factor" mems)
  in
  let scaled =
    match find "rope_type" params with
    | Some (Jsont.String (k, _)) -> List.mem k scaled_types
    | _ -> false
  in
  let original = "original_max_position_embeddings" in
  (* Phi-3's class reads the top level's in place of the context; Llama's and
     gpt-oss's do not. *)
  if
    scaled
    && Option.is_none (find original params)
    && Option.is_some (find original mems)
  then
    fail
      (Printf.sprintf "%s: %s at the top level, which its class decides" name
         original);
  let params =
    if not scaled then params
    else default original (find "max_position_embeddings" mems) params
  in
  Jsont.Json.object' params

(* Loading weights *)

let index_file = "model.safetensors.index.json"
let single_file = "model.safetensors"

(* A name that joined to a directory stays a file of it. *)
let plain_file_name s =
  s <> "" && s <> "." && s <> ".."
  && not (String.exists (fun c -> c = '/' || c = '\\' || c = '\000') s)

(* The shard of each tensor the index [index_path] names. A shard's name becomes
   a cache path and a URL, and the repository's owner wrote it. *)
let weight_map index_path =
  let bad () = failwith (err_bad_weight_map index_path) in
  let entries =
    match read_json_file index_path with
    | Jsont.Object (mems, _) -> (
        match List.filter (fun ((k, _), _) -> k = "weight_map") mems with
        | [ (_, Jsont.Object ((_ :: _ as entries), _)) ] -> entries
        | _ -> bad ())
    | _ -> bad ()
  in
  let names = Hashtbl.create (List.length entries) in
  let shard = function
    | (name, _), Jsont.String (file, _) ->
        if name = "" || name = "__metadata__" || Hashtbl.mem names name then
          bad ();
        if not (plain_file_name file) then
          failwith (err_bad_shard index_path name file);
        Hashtbl.add names name ();
        (name, file)
    | _ -> bad ()
  in
  List.map shard entries

let read_safetensors path =
  Nx_io_unix.load path Nx_io.Safetensors.decode |> Result.error_to_failure

(* The entries the index [index_path] names, each from its shard. *)
let load_sharded fetch source index_path =
  let weight_map = weight_map index_path in
  let shards = Hashtbl.create 8 in
  let shard file =
    match Hashtbl.find_opt shards file with
    | Some archive -> archive
    | None ->
        let archive = read_safetensors (fetch file) in
        Hashtbl.add shards file archive;
        archive
  in
  let entry (name, file) =
    match Nx_io.Archive.find name (shard file) with
    | Some x -> (name, x)
    | None -> failwith (err_missing_tensor source name file)
  in
  Nx_io.Archive.of_list (List.map entry weight_map)

(* [file]'s path in the cache, fetched if need be, if the repository has it. *)
let try_fetch files file =
  try Some (files.fetch file) with Failure _ | Sys_error _ -> None

(* The path of the repository's index, if it has one. *)
let index_path files =
  let cached file = Sys.file_exists (files.local file) in
  (* A cached single file means an earlier call found no index: asking the Hub
     for one again would put a request on every start. *)
  if cached single_file && not (cached index_file) then None
  else try_fetch files index_file

let shard_names = function
  | None -> [ single_file ]
  | Some path -> List.sort_uniq String.compare (List.map snd (weight_map path))

let safetensors_files ?token ?cache_dir ?offline ?revision repo_id =
  let files =
    files ~by:"Kaun_hf.safetensors_files" ?token ?cache_dir ?offline ?revision
      repo_id
  in
  shard_names (index_path files)

let local_index dir =
  let path = Filename.concat dir index_file in
  if Sys.file_exists path then Some path else None

let local_file dir name =
  let path = Filename.concat dir name in
  if not (Sys.file_exists path) then failwith (err_no_file path);
  path

let local_safetensors_files dir =
  List.map (local_file dir) (shard_names (local_index dir))

let local_safetensors dir =
  match local_index dir with
  | Some index -> load_sharded (local_file dir) dir index
  | None -> read_safetensors (local_file dir single_file)

let load_safetensors ?token ?cache_dir ?offline ?revision repo_id =
  let files =
    files ~by:"Kaun_hf.load_safetensors" ?token ?cache_dir ?offline ?revision
      repo_id
  in
  match index_path files with
  | Some index_path -> load_sharded files.fetch repo_id index_path
  | None -> (
      match try_fetch files single_file with
      | Some path -> read_safetensors path
      | None -> failwith (err_no_safetensors repo_id))

(* GGUF files *)

let read_gguf fetch file =
  let load file =
    Nx_io_unix.load (fetch file) Nx_io.Gguf.decode |> Result.error_to_failure
  in
  let g = load file in
  let names = Nx_io.Gguf.part_names file g |> Result.error_to_failure in
  let part name = if name = file then g else load name in
  Nx_io.Gguf.join (List.map part names) |> Result.error_to_failure

let local_gguf = read_gguf Fun.id

let load_gguf ?token ?cache_dir ?offline ?revision ~file repo_id =
  let files =
    files ~by:"Kaun_hf.load_gguf" ?token ?cache_dir ?offline ?revision repo_id
  in
  read_gguf files.fetch file

let gguf_type_name : Nx_io.Gguf.dtype -> string = function
  | F32 -> "F32"
  | F16 -> "F16"
  | BF16 -> "BF16"
  | F64 -> "F64"
  | I8 -> "I8"
  | I16 -> "I16"
  | I32 -> "I32"
  | I64 -> "I64"
  | Q4_0 -> "Q4_0"
  | Q4_1 -> "Q4_1"
  | Q5_0 -> "Q5_0"
  | Q5_1 -> "Q5_1"
  | Q8_0 -> "Q8_0"
  | Q8_1 -> "Q8_1"
  | Q2_K -> "Q2_K"
  | Q3_K -> "Q3_K"
  | Q4_K -> "Q4_K"
  | Q5_K -> "Q5_K"
  | Q6_K -> "Q6_K"
  | Q8_K -> "Q8_K"
  | IQ2_XXS -> "IQ2_XXS"
  | IQ2_XS -> "IQ2_XS"
  | IQ3_XXS -> "IQ3_XXS"
  | IQ1_S -> "IQ1_S"
  | IQ4_NL -> "IQ4_NL"
  | IQ3_S -> "IQ3_S"
  | IQ2_S -> "IQ2_S"
  | IQ4_XS -> "IQ4_XS"
  | IQ1_M -> "IQ1_M"
  | TQ1_0 -> "TQ1_0"
  | TQ2_0 -> "TQ2_0"
  | MXFP4 -> "MXFP4"
  | NVFP4 -> "NVFP4"
  | Q1_0 -> "Q1_0"
  | Q2_0 -> "Q2_0"
  | F8_E4M3 -> "F8_E4M3"
  | PTQ1_0 -> "PTQ1_0"

let shape_string s =
  "[" ^ String.concat "; " (Array.to_list (Array.map string_of_int s)) ^ "]"

let gguf_weight (type b) ?shape (dt : (float, b) Nx.dtype) name g :
    (float, b, Nx.host) Nx.t =
  let fail fmt =
    Printf.ksprintf failwith ("Kaun_hf.gguf_weight: %s: " ^^ fmt) name
  in
  (match dt with
  | Nx.Dtype.Float16 | Bfloat16 | Float32 | Float64 -> ()
  | _ ->
      Printf.ksprintf invalid_arg
        "Kaun_hf.gguf_weight: %s is not float16, bfloat16, float32 or float64"
        (Nx.Dtype.name dt));
  let info = Nx_io.Gguf.info name g in
  let entries = Nx_io.Gguf.tensors g in
  (match shape with
  | Some s when s <> info.shape ->
      fail "shape %s in the file, %s asked for" (shape_string info.shape)
        (shape_string s)
  | _ -> ());
  (* A block format's array is its bytes at uint8, its last axis in bytes. *)
  let packed format =
    if Array.length info.shape < 2 then
      fail "a %s array of shape %s, where a packed matrix has 2 axes or more"
        (gguf_type_name info.dtype)
        (shape_string info.shape);
    Nx_quant.matrix dt
      (Nx_quant.blocks format (Nx_io.Archive.tensor Nx.uint8 name entries))
  in
  (* A float array at another dtype is held as stored and read where it lies,
     where a cast would copy it. *)
  let float (type c) (stored : (float, c) Nx.dtype) =
    match Nx.Dtype.equal_witness stored dt with
    | Some Equal -> Nx_io.Archive.float dt name entries
    | None ->
        if Array.length info.shape < 2 then
          fail
            "type %s at shape %s, held at %s only as a matrix of 2 axes or \
             more; read it with Nx_io.Archive.tensor and cast it"
            (gguf_type_name info.dtype)
            (shape_string info.shape) (Nx.Dtype.name dt);
        Nx_quant.matrix dt
          (Nx_quant.float (Nx_io.Archive.tensor stored name entries))
  in
  match info.dtype with
  | F32 -> float Nx.float32
  | F16 -> float Nx.float16
  | BF16 -> float Nx.bfloat16
  | F8_E4M3 -> float Nx.float8_e4m3fn
  | F64 when Nx.Dtype.equal dt Nx.float64 -> Nx_io.Archive.float dt name entries
  | F64 ->
      fail
        "an F64 array, which float32 does not hold exactly; cast it to %s with \
         Nx_io.Archive.float"
        (Nx.Dtype.name dt)
  | Q8_0 -> packed Q8_0
  | Q4_K -> packed Q4_K
  | Q6_K -> packed Q6_K
  | IQ4_NL -> packed Iq4_nl
  | MXFP4 -> packed Mxfp4_blocks
  | t ->
      fail "type %s, neither a float type nor a block format of Nx_quant"
        (gguf_type_name t)

(* PEFT adapters *)

module Peft = Peft
