(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** HuggingFace Hub integration.

    Fetches files from {{:https://huggingface.co}HuggingFace Hub} repositories
    into a local cache and loads a model's SafeTensors weights, single-file or
    sharded, as an {!Nx_io.Archive.t}. A Hub model names and lays out its
    tensors by the conventions of the framework that exported it, so a model's
    importer asks for each entry by that name and reshapes it with nx (see
    {!Nx_io.Archive.float}):

    {[
    let weights = Kaun_hf.load_safetensors "gpt2" in
    let table =
      Nx_io.Archive.float ~shape:[| 50257; 768 |] Nx.float32 "wte.weight"
        weights
    ]}

    Downloading requires [curl] on the [PATH], 7.55 or later to send a token,
    and curl runs without reading the user's curl configuration files. Fetched
    files are cached under {!cache_path} and served from the cache on subsequent
    calls, so only the first access of a given file touches the network. The
    files of a checkpoint already on disk are found by
    {!local_safetensors_files}.

    {!Peft} reads and writes the low-rank adapters of a Hub model. *)

(** {1:fetching Fetching files} *)

val download_file :
  ?token:string ->
  ?cache_dir:string ->
  ?offline:bool ->
  ?revision:string ->
  file:string ->
  string ->
  string
(** [download_file ~file repo_id] is the local path to [file] from the Hub
    repository [repo_id] (e.g. ["gpt2"] or ["openai-community/gpt2"]), that is
    [cache_path ~file repo_id]. The file is downloaded on first access and
    served from the cache afterwards. A download is written to a temporary file
    beside the cache path, synced, and renamed once complete, so the cache
    path never holds a partial file, even after a crash or a power loss, and
    two processes that fetch the same file each write their own. Optional arguments:

    - [token], a HuggingFace API token sent as a bearer token, for private
      repositories. Defaults to the value of [HF_TOKEN], if set. curl is given
      it on its standard input, never on its command line, which every user of
      the machine can read.
    - [cache_dir], the cache root. Defaults as in {!cache_path}.
    - [offline], whether the network must not be touched. Defaults to [false].
      Cached files are returned either way; when [true] a missing file raises
      instead of downloading.
    - [revision], the branch name, tag, or commit hash to fetch from. Defaults
      to ["main"].

    Raises [Invalid_argument] if the token it would send holds a CR, an LF or a
    NUL, which would end its header, or is longer than 1001 bytes, and [Failure]
    if the download fails, if curl cannot be run, or if the cache path's
    directory or file cannot be made, synced or renamed, each naming the URL,
    as for a [repo_id], [revision] or [file] holding a NUL, which no command
    line carries, or if [offline] is [true] and the file is not cached. *)

val download_url :
  ?cache_dir:string -> ?offline:bool -> sha256:string -> string -> string
(** [download_url ~sha256 url] is the local path of the file at [url] whose
    SHA-256 digest ({{:https://csrc.nist.gov/pubs/fips/180-4/upd1/final}FIPS
    180-4}) is [sha256], 64 hexadecimal digits in either case:
    [cache_dir/sha256/name], with [sha256] in lowercase and [name] the last
    segment of [url]'s path, before any query or fragment. The digest names
    the file, so a file whose publisher gives its digest, such as a release
    checkpoint, is pinned to its bytes.

    The file is downloaded on first access as {!download_file} downloads, its
    digest computed as it is written, and renamed into place only if its
    digest is [sha256]: the cache path only ever holds a file of that digest.
    A file found there is returned without being read again. Optional
    arguments:

    - [cache_dir], the cache root. Defaults to [$RAVEN_CACHE_ROOT/sha256]
      when [RAVEN_CACHE_ROOT] is set, and [$XDG_CACHE_HOME/raven/sha256]
      otherwise ([XDG_CACHE_HOME] itself defaulting to [$HOME/.cache]).
    - [offline], as for {!download_file}.

    Raises [Invalid_argument] if [sha256] is not 64 hexadecimal digits, or
    [url]'s path ends in no name or in one holding a backslash; [Failure] if
    the download fails, curl cannot be run, or the cache path's directory or
    file cannot be made, synced or renamed, naming [url], as for one holding a
    NUL, its digest is another, naming both, or [offline] is [true] and the
    file is not cached. *)

(** {1:loading Loading models} *)

val load_config :
  ?token:string ->
  ?cache_dir:string ->
  ?offline:bool ->
  ?revision:string ->
  string ->
  Jsont.json
(** [load_config repo_id] is the parsed [config.json] of [repo_id]. Optional
    arguments are those of {!download_file}.

    Raises [Invalid_argument] as {!download_file}, and [Failure] on download or
    JSON parse errors. *)

val rope_parameters : Jsont.json -> Jsont.json
(** [rope_parameters config] is the rotary schedule of the transformers
    [config.json] [config], as one object, the way transformers 5.25.1 reads
    either of its layouts for a class that nests no schedule by layer type and
    takes no top-level original context, such as [LlamaConfig] and
    [GptOssConfig]: [rope_scaling] if it has a member, else [rope_parameters],
    else an empty object, with

    - [rope_type] its own, else its [type], else ["default"];
    - [rope_theta] its own, else [config]'s, else none, the model's default;
    - [partial_rotary_factor] its own, else [config]'s, else none;
    - for the types ["llama3"], ["yarn"] and ["longrope"],
      [original_max_position_embeddings] its own, else [config]'s
      [max_position_embeddings].

    Its other members are the object's.

    Raises [Failure] if [config] is not an object; if [rope_scaling] or
    [rope_parameters], when read, is neither null nor an object; if the object
    has a member that is an object, a schedule per layer type; or if a type
    above lacks [original_max_position_embeddings] and [config] has one, which
    classes read differently. *)

val load_safetensors :
  ?token:string ->
  ?cache_dir:string ->
  ?offline:bool ->
  ?revision:string ->
  string ->
  Nx.host Nx_io.Archive.t
(** [load_safetensors repo_id] is the tensors of [repo_id]'s SafeTensors
    weights. When the repository has a [model.safetensors.index.json] index, the
    shards it references are fetched and the result holds each tensor the index
    names, from its shard; otherwise the single [model.safetensors] file is
    fetched. Entry names are the SafeTensors keys (e.g.
    ["h.0.attn.c_attn.weight"]). Loading reads headers only; the entries stay in
    the cached files (see {!Nx_io.load_safetensors}). Optional arguments are
    those of {!download_file}.

    Raises [Invalid_argument] as {!download_file}, and [Failure] if the
    repository has neither an index nor a [model.safetensors] file, if the index
    names a tensor twice or a tensor its shard lacks, or on download or parse
    errors. Raises [Failure] naming the index, before any shard is fetched, if
    it gives a shard a name that is not a plain file name: an empty one, [.],
    [..], or one that holds [/], a backslash or a NUL. *)

val safetensors_files :
  ?token:string ->
  ?cache_dir:string ->
  ?offline:bool ->
  ?revision:string ->
  string ->
  string list
(** [safetensors_files repo_id] is the names of the files that hold [repo_id]'s
    SafeTensors weights, those {!load_safetensors} reads: the shards that
    [model.safetensors.index.json] names, each once and sorted, or
    [["model.safetensors"]] where there is no index. {!download_file} gives a
    name's path. It fetches the index and no weights. As {!load_safetensors}
    does, it asks for no index when [model.safetensors] is cached without one,
    and an index that cannot be fetched counts as none, so the answer for a
    repository with neither file is [["model.safetensors"]], whose download
    fails. Optional arguments are those of {!download_file}.

    Raises [Invalid_argument] as {!download_file}, and [Failure] if the index is
    not JSON, or its [weight_map] is not an object of names or is empty. Raises
    [Failure] naming the index, as {!load_safetensors} does, if it gives a shard
    a name that is not a plain file name. *)

val local_safetensors_files : string -> string list
(** [local_safetensors_files dir] is the paths of the files that hold the
    SafeTensors weights of the checkpoint in the directory [dir]. They are
    [dir]'s file of each shard that [dir]'s [model.safetensors.index.json]
    names, each once and sorted, or [dir]'s [model.safetensors] where [dir] has
    no index, as {!safetensors_files} names them for a repository. A directory
    that a HuggingFace program saved a model to is such a checkpoint. It reads
    the index and no weights.

    Raises [Failure] as {!safetensors_files} does for its index, and naming the
    path of a file of the result that [dir] lacks. *)

(** {1:peft PEFT adapters} *)

module Peft = Peft
(** Low-rank adapters ({!Kaun.Lora}) in PEFT's files: a directory read as plain
    data, laid on a model's parameters, written, and merged into a checkpoint's
    entries. *)

(** {1:cache The cache} *)

val cache_path :
  ?cache_dir:string -> ?revision:string -> file:string -> string -> string
(** [cache_path ~file repo_id] is the local path where {!download_file} caches
    [file] from [repo_id]: [cache_dir/repo/revision/file], where [repo] is
    [repo_id] with ["/"] replaced by ["-"]. [revision] defaults to ["main"].
    [cache_dir] defaults to [$RAVEN_CACHE_ROOT/huggingface] when
    [RAVEN_CACHE_ROOT] is set, and [$XDG_CACHE_HOME/raven/huggingface] otherwise
    ([XDG_CACHE_HOME] itself defaulting to [$HOME/.cache]). The path is
    computed, not touched: the file may not exist. *)

val clear_cache : ?cache_dir:string -> ?repo_id:string -> unit -> unit
(** [clear_cache ()] removes every cached file under [cache_dir] (defaulting as
    in {!cache_path}). When [repo_id] is given, only that repository's files are
    removed. If a file cannot be removed, which happens on platforms that lock a
    file while tensors loaded from it are alive, a major collection runs and the
    removal is retried once.

    Raises [Sys_error] or [Unix.Unix_error] if a file still cannot be removed.
*)
