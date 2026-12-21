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
    and curl runs without reading the user's curl configuration files. A file is
    fetched at a commit and cached once per commit, under {!cache_path}. A
    revision given by name, a branch or a tag, stands for the commit the Hub
    named for it the first time it was asked ({!resolve_revision}), so a file
    fetched by a name or by its commit is fetched once. A call that reads
    several files resolves its revision once, so they all come from one commit.
    Cached files are served from the cache on subsequent calls, so only the
    first access of a given file touches the network. Read a checkpoint already
    on disk with {!local_safetensors}. A GGUF file, whole or in parts, loads as
    an {!Nx_io.Gguf.t}, whose arrays {!gguf_weight} reads as weights.

    {!download_url} fetches the file at any URL whose publisher gives its
    SHA-256 digest, and caches it under that digest.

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
    repository [repo_id] (e.g. ["gpt2"] or ["openai-community/gpt2"]) at
    [revision]: [cache_path ~commit ~file repo_id], where [commit] is
    [resolve_revision ~revision repo_id]. The file is downloaded from that
    commit on first access and served from the cache afterwards. Offline, a name
    with no ref whose directory [cache_dir/repo/revision] exists is read from
    that directory, its files at [cache_dir/repo/revision/file], their commit
    unknown; online, a name always stands for its ref's commit, and the
    directory's files are fetched again at that commit, after which the
    directory can be deleted. To keep its files instead, move them to
    [cache_dir/repo/commit] and write [commit] to the name's ref
    ({!resolve_revision}), [commit] being the one they were fetched at. A
    download is written to a temporary file beside the cache path and renamed
    once complete, so the cache path never holds a partial file, even when the
    process dies midway, and two processes that fetch the same file each write
    their own. Optional arguments:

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

    Raises [Invalid_argument] if [revision] is empty, or if the token it would
    send holds a CR, an LF or a NUL, which would end its header, or is longer
    than 1001 bytes; [Failure] as {!resolve_revision} does, and if the download
    fails, if curl cannot be run, or if the cache path's directory or file
    cannot be made or renamed, each naming the URL, as for a [repo_id] or [file]
    holding a NUL, which no command line carries, or if [offline] is [true] and
    the file is not cached. *)

val resolve_revision :
  ?token:string ->
  ?cache_dir:string ->
  ?offline:bool ->
  ?revision:string ->
  string ->
  string
(** [resolve_revision ~revision repo_id] is the commit, 40 lowercase hexadecimal
    digits, that [revision] of the Hub repository [repo_id] stands for in the
    cache. A [revision] that is such a commit is itself. A name, a branch or a
    tag, is resolved once, to the commit the Hub's API names for it (the [sha]
    of its answer at [https://huggingface.co/api/models/repo_id/revision/name]),
    which the cache keeps as the name's {e ref}: the file
    [cache_dir/repo/refs/name] holding the commit, with [repo] as in
    {!cache_path} and [name] written as one file name, each byte other than an
    ASCII letter, a digit, [-], [_], [~] or a [.] after the first as [%XX] in
    hexadecimal. A name stands for its ref's commit from then on, after its
    branch moves too: the first resolution wins, and a process that resolves the
    name while another publishes its ref takes that ref's commit. On a
    filesystem without hard links the ref is replaced instead, and the last
    resolution wins. To follow a branch forward, remove its ref: the next call
    that is not offline resolves the name again. {!clear_cache} removes every
    ref with the files. Optional arguments are those of {!download_file}; the
    token is sent to the API.

    Raises [Invalid_argument] as {!download_file}, and [Failure] if the request
    fails or its answer holds no commit, naming its URL, if the ref cannot be
    read or holds no commit, naming the ref, if the ref cannot be written, or if
    [offline] is [true] and the name has no ref. *)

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
    [url]'s path ends in no name or in one holding a backslash; [Failure] if the
    download fails, curl cannot be run, or the cache path's directory or file
    cannot be made or renamed, naming [url], as for one holding a NUL, its
    digest is another, naming both, or [offline] is [true] and the file is not
    cached. *)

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

    Raises [Invalid_argument] as {!download_file}, and [Failure] on download,
    file read or JSON parse errors. *)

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
    ["h.0.attn.c_attn.weight"]). See {!Nx_io_unix.load} for mapping and file
    lifetime. Optional arguments are those of {!download_file}.

    Raises [Invalid_argument] as {!download_file}, and [Failure] as
    {!resolve_revision} does, if the repository has neither an index nor a
    [model.safetensors] file, if the index names a tensor its shard lacks, or on
    download or parse errors. It checks the index as {!safetensors_files} does
    before fetching any shard. *)

val local_safetensors : string -> Nx.host Nx_io.Archive.t
(** [local_safetensors dir] reads the SafeTensors weights in directory [dir].
    With a [model.safetensors.index.json] it reads exactly the named tensors,
    each from its assigned shard, as {!load_safetensors} does. Without an index
    it reads [model.safetensors]. See {!Nx_io_unix.load} for mapping and file
    lifetime.

    Raises [Failure] as {!local_safetensors_files} does, if a file cannot be
    opened or decoded, or if a shard lacks a tensor assigned to it. Buffer
    exceptions propagate as in {!Nx_io_unix.load}. *)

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

    Raises [Invalid_argument] as {!download_file}, and [Failure] as
    {!resolve_revision} does or if the index cannot be read or is not JSON.
    Raises [Failure] naming the index unless it holds exactly one [weight_map],
    a nonempty object mapping distinct tensor names to shard file names. A
    tensor name must be nonempty and cannot be ["__metadata__"]. A shard name
    must be a plain file name. It cannot be empty, [.] or [..], or hold [/], a
    backslash or a NUL. *)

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

(** {1:gguf GGUF files}

    A GGUF file ({!Nx_io.Gguf}) holds a model's arrays, each in a float type or
    in a {e block format}, codes and scales in blocks along its last axis. A
    block format that {!Nx_quant} holds is read as a packed matrix
    ({!Nx_quant.matrix}), which a layer reads as it reads a float matrix, so an
    importer reads each array with {!gguf_weight} whatever its type. *)

val load_gguf :
  ?token:string ->
  ?cache_dir:string ->
  ?offline:bool ->
  ?revision:string ->
  file:string ->
  string ->
  Nx_io.Gguf.t
(** [load_gguf ~file repo_id] is the GGUF file [file] of [repo_id]. When [file]
    is a part of a file stored in parts, as ["m-00001-of-00003.gguf"], it is the
    file its parts make ({!Nx_io.Gguf.join}): each part that
    {!Nx_io.Gguf.part_names} names for [file] is fetched as [file] is, at the
    same commit. [file] may be any of the parts. See {!Nx_io_unix.load} for
    mapping and file lifetime. Optional arguments are those of {!download_file}.

    Raises [Invalid_argument] as {!download_file}, and [Failure] as
    {!resolve_revision} does, on download errors, if a file is not a GGUF file
    ({!Nx_io.Gguf.decode}), or if the parts' names or the parts do not make one
    file ({!Nx_io.Gguf.part_names}, {!Nx_io.Gguf.join}), with their message. *)

val local_gguf : string -> Nx_io.Gguf.t
(** [local_gguf path] reads a GGUF checkpoint on disk. For a checkpoint in
    parts, [path] can name any part. The other parts are read beside it
    ({!Nx_io.Gguf.part_names}). See {!Nx_io_unix.load} for mapping and file
    lifetime.

    Raises [Failure] if a file cannot be opened or decoded, or the parts' names
    or contents do not make one checkpoint ({!Nx_io.Gguf.join}). Buffer
    exceptions propagate as in {!Nx_io_unix.load}. *)

val gguf_weight :
  ?shape:int array ->
  (float, 'b) Nx.dtype ->
  string ->
  Nx_io.Gguf.t ->
  (float, 'b, Nx.host) Nx.t
(** [gguf_weight ~shape dt name g] is [g]'s array [name] at [dt], by the type it
    is stored as ({!Nx_io.Gguf.info}):
    - [F32], [F16], [BF16] or [F64] at [dt]: the array, as
      {!Nx_io.Archive.float} reads it.
    - [F32], [F16] or [BF16] at another dtype: [Nx_quant.matrix dt w], [w] the
      weight {!Nx_quant.float} makes of the array at its stored dtype.
    - [Q8_0], [Q4_K], [Q6_K], [IQ4_NL] or [MXFP4]: [Nx_quant.matrix dt w], [w]
      the weight {!Nx_quant.q8_0}, {!Nx_quant.q4_k}, {!Nx_quant.q6_k},
      {!Nx_quant.iq4_nl} or {!Nx_quant.mxfp4_blocks} makes of its blocks.

    Its shape is the array's logical shape, the reverse of the dimensions the
    file lists: a matrix of [n] rows of [k] values, which ggml lists as
    [[k; n]], is [[| n; k |]], its blocks running along [k]. llama.cpp's
    converter stores a projection of [k] inputs to [n] outputs so, the layout of
    {!Kaun.Linear}'s weight.

    It is a view of [g]'s bytes on the host, with no copy: for a file that
    {!load_gguf} or {!Nx_io_unix.load} loads, the file's mapped pages, read from
    the disk when an operation first reads them and kept mapped while the weight
    is reachable. A matrix, packed or held at its stored dtype, is read as
    {!Nx_quant.matrix} states: a product reads it where it lies, and an
    elementwise operation raises. An array a model computes with elementwise, as
    a norm's scale, is read with {!Nx_io.Archive.float}, which casts it.

    Raises [Invalid_argument] if [dt] is not float16, bfloat16, float32 or
    float64. Raises [Failure] naming [name] if [g] has no array [name], if
    [shape] is given and the array's shape is not [shape], if a block format's
    array, or a float array at another dtype than [dt], has fewer than 2 axes,
    if an [F64] array is read at another dtype, and, naming the type, if its
    type is another, an integer type or a block format {!Nx_quant} does not
    hold, such as [Q4_0]. *)

(** {1:peft PEFT adapters} *)

module Peft = Peft
(** Low-rank adapters ({!Kaun.Lora}) in PEFT's files: a directory read as plain
    data, laid on a model's parameters, written, and merged into a checkpoint's
    entries. *)

(** {1:cache The cache} *)

val cache_path :
  ?cache_dir:string -> commit:string -> file:string -> string -> string
(** [cache_path ~commit ~file repo_id] is the local path where {!download_file}
    caches [file] from [repo_id] at the commit [commit], as {!resolve_revision}
    gives it: [cache_dir/repo/commit/file], where [repo] is [repo_id] with ["/"]
    replaced by ["-"]. [cache_dir] defaults to [$RAVEN_CACHE_ROOT/huggingface]
    when [RAVEN_CACHE_ROOT] is set, and [$XDG_CACHE_HOME/raven/huggingface]
    otherwise ([XDG_CACHE_HOME] itself defaulting to [$HOME/.cache]). The path
    is computed, not touched: the file may not exist. *)

val clear_cache : ?cache_dir:string -> ?repo_id:string -> unit -> unit
(** [clear_cache ()] removes every cached file and ref ({!resolve_revision})
    under [cache_dir] (defaulting as in {!cache_path}). When [repo_id] is given,
    only that repository's are removed. If a file cannot be removed, which
    happens on platforms that lock a file while tensors loaded from it are
    alive, a major collection runs and the removal is retried once.

    Raises [Sys_error] or [Unix.Unix_error] if a file still cannot be removed.
*)
