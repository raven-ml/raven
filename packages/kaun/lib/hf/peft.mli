(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Low-rank adapters in PEFT's files.

    {{:https://huggingface.co/docs/peft}PEFT} stores the low-rank adapters of a
    model ({!Kaun.Lora}) as a directory of two files: [adapter_config.json], the
    {e config}, and [adapter_model.safetensors], the factors, which older
    versions wrote as a PyTorch checkpoint, [adapter_model.bin]. A value of
    {!type-t} is what the two files say, as plain data. An adapter is named by
    its {e module}, the name the base model's checkpoint gives a layer, as
    ["model.layers.0.self_attn.q_proj"], whose weight is the checkpoint's entry
    ["model.layers.0.self_attn.q_proj.weight"]. The map from a model's paths to
    modules belongs to the model, beside its importer ({!type-target}).

    A directory loads with its meaning or is refused. The meaning read here is
    the merged matrix [w + s · b · a] at each adapted weight, with one
    {!Kaun.Lora.type-scale} for the directory and each rank in its factors'
    shapes. {!load} refuses, by name, every config key and every entry that
    gives a directory another meaning ({!section-format}).

    This adapts a model of structure [M] with a directory's adapters, where
    [targets] is the model's map:

    {[
    let file = Kaun_hf.Peft.load Nx.float32 dir in
    let adapters = Kaun_hf.Peft.to_adapters (module M) ~targets file model in
    let adapted = Kaun.Lora.adapted (module M) ~scale:file.scale model adapters
    ]}

    No function of this module touches the network. {!Kaun_hf.download_file}
    fetches an adapter's two files into one directory:

    {[
    let config = Kaun_hf.download_file ~file:"adapter_config.json" repo in
    ignore (Kaun_hf.download_file ~file:"adapter_model.safetensors" repo);
    let file = Kaun_hf.Peft.load Nx.float32 (Filename.dirname config)
    ]}

    Unless a function's doc says otherwise, a function of this module raises
    with a message that starts with its name, as ["Kaun_hf.Peft.load"], then the
    file, entry, module or path concerned. *)

(** {1:format The files}

    {b Entries.} Each entry's name starts with ["base_model.model."], then a
    module [M], then one of:
    - [".lora_A.weight"], of shape [[| r; inputs |]], and [".lora_B.weight"], of
      shape [[| outputs; r |]]: the factors [a] and [b] of a linear layer's
      weight.
    - [".lora_embedding_A"], of shape [[| r; vocab |]], and
      [".lora_embedding_B"], of shape [[| dim; r |]]: the transposes of the
      factors [b] and [a] of a token table.
    - [".base_layer."] and a parameter's name: a parameter of the base model
      that the file carries ({!field-base}), as PEFT writes an adapted table's.

    {!load} refuses any other entry, as a DoRA magnitude
    ([".lora_magnitude_vector"]) or a factor's bias. It refuses a module with
    one factor or with factors of both kinds, factors that are not two matrices
    of one rank [r >= 1], as a convolution's, a parameter of a module without
    factors, a module whose name holds a newline, and a file without factors.

    {b The config.} A JSON object. {!load} reads:
    - ["peft_type"], which must be ["LORA"].
    - ["lora_alpha"] (default [8]) and ["use_rslora"] (default [false]), as
      {!field-scale}.
    - ["lora_dropout"], ["ensure_weight_tying"], ["base_model_name_or_path"] and
      ["revision"], as the fields that document them.

    The rank of a module is its factors'. PEFT scales a head tied to a token
    table by the rank its config gives the head, whatever the factors' rank. So
    where ["ensure_weight_tying"] is [true], {!load} reads ["r"] (default [8])
    and ["rank_pattern"], and refuses a module whose factors have another rank
    than the config gives it. Elsewhere it reads neither.

    PEFT gives a module the rank of the first key of ["rank_pattern"] that
    matches the module's name, and ["r"] where none does. A key is a regular
    expression of Python's, whose {e operators} are the backslash and
    [. ^ $ * + ? ( ) [ ] { } |]. A key [k] matches a name where Python's
    [re.match] matches [(.*\.)?(k)$] to it, which is where [k] matches the whole
    name or its end after a dot. {!load} reads a key without operators by that
    rule. ["up"] matches ["up"] and ["blocks.0.up"], and does not match
    ["setup"] or ["up.proj"]. It reads a key with operators only as [^], a
    module's name with a backslash before each operator, and [$], which matches
    that name, and refuses any other. It refuses a key that holds a newline, as
    it refuses such a module name, and a module that two keys match with
    different ranks.

    It does not read ["fan_in_fan_out"] or ["task_type"]. The factors are the
    same for either value. It does not read the keys that chose the modules
    (["target_modules"], ["exclude_modules"], ["layers_to_transform"],
    ["layers_pattern"]), since the entries name them, nor those with no effect
    on a loaded adapter (["inference_mode"], ["peft_version"], ["auto_mapping"],
    ["runtime_config"], ["megatron_core"], ["qalora_group_size"],
    ["eva_config"], ["corda_config"], ["astra_config"], ["lora_ga_config"]).

    It refuses a config, naming the key:
    - if the config gives the key twice, or ["rank_pattern"] does where it is
      read. PEFT reads the last value of such a key;
    - if ["bias"] is not ["none"];
    - if ["init_lora_weights"] is not [true], [false], ["gaussian"], ["eva"],
      ["orthogonal"], ["mica"] or ["nora"]. Every other initialisation rewrites
      the base model's weights;
    - if any key this section does not name has a value other than [null],
      [false], [{}] or [[]]. Such a key is a variant of the adapters switched
      on, as ["use_dora"], ["alpha_pattern"] and ["modules_to_save"], or a key
      this module does not know, to which a later PEFT may give a meaning. *)

(** {1:types Types} *)

type 'c adapter = ((float, 'c, Nx.host) Nx.t, Nx.host) Kaun.Lora.t
(** The type for an adapter on the host, its factors at the float dtype of
    layout ['c]. *)

type 'c t = {
  scale : Kaun.Lora.scale;
      (** The scale of every adapter: [Alpha lora_alpha], or
          [Rs_alpha lora_alpha] where ["use_rslora"] is [true]. *)
  dropout : float;
      (** ["lora_dropout"], the rate the adapters were trained with.
          {!Kaun.Lora.adapted} takes it for more training. The merged matrix
          does not depend on it. *)
  tied : bool;
      (** ["ensure_weight_tying"]. Where it is [true], PEFT keeps one adapter
          for a token table and the head tied to it, and scales the head's by
          the rank the config gives the head ({!section-format}). *)
  base_model : string option;
      (** ["base_model_name_or_path"], the Hub repository or the path of the
          model the adapters were trained on. *)
  revision : string option;  (** ["revision"], the base model's. *)
  linear : (string * 'c adapter) list;
      (** The adapters of linear layers, by module. For a weight read as
          [[| outputs; inputs |]], [a] is [[| r; inputs |]] and [b] is
          [[| outputs; r |]]. *)
  embedding : (string * 'c adapter) list;
      (** The adapters of token tables, by module. For a table
          [[| vocab; dim |]], [a] is [[| r; dim |]] and [b] is [[| vocab; r |]].
      *)
  base : Nx.host Nx_io.Archive.t;
      (** The base model's parameters that the file carries, each named as the
          base checkpoint names it, as ["model.embed_tokens.weight"]. PEFT loads
          them over the base model's, so the adapters are those of a model that
          holds them. A caller must build its model from {!with_base}'s entries.
          Where these differ from the checkpoint's, a model built from the
          checkpoint alone computes another function, which {!to_adapters}
          cannot tell. {!merge} raises. *)
}
(** The type for a PEFT directory of low-rank adapters. Each module is in one
    list, once. *)

(** The type for what a parameter of a model is in the base checkpoint. A
    model's importer gives a function from its paths to targets. *)
type target =
  | Linear of string
      (** The weight of this linear module, [[| outputs; inputs |]] in the
          model. *)
  | Embedding of string  (** The table of this embedding module. *)
  | Tied of { embedding : string; head : string }
      (** A token table that the model also reads as its head's weight: the
          table of [embedding], and the weight of the linear module [head]. Its
          adapter is {!tied_adapter}'s. *)

(** {1:files Files}

    {!save} writes [t]'s factors and [t.base] as entries named as
    {!section-format} states, with the metadata [format] = [pt]. An entry [M.P]
    of [t.base], split at its last dot, is the parameter [P] of the module [M].
    The config holds the keys {!load} reads, and what PEFT needs to rebuild the
    layers:
    - ["r"], the rank of most modules, the lowest such, and ["rank_pattern"],
      the rank of each other module under the pattern that matches its name
      alone.
    - ["target_modules"], every module's name.
    - ["bias"] as ["none"], ["inference_mode"] as [true] and ["task_type"] as
      [null]. *)

val load : (float, 'c) Nx.dtype -> string -> 'c t
(** [load dtype dir] is the adapters of the PEFT directory [dir], each factor at
    [dtype]. A factor is the file's entry where the entry's dtype is [dtype],
    and its cast otherwise ({!Nx_io.Archive.float}). The factors read the file
    where it is mapped, a table's through a transpose. Modules are in name
    order. [adapter_model.bin] is read only where [dir] has no
    [adapter_model.safetensors], as PEFT does, and runs nothing
    ({!Nx_io.Pytorch}).

    Raises [Invalid_argument] if [dtype] is not float16, bfloat16, float32 or
    float64. Raises [Failure] naming the file, and the key or the entry where
    there is one: if [dir] lacks one of the two files, the config is not a JSON
    object or a key has a value of another type than PEFT writes, a key or an
    entry is refused ({!section-format}), and with the error of
    {!Nx_io_unix.load} of {!Nx_io.Safetensors.decode} or of
    {!Nx_io.Pytorch.decode}, and of {!Nx_io.Pytorch.tensors}. *)

val save : string -> 'c t -> unit
(** [save dir t] writes [t] as the PEFT directory [dir], which it makes if it
    does not exist. [load dtype dir] is then [t], for [t]'s dtype and modules in
    name order. A record that {!load} read from [dir] before keeps its values.
    PEFT 0.22.0 loads the directory onto [t]'s base model with the meaning
    {!load} reads.

    Callers must exclude other saves and loads of [dir] while saving. A load
    opens the two files separately.

    It writes the two files beside their destinations. Once both writes finish,
    it moves any old [adapter_config.json] aside, replaces
    [adapter_model.safetensors], then puts the new config in place. A save
    stopped between the two config moves leaves [dir] without a config, which
    {!load} refuses.

    Raises [Invalid_argument], before it changes a file of [dir]:
    - naming the module, if it is in both lists or twice in one, its factors are
      not [[| r; n |]] and [[| m; r |]] with [r >= 1], or its name is empty or
      holds a newline;
    - naming the entry of [t.base] whose module [t] lacks, or whose name {!load}
      would read otherwise, as a parameter named [lora_embedding_A];
    - if [t] has no module, [t]'s dtype is not float16, bfloat16, float32 or
      float64, [t.scale]'s number is not finite, [t.dropout] is outside
      \[[0];[1]), or a name, [t.base_model] or [t.revision] is not UTF-8.

    Raises [Invalid_argument] as {!Nx_io.Safetensors.encode} does, naming the
    entry of [t.base] whose dtype SafeTensors does not store, and [Failure]
    naming the file if a write fails. A failed write leaves the old pair in
    place. If the factors cannot replace the old ones, [save] moves the old
    config back. If that move also fails, [Failure] names both errors and the
    file holding the old config.

    A directory sync can fail after the new factors replace the old ones. Then,
    as when the new config cannot move into place, [dir] has the new factors and
    no [adapter_config.json]. The [Failure] names the file that holds the new
    config. If removing the old config fails after replacement, [Failure] names
    the file that keeps it. *)

(** {1:models Models} *)

val with_base : 'c t -> Nx.host Nx_io.Archive.t -> Nx.host Nx_io.Archive.t
(** [with_base t a] is the base checkpoint's entries [a] as PEFT loads them
    under [t]. Each entry that [t.base] holds replaces [a]'s entry of that name,
    cast to the dtype of [a]'s ({!Nx.cast}), and one that [a] lacks is added as
    [t.base] holds it. The model that [t]'s adapters adapt is imported from it.
    An entry [a] lacks is a tied head's, which an importer that ties the head
    does not read, and {!tied_adapter} checks it against the table's.

    Raises [Failure] naming the entry if [t.base] holds it at another shape than
    [a] does. *)

val tied_adapter : embedding:string -> head:string -> 'c t -> 'c adapter option
(** [tied_adapter ~embedding ~head t] is the adapter [t] holds for a token table
    that the base model reads as [embedding]'s table and as [head]'s weight:
    [embedding]'s adapter, where [head]'s is equal to it, bit for bit. It is
    [None] if [t] adapts neither module. PEFT keeps an adapter for each of the
    two modules, and such a model has one.

    Raises [Failure] naming both modules if [t] adapts one and not the other, or
    their adapters differ, and naming the module if [embedding]'s adapter is a
    linear layer's or [head]'s a table's. PEFT's model then adapts the table one
    way as rows and another way as the head's weight. A base loaded with a head
    of its own, whose targets are [Embedding] and [Linear], takes such a file.
    Raises [Failure] naming both entries if [t.base] holds a ["weight"] of each
    module and the two differ in dtype, shape or an element's bits. PEFT then
    loads both into the one table. *)

val to_adapters :
  (module M : Nx.Ptree.S) ->
  targets:(Nx.Ptree.Path.t -> target option) ->
  'c t ->
  ((float, 'b, 'd) Nx.t, 'd) M.t ->
  (((float, 'c, 'd) Nx.t, 'd) Kaun.Lora.t option, 'd) M.t
(** [to_adapters (module M) ~targets t model] is the adapters of [model] that
    [t] holds: at each parameter of path [p], the adapter of the module
    [targets p] names, if [t] has one, and [None] elsewhere. Each is placed for
    its matrix from the host ({!Kaun.Lora.place}). {!Kaun.Lora.adapted} takes
    the result with [~scale:t.scale]. [model] must be imported from
    {!with_base}'s entries ({!field-base}).

    Raises [Failure], before it places a factor:
    - naming a module of [t] that no path's target names, and how many there
      are;
    - naming the path and the module, if the module's adapter is of the other
      kind than the target, or its factors are not [[| r; n |]] and [[| m; r |]]
      for the matrix's [[| m; n |]];
    - as {!tied_adapter} does at a [Tied] target.

    Raises [Invalid_argument] naming the path, if two paths name one module, or
    as {!Kaun.Lora.place} does. *)

val empty : scale:Kaun.Lora.scale -> 'c t
(** [empty ~scale] is the record of no module at [scale]. [dropout] is [0.],
    [tied] is [false], [base_model] and [revision] are [None] and [base] is
    empty. {!of_adapters} takes it for adapters that no file gave. *)

val of_adapters :
  (module M : Nx.Ptree.S) ->
  targets:(Nx.Ptree.Path.t -> target option) ->
  'e t ->
  (((float, 'c, 'd) Nx.t, 'd) Kaun.Lora.t option, 'd) M.t ->
  'c t
(** [of_adapters (module M) ~targets t adapters] is [t] holding [adapters] in
    the place of its own, under the modules [targets] names, in name order,
    their factors moved to the host ({!Nx.place}), which waits on their set. An
    adapter at [Tied { embedding; head }] is held for both modules, and [tied]
    is [true] if there is one. Every other field is [t]'s, so adapters trained
    from [to_adapters (module M) ~targets t model] are written with [t]'s base.
    For such a [model] and [t],
    [to_adapters (module M) ~targets (of_adapters (module M) ~targets t a)
     model] is [a] for [a = to_adapters (module M) ~targets t model].

    Raises [Invalid_argument] naming the path, if an adapter sits where
    [targets] is [None], or two paths with adapters name one module. *)

(** {1:merging Merging a checkpoint}

    A base checkpoint with [t]'s adapters merged is the checkpoint's files with
    each entry as {!with_base} gives it and each adapted entry replaced by its
    {!merge}, each file saved under its name with its metadata. Names and shapes
    are the base's, and so are the dtypes that {!Nx_io} stores, so its index and
    its configuration serve unchanged.

    {!merge_files} writes it for a model whose targets name every module of [t].
    Before it writes a file it raises [Failure] if the files hold no entry for a
    module of [t] at a [Linear] or [Embedding] target or for a [Tied] table that
    [t] adapts, raises as {!to_adapters} does for the model, and raises as
    {!with_base} and {!merge} do for each entry, naming it. Let an importer read
    each module's entry unchanged as the matrix at its path, [m] be the model it
    imports on the host from [with_base t a], where [a] is the files' entries,
    and [m'] the model it imports from the merged files. Then [m'] is
    [Kaun.Lora.merged (module M) (Kaun.Lora.adapted (module M) ~scale:t.scale m
     (to_adapters (module M) ~targets t m))], bit for bit.

    A checkpoint that no [targets] maps, as one that stores several of a model's
    matrices as one module, is merged entry by entry with {!with_base} and
    {!merge}. The export must then check two things before it writes a file,
    since {!merge} raises for neither:
    - Each module of [t] has its entry in the checkpoint, the module's name
      followed by [".weight"]. An adapter without one is left out of the export.
    - Where the model reads a token table as a head's weight, {!tied_adapter}
      accepts the two modules, whether or not the checkpoint stores the head.
      PEFT adapts a table alone as rows, and merging it changes the head too. *)

val merge : 'c t -> string -> Nx.host Nx.packed -> Nx.host Nx.packed option
(** [merge t name w] is the merged matrix of the base checkpoint's entry [name],
    whose array is [w], if [name] is a module of [t] followed by [".weight"],
    and [None] for any other name. It is [Kaun.Lora.merge ~scale:t.scale l w]
    for the module's adapter [l], at [w]'s shape and dtype. [w] must be the
    module's weight as [[| outputs; inputs |]], or its table as
    [[| vocab; dim |]]. PEFT's factors of a linear module are those of
    [[| outputs; inputs |]] also where the checkpoint stores the weight as
    [[| inputs; outputs |]], as GPT-2's does. Such an entry [e] merges as the
    transpose of [merge t name] applied to [e]'s transpose. Neither file says
    which layout a weight has, and a square one merges either way.

    Raises [Failure] naming [name] if [t] adapts it and [w]'s dtype is not
    float16, bfloat16, float32 or float64, or [t.base] holds [name] and [w] is
    not that entry cast to [w]'s dtype, as {!with_base} gives it. Raises
    [Invalid_argument] as {!Kaun.Lora.merge} does: if the factors do not fit
    [w], or [w]'s dtype is not exact into [t]'s, as a float64 entry's into
    float32 factors. *)

val merge_files :
  (module M : Nx.Ptree.S) ->
  targets:(Nx.Ptree.Path.t -> target option) ->
  'c t ->
  ('a, 'd) M.t ->
  string list ->
  string ->
  unit
(** [merge_files (module M) ~targets t model files dir] writes the merged
    checkpoint ({!section-merging}) of the SafeTensors files [files] to [dir],
    each under its file name, and makes [dir] if it does not exist. [targets]
    maps [model]'s paths as {!to_adapters} takes them, and only the paths are
    read. Each entry at a [Linear] target must store the weight as
    [[| outputs; inputs |]] ({!merge}).

    It checks [t], [model] and the files' headers and metadata, then reads and
    writes one file at a time, in [files]' order. A failed write leaves [dir]
    with the files written before it, each complete, and the failed one as
    {!Nx_io_unix.save} leaves it.

    Raises, before it writes a file, as {!section-merging} states, [Failure]
    with the error of {!Nx_io_unix.load} of
    {!Nx_io.Safetensors.decode_metadata}, and [Invalid_argument] if two paths
    name one module, two of [files] have one file name, or names that differ
    only in ASCII case, which a file system that ignores case writes to one
    file, or [dir] is the directory of one by device and inode. Raises as
    {!Nx_io.Safetensors.encode} does, [Failure] with the error of
    {!Nx_io_unix.save}, and [Failure] naming [dir] if it cannot be made. *)
