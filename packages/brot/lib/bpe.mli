(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** BPE (Byte Pair Encoding) tokenization model.

    {b Internal module.} Iteratively merges the most frequent adjacent character
    pairs to build a subword vocabulary. Used by GPT-2, GPT-3, and RoBERTa.

    A word is first split into characters, then merge rules are applied in
    priority order (earlier rules have higher priority). Merging continues until
    no more rules apply.

    Tokenizations are cached per pretoken in a two-way set-associative table
    seeded with the whole vocabulary, so a word the vocabulary holds is answered
    without merging. A set's evicted entry moves to the set beside it, where a
    miss looks before merging.

    A span longer than a cache key is first cut into SentencePiece word units —
    each opening at a ["▁"] that follows a non-["▁"] character (at a space that
    follows a non-space byte, for a [spaced] model), or at one of
    eight punctuation bytes no vocabulary piece reaches across — whenever
    scanning the vocabulary at creation proves the cut exact, so pipelines that
    hand the model whole documents (Llama, Mistral, Gemma) encode through the
    cache and the linear merge too. On native code that walk, the cache probe
    and the short merge run fused in the C kernel; bytecode runs the OCaml
    walk, which is the reference the kernel is held to. *)

type t
(** The type for BPE models. What a model encodes to is fixed at creation.

    Several domains and threads may tokenize with the same model: it holds
    states of merge buffers and a pretoken cache, each used by one encoding at
    a time, as {!with_state} says. *)

type vocab = (string, int) Hashtbl.t
(** The type for vocabularies mapping token strings to IDs. *)

type merges = (string * string) list
(** The type for merge rules in priority order (earlier rules have higher
    priority). *)

(** {1:creation Creation} *)

val create :
  vocab:vocab ->
  merges:merges ->
  ?byte_level:bool ->
  ?spaced:bool ->
  ?cache_capacity:int ->
  ?dropout:float ->
  ?rng:Random.State.t ->
  ?unk_token:string ->
  ?continuing_subword_prefix:string ->
  ?end_of_word_suffix:string ->
  ?fuse_unk:bool ->
  ?byte_fallback:bool ->
  ?ignore_merges:bool ->
  unit ->
  t
(** [create ~vocab ~merges ()] is a BPE model. Its ids may leave any gaps, and
    its memory follows the number of tokens. Raises [Invalid_argument] where
    OCaml's integers have fewer than 63 bits (js_of_ocaml, wasm_of_ocaml), if an
    id is not {!Id_table.in_range}, or if [merges] holds more than 2{^ 31}
    rules, or a merge names or makes a token [vocab] lacks. Two ids, or a rank
    and an id, pack into one 63-bit integer.

    - [byte_level], when [true], matches pretokens against the {e bytes} each
      vocabulary entry stands for rather than against the entry itself, so a
      byte-level pipeline can hand the model raw text instead of encoding every
      pretoken first. Every entry is decoded through the byte-to-unicode table
      once, at creation; the vocabulary, {!token_to_id}, {!id_to_token},
      {!get_vocab} and {!save} keep speaking the encoded form. Raises
      [Invalid_argument] together with [continuing_subword_prefix] or
      [end_of_word_suffix]. Defaults to [false].
    - [spaced], when [true], matches pretokens against each vocabulary entry
      with every ["▁"] read as a space. A SentencePiece pipeline writes ["▁"]
      for every space just before the model, and so can hand a spaced model
      its text with the spaces in place instead, every ["▁"] in it a space and
      every ["▁"] it prefixes a space too: both texts give the same tokens,
      since an entry and the text match the same way once each ["▁"] reads as
      a space. As with [byte_level], the entries are read once, at creation,
      and everything that speaks the vocabulary keeps the form it holds.
      Raises [Invalid_argument] when {!spaceable} is [false] for [vocab],
      together with [byte_level], or with [continuing_subword_prefix] or
      [end_of_word_suffix]. Defaults to [false].
    - [cache_capacity] is the most entries of the pretoken cache, rounded up
      to a power of two and held two per set: a pretoken may sit in either
      entry of its set or of the set beside it, and a miss evicts the older of
      the two of its set into the set beside it, which drops its own older one.
      Each entry costs 32 bytes and each state of the model (see {!with_state})
      holds a table of its own, which starts at 512 entries, takes the
      vocabulary's seeds and doubles once half its entries are live, as
      {!Pretoken_cache.create} grows it, and never shrinks. Defaults to
      [1048576] (32 MB at most). Set to [0] to disable caching. Pretokens over
      4096 bytes are never cached.
    - [dropout] is the probability of randomly skipping a merge during
      tokenization (BPE-dropout regularization). Defaults to [0.] (no dropout).
      Raises [Invalid_argument] if it is outside \[[0]; [1]\], NaN included. A
      non-zero value disables the cache and [ignore_merges], both of which would
      reuse a choice that is drawn per occurrence.
    - [rng] is the state [dropout] draws from. Each encoder state of the model
      (see {!with_state}) draws from its own, split off [rng] when it is made,
      so encodings running at once share none. Defaults to a state of the
      model's own made from a constant seed, so that its draws repeat from run
      to run.
    - [unk_token] is emitted for characters whose affixed form is not in [vocab]
      (when {!byte_fallback} is off). Encoding raises [Failure] at such a
      character when [vocab] does not hold [unk_token]. No default: without one,
      such a character gives no token.
    - [continuing_subword_prefix] is prepended to every character of a word but
      the first before merging, so continuation subwords carry it. No default;
      [""] is the same as none.
    - [end_of_word_suffix] is appended to the last character of a word before
      merging, so the final subword carries it. A one-character word takes the
      suffix but not the prefix. No default; [""] is the same as none.
    - [fuse_unk], when [true], merges consecutive unknown bytes into a single
      [unk_token] instead of emitting one per byte. Defaults to [false].
    - [byte_fallback], when [true], falls back to byte-level tokens (e.g.
      ["<0xFF>"]) for the bytes of the affixed character, prefix and suffix
      bytes included, instead of emitting [unk_token]. Defaults to [false].
    - [ignore_merges], when [true], emits a word that is itself in [vocab] as
      that single token, without applying any merge; other words are merged as
      usual. Defaults to [false]. *)

val spaceable : vocab -> bool
(** [spaceable vocab] is [true] iff a model of [vocab] can be {!create}d
    [spaced]: [vocab] holds ["▁"], which a space then stands for, and no entry
    holds a space, which would read as one holding ["▁"] there. *)

val of_texts :
  ?byte_level:bool ->
  ?unk_token:string ->
  vocab:string ->
  merges:string ->
  unit ->
  t
(** [of_texts ~vocab ~merges ()] is the BPE model of the texts of HuggingFace's
    model files. [byte_level] and [unk_token] are as in {!create}.

    - [vocab] is a [vocab.json]: a JSON object mapping token strings to integer
      IDs.
    - [merges] is a [merges.txt]: one space-separated merge pair per line, a
      line ending in LF or CRLF. Empty lines and lines starting with
      ["#version"] are skipped.

    Raises [Failure] if a text is not in its format. *)

(** {1:tokenization Tokenization} *)

type state
(** The type for a model's encoding scratch: merge buffers and the pretoken
    cache. Every one of them has a single writer, so a state is never shared. *)

val with_state : t -> (state -> 'a) -> 'a
(** [with_state t f] is [f st] for one of [t]'s states, held for the duration of
    the call, as {!Pretoken_cache.with_state} holds it: a state is built and
    seeded when every one [t] holds is in use, up to
    [Domain.recommended_domain_count ()] states; past that, [st] is merge
    buffers without a cache, built for the call. A state is dropped when [f]
    raises. [st] must not escape [f]. *)

val encode_into :
  t -> state -> Ints.t -> opaque:Ints.t -> string -> pos:int -> len:int -> unit
(** [encode_into t st ids ~opaque text ~pos ~len] appends the ids of
    [text.\[pos..pos+len)] to [ids]. The range must lie within [text]; it is not
    checked.

    An id that stands for bytes other than the ones {!len_table} gives it — the
    unknown token for the run it covers, a fallback token merged from the text
    spelling its name — is recorded in [opaque] as three integers: its index in
    [ids], [1], and the number of bytes it stands for. So is an id past the
    dense part of {!len_table} ({!Id_table.dense}).

    This is the throughput path: nothing is allocated per pretoken that hits the
    cache. *)

val fused : t -> bool
(** [fused t] is [true] iff {!encode_walk} runs the fused C kernel: native code,
    a byte-level model, no dropout. Bytecode walks and encodes in OCaml through
    the same public API, which is the reference the kernel is held to. *)

val encode_walk :
  t ->
  state ->
  walker:Pre_tokenizer.walker ->
  Ints.t ->
  opaque:Ints.t ->
  marks:Ints.t ->
  Spans.t ->
  string ->
  pos:int ->
  stop:int ->
  int
(** [encode_walk t st ~walker ids ~opaque ~marks spans text ~pos ~stop] walks
    [text.\[pos..stop)] with [walker]'s pattern and encodes each pretoken as it
    is cut: the spans go to [spans], their ids to [ids], the id count after each
    span to [marks], and opaque runs to [opaque] as {!encode_into} records them.
    Returns as {!Pre_tokenizer.fill} does: [stop] once the range is exhausted,
    otherwise the start of the first span that did not fit, and a call that
    appends nothing and returns [pos] means [spans] is too small. Spans are
    never cut. Only meaningful when {!fused} — the walker is [walker] whatever
    the tokenizer's pre-tokenizer says.

    Raises [Invalid_argument] if [pos] and [stop] are not within [0] and
    [String.length text], or if [stop] does not fit in 32 bits. *)

type sink = { mutable ba : Kernel.ids32; mutable used : int }
(** The type for batch id sinks: an int32 buffer the fused kernels write token
    ids into directly, holding [used] ids, grown as needed. What OCaml encodes —
    added-token literals, hand-backs — is appended to an [Ints.t] spill instead,
    which {!flush_spill} moves into the sink; the ids32 encoders flush it before
    every kernel call, and the driver once more at document end, so the sink
    then holds every id in order. *)

val append_ids : sink -> int array -> unit
(** [append_ids sink ids] appends [ids] to [sink], narrowed to 32 bits. *)

val flush_spill : sink -> Ints.t -> unit
(** [flush_spill sink spill] appends the ids of [spill] to [sink], narrowed to
    32 bits, and clears [spill]. *)

val encode_into_ids32 :
  t ->
  state ->
  sink ->
  Ints.t ->
  opaque:Ints.t ->
  string ->
  pos:int ->
  len:int ->
  unit
(** [encode_into_ids32 t st sink spill ~opaque text ~pos ~len] is {!encode_into}
    with the kernel's ids written to [sink] and everything OCaml encodes to
    [spill], under {!sink}'s flush rule. On paths no kernel serves — bytecode,
    short ranges, no SentencePiece cut — every id goes to [spill], and the
    document-end flush makes the two encoders agree. *)

val encode_walk_ids32 :
  t ->
  state ->
  walker:Pre_tokenizer.walker ->
  sink ->
  Ints.t ->
  opaque:Ints.t ->
  string ->
  pos:int ->
  stop:int ->
  int
(** [encode_walk_ids32 t st ~walker sink spill ~opaque text ~pos ~stop] is
    {!encode_walk} recording no spans or marks, with the kernel's ids written to
    [sink] and every hand-back's to [spill], under {!sink}'s flush rule. It
    walks the whole range and returns [stop]. Only meaningful when {!fused},
    like {!encode_walk}. *)

val token_table : t -> string Id_table.t
(** [token_table t] maps an id to its token string, [""] for an id no token
    has. *)

val len_table : t -> int Id_table.t
(** [len_table t] maps an id to the number of source bytes an occurrence of it
    accounts for unless {!encode_into} recorded otherwise: the bytes an entry
    stands for in a byte-level model, and the entry stripped of its affixes
    otherwise. A byte fallback token reads [1]. *)

(** {1:vocabulary Vocabulary} *)

val token_to_id : t -> string -> int option
(** [token_to_id t tok] is the ID of [tok] in the vocabulary. *)

val id_to_token : t -> int -> string option
(** [id_to_token t id] is the token string for [id]. *)

val get_vocab : t -> (string * int) list
(** [get_vocab t] is the vocabulary as [(token, id)] pairs. *)

val get_vocab_size : t -> int
(** [get_vocab_size t] is the number of tokens in the vocabulary. *)

val get_unk_token : t -> string option
(** [get_unk_token t] is the unknown token, if configured. *)

val get_continuing_subword_prefix : t -> string option
(** [get_continuing_subword_prefix t] is the subword prefix, if configured (e.g.
    ["##"]). *)

val get_end_of_word_suffix : t -> string option
(** [get_end_of_word_suffix t] is the word-end suffix, if configured (e.g.
    ["</w>"]). *)

val copy_rng : t -> Random.State.t
(** [copy_rng t] is a copy of the state [t]'s dropout draws from, as it stands:
    a model rebuilt from [t] draws what [t] would, from a state of its own. *)

val get_dropout : t -> float option
(** [get_dropout t] is the merge dropout probability, if configured. *)

val get_byte_level : t -> bool
(** [get_byte_level t] is [true] iff [t] matches pretokens against the bytes its
    entries stand for rather than against the entries. *)

val get_spaced : t -> bool
(** [get_spaced t] is [true] iff [t] matches pretokens against its entries with
    every ["▁"] read as a space. *)

val get_cache_capacity : t -> int
(** [get_cache_capacity t] is the number of pretoken cache entries asked for at
    creation, [0] when caching is off. *)

val get_fuse_unk : t -> bool
(** [get_fuse_unk t] is [true] iff consecutive unknown bytes are fused into a
    single unknown token. *)

val get_byte_fallback : t -> bool
(** [get_byte_fallback t] is [true] iff a character absent from the vocabulary
    falls back to byte tokens rather than the unknown token. *)

val get_ignore_merges : t -> bool
(** [get_ignore_merges t] is [true] iff a word that is itself in the vocabulary
    is emitted as one token without merging. *)

val get_merges : t -> (string * string) list
(** [get_merges t] is the merge rules in priority order. *)

(** {1:serialization Serialization} *)

val files : ?prefix:string -> t -> (string * string) list
(** [files t] is the names and texts of the model's files: [vocab.json], a JSON
    object mapping token strings to IDs, and [merges.txt], the merge pairs one
    per line under a [#version: 0.2] header. With [prefix], each name is
    preceded by [prefix] and [-]. *)

(** {1:training Training} *)

val train :
  min_frequency:int ->
  vocab_size:int ->
  show_progress:bool ->
  special_tokens:string list ->
  limit_alphabet:int option ->
  initial_alphabet:string list ->
  continuing_subword_prefix:string option ->
  end_of_word_suffix:string option ->
  max_token_length:int option ->
  unk_token:string option ->
  (string * int) list ->
  t
(** [train ~min_frequency ~vocab_size ~show_progress ~special_tokens
     ~limit_alphabet ~initial_alphabet ~continuing_subword_prefix
     ~end_of_word_suffix ~max_token_length ~unk_token word_counts] learns BPE
    merges from [word_counts], each word paired with the number of times it
    occurs.

    Each word starts out as its characters, in the form the affixes give them,
    and the most frequent adjacent pair is merged over and over until
    [vocab_size] is reached, no pair is left, or the best pair falls below
    [min_frequency]. Pairs of equal frequency are merged lowest vocabulary id
    first.

    - [min_frequency] is the number of occurrences a pair needs to be merged.
    - [vocab_size] is the target size, special tokens and alphabet included.
    - [show_progress] is ignored.
    - [special_tokens] take the first ids, in order.
    - [limit_alphabet] caps how many distinct characters are kept; the rarest go
      first, and words drop the characters that did not make the cut.
    - [initial_alphabet] are characters kept whatever their frequency. Each
      string is one code point.
    - [continuing_subword_prefix] goes on every character of a word but the
      first and [end_of_word_suffix] on the last, before any pair is counted, so
      merges are learned — and written — over the affixed forms: a model trained
      with [end_of_word_suffix:"</w>"] holds ["w</w>"] and merges ["lo w</w>"].
    - [max_token_length] holds a merge back once the run of characters it would
      join reaches that many. The merges of single characters that open the
      training are not held back.
    - [unk_token] is the model's, as in {!create}. *)
