(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Tokenizers and training text in files.

    {!Brot} works on texts and values. This module reads its texts from files
    and writes them to files, through OCaml's [Unix] library:
    {[
    let tokenizer = Brot_unix.from_file "tokenizer.json" |> Result.get_ok in
    let trained =
      Brot.train_bpe (Brot_unix.lines [ "corpus.txt" ]) ~vocab_size:1000
    in
    Brot_unix.save_pretrained trained ~path:"./my_tokenizer"
    ]} *)

(** {1:loading Loading} *)

val from_file : string -> (Brot.t, string) result
(** [from_file path] is {!Brot.of_string} of the bytes of the file [path].
    Errors if the file cannot be read or {!Brot.of_string} errors. *)

val from_model_file :
  vocab:string ->
  ?merges:string ->
  ?normalizer:Brot.Normalizer.t ->
  ?pre:Brot.Pre_tokenizer.t ->
  ?post:Brot.Post_processor.t ->
  ?decoder:Brot.Decoder.t ->
  ?added_tokens:Brot.added_token list ->
  ?bos_token:string ->
  ?eos_token:string ->
  ?pad_token:string ->
  ?unk_token:string ->
  unit ->
  Brot.t
(** [from_model_file ~vocab ()] is {!Brot.of_model_files} of the bytes of the
    files [vocab] and [merges], with the other arguments as given.

    Raises [Sys_error] if a file cannot be read, and as {!Brot.of_model_files}
    raises. *)

(** {1:saving Saving}

    A file is saved whole. Its text is written to a file created beside it under
    another name, then renamed over it, or over the file it links to. A save
    that fails leaves the old file as it was and no other file; one interrupted
    leaves the old file or the new one, and may leave the temporary file, named
    [.<name>.<random>.tmp]. A new file has the permissions the umask allows; a
    replaced one keeps its own. *)

val save_pretrained : Brot.t -> path:string -> unit
(** [save_pretrained t ~path] saves {!Brot.to_string}[ t] to
    [path/tokenizer.json], creating the directory [path] when it does not exist.

    Raises [Invalid_argument] as {!Brot.to_string} does, and [Sys_error] if
    [path] cannot be written or [tokenizer.json] is read-only. *)

val save_model_files : ?prefix:string -> Brot.t -> folder:string -> string list
(** [save_model_files t ~folder] saves each of
    {!Brot.val-model_files}[ ?prefix t] under its name in [folder], one after
    the other, and returns their paths. A save interrupted between BPE's two
    files can leave a new [vocab.json] beside the old [merges.txt].

    Raises [Invalid_argument] as {!Brot.val-model_files} does, before any file
    is written, and [Sys_error] if a file is read-only or cannot be written. *)

(** {1:training Training text} *)

val lines : string list -> string Seq.t
(** [lines paths] is the lines of the files [paths], in order, for the trainers
    of {!Brot}. A line keeps the line feed that ends it, so a byte-level
    pipeline learns a token for it; a file's last line ends where the file does,
    and an empty file has none.

    The files are read as the sequence is traversed. Each read opens a file,
    reads a chunk from where the last read stopped and closes it, so no file
    stays open between two lines and the sequence can be traversed again from
    any of its nodes. A file that changes during a traversal gives lines of both
    versions.

    Raises [Sys_error], during the traversal, if a file cannot be read. A pipe
    cannot be read from an offset, so it raises too. *)
