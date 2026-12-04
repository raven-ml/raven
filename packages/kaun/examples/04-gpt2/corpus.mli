(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** A tokenized corpus on disk, and the windows a training run reads from it.

    A {e token file} is an npy file of one axis of int32 token ids. A {e window}
    of length [seq] is [seq + 1] consecutive tokens of it starting at a multiple
    of [seq]: window [w] holds tokens [w seq] to [w seq + seq], the model's
    inputs its first [seq] and the targets its last [seq]. A file of [k] tokens
    holds [n = (k - 1) / seq] windows.

    A run's data state is one integer, its {e position}: the number of windows
    it has read. Position [p] is in epoch [e = p / n], and names window
    [Nx.Rng.permute ~key:(Nx.Rng.fold_in key e) ~n (p mod n)], so each epoch
    visits every window once, in an order of its own. The window at a position
    depends on the key and the position alone: a run that saves its position and
    resumes from it reads the windows it would have read without stopping. *)

val write : ?piece:int -> Brot.t -> string -> string -> unit
(** [write ~piece tok text path] writes to [path] the token file of the text
    file [text]. The text is read in {e pieces}: each is the shortest run of the
    text left that holds [piece] bytes (default 1 MiB) and ends at a {e cut}, or
    else the text left whole. A cut is in a line break between two printable
    ASCII characters other than space: after its LF, or between the CR and the
    LF of a CRLF. A text without cuts, as one line, is thus one piece. The file
    holds each piece's ids in turn, as {!Brot.encode_batch_ids} gives them
    without special tokens, in time linear in the text. An npy header states the
    count of ids before them, so [write] tokenizes the text twice, once to count
    its ids and once to write them ({!Nx_io.Npy.encode_concat}): the second pass
    costs as much time as the first, and no memory or disk past the file.

    These are the ids of the whole text when [tok]'s pre-tokenizer ends a token
    at each cut and adds nothing at a text's start, as GPT-2's does and one that
    splits on white space does. A byte-level pre-tokenizer that adds a space to
    a text that does not start with one, as {!Brot.Pre_tokenizer.byte_level}'s
    does by default, adds it to each piece.

    Raises [Invalid_argument] if [piece < 1] or [text] changes between the two
    passes, [Sys_error] if [text] cannot be read, and [Failure] with the error
    of {!Nx_io_unix.save}. If it raises, [path] is as it was. *)

val windows : string -> seq:int -> int
(** [windows path ~seq] is the number of windows of length [seq] of the token
    file [path].

    Raises [Invalid_argument] if [seq < 1] or [path] holds another dtype than
    int32, [Failure] if its array has more than one axis, and with the error of
    {!Nx_io_unix.load} of {!Nx_io.Npy.decode}. *)

val batch :
  Nx.host Nx.Rng.key ->
  string ->
  n:int ->
  seq:int ->
  size:int ->
  int ->
  Nx.host Nx.int32_t
(** [batch key path ~n ~seq ~size p] is the windows at positions [p] to
    [p + size - 1] of the token file [path], of shape [[| size; seq + 1 |]], row
    [i] the window at position [p + i], [n] the file's {!windows}. They are read
    with one {!Nx_io.Npy.decode_rows}, so only their bytes are read.

    Raises [Invalid_argument] if [n < 1], [p < 0] or [size < 0], and [Failure]
    with the error of {!Nx_io_unix.load} of {!Nx_io.Npy.decode_rows}. *)
