(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The libraries a notebook declares.

    A notebook's {e declaration} is the [#require "LIB"] directives that start
    its first cell, each naming one library by its findlib name, as dune's
    [(libraries …)] field does: [nx], [nx.io]. A findlib name is one or more
    components joined by [.], each made of ASCII letters, digits, [_] and [-].
    The cells of a run may use exactly the declared libraries.

    Comments, docstrings and [;;] may come before and between them. A [#require]
    anywhere else is an error: in a later cell, or in the first cell after a
    phrase that is neither a [#require] nor a docstring. So is a [#require]
    whose argument is not a findlib name in a string. A cell that does not parse
    declares nothing; running it reports its syntax error. *)

val libraries : Quill_doc.t -> (string list, Quill_doc.error list) result
(** [libraries doc] is the libraries [doc] declares, sorted and without
    duplicates. [Error] lists each misplaced or malformed [#require], in file
    order. *)
