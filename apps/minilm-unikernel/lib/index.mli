(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Search of vectors by cosine similarity, exhaustively.

    An {e index} holds vectors of [dim] floats, its {e rows}, each numbered by
    its {e id}: [0] for the first added, then [1], and so on. A search scores
    every row by its {e cosine similarity} with a query vector, the dot product
    of the two divided by the product of their Euclidean norms, and returns the
    rows of the greatest scores. A norm below [1e-12] counts as [1e-12], so a
    vector of zeros scores [0] against every vector. For the embeddings of
    {!Model}, of norm 1, the score is the dot product.

    An index is a value: {!add} gives a new index and leaves its argument as it
    was. Its rows lie where the first rows given to it lie, and a search
    computes there, at float32. A search reads every row, so its cost grows with
    the number of rows times [dim].

    {[
    let i =
      Minilm_unikernel.Index.of_rows (Minilm_unikernel.Model.embed m documents)
    in
    let q =
      Nx.reshape
        [| Minilm_unikernel.Model.dim m |]
        (Minilm_unikernel.Model.embed m [ query ])
    in
    Minilm_unikernel.Index.search i ~k:3 q
    ]} *)

type 'd t
(** The type for indexes whose rows lie on the set ['d]. *)

val of_rows : 'd Nx.float32_t -> 'd t
(** [of_rows x] is the index of the rows of [x], of shape [[| n; dim |]], their
    ids [0] to [n - 1]. [n] may be [0].

    Raises [Invalid_argument] if [x] is not 2-d. *)

val dim : 'd t -> int
(** [dim i] is the number of floats of [i]'s rows. *)

val length : 'd t -> int
(** [length i] is the number of [i]'s rows. *)

val add : 'd t -> 'd Nx.float32_t -> 'd t
(** [add i x] is [i] with the rows of [x], of shape [[| n; dim i |]], after its
    own, their ids [length i] to [length i + n - 1]. It copies [i]'s rows, so
    adding rows one at a time costs the square of their number in copies, and
    adding them as one value costs their number.

    Raises [Invalid_argument] if [x]'s shape is not [[| n; dim i |]]. *)

val search : 'd t -> k:int -> 'd Nx.float32_t -> (id:int * score:float) list
(** [search i ~k q] is the [min k (length i)] rows of [i] of greatest cosine
    similarity with the vector [q], of shape [[| dim i |]]: each row's id and
    score, the greatest score first, and the lower id first among equal scores.
    It reads the scores on the host, a wait on [i]'s set
    ({!Nx.section-waiting}).

    Raises [Invalid_argument] if [k] is negative or [q]'s shape is not
    [[| dim i |]]. *)
