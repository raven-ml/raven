(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** A part of any dtype, so that two values can differ only in dtype. *)

val field :
  string ->
  ('p, 'q, 'd, 'e) Nx.Ptree.Walk.cursor ->
  'd Nx.packed ->
  'e Nx.packed
(** [field name c (Nx.P a)] walks [a] as the field [name], whatever its dtype:
    [Nx.P (Nx.Ptree.Walk.field c name Nx.Ptree.Walk.tensor a)]. *)

val ptree : string -> ('d Nx.packed, 'd) Nx.Ptree.t
(** [ptree name] is [Nx.Ptree.v (field name)]: one array at path [name]. *)
