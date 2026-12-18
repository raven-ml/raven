(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** [Nx.Rng]: keys, samplers and the scope, as [Nx.Rng] states them. A draw's
    random words come from one map whose elements compute their Threefry blocks
    from their positions. A keyed draw reads its key as an operand of that map.
    A keyless draw in a scope at a host key that no interpretation traces reads
    the scope's next key on the host, where no interpretation receives it, and
    binds its two words into the map's program, so the map reads its parameters
    alone; without parameters it is a creation at its placement. In a scope at
    another key it computes that key's [fold_in] where the key lies, by the
    interpretations around it, and reads the result as a keyed draw does. This
    module lies above {!Eval}, {!Check}, {!Ptree} and {!Special}. *)

type +'d key = private (int32, Nx_array.Dtype.int32_elt, 'd) Value.t

val key : int -> Devices.host key
val of_tensor : (int32, Nx_array.Dtype.int32_elt, 'd) Value.t -> 'd key
val to_tensor : 'd key -> (int32, Nx_array.Dtype.int32_elt, 'd) Value.t
val reshape : int array -> 'd key -> 'd key
val place : 'e Devices.placement -> 'd key -> 'e key
val placement : 'd key -> 'd Devices.placement
val walk : ('a, 'b, 'd, 'e) Ptree.Walk.cursor -> 'd key -> 'e key
val ptree : ('d key, 'd) Ptree.t
val split : ?n:int -> 'd key -> 'd key array
val split_batch : n:int -> 'd key -> 'd key
val fold_in : 'd key -> int -> 'd key

val fold_in_tensor :
  'd key -> (int64, Nx_array.Dtype.int64_elt, 'd) Value.t -> 'd key

val bits :
  ?key:Devices.host key ->
  int array ->
  (int32, Nx_array.Dtype.int32_elt, Devices.host) Value.t

val bits_at :
  'd Devices.placement ->
  ?key:'d key ->
  int array ->
  (int32, Nx_array.Dtype.int32_elt, 'd) Value.t

val uniform :
  ?key:Devices.host key ->
  (float, 's) Nx_array.Dtype.t ->
  int array ->
  (float, 's, Devices.host) Value.t

val uniform_at :
  'd Devices.placement ->
  ?key:'d key ->
  (float, 's) Nx_array.Dtype.t ->
  int array ->
  (float, 's, 'd) Value.t

val normal :
  ?key:Devices.host key ->
  (float, 's) Nx_array.Dtype.t ->
  int array ->
  (float, 's, Devices.host) Value.t

val normal_at :
  'd Devices.placement ->
  ?key:'d key ->
  (float, 's) Nx_array.Dtype.t ->
  int array ->
  (float, 's, 'd) Value.t

val exponential :
  ?key:Devices.host key ->
  (float, 's) Nx_array.Dtype.t ->
  int array ->
  (float, 's, Devices.host) Value.t

val exponential_at :
  'd Devices.placement ->
  ?key:'d key ->
  (float, 's) Nx_array.Dtype.t ->
  int array ->
  (float, 's, 'd) Value.t

val gumbel :
  ?key:Devices.host key ->
  (float, 's) Nx_array.Dtype.t ->
  int array ->
  (float, 's, Devices.host) Value.t

val gumbel_at :
  'd Devices.placement ->
  ?key:'d key ->
  (float, 's) Nx_array.Dtype.t ->
  int array ->
  (float, 's, 'd) Value.t

val randint :
  ?key:'d key ->
  ?low:('v, 's, 'd) Value.t ->
  ('v, 's, 'd) Value.t ->
  ('v, 's, 'd) Value.t

val bernoulli :
  ?key:'d key ->
  (float, 's, 'd) Value.t ->
  (bool, Nx_array.Dtype.bool_elt, 'd) Value.t

val gamma : ?key:'d key -> (float, 's, 'd) Value.t -> (float, 's, 'd) Value.t

val beta :
  ?key:'d key ->
  (float, 's, 'd) Value.t ->
  (float, 's, 'd) Value.t ->
  (float, 's, 'd) Value.t

val von_mises :
  ?key:'d key -> (float, 's, 'd) Value.t -> (float, 's, 'd) Value.t

val poisson :
  ?key:'d key ->
  (float, 's, 'd) Value.t ->
  (int32, Nx_array.Dtype.int32_elt, 'd) Value.t

val binomial :
  ?key:'d key ->
  (int32, Nx_array.Dtype.int32_elt, 'd) Value.t ->
  (float, 's, 'd) Value.t ->
  (int32, Nx_array.Dtype.int32_elt, 'd) Value.t

val truncated_normal :
  ?key:'d key ->
  (float, 's, 'd) Value.t ->
  (float, 's, 'd) Value.t ->
  (float, 's, 'd) Value.t

val dirichlet :
  ?key:'d key -> (float, 's, 'd) Value.t -> (float, 's, 'd) Value.t

val dirichlet_width :
  int -> ?key:'d key -> (float, 's, 'd) Value.t -> (float, 's, 'd) Value.t

val categorical :
  ?key:'d key ->
  ?axis:int ->
  (float, 's, 'd) Value.t ->
  (int64, Nx_array.Dtype.int64_elt, 'd) Value.t

val permutation :
  ?key:Devices.host key ->
  int ->
  (int64, Nx_array.Dtype.int64_elt, Devices.host) Value.t

val permutation_at :
  'd Devices.placement ->
  ?key:'d key ->
  int ->
  (int64, Nx_array.Dtype.int64_elt, 'd) Value.t

val permute :
  ?key:'d key ->
  n:int ->
  (int64, Nx_array.Dtype.int64_elt, 'd) Value.t ->
  (int64, Nx_array.Dtype.int64_elt, 'd) Value.t

val with_key : 'd key -> (unit -> 'a) -> 'a
val refusing : string -> (unit -> 'a) -> 'a
val next_key : unit -> Devices.host key
