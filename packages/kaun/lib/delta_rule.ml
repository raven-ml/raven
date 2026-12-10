(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let invalid_argf fmt = Format.kasprintf invalid_arg fmt

(* The tokens solved together. A longer block passes over the state less often
   and solves a larger system. *)
let block = 64

(* The rule over a block of n tokens, from the state S.

   Let a_i be the decay from S through token i, exp (g_0 + ... + g_i), and D_ij
   the decay after token j through token i, exp (g_(j+1) + ... + g_i). The state
   after token i is

   S_i = a_i S + sum over j <= i of D_ij k_j u_j^T

   so the corrections u solve a unit lower triangular system, where T_ij is
   beta_i D_ij (k_i . k_j) for j < i:

   u_i + sum over j < i of T_ij u_j = beta_i (v_i - a_i S^T k_i)

   Its solution is linear in S. Let [U0 | W] be the solutions for the right-hand
   sides [beta v | beta a k], which the tokens alone give, and A_ij be D_ij (q_i
   . k_j) for j <= i. With the keys and queries as rows, the corrections, the
   outputs and the state after the block are

   U = U0 - W S

   O = A U0 + (a q - A W) S

   S' = a_(n-1) S + sum over j of D_(n-1)j k_j u_j^T

   A block reads S once, at the 2n rows W and a q - A W, and writes it once. In
   the patterns [i] and [j] are tokens, [d] is a key feature and [e] a value
   feature.

   The write adds the block's corrections in one sum. Each may be twice the
   state's norm, and they cancel where tokens overwrite one key, so the sum
   rounds at the corrections' size and leaves that rounding in the state for the
   blocks after it, where the recurrence token by token rounds at the state's
   size. So a call's error bound grows with its blocks. *)
let gram = Nx.Pattern.v "... i d, ... j d -> ... i j | d"
let mix = Nx.Pattern.v "... i j, ... j e -> ... i e | j"
let read = Nx.Pattern.v "... i d, ... d e -> ... i e | d"
let write = Nx.Pattern.v "... j d, ... j e -> ... d e | j"
let col x = Nx.unsqueeze ~axes:[ Nx.ndim x ] x

(* One token, by the recurrence, its output read from the state it starts from:
   with S' = a S + k u^T, the output S'^T q is a S^T q + (q . k) u. Read from
   S', the output would be a second reader of S', which indexes it otherwise
   than the caller's write does, and a compiled call would store S' to serve
   both. Padding keeps its state by selection, whatever it computed. *)
let step dt ~pos ~g ~beta q k v s =
  let decay = col (Nx.exp g) in
  let from = Nx.where (col (Nx.equal_s pos 0L)) (Nx.scalar_like s 0.) s in
  let held = Nx.mul decay (Nx.contract dt read k from) in
  let u = Nx.mul (col beta) (Nx.sub v held) in
  let next = Nx.contract dt write ~init:(Nx.mul decay from) k u in
  let seen = Nx.mul decay (Nx.contract dt read q from) in
  let o = Nx.add seen (Nx.mul (Nx.contract dt gram q k) u) in
  (o, Nx.where (col (Nx.greater_equal_s pos 0L)) next s)

(* Two tokens or more, in blocks of [block] once padding precedes them, or in
   one block when they are fewer. *)
let blocked dt ~pos ~g ~beta q k v s =
  let rank = Nx.ndim pos - 1 in
  let seq = Nx.dim rank pos and dk = Nx.dim (rank + 1) k in
  let dv = Nx.dim (rank + 1) v in
  let n = Int.min seq block and count = (seq + block - 1) / block in
  let pad = (count * n) - seq in
  (* [x]'s tokens in blocks, [...; count; n] before its other axes. *)
  let split fill x =
    let shape = Nx.shape x in
    let r = Array.length shape in
    let widths = Array.init r (fun i -> ((if i = rank then pad else 0), 0)) in
    let rest = Array.sub shape (rank + 1) (r - rank - 1) in
    Nx.reshape
      (Array.concat [ Array.sub shape 0 rank; [| count; n |]; rest ])
      (if pad = 0 then x else Nx.pad widths fill x)
  in
  (* Padding decays and writes nothing, whatever it holds. *)
  let real = Nx.greater_equal_s pos 0L and zero = Nx.scalar_like s 0. in
  let g = split 0. (Nx.where real g zero) in
  let beta = split 0. (Nx.where real beta zero) in
  let k = split 0. (Nx.where (col real) k zero) in
  let v = split 0. (Nx.where (col real) v zero) in
  let pos = split (-1L) pos and q = split 0. q in
  let axes n = List.init n (fun _ -> Nx.A) in

  (* [sums], [...; n; n + 1]: row [i] holds the log-decays summed through token
     [i], from the block's first token in column [0] and from the token after
     [j] in column [j + 1]. Each pair's sum is taken on its own, since a
     difference of two sums from the block's start loses what the larger rounds
     away: two float32 sums near -1e4 differ by a multiple of 1e-3, and the
     pair's decay would be off by as much. A start decays what precedes it to
     nothing, so a sum through it is [-infinity]. *)
  let sums =
    let g = Nx.where (Nx.equal_s pos 0L) (Nx.scalar_like s neg_infinity) g in
    let shape = Array.append (Nx.shape g) [| n + 1 |] in
    Nx.cumsum ~axis:(rank + 1) (Nx.tril (Nx.broadcast_to shape (col g)))
  in
  let through = Nx.slice (axes (rank + 2) @ [ I 0 ]) sums in
  let decays = Nx.exp sums in
  let decay = Nx.slice (axes (rank + 2) @ [ I 0 ]) decays in
  let pair = Nx.tril (Nx.slice (axes (rank + 2) @ [ R (1, n + 1) ]) decays) in

  (* The tokens that read the state their block starts from, and whether the
     state it ends with does. What does not is selected away, never multiplied
     by zero, so that a state it must not read may hold anything. *)
  let reads = Nx.greater_s through neg_infinity in
  let carries = Nx.slice (axes (rank + 1) @ [ R (n - 1, n) ]) reads in
  let writes = Nx.logical_and reads carries in

  let solved =
    let system = Nx.mul (col beta) (Nx.mul pair (Nx.contract dt gram k k)) in
    Nx.solve_triangular ~unit_diag:true system
      (Nx.concatenate ~axis:(rank + 2)
         [ Nx.mul (col beta) v; Nx.mul (col (Nx.mul beta decay)) k ])
  in
  let mixed =
    Nx.contract dt mix (Nx.mul pair (Nx.contract dt gram q k)) solved
  in
  let part x lo hi = Nx.slice (axes (rank + 2) @ [ R (lo, hi) ]) x in
  let u0 = part solved 0 dv and o0 = part mixed 0 dv in
  let rows =
    Nx.concatenate ~axis:(rank + 1)
      [
        part solved dv (dv + dk);
        Nx.sub (Nx.mul (col decay) q) (part mixed dv (dv + dk));
      ]
  in
  (* What the block's last token keeps of the state and of each token's
     write. *)
  let total = Nx.slice (axes (rank + 1) @ [ R (n - 1, n) ]) decay in
  let kept = Nx.mul (col (Nx.slice (axes (rank + 1) @ [ I (n - 1) ]) pair)) k in

  let rec run i s outputs =
    if i = count then (List.rev outputs, s)
    else
      let at x = Nx.slice (axes rank @ [ I i ]) x in
      let seen = Nx.contract dt read (at rows) s in
      let half lo mask =
        let seen = Nx.slice (axes rank @ [ R (lo, lo + n) ]) seen in
        Nx.where (col (at mask)) seen zero
      in
      let u = Nx.sub (at u0) (half 0 writes) in
      let o = Nx.add (at o0) (half n reads) in
      let init = Nx.where (col (at carries)) (Nx.mul (col (at total)) s) zero in
      run (i + 1) (Nx.contract dt write ~init (at kept) u) (o :: outputs)
  in
  let outputs, next = run 0 s [] in
  let o = Nx.concatenate ~axis:rank outputs in
  (* Padding alone keeps its state by selection, as one token does: the sums
     above would turn an infinity into NaN and [-0.] into [0.]. *)
  let busy = Nx.any ~axes:[ rank ] ~keepdims:true real in
  (Nx.slice (axes rank @ [ R (pad, pad + seq) ]) o, Nx.where (col busy) next s)

let apply ~pos ~g ~beta q k v s =
  let dt = Nx.dtype s in
  if not (Nx.Dtype.exact Nx.float32 dt) then
    invalid_argf "Delta_rule.apply: a %s state is narrower than float32"
      (Nx.Dtype.name dt);
  let extent name shape i =
    let r = Array.length shape in
    if r < i then
      invalid_argf "Delta_rule.apply: %s has shape %a, fewer than %d axes" name
        Nx.pp_shape shape i;
    shape.(r - i)
  in
  let dk = extent "s" (Nx.shape s) 2 and dv = extent "s" (Nx.shape s) 1 in
  let seq = extent "pos" (Nx.shape pos) 1 in
  (* The leading axes of [shape], whose last axes must be [last]. *)
  let leading name shape last =
    let r = Array.length shape - Array.length last in
    if r < 0 || Array.sub shape r (Array.length last) <> last then
      invalid_argf "Delta_rule.apply: %s has shape %a, which does not end in %a"
        name Nx.pp_shape shape Nx.pp_shape last;
    Array.sub shape 0 r
  in
  let leads =
    [
      leading "pos" (Nx.shape pos) [| seq |];
      leading "g" (Nx.shape g) [| seq |];
      leading "beta" (Nx.shape beta) [| seq |];
      leading "q" (Nx.shape q) [| seq; dk |];
      leading "k" (Nx.shape k) [| seq; dk |];
      leading "v" (Nx.shape v) [| seq; dv |];
      leading "s" (Nx.shape s) [| dk; dv |];
    ]
  in
  let lead =
    match Nx.broadcast_shapes leads with
    | lead -> lead
    | exception Invalid_argument _ ->
        invalid_argf "Delta_rule.apply: the leading axes %a do not broadcast"
          (Format.pp_print_list
             ~pp_sep:(fun ppf () -> Format.pp_print_string ppf ", ")
             Nx.pp_shape)
          leads
  in
  let whole last x = Nx.broadcast_to (Array.append lead last) x in
  let pos = whole [| seq |] pos in
  let g = whole [| seq |] g and beta = whole [| seq |] beta in
  let q = whole [| seq; dk |] q and k = whole [| seq; dk |] k in
  let v = whole [| seq; dv |] v and s = whole [| dk; dv |] s in
  match seq with
  | 0 -> (v, s)
  | 1 -> step dt ~pos ~g ~beta q k v s
  | _ -> blocked dt ~pos ~g ~beta q k v s
