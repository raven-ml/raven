(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('u, 'f, 'd) t = {
  sample : ('u, 'f, 'd) Weighted.t;
  log_evidence : (float, 'f, 'd) Nx.t;
  error : (float, 'f, 'd) Nx.t;
  information : (float, 'f, 'd) Nx.t;
  stop : 'd Nx.int32_t;
      (* [converged_code], [remaining_code] or [temperature_code] *)
  reached : (float, 'f, 'd) Nx.t; (* the payload of [stop] *)
  replicates : (float, 'f, 'd) Nx.t;
      (* the sample's normalised log weights in each resampled run, [[r; n]];
         one row, the weights themselves, without one *)
  groups : 'd Nx.int32_t;
      (* each draw's group, below [group_count]: draws of one group may be
         correlated, draws of two are independent *)
  group_count : int;
  effective : (float, 'f, 'd) Nx.t;
      (* the effective number of groups, [1 / Σ_g W_g²] over the groups'
         posterior masses *)
}

type ('u, 'f, 'd) evidence = ('u, 'f, 'd) t

let converged_code = 0l
let remaining_code = 1l
let temperature_code = 2l

(* [masses w groups g] is the posterior mass of each of the [g] groups. *)
let masses w groups g =
  Nx.scatter ~combine:Add ~axis:0 (Nx.cast Nx.int64 groups) w
    (Nx.zeros_at (Nx.beside w) (Nx.dtype w) [| g |])

(* [v ... ~stop ~reached ~replicates ~groups] is an estimate that stopped as
   [stop] codes it: [converged_code], [remaining_code] or [temperature_code],
   whose payload is [reached], a scalar. The error of an expectation reads
   [replicates] and [groups]. *)
let v ~sample ~log_evidence ~error ~information ~stop ~reached ~replicates
    ~groups ~group_count =
  let w = Nx.exp sample.Weighted.log_weights in
  let effective =
    Nx.recip (Nx.sum (Nx.square (masses w groups group_count)))
  in
  {
    sample;
    log_evidence;
    error;
    information;
    stop;
    reached;
    replicates;
    groups;
    group_count;
    effective;
  }

let log_evidence z = z.log_evidence
let error z = z.error
let information z = z.information
let effective_groups z = z.effective
let converged z = Nx.equal_s z.stop converged_code

(* A run's [ln Z] is 0-d, so a batch of runs, stacked by a map, witnesses
   itself by rank. The readers of one run's axes refuse it. *)
let one context z =
  let runs = Nx.shape z.log_evidence in
  if Array.length runs > 0 then
    let ix =
      List.init (Array.length runs) (fun a ->
          String.make 1 (Char.chr (Char.code 'i' + a)))
    in
    Printf.ksprintf invalid_arg
      "%s: the estimate is a batch of [%s] runs; read one with Nx.Ptree.map \
       (Evidence.ptree u) (fun _ t -> Nx.get [ %s ] t) z, or all with \
       Evidence.converged"
      context
      (String.concat "; " (Array.to_list (Array.map string_of_int runs)))
      (String.concat "; " ix)

let sample z =
  one "Norn.Evidence.sample" z;
  z.sample

let ptree (type u f) (u : (u, 'd) Nx.Ptree.t) : ((u, f, 'd) t, 'd) Nx.Ptree.t =
  let w = Weighted.ptree u in
  Nx.Ptree.(
    record (fun (r : ((u, f, 'd) evidence, _) parts) ->
        let sample = part r "sample" w (fun z -> z.sample) in
        let log_evidence =
          part r "log_evidence" tensor (fun z -> z.log_evidence)
        in
        let error = part r "error" tensor (fun z -> z.error) in
        let information =
          part r "information" tensor (fun z -> z.information)
        in
        let stop = part r "stop" tensor (fun z -> z.stop) in
        let reached = part r "reached" tensor (fun z -> z.reached) in
        let replicates = part r "replicates" tensor (fun z -> z.replicates) in
        let groups = part r "groups" tensor (fun z -> z.groups) in
        let group_count = part r "group_count" int (fun z -> z.group_count) in
        let effective = part r "effective" tensor (fun z -> z.effective) in
        {
          sample;
          log_evidence;
          error;
          information;
          stop;
          reached;
          replicates;
          groups;
          group_count;
          effective;
        }))

(* Expectations

   An expectation's variance comes from one of two sources. Replicates of more
   than one row are runs resampled so that they vary as runs do, and the
   variance is the expectation's spread over them. Otherwise it is the variance
   between groups, independent sets of draws: for a self-normalised mean,
   [Σ_g W_g² (m_g - m)²], [W_g] a group's weight and [m_g] its mean, scaled by
   [G / (G - 1)]; a group of one draw makes it the delta method's
   [Σ_i w_i² (f_i - m)²], and a group per chain of correlated draws counts
   their correlation.

   A spread over resampled groups misses the [K / (K - 1)] the variance
   between them carries ([K] the effective number of groups), so it is scaled
   by that: a cluster bootstrap's variance is the cluster variance without its
   small-sample factor, and Cameron and Miller (2015, §VI) take that factor at
   least.

   The error is the standard deviation widened by [t_(K-1) / z], the 0.975
   quantiles of Student's t and of the normal, so [± 1.96] errors make the
   95% interval of a t pivot, as Cameron and Miller take [T (G - 1)] critical
   values for [G] clusters. [K - 1] degrees of freedom is a heuristic for
   groups of unequal mass. Satterthwaite's count, [(Σ W_g²)² / Σ W_g⁴], is
   stricter: on the banana of norn's tests at 50 live points it widened the
   errors 2.7 to 3.1 times where [K - 1] widens them 1.5 to 1.8, and held the
   truth in 99% of 95% intervals, so [K - 1] stays. *)

(* The normal's 0.975 quantile. *)
let z975 = 1.959963984540054

(* Student's t's 0.975 quantile at [df] degrees of freedom, capped at the
   largest float so that its product with a spread of 0 is 0. *)
let t975 df =
  let t = Dist.student_t ~df ~loc:(Nx.zeros_like df) ~scale:(Nx.ones_like df) in
  let q = Dist.upper_quantile t (Nx.full_like df 0.025) in
  Nx.minimum q (Nx.full_like q (Prec.huge (Nx.dtype q)))

let expectation (type u f) (u : (u, 'd) Nx.Ptree.t) (f : u -> (float, f, 'd) Nx.t)
    (z : (u, f, 'd) t) =
  one "Norn.Evidence.expectation" z;
  let fx = Rune.vmap Nx.Ptree.(u @-> returns tensor) f z.sample.values in
  let n = (Nx.shape fx).(0) in
  let shape = Array.sub (Nx.shape fx) 1 (Nx.ndim fx - 1) in
  let fx = Nx.reshape [| n; -1 |] fx in
  let w = Nx.exp z.sample.log_weights in
  (* Draws of weight zero, such as padding, carry no value. *)
  let fx =
    Nx.where (Nx.reshape [| n; 1 |] (Nx.greater_s w 0.)) fx (Nx.zeros_like fx)
  in
  let mean = Nx.matmul (Nx.reshape [| 1; n |] w) fx in
  let variance =
    if (Nx.shape z.replicates).(0) > 1 then
      Nx.mul
        (Nx.var ~axes:[ 0 ] ~keepdims:true (Nx.matmul (Nx.exp z.replicates) fx))
        (Nx.div z.effective (Nx.sub_s z.effective 1.))
    else
      let g = z.group_count in
      let e = (Nx.shape fx).(1) in
      let ids = Nx.cast Nx.int64 z.groups in
      let total = Nx.reshape [| g; 1 |] (masses w z.groups g) in
      let sums =
        Nx.scatter ~combine:Add ~axis:0
          (Nx.reshape [| n; 1 |] ids)
          (Nx.mul (Nx.reshape [| n; 1 |] w) fx)
          (Nx.zeros_at (Nx.beside w) (Nx.dtype w) [| g; e |])
      in
      let means =
        Nx.div sums
          (Nx.where (Nx.greater_s total 0.) total (Nx.ones_like total))
      in
      Nx.mul_s
        (Nx.sum ~axes:[ 0 ] ~keepdims:true
           (Nx.mul (Nx.square total) (Nx.square (Nx.sub means mean))))
        (float_of_int g /. float_of_int (max 1 (g - 1)))
  in
  (* One group: no spread to estimate the error from, whatever [f]. *)
  let some = Nx.greater_s z.effective 1. in
  let df = Nx.where some (Nx.sub_s z.effective 1.) (Nx.ones_like z.effective) in
  let error = Nx.mul (Nx.sqrt variance) (Nx.div_s (t975 df) z975) in
  let error = Nx.where some error (Nx.full_like error Float.infinity) in
  (Nx.reshape shape mean, Nx.reshape shape error)

type stop = Converged | Remaining of float | Temperature of float

let float x = Nx.item [] (Nx.cast Nx.float64 x)

let stop_of context z =
  one context z;
  let code = Nx.item [] z.stop in
  if code = remaining_code then Remaining (float z.reached)
  else if code = temperature_code then Temperature (float z.reached)
  else Converged

let stop z = stop_of "Norn.Evidence.stop" z

(* [f2 x] is [x] to two decimals, as C's [%.2f] writes it where it rounds
   once, the same text on every system. *)
let f2 = Float_print.f 2

let pp ppf z =
  let stopped = stop_of "Norn.Evidence.pp" z in
  Format.fprintf ppf "ln Z = %s ± %s, H = %s nats"
    (f2 (float z.log_evidence))
    (f2 (float z.error))
    (f2 (float z.information));
  match stopped with
  | Converged -> ()
  | Remaining r -> Format.fprintf ppf ", budget spent with %s nats left" (f2 r)
  | Temperature b -> Format.fprintf ppf ", budget spent at β = %s" (f2 b)
