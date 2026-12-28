(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type average = [ `Macro | `Micro ]

let invalid_argf fn fmt =
  Printf.ksprintf (fun msg -> invalid_arg ("Metric." ^ fn ^ ": " ^ msg)) fmt

(* Metrics compute on the host, element by element and in float64, which a
   device may not hold. *)
let host x = Nx.place Nx.Host.on x

let shape_str s =
  "[" ^ String.concat "; " (Array.to_list (Array.map string_of_int s)) ^ "]"

(* A metric depends on the order of the scores alone, and a NaN has no place in
   it. *)
let refuse_nan ~fn name scores =
  if Nx.item [] (Nx.any (Nx.isnan scores)) then
    invalid_argf fn "%s hold a NaN" name

(* Validates the [[...; classes]] predictions / class-index labels convention
   and returns the class count with the labels as a flat row-major array. *)
let check_predictions ~fn predictions (labels : Nx.host Nx.int64_t) =
  let shape = Nx.shape predictions in
  let rank = Array.length shape in
  if rank < 1 then invalid_argf fn "predictions must have rank >= 1";
  let classes = shape.(rank - 1) in
  if classes <= 0 then
    invalid_argf fn "predictions class dimension must be positive (got %d)"
      classes;
  let batch_shape = Array.sub shape 0 (rank - 1) in
  let labels_shape = Nx.shape labels in
  if labels_shape <> batch_shape then
    invalid_argf fn "labels shape %s does not match predictions batch shape %s"
      (shape_str labels_shape) (shape_str batch_shape);
  refuse_nan ~fn "predictions" predictions;
  Nx.Host.read labels @@ fun labels ->
  let n = Bigarray.Array1.dim labels in
  if n = 0 then invalid_argf fn "there are no examples";
  let flat =
    Array.init n (fun i ->
        let l = labels.{i} in
        if l < 0L || l >= Int64.of_int classes then
          invalid_argf fn "label %Ld is out of range [0;%d]" l (classes - 1);
        Int64.to_int l)
  in
  (classes, flat)

let fraction correct = Nx.item [] (Nx.mean (Nx.cast Nx.float64 correct))

(* Accuracy *)

let classify ~fn predictions labels =
  let predictions = host predictions and labels = host labels in
  let classes, labels = check_predictions ~fn predictions labels in
  (classes, labels, Nx.argmax ~axis:(-1) predictions)

let iter_classes labels (predicted : Nx.host Nx.int64_t) f =
  Nx.Host.read predicted @@ fun guesses ->
  Array.iteri (fun i label -> f label (Int64.to_int guesses.{i})) labels

let accuracy_for ~fn predictions labels =
  let _, labels, predicted = classify ~fn predictions labels in
  let correct = ref 0 in
  iter_classes labels predicted (fun l p -> if l = p then incr correct);
  float_of_int !correct /. float_of_int (Array.length labels)

let accuracy predictions labels = accuracy_for ~fn:"accuracy" predictions labels

let top_k_accuracy ~k predictions labels =
  let fn = "top_k_accuracy" in
  let predictions = host predictions and labels = host labels in
  let classes, _ = check_predictions ~fn predictions labels in
  if k < 1 || k > classes then
    invalid_argf fn "k must be in [1;%d] (got %d)" classes k;
  (* The label is in the top k iff fewer than [k] classes score strictly higher,
     which needs no sort and resolves ties in the label's favor. *)
  let label_score =
    Nx.take_along_axis ~axis:(-1) (Nx.unsqueeze ~axes:[ -1 ] labels) predictions
  in
  let higher =
    Nx.sum ~axes:[ -1 ] (Nx.cast Nx.int32 (Nx.greater predictions label_score))
  in
  fraction (Nx.less_s higher (Int32.of_int k))

(* Classification scores *)

let confusion_matrix predictions labels =
  let classes, labels, predicted =
    classify ~fn:"confusion_matrix" predictions labels
  in
  let counts = Array.make (classes * classes) 0 in
  iter_classes labels predicted (fun l p ->
      let cell = (l * classes) + p in
      counts.(cell) <- counts.(cell) + 1);
  Nx.create Nx.int32 [| classes; classes |] (Array.map Int32.of_int counts)

let ratio num den =
  if den = 0 then 0.0 else float_of_int num /. float_of_int den

let score ~fn average per_class predictions labels =
  match average with
  | `Micro -> accuracy_for ~fn predictions labels
  | `Macro ->
      (* Only the diagonal and the row and column sums are needed. *)
      let classes, labels, guesses = classify ~fn predictions labels in
      let tp = Array.make classes 0 in
      let actual = Array.make classes 0 in
      let predicted = Array.make classes 0 in
      iter_classes labels guesses (fun l p ->
          actual.(l) <- actual.(l) + 1;
          predicted.(p) <- predicted.(p) + 1;
          if l = p then tp.(l) <- tp.(l) + 1);
      let sum = ref 0.0 in
      for c = 0 to classes - 1 do
        sum := !sum +. per_class tp.(c) actual.(c) predicted.(c)
      done;
      !sum /. float_of_int classes

let precision ?(average = `Macro) predictions labels =
  score ~fn:"precision" average
    (fun tp _ predicted -> ratio tp predicted)
    predictions labels

let recall ?(average = `Macro) predictions labels =
  score ~fn:"recall" average
    (fun tp actual _ -> ratio tp actual)
    predictions labels

let f1 ?(average = `Macro) predictions labels =
  score ~fn:"f1" average
    (fun tp actual predicted -> ratio (2 * tp) (actual + predicted))
    predictions labels

(* Ranking *)

let auc_roc scores labels =
  let fn = "auc_roc" in
  let scores = host scores and labels = host labels in
  let scores_shape = Nx.shape scores and labels_shape = Nx.shape labels in
  if labels_shape <> scores_shape then
    invalid_argf fn "labels shape %s does not match scores shape %s"
      (shape_str labels_shape) (shape_str scores_shape);
  refuse_nan ~fn "scores" scores;
  let s = Nx.to_array scores in
  let positive =
    Array.map
      (fun l ->
        if l <> 0L && l <> 1L then
          invalid_argf fn "label %Ld is neither 0 nor 1" l;
        l = 1L)
      (Nx.to_array labels)
  in
  let n = Array.length s in
  let n_pos =
    Array.fold_left (fun acc p -> if p then acc + 1 else acc) 0 positive
  in
  let n_neg = n - n_pos in
  if n_pos = 0 || n_neg = 0 then
    invalid_argf fn "labels must contain both classes";
  let order = Array.init n Fun.id in
  Array.sort (fun i j -> Float.compare s.(i) s.(j)) order;
  (* Mann-Whitney form: AUC = (R - p (p + 1) / 2) / (p n), where [R] sums the
     ascending 1-based ranks of the positives, tied scores taking their midrank.
     Equals trapezoidal integration of the ROC curve. *)
  let rank_sum = ref 0.0 in
  let i = ref 0 in
  while !i < n do
    let j = ref (!i + 1) in
    while !j < n && s.(order.(!j)) = s.(order.(!i)) do
      incr j
    done;
    (* Positions [!i, !j) hold ranks [!i + 1, !j]. *)
    let midrank = float_of_int (!i + !j + 1) /. 2.0 in
    for k = !i to !j - 1 do
      if positive.(order.(k)) then rank_sum := !rank_sum +. midrank
    done;
    i := !j
  done;
  let n_pos = float_of_int n_pos and n_neg = float_of_int n_neg in
  (!rank_sum -. (n_pos *. (n_pos +. 1.) /. 2.)) /. (n_pos *. n_neg)
