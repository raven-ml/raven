(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The model of qwen4-sparse's GGUF file of Q8_0 arrays, which llama.cpp's
   converter wrote: Q8_0 where a row is a whole number of blocks of 32, float16
   elsewhere, float32 where the converter keeps it. Load.of_gguf holds each Q8_0
   array packed, and each float16 matrix at float16, and the model reads them
   there.

   The fixture records transformers on the values the file holds, decoded
   (gen/reference.py checks them against the file bit for bit), at float32, on
   the "medium" prompt, with the exact recurrence. The model's logits are
   compared with those within the tolerance the generator states for a port of
   the exact recurrence (Fixture.tau); and the next token at each token whose
   two best logits are further apart than twice that. The values rounding moves
   are far from the float checkpoint's (logits 1.3 apart there), so a model that
   read a packed array wrongly, or decoded its blocks to other values, is far
   outside the tolerance. *)

open Windtrap
open Fixture

let loaded =
  lazy
    (let cfg, _ = checkpoint "qwen4-sparse" in
     let g =
       Nx_io_unix.load
         (Filename.concat (checkpoint_dir "qwen4-sparse") "model-q8_0.gguf")
         Nx_io.Gguf.decode
       |> Result.error_to_failure
     in
     (cfg, Load.of_gguf ~placement:Nx.Host.on cfg Nx.float32 g))

(* How a leaf is held: a matrix in a block format, a matrix of floats at their
   stored dtype, or an array. *)
let holding w =
  match Nx_quant.find w with
  | Some (Float { values }) -> "floats at " ^ Nx.Dtype.name (Nx.dtype values)
  | Some _ -> "packed"
  | None -> "an array"

let () =
  let fx = load "qwen4-sparse" in
  let at = Printf.sprintf "q8_0.prompts.medium.%s" in
  run "Packed"
    [
      test "Q8_0 arrays are held packed, float16 matrices as stored" (fun () ->
          let _, (m : _ Qwen4.t) = Lazy.force loaded in
          (match (List.hd m.layers).mixer with
          | Delta d ->
              equal ~msg:"layer 0's ssm_out" string "packed" (holding d.out.w)
          | Sparse _ -> failwith "layer 0 is Gated DeltaNet");
          equal ~msg:"output_hc_down" string "packed"
            (holding m.mix_out.down.w);
          (* The head's rows of 16 values are float16 in the file. *)
          equal ~msg:"the head" string "floats at float16" (holding m.head.w);
          equal ~msg:"output_hc_norm" string "an array"
            (holding m.mix_out.norm));
      test "logits" (fun () ->
          let cfg, (m : _ Qwen4.t) = Lazy.force loaded in
          let ids = ints fx "prompts.medium.ids" in
          let n = Array.length ids in
          let room = room ~lanes:1 n in
          let pass =
            cached cfg ~rope:(rope cfg) m
              (empty cfg Nx.float32 room ~context:n)
              (piece room 0 n) (ids_tensor [| ids |])
          in
          next_logits ~tol:(tau fx)
            ~want:(tensor fx (at "exact.logits"))
            ~argmax:(ints fx (at "exact.logits_argmax"))
            (ints fx "prompts.medium.positions")
            (Qwen4.logits cfg m pass.outputs.(Array.length pass.outputs - 1)));
    ]
  |> exit
