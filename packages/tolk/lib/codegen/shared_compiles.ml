(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Compiler = Renderer.Compiler

(* The call that took a text holds [compiling] while it compiles it, and [lib]
   is its binary once made. *)
type text = { compiling : Mutex.t; mutable lib : string option }

(* Each compiler's texts, by their source. *)
type t = {
  lock : Mutex.t;
  mutable taken : (Compiler.t * (string, text) Hashtbl.t) list;
}

let create () = { lock = Mutex.create (); taken = [] }

let texts t c =
  match List.assq_opt c t.taken with
  | Some texts -> texts
  | None ->
      let texts = Hashtbl.create 16 in
      t.taken <- (c, texts) :: t.taken;
      texts

(* Takes the texts of [sources] that no call has, adding them to [mine]. A text
   is locked and in [mine] before the table shows it, so that its taker unlocks
   every text another worker can wait on, whatever raises, Ctrl-C's [Sys.Break]
   included. *)
let take texts sources mine =
  let take source =
    if not (Hashtbl.mem texts source) then begin
      let text = { compiling = Mutex.create (); lib = None } in
      Mutex.lock text.compiling;
      mine := (source, text) :: !mine;
      Hashtbl.replace texts source text
    end
  in
  List.iter take sources

let compile_taken t (c, sources) =
  let mine = ref [] in
  let release () =
    List.iter (fun (_, text) -> Mutex.unlock text.compiling) !mine
  in
  Fun.protect ~finally:release (fun () ->
      Mutex.protect t.lock (fun () -> take (texts t c) sources mine);
      let libs = Compiler.compile_all c (List.map fst !mine) in
      List.iter2 (fun (_, text) lib -> text.lib <- Some lib) !mine libs)

(* The binary of a text some call took, once its compile has ended. *)
let binary t (c, source) =
  let text = Mutex.protect t.lock (fun () -> Hashtbl.find (texts t c) source) in
  Mutex.protect text.compiling (fun () ->
      match text.lib with
      | Some lib -> lib
      | None ->
          let lib = Compiler.compile_cached c source in
          text.lib <- Some lib;
          lib)

(* A call compiles every text it took before it waits, so a text waited for is
   being compiled, whatever the order the workers run in. *)
let compile t l =
  let by_compiler = Helpers.group_by fst ( == ) l in
  List.iter (fun (c, l) -> compile_taken t (c, List.map snd l)) by_compiler;
  List.map (binary t) l
