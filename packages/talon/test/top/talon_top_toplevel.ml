(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The load path the compiler used for [Talon_top_interfaces], whose relative
   directories start at the workspace's root, then the toplevel. *)
let () =
  let cmt =
    Cmt_format.read_cmt (Filename.remove_extension Paths.cmo ^ ".cmt")
  in
  let { Load_path.visible; hidden } = cmt.cmt_loadpath in
  let resolve d =
    if Filename.is_relative d then Filename.concat Paths.root d else d
  in
  Clflags.include_dirs :=
    List.rev_append
      (List.rev_map resolve (visible @ hidden))
      !Clflags.include_dirs;
  Topeval.init ();
  Toploop.initialize_toplevel_env ()
