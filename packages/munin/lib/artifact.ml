(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type t = Version.t

let name (a : t) = a.name
let version (a : t) = a.version
let digest = Version.digest
let path (a : t) = Filename.concat (Version.blob_dir a.root) a.hex
let size_bytes (a : t) = a.size_bytes
let metadata (a : t) = a.metadata
let run (a : t) = a.run
let step (a : t) = a.step
let created_at (a : t) = a.created_at

(* An alias and a tombstone are written through a [.]-named temporary under
   [artifacts/], which gc removes under its exclusive lock: their writers hold
   the shared lock, as a publication does, so gc never removes one in progress
   (Store_format, section blobs). *)
let set_alias (a : t) alias =
  if not (File.is_segment alias) then
    invalid_arg (Printf.sprintf "Artifact.set_alias: %S is not a name" alias);
  let { Version.root; name; version = n; _ } = a in
  Version.with_lock root `Shared @@ fun () ->
  (match Version.load ~root name n with
  | `Version _ -> ()
  | `Deleted ->
      failwith
        (Printf.sprintf "Artifact.set_alias: version %d of %s is deleted" n name)
  | `Missing ->
      failwith
        (Printf.sprintf
           "Artifact.set_alias: version %d of %s cannot be read in %s" n name
           root));
  File.replace
    (Filename.concat (Version.alias_dir root name) alias)
    (string_of_int n ^ "\n")

(* The tombstone alone: from then on the version's aliases name nothing, and gc
   removes them under its exclusive lock, which no set_alias can race. *)
let delete (a : t) =
  Version.with_lock a.root `Shared @@ fun () -> Version.tombstone a
