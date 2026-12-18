(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Nothing here touches the network: a cache is seeded in a temporary directory,
   and a [curl] stand-in on [PATH] serves what a test downloads. *)

open Windtrap
module Archive = Nx_io.Archive
module Hf = Kaun_hf

let write path s =
  let oc = open_out_bin path in
  output_string oc s;
  close_out oc

let read path =
  let ic = open_in_bin path in
  Fun.protect
    ~finally:(fun () -> close_in ic)
    (fun () -> really_input_string ic (in_channel_length ic))

let rec mkdir_p path =
  if not (Sys.file_exists path) then begin
    mkdir_p (Filename.dirname path);
    Sys.mkdir path 0o755
  end

let listing dir =
  if Sys.file_exists dir then
    List.sort compare (Array.to_list (Sys.readdir dir))
  else []

let path parts = List.fold_left Filename.concat (List.hd parts) (List.tl parts)

(* The commit the curl stand-in resolves every name to, and another. *)
let commit = "0123456789abcdef0123456789abcdef01234567"
let other_commit = "89abcdef0123456789abcdef0123456789abcdef"

(* The file of the ref of [repo_id]'s name written [name]. *)
let ref_file ~cache_dir ~repo_id name =
  let file = Hf.cache_path ~cache_dir ~commit ~file:"f" repo_id in
  path [ Filename.dirname (Filename.dirname file); "refs"; name ]

(* Writes the ref that makes the name written [name] stand for [commit]. *)
let seed_ref ~cache_dir ~repo_id ?(name = "main") commit =
  let file = ref_file ~cache_dir ~repo_id name in
  mkdir_p (Filename.dirname file);
  write file commit

(* Writes [file] of [repo_id] at [commit]'s cache path, and the ref of ["main"]
   to [commit], as if an earlier run had downloaded it by that name. *)
let seed ~cache_dir ~repo_id ~file write_to =
  let path = Hf.cache_path ~cache_dir ~commit ~file repo_id in
  mkdir_p (Filename.dirname path);
  write_to path;
  seed_ref ~cache_dir ~repo_id commit;
  path

let vec xs = Nx.create Nx.float32 [| Array.length xs |] xs

let safetensors entries path =
  Nx_io_unix.save path
    (Nx_io.Safetensors.encode
       (Archive.of_list
          (List.map (fun (name, xs) -> (name, Nx.P (vec xs))) entries)))
  |> Result.error_to_failure

let entry name weights =
  let shape =
    match Archive.find name weights with
    | Some (Nx.P t) -> Nx.shape t
    | None -> failf "no entry %S" name
  in
  Nx.to_array (Archive.tensor ~shape Nx.float32 name weights)

(* A [curl] on [PATH] that writes its arguments to the file it returns, one per
   line, appends its URL to that file's [urls] beside it ({!fetched}), and,
   given [-H @-], writes what it reads on its standard input to that file's
   [given] ({!given}); then answers a revision of the Hub's API with [commit],
   or with no commit for a repository holding "nosha", writes the file a
   [file://] URL names, before any query or fragment, fails as curl does on a
   404 after a partial write for a URL holding "missing", and writes "payload"
   for any other URL. [hook], shell lines, runs first, with the URL in [$url],
   standing in for what happens meanwhile. [HF_TOKEN] is unset, so no inherited
   token reaches the log. *)
let curl_stand_in ?(hook = []) () =
  if Sys.win32 then skip ~reason:"the curl stand-in is a shell script" ();
  let bin = temp_dir ~prefix:"bin" () in
  let log = Filename.concat (temp_dir ~prefix:"curl" ()) "arguments" in
  let curl = Filename.concat bin "curl" in
  write curl
    (String.concat "\n"
       ([
          "#!/bin/sh";
          Printf.sprintf "printf '%%s\\n' \"$@\" > %s" (Filename.quote log);
          Printf.sprintf "for a; do [ \"$a\" = @- ] && cat > %s; done"
            (Filename.quote (log ^ ".given"));
          "for url; do :; done";
          Printf.sprintf "printf '%%s\\n' \"$url\" >> %s"
            (Filename.quote (log ^ ".urls"));
        ]
       @ hook
       @ [
           "case \"$url\" in";
           "  */api/models/*nosha*) printf '{}'; exit 0 ;;";
           Printf.sprintf
             "  */api/models/*) printf '{\"id\": \"x\", \"sha\": \"%s\"}'; \
              exit 0 ;;"
             commit;
           "  file://*) path=${url#file://}; path=${path%%\\?*}; exec cat \
            \"${path%%#*}\" ;;";
           "  *missing*) printf 'part'; exit 22 ;;";
           "esac";
           "printf 'payload'";
           "";
         ]));
  Unix.chmod curl 0o755;
  setenv "PATH" (Some (bin ^ ":" ^ Sys.getenv "PATH"));
  setenv "HF_TOKEN" None;
  log

(* The arguments curl ran with, if it ran. *)
let ran log =
  if Sys.file_exists log then
    Some (List.filter (( <> ) "") (String.split_on_char '\n' (read log)))
  else None

(* What curl read on its standard input, if it read it. *)
let given log =
  let path = log ^ ".given" in
  if Sys.file_exists path then Some (read path) else None

(* The URLs curl was asked for, in order. *)
let fetched log =
  let path = log ^ ".urls" in
  if Sys.file_exists path then
    List.filter (( <> ) "") (String.split_on_char '\n' (read path))
  else []

let curl_never_ran log =
  equal ~msg:"curl's arguments" (option (list string)) None (ran log)

let existing paths = List.filter Sys.file_exists paths

(* The cache *)

let cache_path_layout () =
  equal string
    (path [ "/c"; "openai-community-gpt2"; commit; "config.json" ])
    (Hf.cache_path ~cache_dir:"/c" ~commit ~file:"config.json"
       "openai-community/gpt2")

let touches_nothing () =
  let dir = temp_dir () in
  ignore
    (Hf.cache_path
       ~cache_dir:(Filename.concat dir "cache")
       ~commit ~file:"config.json" "gpt2");
  equal ~msg:"files made" (list string) [] (listing dir)

(* The variable raven's cache root comes from. *)
type root = Raven_cache_root | Xdg_cache_home | Home

let environments =
  [
    ("RAVEN_CACHE_ROOT set", Raven_cache_root);
    ("XDG_CACHE_HOME set and RAVEN_CACHE_ROOT not", Xdg_cache_home);
    ("HOME alone", Home);
  ]

(* Sets [RAVEN_CACHE_ROOT], [XDG_CACHE_HOME] and [HOME] to fresh directories,
   unsetting those before [root]'s in that order, and is the cache root they
   give. *)
let cache_root root =
  let raven = temp_dir () and xdg = temp_dir () and home = temp_dir () in
  setenv "RAVEN_CACHE_ROOT"
    (if root = Raven_cache_root then Some raven else None);
  setenv "XDG_CACHE_HOME" (if root = Home then None else Some xdg);
  setenv "HOME" (Some home);
  match root with
  | Raven_cache_root -> raven
  | Xdg_cache_home -> Filename.concat xdg "raven"
  | Home -> path [ home; ".cache"; "raven" ]

let cache_path_default (_, root) =
  let root = cache_root root in
  equal string
    (path [ root; "huggingface"; "gpt2"; commit; "vocab.json" ])
    (Hf.cache_path ~commit ~file:"vocab.json" "gpt2")

let clears () =
  let cache_dir = temp_dir () in
  let seeded repo_id =
    seed ~cache_dir ~repo_id ~file:"f" (fun p -> write p "x")
  in
  let a = seeded "acme/a" and b = seeded "acme/b" in
  let main_ref repo_id = ref_file ~cache_dir ~repo_id "main" in
  let all = [ a; main_ref "acme/a"; b; main_ref "acme/b" ] in
  Hf.clear_cache ~cache_dir ~repo_id:"acme/a" ();
  equal ~msg:"files left after clearing acme/a" (list string)
    [ b; main_ref "acme/b" ]
    (existing all);
  Hf.clear_cache ~cache_dir ();
  equal ~msg:"files left after clearing all" (list string) [] (existing all)

(* Fetching files *)

let serves_cached () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  let seeded =
    seed ~cache_dir ~repo_id:"acme/tiny" ~file:"vocab.json" (fun p ->
        write p "{}")
  in
  equal ~msg:"offline" string seeded
    (Hf.download_file ~cache_dir ~offline:true ~file:"vocab.json" "acme/tiny");
  equal ~msg:"online" string seeded
    (Hf.download_file ~cache_dir ~file:"vocab.json" "acme/tiny");
  curl_never_ran log

(* The stand-in would serve the file: a [Failure] with curl never run is the
   offline refusal, never a failed download. *)
let offline_miss () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  raises_match
    (fun e -> Exn.failure e)
    (fun () ->
      Hf.download_file ~cache_dir ~offline:true ~file:"vocab.json" "acme/tiny");
  curl_never_ran log

let no_curl () =
  setenv "PATH" None;
  let cache_dir = temp_dir () in
  raises_match
    (fun e -> Exn.failure e)
    (fun () -> Hf.download_file ~cache_dir ~file:"vocab.json" "acme/tiny")

(* The number of this process's open descriptors, where /dev/fd lists them:
   Windows has none. *)
let descriptors () =
  if Sys.win32 then None else Some (Array.length (Sys.readdir "/dev/fd"))

(* A NUL, which no command line can carry, in each part of the URL curl would
   be given. *)
let nul_requests =
  [
    ( "a repo id",
      "acme/ti",
      fun cache_dir ->
        Hf.download_file ~cache_dir ~file:"vocab.json" "acme/ti\000ny" );
    ( "a file name",
      "acme/tiny/resolve/" ^ commit ^ "/vo",
      fun cache_dir ->
        Hf.download_file ~cache_dir ~revision:commit ~file:"vo\000cab.json"
          "acme/tiny" );
    ( "a URL",
      "https://example.com/a",
      fun cache_dir ->
        Hf.download_url ~cache_dir ~sha256:(String.make 64 '0')
          "https://example.com/a\000b/f.pt" );
  ]

let refuses_nul (_, url, request) =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  let before = descriptors () in
  raises_match (Exn.failure ~sub:url) (fun () ->
      ignore (request cache_dir));
  equal ~msg:"descriptors" (option int) before (descriptors ());
  curl_never_ran log

(* A [curl] on [PATH] that cannot be executed: the process is never made. *)
let curl_not_executable () =
  if Sys.win32 then skip ~reason:"the execute bit is POSIX's" ();
  let bin = temp_dir ~prefix:"bin" () in
  let curl = Filename.concat bin "curl" in
  write curl "#!/bin/sh\n";
  Unix.chmod curl 0o644;
  setenv "PATH" (Some bin);
  let cache_dir = temp_dir () in
  let before = descriptors () in
  raises_match
    (Exn.failure
       ~sub:
         ("https://huggingface.co/acme/tiny/resolve/" ^ commit ^ "/vocab.json"))
    (fun () ->
      Hf.download_file ~cache_dir ~revision:commit ~file:"vocab.json"
        "acme/tiny");
  equal ~msg:"descriptors" (option int) before (descriptors ());
  equal ~msg:"files beside the cache path" (list string) []
    (listing
       (Filename.dirname
          (Hf.cache_path ~cache_dir ~commit ~file:"vocab.json" "acme/tiny")))

let renamed_into_place () =
  ignore (curl_stand_in ());
  let cache_dir = temp_dir () in
  let local = Hf.download_file ~cache_dir ~file:"vocab.json" "acme/tiny" in
  equal ~msg:"path" string
    (Hf.cache_path ~cache_dir ~commit ~file:"vocab.json" "acme/tiny")
    local;
  equal ~msg:"contents" string "payload" (read local);
  equal ~msg:"files beside it" (list string) [ "vocab.json" ]
    (listing (Filename.dirname local))

let failure_leaves_nothing () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  raises_match
    (fun e -> Exn.failure e)
    (fun () -> Hf.download_file ~cache_dir ~file:"missing.json" "acme/tiny");
  is_some ~msg:"curl ran" (ran log);
  equal (list string) []
    (listing
       (Filename.dirname
          (Hf.cache_path ~cache_dir ~commit ~file:"missing.json" "acme/tiny")))

(* A umask without the owner's write bit makes a new file one only its creating
   descriptor can write: the download goes through that descriptor. *)
let under_umask () =
  ignore (curl_stand_in ());
  if Unix.geteuid () = 0 then skip ~reason:"root writes any file" ();
  let cache_dir = temp_dir () in
  mkdir_p
    (Filename.dirname
       (Hf.cache_path ~cache_dir ~commit ~file:"vocab.json" "acme/tiny"));
  let umask = Unix.umask 0o277 in
  let local =
    Fun.protect
      ~finally:(fun () -> ignore (Unix.umask umask))
      (fun () ->
        Hf.download_file ~cache_dir ~revision:commit ~file:"vocab.json"
          "acme/tiny")
  in
  equal string "payload" (read local)

let bearer t = "Authorization: Bearer " ^ t

let holds ~sub s =
  let n = String.length sub in
  let rec at i =
    i + n <= String.length s && (String.sub s i n = sub || at (i + 1))
  in
  at 0

(* The token passed, [HF_TOKEN], and the header curl must send. *)
let tokens =
  [
    ("~token", (Some "t0k", Some "env"), Some (bearer "t0k"));
    ("HF_TOKEN", (None, Some "env"), Some (bearer "env"));
    ("neither", (None, None), None);
  ]

(* The header reaches curl on its standard input; its command line, which every
   user of the machine can read, holds no token. *)
let sends_token (_, (token, hf_token), header) =
  let log = curl_stand_in () in
  setenv "HF_TOKEN" hf_token;
  ignore
    (Hf.download_file ?token ~cache_dir:(temp_dir ()) ~file:"f.json" "acme/tiny");
  let args = Option.value (ran log) ~default:[] in
  let secret =
    match (token, hf_token) with
    | Some t, _ | None, Some t -> t
    | None, None -> "Authorization"
  in
  satisfies
    ~claim:("no argument holds " ^ secret)
    (list string)
    (List.for_all (fun a -> not (holds ~sub:secret a)))
    args;
  (match header with
  | Some _ ->
      satisfies ~claim:"holds the adjacent arguments -H @-" (list string)
        (let rec adjacent = function
           | "-H" :: "@-" :: _ -> true
           | _ :: rest -> adjacent rest
           | [] -> false
         in
         adjacent)
        args
  | None -> ());
  equal ~msg:"curl's standard input" (option string)
    (Option.map (fun h -> h ^ "\n") header)
    (given log)

(* A line break in a token would end its header and start another; a NUL would
   end it. The token is refused before curl runs, and the message does not print
   it. *)
let refuses_token (_, (token, hf_token)) =
  let log = curl_stand_in () in
  setenv "HF_TOKEN" hf_token;
  raises_match
    (function Invalid_argument m -> not (holds ~sub:"s3cret" m) | _ -> false)
    (fun () ->
      Hf.download_file ?token ~cache_dir:(temp_dir ()) ~file:"f.json"
        "acme/tiny");
  curl_never_ran log

(* Names and commits *)

let api name = "https://huggingface.co/api/models/acme/tiny/revision/" ^ name

let resolve rev file =
  Printf.sprintf "https://huggingface.co/acme/tiny/resolve/%s/%s" rev file

(* A file fetched under a name is its commit's file: asked for by the commit, it
   is not fetched again. *)
let name_then_commit () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  let by_name = Hf.download_file ~cache_dir ~file:"f.json" "acme/tiny" in
  let by_commit =
    Hf.download_file ~cache_dir ~revision:commit ~file:"f.json" "acme/tiny"
  in
  equal ~msg:"path" string by_name by_commit;
  equal ~msg:"fetched" (list string)
    [ api "main"; resolve commit "f.json" ]
    (fetched log)

(* A file fetched by its commit is found under a name that resolves to it. *)
let commit_then_name () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  let by_commit =
    Hf.download_file ~cache_dir ~revision:commit ~file:"f.json" "acme/tiny"
  in
  let by_name = Hf.download_file ~cache_dir ~file:"f.json" "acme/tiny" in
  equal ~msg:"path" string by_commit by_name;
  equal ~msg:"fetched" (list string)
    [ resolve commit "f.json"; api "main" ]
    (fetched log)

(* Offline, a name resolved earlier finds the file its commit fetched. *)
let offline_name () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  ignore (Hf.download_file ~cache_dir ~file:"a.json" "acme/tiny");
  let by_commit =
    Hf.download_file ~cache_dir ~revision:commit ~file:"b.json" "acme/tiny"
  in
  equal string by_commit
    (Hf.download_file ~cache_dir ~offline:true ~file:"b.json" "acme/tiny");
  equal ~msg:"fetched" (list string)
    [ api "main"; resolve commit "a.json"; resolve commit "b.json" ]
    (fetched log)

(* The Hub serves a file of a repository at a revision at
   https://huggingface.co/<repo_id>/resolve/<revision>/<file> (the Hub's
   documentation, "Download files from the Hub"); a name is asked for at the
   commit the Hub names for it. *)
let fetches_revision () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  let local =
    Hf.download_file ~cache_dir ~revision:"v1" ~file:"f.json" "acme/tiny"
  in
  equal ~msg:"path" string
    (Hf.cache_path ~cache_dir ~commit ~file:"f.json" "acme/tiny")
    local;
  equal ~msg:"fetched" (list string)
    [ api "v1"; resolve commit "f.json" ]
    (fetched log)

(* A name's ref decides its commit: the Hub is not asked again, though the name
   has moved since. *)
let ref_pins () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  seed_ref ~cache_dir ~repo_id:"acme/tiny" other_commit;
  equal ~msg:"commit" string other_commit
    (Hf.resolve_revision ~cache_dir "acme/tiny");
  equal ~msg:"path" string
    (Hf.cache_path ~cache_dir ~commit:other_commit ~file:"f.json" "acme/tiny")
    (Hf.download_file ~cache_dir ~file:"f.json" "acme/tiny");
  equal ~msg:"fetched" (list string)
    [ resolve other_commit "f.json" ]
    (fetched log)

(* Resolved once, a name is kept as its ref, which offline calls read. *)
let resolves_once (revision, segment) =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () and repo_id = "acme/tiny" in
  let resolve offline =
    Hf.resolve_revision ~cache_dir ~revision ~offline repo_id
  in
  equal ~msg:"online" string commit (resolve false);
  equal ~msg:"again" string commit (resolve false);
  equal ~msg:"offline" string commit (resolve true);
  let file = ref_file ~cache_dir ~repo_id segment in
  equal ~msg:"the refs" (list string) [ segment ]
    (listing (Filename.dirname file));
  equal ~msg:"the ref" string commit (read file);
  equal ~msg:"fetched" (list string) [ api segment ] (fetched log)

let resolves_commit () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  equal string commit
    (Hf.resolve_revision ~cache_dir ~offline:true ~revision:commit "acme/tiny");
  curl_never_ran log;
  equal ~msg:"files made" (list string) [] (listing cache_dir)

(* The bytes that may stand for themselves in a ref. *)
let encoded name =
  let literal =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_~"
  in
  String.concat ""
    (List.init (String.length name) (fun i ->
         let c = name.[i] in
         if String.contains literal c || (i > 0 && c = '.') then String.make 1 c
         else Printf.sprintf "%%%02X" (Char.code c)))

(* Names of any bytes, a slash, a dot and a percent sign often among them. *)
let names =
  let marked = Gen.one_of (List.map Gen.constant [ '/'; '.'; '%' ]) in
  Gen.string_of ~size:(Gen.int_range 1 8)
    (Gen.frequency [ (1, Gen.char); (1, marked) ])

(* With curl absent the failed request names its URL. Seed the corresponding ref
   to check the reverse lookup without launching a process per name. *)
let escapes_name name =
  cover "a slash" (String.contains name '/');
  cover "a leading dot" (name.[0] = '.');
  (* Keep generated file names clear of Windows device names and trailing
     dots. *)
  let revision = if Sys.win32 then "." ^ name ^ "/" else name in
  let segment = encoded revision in
  let cache_dir = temp_dir () and repo_id = "acme/tiny" in
  setenv "PATH" None;
  setenv "HF_TOKEN" None;
  raises_match
    (Exn.failure ~sub:(api segment))
    (fun () -> Hf.resolve_revision ~cache_dir ~revision repo_id);
  seed_ref ~cache_dir ~repo_id ~name:segment commit;
  equal ~msg:"offline" string commit
    (Hf.resolve_revision ~cache_dir ~offline:true ~revision repo_id)

(* Another process publishes the name's ref while this one asks the Hub: the
   first ref wins, and the name's files come from its commit. *)
let first_ref_wins () =
  let cache_dir = temp_dir () in
  let ref = ref_file ~cache_dir ~repo_id:"acme/tiny" "main" in
  let log =
    curl_stand_in
      ~hook:
        [
          Printf.sprintf
            "case \"$url\" in */api/models/*) mkdir -p %s; printf %s > %s ;; \
             esac"
            (Filename.quote (Filename.dirname ref))
            other_commit (Filename.quote ref);
        ]
      ()
  in
  equal ~msg:"commit" string other_commit
    (Hf.resolve_revision ~cache_dir "acme/tiny");
  equal ~msg:"the ref" string other_commit (read ref);
  equal ~msg:"path" string
    (Hf.cache_path ~cache_dir ~commit:other_commit ~file:"f.json" "acme/tiny")
    (Hf.download_file ~cache_dir ~file:"f.json" "acme/tiny");
  equal ~msg:"fetched" (list string)
    [ api "main"; resolve other_commit "f.json" ]
    (fetched log);
  equal ~msg:"the refs" (list string) [ "main" ]
    (listing (Filename.dirname ref))

let unresolved_offline () =
  let log = curl_stand_in () in
  raises_match
    (fun e -> Exn.failure e)
    (fun () ->
      Hf.resolve_revision ~cache_dir:(temp_dir ()) ~offline:true "acme/tiny");
  curl_never_ran log

let no_commit () =
  ignore (curl_stand_in ());
  let cache_dir = temp_dir () in
  let url = "https://huggingface.co/api/models/acme/nosha/revision/main" in
  raises
    (Failure (url ^ ": answered no commit"))
    (fun () -> ignore (Hf.download_file ~cache_dir ~file:"f.json" "acme/nosha"));
  equal ~msg:"files made" (list string) [] (listing cache_dir)

let bad_ref () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  seed_ref ~cache_dir ~repo_id:"acme/tiny" "not a commit";
  raises
    (Failure
       (ref_file ~cache_dir ~repo_id:"acme/tiny" "main" ^ ": holds no commit"))
    (fun () -> ignore (Hf.resolve_revision ~cache_dir "acme/tiny"));
  curl_never_ran log

let empty_revision () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  raises_match
    (fun e -> Exn.invalid_arg e)
    (fun () -> Hf.download_file ~cache_dir ~revision:"" ~file:"f" "acme/tiny");
  raises_match
    (fun e -> Exn.invalid_arg e)
    (fun () -> Hf.resolve_revision ~cache_dir ~revision:"" "acme/tiny");
  curl_never_ran log

(* Offline, a name with no ref reads the directory kept under it. Online the
   name stands for its ref's commit, offline too from then on, and the directory
   is left as it was. *)
let kept_under_name () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  let kept = path [ cache_dir; "acme-tiny"; "main"; "f.json" ] in
  mkdir_p (Filename.dirname kept);
  write kept "{}";
  equal ~msg:"offline, no ref" string kept
    (Hf.download_file ~cache_dir ~offline:true ~file:"f.json" "acme/tiny");
  raises (Failure "Not cached (offline): acme/tiny/g.json") (fun () ->
      ignore
        (Hf.download_file ~cache_dir ~offline:true ~file:"g.json" "acme/tiny"));
  curl_never_ran log;
  let at_commit = Hf.cache_path ~cache_dir ~commit ~file:"f.json" "acme/tiny" in
  equal ~msg:"online" string at_commit
    (Hf.download_file ~cache_dir ~file:"f.json" "acme/tiny");
  equal ~msg:"offline, with a ref" string at_commit
    (Hf.download_file ~cache_dir ~offline:true ~file:"f.json" "acme/tiny");
  equal ~msg:"fetched" (list string)
    [ api "main"; resolve commit "f.json" ]
    (fetched log);
  equal ~msg:"the name's directory" (list string) [ "f.json" ]
    (listing (Filename.dirname kept))

(* curl reads ~/.curlrc before its arguments unless [-q] comes first (man curl,
   [-q]); an option there, such as [--location-trusted], would act on the
   download. *)
let reads_no_curlrc () =
  let log = curl_stand_in () in
  ignore
    (Hf.download_file ~token:"t0k" ~cache_dir:(temp_dir ()) ~file:"f.json"
       "acme/tiny");
  equal ~msg:"curl's first argument" (option string) (Some "-q")
    (Option.bind (ran log) (function a :: _ -> Some a | [] -> None))

(* FIPS 180-2, appendix B, and the digest of no bytes. The 56-byte message pads
   into a second block. *)
let digests =
  [
    ( "abc",
      lazy "abc",
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" );
    ( "two blocks",
      lazy "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
      "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1" );
    ( "a million a",
      lazy (String.make 1_000_000 'a'),
      "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0" );
    ( "no bytes",
      lazy "",
      "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" );
  ]

(* A file to fetch by a [file://] URL ending in [suffix], which curl does not
   read. *)
let source ?(suffix = "?sig=x") bytes =
  let src = Filename.concat (temp_dir ()) "m.bin" in
  write src bytes;
  "file://" ^ src ^ suffix

let keeps_by_digest (_, bytes, sha256) =
  let bytes = Lazy.force bytes in
  ignore (curl_stand_in ());
  let cache_dir = temp_dir () in
  let local = Hf.download_url ~cache_dir ~sha256 (source bytes) in
  equal ~msg:"path" string (path [ cache_dir; sha256; "m.bin" ]) local;
  equal ~msg:"bytes" string bytes (read local)

let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

let refuses_another_digest () =
  ignore (curl_stand_in ());
  let cache_dir = temp_dir () in
  let want = String.make 64 '0' in
  raises_match
    (function
      | Failure m ->
          let has sub = Exn.failure ~sub (Failure m) in
          has abc && has want
      | _ -> false)
    (fun () -> Hf.download_url ~cache_dir ~sha256:want (source "abc"));
  equal ~msg:"the digest's directory" (list string) []
    (listing (Filename.concat cache_dir want))

let lowercase_name () =
  ignore (curl_stand_in ());
  let cache_dir = temp_dir () in
  equal string
    (path [ cache_dir; abc; "m.bin" ])
    (Hf.download_url ~cache_dir
       ~sha256:(String.uppercase_ascii abc)
       (source "abc"))

let names_by_last_segment suffix =
  ignore (curl_stand_in ());
  let cache_dir = temp_dir () in
  equal string
    (path [ cache_dir; abc; "m.bin" ])
    (Hf.download_url ~cache_dir ~sha256:abc (source ~suffix "abc"))

(* The cached file's bytes have another digest than its name: a call that read
   it again would refuse it. *)
let url_served_cached () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  let local = path [ cache_dir; abc; "f.pt" ] in
  mkdir_p (Filename.dirname local);
  write local "not abc";
  let url = "https://example.com/weights/f.pt" in
  equal ~msg:"online" string local (Hf.download_url ~cache_dir ~sha256:abc url);
  equal ~msg:"offline" string local
    (Hf.download_url ~cache_dir ~offline:true ~sha256:abc url);
  curl_never_ran log

(* As for download_file: a [Failure] with curl never run is the offline
   refusal. *)
let url_offline_miss () =
  let log = curl_stand_in () in
  let url = "https://example.com/f.pt" in
  raises_match
    (fun e -> Exn.failure e)
    (fun () ->
      Hf.download_url ~cache_dir:(temp_dir ()) ~offline:true ~sha256:abc url);
  curl_never_ran log

let url_cache_default (_, root) =
  let log = curl_stand_in () in
  let local = path [ cache_root root; "sha256"; abc; "f.pt" ] in
  mkdir_p (Filename.dirname local);
  write local "abc";
  equal string local
    (Hf.download_url ~offline:true ~sha256:abc "https://example.com/f.pt");
  curl_never_ran log

let invalid_url_arguments =
  let sha256 = String.make 64 'a' in
  [
    ("a digest of 3 digits", "abc", "https://example.com/f");
    ("a digest with a g", String.make 63 'a' ^ "g", "https://example.com/f");
    ("no path", sha256, "https://example.com");
    ("an empty name", sha256, "https://example.com/");
    ("an empty name before a query", sha256, "https://example.com/a/?q=1");
    ("a backslash", sha256, "https://example.com/a%5C..\\..\\x");
  ]

(* Loading models *)

let parses_config () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  ignore
    (seed ~cache_dir ~repo_id:"acme/tiny" ~file:"config.json" (fun p ->
         write p {|{"n_layer": 2}|}));
  let n_layer =
    match Hf.load_config ~cache_dir ~offline:true "acme/tiny" with
    | Jsont.Object (mems, _) -> (
        match Jsont.Json.find_mem "n_layer" mems with
        | Some (_, Jsont.Number (n, _)) -> Some n
        | _ -> None)
    | _ -> None
  in
  equal (option float_exact) (Some 2.) n_layer;
  curl_never_ran log

let config_parse_error () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  ignore
    (seed ~cache_dir ~repo_id:"acme/tiny" ~file:"config.json" (fun p ->
         write p {|{"n_layer": |}));
  raises_match
    (fun e -> Exn.failure e)
    (fun () -> Hf.load_config ~cache_dir ~offline:true "acme/tiny");
  curl_never_ran log

let single_file () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  ignore
    (seed ~cache_dir ~repo_id:"acme/tiny" ~file:"model.safetensors"
       (safetensors [ ("w", [| 1.; 2. |]); ("b", [| 3. |]) ]));
  let weights = Hf.load_safetensors ~cache_dir ~offline:true "acme/tiny" in
  equal ~msg:"names" (list string) [ "b"; "w" ] (Archive.names weights);
  equal ~msg:"w" (array float_exact) [| 1.; 2. |] (entry "w" weights);
  equal ~msg:"b" (array float_exact) [| 3. |] (entry "b" weights);
  curl_never_ran log

(* A repository cached as one file is loaded without asking the Hub whether it
   has a shard index. *)
let single_file_stays_local () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  ignore
    (seed ~cache_dir ~repo_id:"acme/tiny" ~file:"model.safetensors"
       (safetensors [ ("w", [| 1.; 2. |]) ]));
  let weights = Hf.load_safetensors ~cache_dir "acme/tiny" in
  equal ~msg:"w" (array float_exact) [| 1.; 2. |] (entry "w" weights);
  curl_never_ran log

let index weight_map p =
  write p
    (Printf.sprintf {|{"metadata": {}, "weight_map": {%s}}|}
       (String.concat ", "
          (List.map
             (fun (name, shard) -> Printf.sprintf "%S: %S" name shard)
             weight_map)))

let sharded_repo ~weight_map shards =
  let cache_dir = temp_dir () in
  let repo_id = "acme/sharded" in
  ignore
    (seed ~cache_dir ~repo_id ~file:"model.safetensors.index.json"
       (index weight_map));
  List.iter
    (fun (file, entries) ->
      ignore (seed ~cache_dir ~repo_id ~file (safetensors entries)))
    shards;
  fun () -> Hf.load_safetensors ~cache_dir ~offline:true repo_id

let sharded () =
  let log = curl_stand_in () in
  let load =
    sharded_repo
      ~weight_map:
        [
          ("a", "model-00001.safetensors");
          ("b", "model-00002.safetensors");
          ("c", "model-00001.safetensors");
        ]
      [
        ( "model-00001.safetensors",
          [ ("a", [| 1. |]); ("c", [| 3. |]); ("unlisted", [| 9. |]) ] );
        ("model-00002.safetensors", [ ("b", [| 2. |]) ]);
      ]
  in
  let weights = load () in
  equal ~msg:"names" (list string) [ "a"; "b"; "c" ] (Archive.names weights);
  List.iter
    (fun (name, v) ->
      equal ~msg:name (array float_exact) [| v |] (entry name weights))
    [ ("a", 1.); ("b", 2.); ("c", 3.) ];
  curl_never_ran log

let load_refusals =
  [
    ( "a tensor its shard lacks",
      fun () ->
        sharded_repo
          ~weight_map:
            [
              ("a", "model-00001.safetensors"); ("b", "model-00001.safetensors");
            ]
          [ ("model-00001.safetensors", [ ("a", [| 1. |]) ]) ]
          () );
    ( "a tensor named twice",
      fun () ->
        sharded_repo
          ~weight_map:
            [
              ("a", "model-00001.safetensors"); ("a", "model-00002.safetensors");
            ]
          [
            ("model-00001.safetensors", [ ("a", [| 1. |]) ]);
            ("model-00002.safetensors", [ ("a", [| 2. |]) ]);
          ]
          () );
    ( "neither an index nor model.safetensors",
      fun () ->
        Hf.load_safetensors ~cache_dir:(temp_dir ()) ~offline:true "acme/empty"
    );
  ]

(* Shard names that are no plain file name: the JSON string an index holds, and
   the name it spells. *)
let bad_shards =
  [
    ("the parent directory", {|..|}, "..");
    ( "a file beside the cache",
      {|../outside.safetensors|},
      "../outside.safetensors" );
    ( "a file of a subdirectory",
      {|sub/model.safetensors|},
      "sub/model.safetensors" );
    ("an absolute path", {|/model.safetensors|}, "/model.safetensors");
    ("a backslash", {|..\\outside.safetensors|}, "..\\outside.safetensors");
    ("the directory itself", {|.|}, ".");
    ("an empty name", {||}, "");
    ("a NUL", {|model\u0000.safetensors|}, "model\000.safetensors");
  ]

(* [call ~cache_dir repo] refuses the index before it fetches a shard. *)
let refuses_shard call (_, json, shard) =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  let index =
    seed ~cache_dir ~repo_id:"acme/sharded" ~file:"model.safetensors.index.json"
      (fun p -> write p (Printf.sprintf {|{"weight_map": {"a": "%s"}}|} json))
  in
  raises
    (Failure
       (Printf.sprintf "%s: the shard %S of \"a\" is not a plain file name"
          index shard))
    (fun () -> ignore (call ~cache_dir "acme/sharded"));
  curl_never_ran log;
  equal ~msg:"the cache" (list string)
    [ "model.safetensors.index.json" ]
    (listing (path [ cache_dir; "acme-sharded"; commit ]));
  equal ~msg:"beside the commit" (list string) [ commit; "refs" ]
    (listing (path [ cache_dir; "acme-sharded" ]))

(* safetensors_files *)

let files_sharded () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  ignore
    (seed ~cache_dir ~repo_id:"acme/sharded"
       ~file:"model.safetensors.index.json"
       (index
          [
            ("a", "model-00002.safetensors");
            ("b", "model-00001.safetensors");
            ("c", "model-00002.safetensors");
          ]));
  equal (list string)
    [ "model-00001.safetensors"; "model-00002.safetensors" ]
    (Hf.safetensors_files ~cache_dir "acme/sharded");
  curl_never_ran log

let files_single_stays_local () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  ignore
    (seed ~cache_dir ~repo_id:"acme/tiny" ~file:"model.safetensors"
       (safetensors [ ("w", [| 1. |]) ]));
  equal (list string) [ "model.safetensors" ]
    (Hf.safetensors_files ~cache_dir "acme/tiny");
  curl_never_ran log

let files_nothing_cached () =
  let log = curl_stand_in () in
  equal (list string) [ "model.safetensors" ]
    (Hf.safetensors_files ~cache_dir:(temp_dir ()) ~offline:true
       ~revision:commit "acme/empty");
  curl_never_ran log

(* The SafeTensors readers, each reading [acme/tiny] offline at ["main"]. *)
let offline_readers =
  [
    ( "safetensors_files",
      fun cache_dir ->
        ignore (Hf.safetensors_files ~cache_dir ~offline:true "acme/tiny") );
    ( "load_safetensors",
      fun cache_dir ->
        ignore (Hf.load_safetensors ~cache_dir ~offline:true "acme/tiny") );
  ]

(* Offline, a name with no ref stands for no known commit, though a commit's
   files are cached. *)
let unresolved_reader (_, read) =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  let file =
    Hf.cache_path ~cache_dir ~commit ~file:"model.safetensors" "acme/tiny"
  in
  mkdir_p (Filename.dirname file);
  safetensors [ ("w", [| 1. |]) ] file;
  raises (Failure "Not cached (offline): the commit of acme/tiny at main")
    (fun () -> read cache_dir);
  curl_never_ran log

(* The stand-in fails as curl does on a 404 for a URL that holds "missing", and
   answers the API with the commit. *)
let files_no_index () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  equal (list string) [ "model.safetensors" ]
    (Hf.safetensors_files ~cache_dir "acme/missing");
  equal ~msg:"what curl was asked for" (list string)
    [
      "https://huggingface.co/api/models/acme/missing/revision/main";
      "https://huggingface.co/acme/missing/resolve/" ^ commit
      ^ "/model.safetensors.index.json";
    ]
    (fetched log);
  equal ~msg:"files cached" (list string) []
    (listing (path [ cache_dir; "acme-missing"; commit ]))

let files_refusals =
  [
    ("an index that is not JSON", {|{"weight_map": |});
    ("an index that is no object", {|[]|});
    ("no weight_map", {|{"metadata": {}}|});
    ("a weight_map that is no object", {|{"weight_map": []}|});
    ("a shard that is no name", {|{"weight_map": {"a": 1}}|});
    ("an empty weight_map", {|{"weight_map": {}}|});
  ]

(* local_safetensors_files *)

let index_file = "model.safetensors.index.json"

let local_sharded () =
  let dir = temp_dir () in
  index
    [
      ("a", "model-00002.safetensors");
      ("b", "model-00001.safetensors");
      ("c", "model-00002.safetensors");
    ]
    (Filename.concat dir index_file);
  safetensors
    [ ("b", [| 1. |]) ]
    (Filename.concat dir "model-00001.safetensors");
  safetensors
    [ ("a", [| 2. |]); ("c", [| 3. |]) ]
    (Filename.concat dir "model-00002.safetensors");
  (* A file the index does not name is not the checkpoint's. *)
  safetensors [ ("d", [| 4. |]) ] (Filename.concat dir "model.safetensors");
  equal (list string)
    [
      Filename.concat dir "model-00001.safetensors";
      Filename.concat dir "model-00002.safetensors";
    ]
    (Hf.local_safetensors_files dir)

let local_single () =
  let dir = temp_dir () in
  safetensors [ ("w", [| 1. |]) ] (Filename.concat dir "model.safetensors");
  equal (list string)
    [ Filename.concat dir "model.safetensors" ]
    (Hf.local_safetensors_files dir)

let local_missing =
  cases
    "raises Failure naming a file of the checkpoint that the directory lacks"
    ~id:fst
    [
      ( "a shard",
        fun dir ->
          index
            [
              ("a", "model-00001.safetensors"); ("b", "model-00002.safetensors");
            ]
            (Filename.concat dir index_file);
          safetensors
            [ ("a", [| 1. |]) ]
            (Filename.concat dir "model-00001.safetensors");
          "model-00002.safetensors" );
      ("model.safetensors without an index", fun _ -> "model.safetensors");
    ]
    (fun (_, make) ->
      let dir = temp_dir () in
      let lacks = Filename.concat dir (make dir) in
      raises
        (Failure (lacks ^ ": no such file of the checkpoint"))
        (fun () -> Hf.local_safetensors_files dir))

(* rope_parameters *)

let json s =
  Result.fold ~ok:Fun.id ~error:failwith
    (Jsont_bytesrw.decode_string Jsont.json s)

(* An object's members in name order, each value as JSON text. *)
let members = function
  | Jsont.Object (mems, _) ->
      List.sort compare
        (List.map
           (fun ((n, _), v) ->
             ( n,
               Result.fold ~ok:Fun.id ~error:failwith
                 (Jsont_bytesrw.encode_string Jsont.json v) ))
           mems)
  | _ -> failwith "not an object"

let context = {|"max_position_embeddings": 128|}

(* Each config, which holds max_position_embeddings 128 too, and the
   rope_parameters transformers 5.25.1's LlamaConfig.from_dict gives it, less
   the theta 10000 it takes from the class's default where the config has
   none. *)
let rope_rows =
  [
    ( "the older layout",
      {|{"rope_theta": 500000, "rope_scaling": {"rope_type": "llama3",
         "factor": 8, "low_freq_factor": 1, "high_freq_factor": 4}}|},
      {|{"rope_type": "llama3", "factor": 8, "low_freq_factor": 1,
         "high_freq_factor": 4, "rope_theta": 500000,
         "original_max_position_embeddings": 128}|}
    );
    ("neither group", "{}", {|{"rope_type": "default"}|});
    ( "type for rope_type",
      {|{"rope_scaling": {"type": "linear", "factor": 2}}|},
      {|{"type": "linear", "factor": 2, "rope_type": "linear"}|} );
    ( "an empty rope_scaling",
      {|{"rope_scaling": {}, "rope_parameters": {"rope_type": "default",
         "rope_theta": 500}}|},
      {|{"rope_type": "default", "rope_theta": 500}|} );
    ( "rope_scaling over rope_parameters",
      {|{"rope_theta": 10000, "rope_scaling": {"rope_type": "yarn",
         "factor": 4, "original_max_position_embeddings": 64},
         "rope_parameters": {"rope_type": "default", "rope_theta": 500}}|},
      {|{"rope_type": "yarn", "factor": 4,
         "original_max_position_embeddings": 64, "rope_theta": 10000}|}
    );
    ( "the group's theta over the top level's",
      {|{"rope_theta": 1, "rope_parameters": {"rope_theta": 2}}|},
      {|{"rope_theta": 2, "rope_type": "default"}|} );
    ( "partial_rotary_factor from the top level",
      {|{"partial_rotary_factor": 0.5, "rope_parameters": {"rope_type":
         "default", "rope_theta": 500}}|},
      {|{"rope_type": "default", "rope_theta": 500,
         "partial_rotary_factor": 0.5}|}
    );
    ( "the group's partial_rotary_factor over the top level's",
      {|{"partial_rotary_factor": 0.5, "rope_parameters": {"rope_type":
         "default", "rope_theta": 500, "partial_rotary_factor": 0.25}}|},
      {|{"rope_type": "default", "rope_theta": 500,
         "partial_rotary_factor": 0.25}|}
    );
  ]

(* The config's text with [context] added inside its outer braces. *)
let with_context s =
  let i = String.index s '{' in
  let rest = String.sub s (i + 1) (String.length s - i - 1) in
  let sep = if String.trim rest = "}" then "" else ", " in
  "{" ^ context ^ sep ^ rest

let test_rope_parameters =
  cases
    ~id:(fun (name, _, _) -> name)
    "rope_parameters reads either layout as transformers does" rope_rows
    (fun (_, config, expected) ->
      equal
        (list (pair string string))
        (members (json expected))
        (members (Hf.rope_parameters (json (with_context config)))))

(* Configs whose reading depends on their class: Gemma 3's nests a group per
   layer type, and Phi-3's reads a top-level original context that Llama's
   ignores. *)
let rope_parameters_refuses =
  cases
    ~id:(fun (name, _, _) -> name)
    "rope_parameters raises Failure on what it does not read"
    [
      ( "a group that is not an object",
        {|{"rope_parameters": 500}|},
        "config.json: rope_parameters is not an object" );
      ( "a group per layer type",
        {|{"rope_parameters": {"full_attention": {"rope_type": "default"},
           "sliding_attention": {"rope_type": "default"}}}|},
        "config.json: rope_parameters.full_attention: a schedule per layer \
         type, not read" );
      ( "a top-level original context beside a group without one",
        {|{"original_max_position_embeddings": 64, "rope_scaling":
           {"rope_type": "llama3", "factor": 8, "low_freq_factor": 1,
           "high_freq_factor": 4}}|},
        "config.json: rope_scaling: original_max_position_embeddings at the \
         top level, which its class decides" );
    ]
    (fun (_, config, message) ->
      raises (Failure message) (fun () ->
          Hf.rope_parameters (json (with_context config))))

(* GGUF files *)

let gguf_at path kvs arrays =
  write path (Gguf_file.file kvs arrays);
  Nx_io_unix.load path Nx_io.Gguf.decode |> Result.error_to_failure

let gguf kvs arrays =
  gguf_at (Filename.concat (temp_dir ()) "w.gguf") kvs arrays

(* An array's bits, as bytes: NaN payloads and signed zeros included. *)
let bits x = Nx.to_array (Nx.bitcast Nx.uint8 x)
let bytes_of x = String.of_seq (Seq.map Char.chr (Array.to_seq (bits x)))

let uint8_of s =
  Nx.create Nx.uint8
    [| String.length s |]
    (Array.init (String.length s) (fun i -> Char.code s.[i]))

type float_type =
  | Float_type : string * int * (float, 'b) Nx.dtype -> float_type

type asked = Asked : (float, 'b) Nx.dtype -> asked

(* GGUF's float types by their tags in ggml's [ggml_type]. *)
let float_types =
  [
    Float_type ("F32", 0, Nx.float32);
    Float_type ("F16", 1, Nx.float16);
    Float_type ("BF16", 30, Nx.bfloat16);
    Float_type ("F64", 28, Nx.float64);
  ]

let float_dtypes =
  [ Asked Nx.float32; Asked Nx.float16; Asked Nx.bfloat16; Asked Nx.float64 ]

(* Values that a cast rounds, overflows or keeps apart. *)
let awkward =
  [|
    Float.nan;
    -0.;
    0.;
    Float.infinity;
    Float.neg_infinity;
    1.;
    -2.5;
    65504.;
    65520.;
    1e-8;
    Float.pi;
    1e300;
  |]

(* At its own dtype a float array is the array. At another it is a matrix of the
   array as stored, whose values are the array's cast, and an F64 array raises
   there. *)
let reads_float_type (Float_type (name, tag, stored), Asked dt) =
  let x = Nx.cast stored (Nx.create Nx.float64 [| 3; 4 |] awkward) in
  let g = gguf [] [ ("w", tag, [| 4; 3 |], bytes_of x) ] in
  let own = Nx.Dtype.equal stored dt in
  if name = "F64" && not own then
    raises
      (Failure
         (Printf.sprintf
            "Kaun_hf.gguf_weight: w: an F64 array, which float32 does not hold \
             exactly; cast it to %s with Nx_io.Archive.float"
            (Nx.Dtype.name dt)))
      (fun () -> Hf.gguf_weight dt "w" g)
  else
    let w = Hf.gguf_weight dt "w" g in
    equal ~msg:"shape" (array int) [| 3; 4 |] (Nx.shape w);
    equal ~msg:"dtype" string (Nx.Dtype.name dt) (Nx.Dtype.name (Nx.dtype w));
    match Nx_quant.find w with
    | None ->
        equal ~msg:"an array at its own dtype" bool true own;
        equal ~msg:"bits" (array int) (bits x) (bits w)
    | Some (Float { values }) ->
        equal ~msg:"a matrix at another dtype" bool false own;
        equal ~msg:"its values as stored" (array int) (bits x) (bits values);
        equal ~msg:"their values at its dtype" (array int)
          (bits (Nx.cast dt x))
          (bits (Nx_quant.dequant dt (Nx_quant.float values)))
    | Some _ -> fail "a packed matrix of a float array"

(* The block formats nx.quant holds: name, tag, values and bytes a block, and
   Nx_quant's constructor. *)
let formats =
  [
    ("Q8_0", 8, 32, 34, Nx_quant.q8_0);
    ("Q4_K", 12, 256, 144, Nx_quant.q4_k);
    ("Q6_K", 14, 256, 210, Nx_quant.q6_k);
    ("IQ4_NL", 20, 32, 18, Nx_quant.iq4_nl);
    ("MXFP4", 39, 32, 17, Nx_quant.mxfp4_blocks);
  ]

let case : Nx.host Nx_quant.t -> string * Nx.host Nx.uint8_t = function
  | Q8_0 { blocks } -> ("Q8_0", blocks)
  | Q4_K { blocks } -> ("Q4_K", blocks)
  | Q6_K { blocks } -> ("Q6_K", blocks)
  | Iq4_nl { blocks } -> ("IQ4_NL", blocks)
  | Mxfp4_blocks { blocks } -> ("MXFP4", blocks)
  | Mxfp4 _ -> ("MXFP4 with its scales apart", Nx.zeros Nx.uint8 [| 0 |])
  | Float _ -> ("a float weight", Nx.zeros Nx.uint8 [| 0 |])

(* Any bytes are blocks: scales that are infinite or NaN included. *)
let reads_format ((format, tag, values, block, quant), Asked dt) =
  let n = 3 and b = 2 in
  let st = Random.State.make [| tag |] in
  let data =
    String.init (n * b * block) (fun _ -> Char.chr (Random.State.int st 256))
  in
  let g = gguf [] [ ("w", tag, [| b * values; n |], data) ] in
  let m = Hf.gguf_weight dt "w" g in
  equal ~msg:"shape" (array int) [| n; b * values |] (Nx.shape m);
  equal ~msg:"dtype" string (Nx.Dtype.name dt) (Nx.Dtype.name (Nx.dtype m));
  let case, blocks =
    case (require_some ~msg:"a packed matrix" (Nx_quant.find m))
  in
  equal ~msg:"case" string format case;
  equal ~msg:"blocks' shape" (array int) [| n; b * block |] (Nx.shape blocks);
  equal ~msg:"blocks" (array int) (bits (uint8_of data)) (bits blocks);
  let rows = Nx.create Nx.int64 [| n |] (Array.init n Int64.of_int) in
  let expected =
    Nx_quant.dequant dt (quant (Nx.reshape [| n; b * block |] (uint8_of data)))
  in
  equal ~msg:"its rows read" (array int) (bits expected)
    (bits (Nx.take ~axis:0 rows m))

(* The file lists a matrix of 2 rows of 3 values as [3; 2], its first dimension
   varying fastest: the values run along a row. *)
let reversed_dims () =
  let values = [| 0.; 1.; 2.; 3.; 4.; 5. |] in
  let x = Nx.create Nx.float32 [| 6 |] values in
  let q = String.make (3 * 68) '\000' in
  let g =
    gguf [] [ ("f", 0, [| 3; 2 |], bytes_of x); ("q", 8, [| 64; 3 |], q) ]
  in
  let f = Hf.gguf_weight Nx.float32 "f" g in
  equal ~msg:"a float array's shape" (array int) [| 2; 3 |] (Nx.shape f);
  equal ~msg:"its values" (array float_exact) values (Nx.to_array f);
  equal ~msg:"its element [1; 0]" float_exact 3. (Nx.item [ 1; 0 ] f);
  let q = Hf.gguf_weight Nx.float32 "q" g in
  equal ~msg:"a Q8_0 matrix's shape" (array int) [| 3; 64 |] (Nx.shape q);
  let _, blocks = case (require_some (Nx_quant.find q)) in
  equal ~msg:"its blocks' shape" (array int) [| 3; 68 |] (Nx.shape blocks)

(* Types no weight holds: name, tag, values and bytes a block. *)
let unknown_types =
  [
    ("Q4_0", 2, 32, 18);
    ("Q5_K", 13, 256, 176);
    ("IQ4_XS", 23, 256, 136);
    ("TQ2_0", 35, 256, 66);
    ("I8", 24, 1, 1);
    ("I32", 26, 1, 4);
  ]

let refuses_type (name, tag, values, block) =
  let g =
    gguf []
      [
        ("w", tag, [| 256; 2 |], String.make (2 * 256 / values * block) '\000');
      ]
  in
  raises
    (Failure
       (Printf.sprintf
          "Kaun_hf.gguf_weight: w: type %s, neither a float type nor a block \
           format of Nx_quant"
          name))
    (fun () -> Hf.gguf_weight Nx.float32 "w" g)

let weight_refusals =
  let g =
    lazy
      (gguf []
         [
           ("f", 0, [| 2; 3 |], String.make 24 '\000');
           ("v", 8, [| 64 |], String.make 68 '\000');
           ("u", 1, [| 4 |], String.make 8 '\000');
         ])
  in
  [
    ( "a name the file lacks",
      "Nx_io.Gguf.info: x: no tensor in the file",
      fun () -> Hf.gguf_weight Nx.float32 "x" (Lazy.force g) );
    ( "another shape",
      "Kaun_hf.gguf_weight: f: shape [3; 2] in the file, [2; 3] asked for",
      fun () -> Hf.gguf_weight ~shape:[| 2; 3 |] Nx.float32 "f" (Lazy.force g)
    );
    ( "a packed vector",
      "Kaun_hf.gguf_weight: v: a Q8_0 array of shape [64], where a packed \
       matrix has 2 axes or more",
      fun () -> Hf.gguf_weight Nx.float32 "v" (Lazy.force g) );
    ( "a float vector at another dtype",
      "Kaun_hf.gguf_weight: u: type F16 at shape [4], held at float32 only as \
       a matrix of 2 axes or more; cast it with Nx_io.Archive.float",
      fun () -> Hf.gguf_weight Nx.float32 "u" (Lazy.force g) );
  ]

let float8_refused () =
  let g = gguf [] [ ("f", 0, [| 2 |], String.make 8 '\000') ] in
  raises_match
    (Exn.invalid_arg ~sub:"is not float16, bfloat16, float32 or float64")
    (fun () -> Hf.gguf_weight Nx.float8_e4m3fn "f" g)

(* A float vector's array, its file dimensions [[| n |]]. *)
let vector name xs =
  let x = Nx.create Nx.float32 [| Array.length xs |] xs in
  (name, 0, [| Array.length xs |], bytes_of x)

let parts_dir = "Q4_K_M"
let part_name i = Printf.sprintf "%s/m-%05d-of-00003.gguf" parts_dir i

(* Part 0's key-values, which the file joined keeps. *)
let part0_kvs =
  Nx_io.Gguf.
    [
      ("general.architecture", String "llama");
      ("split.no", Uint16 0);
      ("split.count", Uint16 3);
      ("split.tensors.count", Int32 3);
    ]

(* The bytes of part [i] of a file split in three, its one array named "a", "b"
   or "c". *)
let part_bytes i =
  let kvs =
    if i = 1 then part0_kvs
    else Nx_io.Gguf.[ ("split.no", Uint16 (i - 1)); ("split.count", Uint16 3) ]
  in
  Gguf_file.file kvs
    [
      vector
        (List.nth [ "a"; "b"; "c" ] (i - 1))
        [| Float.of_int (i - 1); 0.5 |];
    ]

(* Seeds the parts of a file split in three, but those [absent], and is the
   cache. *)
let seed_parts ?(absent = []) () =
  let cache_dir = temp_dir () in
  List.iter
    (fun i ->
      if not (List.mem i absent) then
        ignore
          (seed ~cache_dir ~repo_id:"acme/m" ~file:(part_name i) (fun p ->
               write p (part_bytes i))))
    [ 1; 2; 3 ];
  cache_dir

(* A load resolves its revision once: a ref that moves while a part is fetched
   moves none of the parts after it. *)
let parts_one_commit () =
  let cache_dir = seed_parts ~absent:[ 2 ] () in
  let part2 = Filename.concat (temp_dir ()) "part2" in
  write part2 (part_bytes 2);
  let ref = ref_file ~cache_dir ~repo_id:"acme/m" "main" in
  let log =
    curl_stand_in
      ~hook:
        [
          Printf.sprintf
            "case \"$url\" in */%s) printf %s > %s; exec cat %s ;; esac"
            (part_name 2) other_commit (Filename.quote ref)
            (Filename.quote part2);
        ]
      ()
  in
  let g = Hf.load_gguf ~cache_dir ~file:(part_name 1) "acme/m" in
  equal ~msg:"arrays" (list string) [ "a"; "b"; "c" ]
    (Nx_io.Archive.names (Nx_io.Gguf.tensors g));
  equal ~msg:"fetched" (list string)
    [
      Printf.sprintf "https://huggingface.co/acme/m/resolve/%s/%s" commit
        (part_name 2);
    ]
    (fetched log)

let joins_parts i =
  let log = curl_stand_in () in
  let cache_dir = seed_parts () in
  let g = Hf.load_gguf ~cache_dir ~file:(part_name i) "acme/m" in
  equal ~msg:"arrays" (list string) [ "a"; "b"; "c" ]
    (Nx_io.Archive.names (Nx_io.Gguf.tensors g));
  equal ~msg:"key-values" (list string) (List.map fst part0_kvs)
    (List.map fst (Nx_io.Gguf.metadata g));
  equal ~msg:"the third part's array" (array float_exact) [| 2.; 0.5 |]
    (Nx.to_array (Hf.gguf_weight Nx.float32 "c" g));
  curl_never_ran log

let loads_whole () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  ignore
    (seed ~cache_dir ~repo_id:"acme/m" ~file:"m.gguf" (fun p ->
         write p (Gguf_file.file [] [ vector "w" [| 1.; 2. |] ])));
  let g = Hf.load_gguf ~cache_dir ~file:"m.gguf" "acme/m" in
  equal (array float_exact) [| 1.; 2. |]
    (Nx.to_array (Hf.gguf_weight Nx.float32 "w" g));
  curl_never_ran log

let absent_part () =
  let log = curl_stand_in () in
  let cache_dir = seed_parts ~absent:[ 2 ] () in
  raises
    (Failure ("Not cached (offline): acme/m/" ^ part_name 2))
    (fun () ->
      Hf.load_gguf ~cache_dir ~offline:true ~file:(part_name 1) "acme/m");
  curl_never_ran log

(* Part 0 cached under a name that is not its part's. *)
let misnamed_part () =
  let log = curl_stand_in () in
  let cache_dir = temp_dir () in
  ignore
    (seed ~cache_dir ~repo_id:"acme/m" ~file:"m.gguf" (fun p ->
         write p (Gguf_file.file part0_kvs [ vector "a" [| 1. |] ])));
  raises_match (Exn.failure ~sub:"m.gguf") (fun () ->
      Hf.load_gguf ~cache_dir ~file:"m.gguf" "acme/m");
  curl_never_ran log

let () =
  exit
    (run "kaun hf"
       [
         group "download_file"
           [
             test "serves a cached file without the network" serves_cached;
             test "raises Failure offline on a file not cached" offline_miss;
             test "raises Failure without curl on the PATH" no_curl;
             test "renames a complete download into its cache path"
               renamed_into_place;
             test "leaves nothing of a failed download" failure_leaves_nothing;
             test "writes under a umask that denies the owner write" under_umask;
             cases "sends the token, else HF_TOKEN, as a bearer token"
               ~id:(fun (id, _, _) -> id)
               tokens sends_token;
             cases
               "raises on a token holding a CR, an LF or a NUL, or longer than \
                1001 bytes"
               ~id:fst
               [
                 ("a trailing LF", (Some "s3cret\n", None));
                 ("a trailing CRLF", (Some "s3cret\r\n", None));
                 ("an LF inside", (Some "s3c\nret", None));
                 ("a CR inside", (Some "s3c\rret", None));
                 ("a NUL", (Some "s3c\000ret", None));
                 ("HF_TOKEN with a trailing CRLF", (None, Some "s3cret\r\n"));
                 ("1002 bytes", (Some ("s3cret" ^ String.make 996 'a'), None));
               ]
               refuses_token;
             test "fetches a name's file from the commit the Hub names"
               fetches_revision;
             test "fetches a name's file once, asked for by its commit"
               name_then_commit;
             test "finds a commit's file under a name resolved to it"
               commit_then_name;
             test "finds a commit's file offline under a name resolved to it"
               offline_name;
             test "fetches a name's file from its ref's commit" ref_pins;
             test
               "reads a directory kept under a name offline while the name has \
                no ref"
               kept_under_name;
             test "raises Invalid_argument on an empty revision" empty_revision;
             test "runs curl reading no configuration file" reads_no_curlrc;
             test
               "raises Failure naming the URL when curl cannot be executed, \
                leaving no descriptor open"
               curl_not_executable;
             cases
               "raises Failure naming the URL on one holding a NUL, leaving \
                no descriptor open"
               ~id:(fun (id, _, _) -> id)
               nul_requests refuses_nul;
           ];
         group "resolve_revision"
           [
             cases "is a name's commit, asked for once and kept as its ref"
               ~id:snd
               [
                 ("main", "main");
                 ("refs/pr/1", "refs%2Fpr%2F1");
                 (".", "%2E");
                 ("..", "%2E.");
                 (".v1.0-_~% ?\000\255", "%2Ev1.0-_~%25%20%3F%00%FF");
               ]
               resolves_once;
             test "is a commit itself, with no request and no file"
               resolves_commit;
             prop "escapes the same bytes in the API URL and the offline ref"
               names escapes_name;
             test "keeps the first ref published for a name" first_ref_wins;
             test "raises Failure offline on a name with no ref"
               unresolved_offline;
             test "raises Failure naming the URL on an answer with no commit"
               no_commit;
             test "raises Failure naming a ref that holds no commit" bad_ref;
           ];
         group "download_url"
           [
             cases "keeps a file under its FIPS 180-4 digest"
               ~id:(fun (id, _, _) -> id)
               digests keeps_by_digest;
             test "names the file by the digest in lowercase" lowercase_name;
             cases
               "names the file by the URL's last segment before a query or \
                fragment"
               ~id:Fun.id
               [ "?sig=x"; "#f"; "?q=1#f" ]
               names_by_last_segment;
             test
               "refuses a file of another digest, naming both, and keeps \
                nothing"
               refuses_another_digest;
             test "serves a cached file without reading it or the network"
               url_served_cached;
             test "raises Failure offline on a file not cached" url_offline_miss;
             cases
               "defaults its cache to the sha256 directory of raven's cache \
                root"
               ~id:fst environments url_cache_default;
             cases
               "raises on a digest of other than 64 hexadecimal digits or a \
                URL naming no file"
               ~id:(fun (id, _, _) -> id)
               invalid_url_arguments
               (fun (_, sha256, url) ->
                 let log = curl_stand_in () in
                 raises_match
                   (fun e -> Exn.invalid_arg e)
                   (fun () ->
                     Hf.download_url ~cache_dir:(temp_dir ()) ~sha256 url);
                 curl_never_ran log);
           ];
         group "load_config"
           [
             test "parses config.json" parses_config;
             test "raises Failure on a JSON parse error" config_parse_error;
           ];
         group "rope_parameters"
           [ test_rope_parameters; rope_parameters_refuses ];
         group "load_safetensors"
           [
             test "loads the single model.safetensors" single_file;
             test "loads a cached single file without the network"
               single_file_stays_local;
             test "holds each tensor the index names, from its shard" sharded;
             cases "raises Failure on a broken repository" ~id:fst load_refusals
               (fun (_, load) ->
                 let log = curl_stand_in () in
                 raises_match (fun e -> Exn.failure e) load;
                 curl_never_ran log);
             cases
               "raises Failure on an index whose shard is no plain file name"
               ~id:(fun (id, _, _) -> id)
               bad_shards
               (refuses_shard (fun ~cache_dir r ->
                    Hf.load_safetensors ~cache_dir r));
           ];
         group "safetensors_files"
           [
             test "is the shards the index names, each once and sorted"
               files_sharded;
             test
               "is model.safetensors, cached without an index, with no request"
               files_single_stays_local;
             test "is model.safetensors offline with nothing cached"
               files_nothing_cached;
             cases "raises Failure offline on a name with no ref" ~id:fst
               offline_readers unresolved_reader;
             test "counts an index that cannot be fetched as none"
               files_no_index;
             cases
               "raises Failure on an index whose shard is no plain file name"
               ~id:(fun (id, _, _) -> id)
               bad_shards
               (refuses_shard (fun ~cache_dir r ->
                    Hf.safetensors_files ~cache_dir r));
             cases "raises Failure on a broken index" ~id:fst files_refusals
               (fun (_, text) ->
                 let log = curl_stand_in () in
                 let cache_dir = temp_dir () in
                 ignore
                   (seed ~cache_dir ~repo_id:"acme/sharded"
                      ~file:"model.safetensors.index.json" (fun p ->
                        write p text));
                 raises_match
                   (fun e -> Exn.failure e)
                   (fun () -> Hf.safetensors_files ~cache_dir "acme/sharded");
                 curl_never_ran log);
           ];
         group "local_safetensors_files"
           [
             test "is the paths of the shards the index names, sorted"
               local_sharded;
             test "is model.safetensors's path without an index" local_single;
             local_missing;
             cases
               "raises Failure on an index whose shard is no plain file name"
               ~id:(fun (id, _, _) -> id)
               bad_shards
               (fun (_, json, shard) ->
                 let dir = temp_dir () in
                 let index = Filename.concat dir index_file in
                 write index
                   (Printf.sprintf {|{"weight_map": {"a": "%s"}}|} json);
                 raises
                   (Failure
                      (Printf.sprintf
                         "%s: the shard %S of \"a\" is not a plain file name"
                         index shard))
                   (fun () -> Hf.local_safetensors_files dir));
             cases "raises Failure on a broken index" ~id:fst files_refusals
               (fun (_, text) ->
                 let dir = temp_dir () in
                 write (Filename.concat dir index_file) text;
                 raises_match
                   (fun e -> Exn.failure e)
                   (fun () -> Hf.local_safetensors_files dir));
           ];
         group "load_gguf"
           [
             test "loads a whole file from the cache without the network"
               loads_whole;
             cases "joins a file's three parts, named by any of them"
               ~id:string_of_int [ 1; 2; 3 ] joins_parts;
             test "raises Failure naming a part not cached, offline" absent_part;
             test "fetches every part at the commit the load resolved"
               parts_one_commit;
             test "raises Failure naming a part cached under another name"
               misnamed_part;
           ];
         group "gguf_weight"
           [
             cases "reads a float type as its array, cast to the dtype asked"
               ~id:(fun (Float_type (name, _, _), Asked dt) ->
                 name ^ " at " ^ Nx.Dtype.name dt)
               (List.concat_map
                  (fun t -> List.map (fun d -> (t, d)) float_dtypes)
                  float_types)
               reads_float_type;
             cases
               "reads a block format as the packed matrix of Nx_quant's weight \
                of its blocks"
               ~id:(fun ((name, _, _, _, _), Asked dt) ->
                 name ^ " at " ^ Nx.Dtype.name dt)
               (List.concat_map
                  (fun f ->
                    List.map
                      (fun d -> (f, d))
                      [ Asked Nx.float32; Asked Nx.bfloat16 ])
                  formats)
               reads_format;
             test "reads the file's dimensions reversed, the first fastest"
               reversed_dims;
             cases "raises Failure naming a type no weight holds"
               ~id:(fun (n, _, _, _) -> n)
               unknown_types refuses_type;
             cases "raises Failure naming the array"
               ~id:(fun (id, _, _) -> id)
               weight_refusals
               (fun (_, message, read) ->
                 raises (Failure message) (fun () -> ignore (read ())));
             test "raises Invalid_argument at a float8 dtype" float8_refused;
           ];
         group "cache_path"
           [
             test "is cache_dir/repo/commit/file, repo's slashes as dashes"
               cache_path_layout;
             test "is computed and touches nothing" touches_nothing;
             cases
               "defaults cache_dir to the huggingface directory of raven's \
                cache root"
               ~id:fst environments cache_path_default;
           ];
         group "clear_cache"
           [
             test "removes repo_id's files, or every repository's without it"
               clears;
           ];
       ])
