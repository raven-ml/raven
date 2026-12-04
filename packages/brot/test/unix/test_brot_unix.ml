(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Tokenizers and training text in files. A saved file holds what Brot gives for
   it; the text itself is tested through Brot in test_huggingface.ml. *)

open Windtrap

let write_file path contents =
  Out_channel.with_open_bin path (fun oc ->
      Out_channel.output_string oc contents)

let read_file path = In_channel.with_open_bin path In_channel.input_all

let file_of contents =
  let path = temp_file () in
  write_file path contents;
  path

let files folder = List.sort String.compare (Array.to_list (Sys.readdir folder))

(* The files of [folder], each with its contents. *)
let folder_files folder =
  List.map
    (fun name -> (name, read_file (Filename.concat folder name)))
    (files folder)

let ids t text = Brot.encode_ids t ~add_special_tokens:false text
let small () = Brot.bpe ~vocab:[ ("a", 0) ] ()

let bpe_model () =
  Brot.bpe
    ~vocab:[ ("<unk>", 0); ("a", 1); ("b", 2); ("c", 3); ("ab", 4); ("abc", 5) ]
    ~merges:[ ("a", "b"); ("ab", "c") ]
    ~unk_token:"<unk>" ()

let wordpiece_model () =
  Brot.wordpiece
    ~vocab:[ ("[UNK]", 0); ("hello", 1); ("world", 2); ("##s", 3) ]
    ()

(* from_file *)

let test_from_file () =
  let text = Brot.to_string (bpe_model ()) in
  let t =
    require_ok ~pp:Format.pp_print_string (Brot_unix.from_file (file_of text))
  in
  equal string text (Brot.to_string t)

(* JSON white space includes CR (RFC 8259, section 2). This fails only where a
   channel opened in text mode turns CRLF into LF, as on Windows, where the file
   reads as fewer characters than its length. *)
let test_crlf_file () =
  let lf =
    {|{"model":{"type":"WordLevel","vocab":{"a":0,"b":1},"unk_token":"a"},
"pre_tokenizer":{"type":"WhitespaceSplit"}}
|}
  in
  let crlf = String.concat "\r\n" (String.split_on_char '\n' lf) in
  let read text =
    require_ok ~pp:Format.pp_print_string (Brot_unix.from_file (file_of text))
  in
  equal (array int) (ids (read lf) "a b") (ids (read crlf) "a b")

let test_file_errors =
  cases "errors on a file it cannot read or parse" ~id:fst
    [
      ("a missing file", fun dir -> Filename.concat dir "missing.json");
      ("a directory", Fun.id);
      ( "an unclosed object",
        fun dir ->
          let path = Filename.concat dir "brace.json" in
          write_file path "{";
          path );
    ]
    (fun (_, path) ->
      is_error ~pp:Brot.pp (Brot_unix.from_file (path (temp_dir ()))))

(* from_model_file *)

let test_model_files_read_back =
  cases "reads back the files save_model_files writes" ~id:fst
    [
      ("bpe", (bpe_model, [ "abc"; "ab"; "cab"; "" ]));
      ("wordpiece", (wordpiece_model, [ "hello"; "worlds"; "xyz" ]));
    ]
    (fun (_, (make, texts)) ->
      let folder = temp_dir () in
      let read =
        match Brot_unix.save_model_files (make ()) ~folder with
        | [ vocab ] -> Brot_unix.from_model_file ~vocab ()
        | [ vocab; merges ] ->
            Brot_unix.from_model_file ~vocab ~merges ~unk_token:"<unk>" ()
        | files -> failf "%d files" (List.length files)
      in
      List.iter
        (fun text ->
          equal ~msg:text (array int) (ids (make ()) text) (ids read text))
        texts)

let test_model_file_unreadable () =
  let missing = Filename.concat (temp_dir ()) "missing.txt" in
  raises_match ~msg:"vocab.txt" Exn.sys_error (fun () ->
      Brot_unix.from_model_file ~vocab:missing ());
  raises_match ~msg:"merges.txt" Exn.sys_error (fun () ->
      Brot_unix.from_model_file ~vocab:(file_of {|{"a": 0}|}) ~merges:missing ())

(* save_pretrained *)

let test_saved () =
  let path = Filename.concat (temp_dir ()) "saved" in
  Brot_unix.save_pretrained (bpe_model ()) ~path;
  equal
    (list (pair string string))
    [ ("tokenizer.json", Brot.to_string (bpe_model ())) ]
    (folder_files path)

(* [old.json], a second name for [tokenizer.json] taken before the save, still
   reads the old text after it: the save wrote a new file and renamed it over
   the old one, so one that fails or is interrupted leaves the old file as it
   was. *)
let test_saved_replaced () =
  let path = temp_dir () in
  let file = Filename.concat path "tokenizer.json" in
  write_file file "old";
  Unix.link file (Filename.concat path "old.json");
  Brot_unix.save_pretrained (small ()) ~path;
  equal ~msg:"the replaced file" string "old"
    (read_file (Filename.concat path "old.json"));
  equal ~msg:"files" (list string) [ "old.json"; "tokenizer.json" ] (files path);
  equal ~msg:"tokenizer.json" string
    (Brot.to_string (small ()))
    (read_file file)

let test_saved_read_only () =
  let path = temp_dir () in
  let file = Filename.concat path "tokenizer.json" in
  write_file file "old";
  Unix.chmod file 0o444;
  raises_match (Exn.sys_error ~sub:"") (fun () ->
      Brot_unix.save_pretrained (small ()) ~path);
  equal ~msg:"tokenizer.json" string "old" (read_file file);
  equal ~msg:"files" (list string) [ "tokenizer.json" ] (files path)

let test_saved_keeps_permissions () =
  if Sys.win32 then skip ~reason:"Windows has no group or other permissions" ();
  let path = temp_dir () in
  let file = Filename.concat path "tokenizer.json" in
  write_file file "old";
  Unix.chmod file 0o640;
  Brot_unix.save_pretrained (small ()) ~path;
  equal int 0o640 (Unix.stat file).st_perm

(* A link's target gets the new text and the link stays a link. Making a
   symbolic link on Windows takes a privilege a test run may not hold. *)
let test_saved_through_link () =
  if Sys.win32 then skip ~reason:"symbolic links need a privilege" ();
  let path = temp_dir () in
  let target = Filename.concat (temp_dir ()) "real.json" in
  let file = Filename.concat path "tokenizer.json" in
  write_file target "old";
  Unix.symlink target file;
  Brot_unix.save_pretrained (small ()) ~path;
  equal ~msg:"a link" bool true ((Unix.lstat file).st_kind = Unix.S_LNK);
  equal ~msg:"its target" string (Brot.to_string (small ())) (read_file target)

let test_saved_onto_directory () =
  let path = temp_dir () in
  Sys.mkdir (Filename.concat path "tokenizer.json") 0o755;
  raises_match (Exn.sys_error ~sub:"") (fun () ->
      Brot_unix.save_pretrained (small ()) ~path);
  equal ~msg:"files" (list string) [ "tokenizer.json" ] (files path)

let test_unwritable_path () =
  let file = temp_file () in
  raises_match (Exn.sys_error ~sub:"") (fun () ->
      Brot_unix.save_pretrained (Brot.chars ())
        ~path:(Filename.concat file "saved"))

let test_saved_not_utf8 () =
  let path = Filename.concat (temp_dir ()) "saved" in
  raises_match Exn.invalid_arg (fun () ->
      Brot_unix.save_pretrained (Brot.bpe ~vocab:[ ("\xff", 0) ] ()) ~path);
  equal ~msg:"tokenizer.json written" bool false
    (Sys.file_exists (Filename.concat path "tokenizer.json"))

(* save_model_files *)

let test_model_files_saved =
  cases "saves model_files' texts under their names and returns their paths"
    ~id:(fun (name, _, prefix) ->
      match prefix with None -> name | Some p -> Printf.sprintf "%s %S" name p)
    [
      ("bpe", bpe_model, None);
      ("bpe", bpe_model, Some "p");
      ("wordpiece", wordpiece_model, None);
      ("chars", (fun () -> Brot.chars ()), None);
    ]
    (fun (_, make, prefix) ->
      let folder = temp_dir () in
      let expected = Brot.model_files ?prefix (make ()) in
      let paths = Brot_unix.save_model_files ?prefix (make ()) ~folder in
      equal ~msg:"paths" (list string)
        (List.map (fun (name, _) -> Filename.concat folder name) expected)
        paths;
      equal ~msg:"files"
        (list (pair string string))
        (List.sort compare expected)
        (folder_files folder))

(* As in [test_saved_replaced]. *)
let test_model_files_replaced () =
  let folder = temp_dir () in
  let vocab = Filename.concat folder "vocab.json" in
  write_file vocab "old";
  Unix.link vocab (Filename.concat folder "old.json");
  ignore (Brot_unix.save_model_files (bpe_model ()) ~folder : string list);
  equal ~msg:"the replaced file" string "old"
    (read_file (Filename.concat folder "old.json"));
  equal ~msg:"files" (list string)
    [ "merges.txt"; "old.json"; "vocab.json" ]
    (files folder)

(* A refused save writes nothing: an empty folder stays empty, and a folder
   holding a model of the same kind keeps its files as they were. *)
let test_model_files_not_utf8 =
  cases
    "raises Invalid_argument on a JSON token that is not UTF-8, writing nothing"
    ~id:(fun (name, _) -> name)
    [
      ("bpe", fun token -> Brot.bpe ~vocab:[ (token, 0) ] ());
      ("word_level", fun token -> Brot.word_level ~vocab:[ (token, 0) ] ());
      ("unigram", fun token -> Brot.unigram ~vocab:[ (token, -1.0) ] ());
    ]
    (fun (_, model) ->
      let save token folder =
        Brot_unix.save_model_files (model token) ~folder
      in
      let empty = temp_dir () in
      raises_match ~msg:"empty folder" Exn.invalid_arg (fun () ->
          save "\xff" empty);
      equal ~msg:"empty folder"
        (list (pair string string))
        [] (folder_files empty);
      let saved = temp_dir () in
      ignore (save "a" saved : string list);
      let before = folder_files saved in
      raises_match ~msg:"saved folder" Exn.invalid_arg (fun () ->
          save "\xff" saved);
      equal ~msg:"saved folder"
        (list (pair string string))
        before (folder_files saved))

(* lines *)

(* The lines of [text]: each piece up to and including a line feed, then what
   follows the last one when it is not empty. *)
let reference text =
  let n = String.length text in
  let rec go start i acc =
    if i = n then
      List.rev
        (if start < n then String.sub text start (n - start) :: acc else acc)
    else if text.[i] = '\n' then
      go (i + 1) (i + 1) (String.sub text start (i + 1 - start) :: acc)
    else go start (i + 1) acc
  in
  go 0 0 []

let corpus =
  let char = Gen.of_list [ 'a'; '\n'; '\r' ] in
  Gen.list ~size:(Gen.int_range 0 4)
    (Gen.string_of ~size:(Gen.int_range 0 12) char)

let lines_law =
  prop "are each file's lines in order, each keeping its line feed" corpus
    (fun contents ->
      cover "an empty file" (List.mem "" contents);
      cover "a file ending inside a line"
        (List.exists
           (fun c -> c <> "" && c.[String.length c - 1] <> '\n')
           contents);
      cover "a blank line"
        (List.exists (fun c -> List.mem "\n" (reference c)) contents);
      let paths = List.map file_of contents in
      equal (list string)
        (List.concat_map reference contents)
        (List.of_seq (Brot_unix.lines paths)))

(* Files read in more than one chunk, with lines that end at, cross or span a
   chunk's boundary. *)
let long_lines =
  cases "reads lines across the chunks a file is read in" ~id:fst
    [
      ("a line feed ending the first chunk", String.make 65535 'a' ^ "\nb");
      ("a line feed starting the second chunk", String.make 65536 'a' ^ "\nb");
      ("a line longer than two chunks", String.make 150000 'a');
      ( "many short lines",
        String.concat "" (List.init 20000 (fun i -> string_of_int i ^ "\n")) );
    ]
    (fun (_, text) ->
      equal (list string) (reference text)
        (List.of_seq (Brot_unix.lines [ file_of text ])))

(* From the start, and from a node inside a file read in several chunks. *)
let test_traversed_again () =
  let long =
    String.concat "" (List.init 20000 (fun i -> string_of_int i ^ "\n"))
  in
  let lines = Brot_unix.lines [ file_of "a\nb\n"; file_of long ] in
  let all = List.of_seq lines in
  equal ~msg:"from the start" (list string) all (List.of_seq lines);
  let rest = Seq.drop 3 lines in
  let expected = List.filteri (fun i _ -> i >= 3) all in
  equal ~msg:"from a node" (list string) expected (List.of_seq rest);
  equal ~msg:"from that node again" (list string) expected (List.of_seq rest)

(* The descriptors the process holds, where the system lists them. *)
let open_descriptors () =
  if not (Sys.file_exists "/dev/fd") then
    skip ~reason:"the system lists no descriptors in /dev/fd" ();
  Array.length (Sys.readdir "/dev/fd")

let test_stopped_early () =
  let path =
    file_of
      (String.concat "" (List.init 20000 (fun i -> string_of_int i ^ "\n")))
  in
  let before = open_descriptors () in
  let first = Option.map fst (Seq.uncons (Brot_unix.lines [ path ])) in
  let sampled = List.of_seq (Seq.take 3 (Brot_unix.lines [ path ])) in
  (try
     Seq.iter
       (fun line -> if line = "2\n" then failwith "stop")
       (Brot_unix.lines [ path ])
   with Failure _ -> ());
  equal ~msg:"first" (option string) (Some "0\n") first;
  equal ~msg:"sampled" (list string) [ "0\n"; "1\n"; "2\n" ] sampled;
  equal ~msg:"open descriptors" int before (open_descriptors ())

(* A pipe has no offsets. The writer ignores the reader's leaving. *)
let test_pipe () =
  if Sys.win32 then skip ~reason:"Windows has no named pipes" ();
  let fifo = Filename.concat (temp_dir ()) "fifo" in
  Unix.mkfifo fifo 0o600;
  Sys.set_signal Sys.sigpipe Sys.Signal_ignore;
  let writer =
    Domain.spawn (fun () ->
        try
          Out_channel.with_open_bin fifo (fun oc ->
              Out_channel.output_string oc "a\nb\n")
        with Sys_error _ -> ())
  in
  let read () = List.of_seq (Brot_unix.lines [ fifo ]) in
  Fun.protect
    ~finally:(fun () -> Domain.join writer)
    (fun () -> raises_match (Exn.sys_error ~sub:"") read)

let test_lines_unreadable () =
  let missing = Filename.concat (temp_dir ()) "missing.txt" in
  let lines = Brot_unix.lines [ missing ] in
  raises_match (Exn.sys_error ~sub:"missing.txt") (fun () -> List.of_seq lines)

let split = Brot.Pre_tokenizer.whitespace_split
let sorted_vocabulary t = List.sort String.compare (List.map fst (Brot.vocab t))

(* A CRLF line keeps both bytes, a blank line is a ["\n"] word of its own, and a
   last line without a line feed keeps none. *)
let test_trained_lines () =
  let path = file_of "a b\nc d\r\n\ne f" in
  equal (list string)
    [ "\n"; "a b\n"; "c d\r\n"; "e f" ]
    (sorted_vocabulary (Brot.train_word_level (Brot_unix.lines [ path ])))

let test_newline_token () =
  let corpus =
    [
      "low low low low low lower lower";
      "newest newest newest newest newest newest";
      "widest widest widest lowest";
    ]
  in
  let path = file_of (String.concat "\n" corpus ^ "\n") in
  let t =
    Brot.train_bpe
      ~pre:(Brot.Pre_tokenizer.byte_level ~add_prefix_space:false ())
      ~vocab_size:40 (Brot_unix.lines [ path ])
  in
  let vocabulary =
    List.map fst
      (List.sort (fun (_, i) (_, j) -> Int.compare i j) (Brot.vocab t))
  in
  equal (list string)
    (String.split_on_char ' '
       "d e i l n o r s t w Ċ Ġ es est lo low Ġlow ew new newest Ġnewest dest \
        idest widest er Ġwidest Ġlower Ġlowest")
    vocabulary

let test_trained_unreadable =
  cases "a trainer raises Sys_error for a file that cannot be read" ~id:fst
    [
      ("train_bpe", fun texts -> Brot.train_bpe ~pre:split texts);
      ("train_wordpiece", fun texts -> Brot.train_wordpiece ~pre:split texts);
      ("train_word_level", fun texts -> Brot.train_word_level ~pre:split texts);
    ]
    (fun (_, train) ->
      let missing = Filename.concat (temp_dir ()) "missing.txt" in
      raises_match (Exn.sys_error ~sub:"missing.txt") (fun () ->
          train (Brot_unix.lines [ missing ])))

let () =
  exit
    (run "Brot_unix"
       [
         group "from_file"
           [
             test "is of_string of the file's bytes" test_from_file;
             test "reads a file whose lines end in CRLF" test_crlf_file;
             test_file_errors;
           ];
         group "from_model_file"
           [
             test_model_files_read_back;
             test "raises Sys_error for a file it cannot read"
               test_model_file_unreadable;
           ];
         group "save_pretrained"
           [
             test "creates path/tokenizer.json holding to_string" test_saved;
             test
               "replaces tokenizer.json whole, leaving the file it replaced as \
                it was"
               test_saved_replaced;
             test
               "raises Sys_error and leaves tokenizer.json as it was when it \
                is read-only"
               test_saved_read_only;
             test "keeps a replaced file's permissions"
               test_saved_keeps_permissions;
             test "writes through a symbolic link to the file it names"
               test_saved_through_link;
             test
               "raises Sys_error and leaves no other file when tokenizer.json \
                is a directory"
               test_saved_onto_directory;
             test "raises Sys_error when path cannot be written"
               test_unwritable_path;
             test
               "raises Invalid_argument on a token that is not UTF-8, writing \
                nothing"
               test_saved_not_utf8;
           ];
         group "save_model_files"
           [
             test_model_files_saved;
             test
               "replaces each file whole, leaving the file it replaced as it \
                was"
               test_model_files_replaced;
             test_model_files_not_utf8;
           ];
         group "lines"
           [
             lines_law;
             long_lines;
             test "can be traversed again from any node" test_traversed_again;
             test "holds no file open when a traversal stops early"
               test_stopped_early;
             test "raises Sys_error for a pipe" test_pipe;
             test "raises Sys_error when traversed for a file it cannot read"
               test_lines_unreadable;
             test "gives a trainer each line with its line feed"
               test_trained_lines;
             test "lets a byte-level pipeline learn a token for the line feed"
               test_newline_token;
             test_trained_unreadable;
           ];
       ])
