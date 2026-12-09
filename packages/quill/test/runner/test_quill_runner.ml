(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module P = Quill_protocol

(* Runners *)

(* The runner most tests drive links quill_test_box; [nx] is the runner raven's
   notebooks use, built as quill builds a notebook's that declares nx;
   [printers] one that declares hugin and talon; [near]'s library installs
   values as observers and waits that are not, and [near_late] links it before
   the runner; [near_boot] and [near_boot_late] are built on quill.runner.boot,
   listed before and after it. *)
let box = "support/runner.bc.exe"
let nx = "../../bin/runner/runner.bc.exe"
let norn = "norn/runner.bc.exe"
let printers = "printers/runner.bc.exe"
let near = "near/runner.bc.exe"
let near_late = "near/late.bc.exe"
let near_boot = "near/boot.bc.exe"
let near_boot_late = "near/boot_late.bc.exe"

(* A runner appends what its cells write to [capture], which [launch] made. *)
type runner = {
  pid : int;
  requests : out_channel;
  replies : in_channel;
  capture : string;
}

let environment ~observers =
  let ours v =
    String.starts_with ~prefix:"OCAMLRUNPARAM=" v
    || String.starts_with ~prefix:"QUILL_TEST_OBSERVERS=" v
  in
  Unix.environment () |> Array.to_list
  |> List.filter (fun v -> not (ours v))
  |> List.cons ("QUILL_TEST_OBSERVERS=" ^ if observers then "1" else "0")
  |> Array.of_list

(* [start exe ~observers] starts the runner [exe], whose answers are unread. *)
let start exe ~observers =
  let request_out, request_in = Unix.pipe ~cloexec:true () in
  let reply_out, reply_in = Unix.pipe ~cloexec:true () in
  let capture = Filename.temp_file "quill-test" ".out" in
  let pid =
    Unix.create_process_env exe
      [| exe; P.child_argument; "."; capture |]
      (environment ~observers) request_out reply_in Unix.stderr
  in
  Unix.close request_out;
  Unix.close reply_in;
  {
    pid;
    requests = Unix.out_channel_of_descr request_in;
    replies = Unix.in_channel_of_descr reply_out;
    capture;
  }

let close r =
  close_out_noerr r.requests;
  close_in_noerr r.replies;
  (try Unix.kill r.pid Sys.sigkill with Unix.Unix_error _ -> ());
  ignore (Unix.waitpid [] r.pid);
  Sys.remove r.capture

(* A runner's start takes most of a test's time. A spare runner of each
   executable and observer setting starts while the one taken works, so that
   tests wait for no start; a spare has done nothing, as one started on demand
   has not. *)
let spares : ((string * bool) * runner) list ref = ref []

(* The spares close as the process that started them ends, which removes their
   captures. *)
let closing = ref false

let close_spares () =
  List.iter (fun (_, r) -> close r) !spares;
  spares := []

(* [launch exe ~observers] is a runner of [exe] that has done nothing, with what
   it answered once ready. *)
let launch exe ~observers =
  let key = (exe, observers) in
  if not !closing then begin
    closing := true;
    at_exit close_spares
  end;
  let r =
    match List.assoc_opt key !spares with
    | Some r ->
        spares := List.remove_assoc key !spares;
        r
    | None -> start exe ~observers
  in
  spares := (key, start exe ~observers) :: !spares;
  (match P.read_version r.replies with
  | Ok () -> ()
  | Error e -> failf "the runner %s" e);
  match P.read_reply r.replies with
  | Ready ready -> (r, ready)
  | _ -> failf "the runner answered before it was ready"

let spawn ?(exe = box) ~observers () =
  match launch exe ~observers with
  | r, Ok _ -> r
  | r, Error e ->
      close r;
      failf "the runner cannot run cells: %s" e

let send r request = P.write_request r.requests request

let reply r =
  match P.read_reply r.replies with
  | reply -> reply
  | exception End_of_file -> failf "the runner died"

let ask r request =
  send r request;
  reply r

(* Cells *)

let cell source = { P.name = "nb.md"; source; fails = false }

(* What a cell did, as a fresh run compares. *)
type view = { text : string; error : string option; stopped : bool }

(* Law 1 excludes weak type names in error messages: the compiler numbers them
   with a counter a restore cannot roll back. [unweak] drops their numbers, from
   ['_weakN] and from ['weakN], as a plain type prints one. *)
let unweak s =
  let b = Buffer.create (String.length s) in
  let n = String.length s in
  let at i prefix = String.starts_with ~prefix (String.sub s i (n - i)) in
  let rec copy i =
    if i < n then
      match List.find_opt (at i) [ "'_weak"; "'weak" ] with
      | Some prefix ->
          Buffer.add_string b prefix;
          digits (i + String.length prefix)
      | None ->
          Buffer.add_char b s.[i];
          copy (i + 1)
  and digits i =
    if i < n && s.[i] >= '0' && s.[i] <= '9' then digits (i + 1) else copy i
  in
  copy 0;
  Buffer.contents b

let output = function
  | P.Text s -> s
  | Display { mime; data; _ } -> Printf.sprintf "[%s %s]" mime data

let pp_control ppf = function
  | Quill.Session.Float { min; max; step } ->
      Format.fprintf ppf "float %g %g%a" min max
        (Format.pp_print_option (fun ppf -> Format.fprintf ppf " by %g"))
        step
  | Int { min; max } -> Format.fprintf ppf "int %d %d" min max
  | Bool -> Format.fprintf ppf "bool"
  | Choice cs -> Format.fprintf ppf "choice %s" (String.concat "|" cs)
  | Text -> Format.fprintf ppf "text"

let read (i : P.input) =
  Format.asprintf "[read %s = %S, default %S, %a%a]" i.label i.value i.default
    pp_control i.control
    (Format.pp_print_option (fun ppf -> Format.fprintf ppf ", refused %S"))
    i.refused

(* What a cell did, as quill assembles it from the capture, the marks and how
   the cell ended. *)
type outcome = {
  outputs : P.output list;
  inputs : P.input list;
  error : string option;
  at : (int * int) option;
  stopped : bool;
}

(* The inputs a cell read follow its text. *)
let view (o : outcome) =
  {
    text =
      String.concat "" (List.map output o.outputs)
      ^ String.concat "" (List.map read o.inputs);
    error = Option.map unweak o.error;
    stopped = o.stopped;
  }

let pp_view ppf v =
  Format.fprintf ppf "@[<v>%s%a%s@]" v.text
    (Format.pp_print_option (fun ppf e -> Format.fprintf ppf "error: %s" e))
    v.error
    (if v.stopped then " (stopped)" else "")

let views = list (Testable.make ~pp:pp_view ~equal:( = ))

(* [ended r] reads the marks and inputs of the running cell, then how it
   ended. *)
let ended r =
  let rec marks acc inputs =
    match reply r with
    | P.Mark m -> marks (m :: acc) inputs
    | Input i -> marks acc (i :: inputs)
    | Ran { error; at; stopped } ->
        let text = In_channel.with_open_bin r.capture In_channel.input_all in
        {
          outputs = P.outputs text (List.rev acc);
          inputs = List.rev inputs;
          error;
          at;
          stopped;
        }
    | _ -> failf "the runner did not answer Run with marks, inputs and Ran"
  in
  marks [] []

let start_cell ?(unstop = false) ?(values = []) r c =
  Out_channel.with_open_bin r.capture ignore;
  send r (Run { cell = c; unstop; values })

let run_cell ?values r source =
  start_cell ?values r (cell source);
  ended r

let run_all ?values r cells =
  List.map (fun s -> view (run_cell ?values r s)) cells

let with_runner ?exe ?(observers = true) f =
  let r = spawn ?exe ~observers () in
  Fun.protect ~finally:(fun () -> close r) (fun () -> f r)

let fresh ?exe ?values cells =
  with_runner ?exe (fun r -> run_all ?values r cells)

(* Sessions *)

(* A session drives a runner as the page does: after a change it restores, runs
   the cells from the checkpoint it kept, and replaces the runner when told to.
   It keeps the values set for inputs, and a value set runs from the first cell
   that read its input. *)
type session = {
  mutable runner : runner;
  exe : string;
  observers : bool;
  mutable cells : string list;
  mutable values : (string * string) list;
  mutable views : view list; (* Of the cells the runner ran last. *)
  mutable read : P.input list list; (* By those cells. *)
}

let take n l = List.filteri (fun i _ -> i < n) l
let drop n l = List.filteri (fun i _ -> i >= n) l

let run_from s kept =
  let ran = List.map (run_cell ~values:s.values s.runner) (drop kept s.cells) in
  s.views <- take kept s.views @ List.map view ran;
  s.read <- take kept s.read @ List.map (fun o -> o.inputs) ran

let with_session ?(exe = box) ?(observers = true) cells f =
  let s =
    {
      runner = spawn ~exe ~observers ();
      exe;
      observers;
      cells;
      values = [];
      views = [];
      read = [];
    }
  in
  Fun.protect
    ~finally:(fun () -> close s.runner)
    (fun () ->
      run_from s 0;
      f s)

type step =
  | Edit of int * string
  | Insert of int * string
  | Delete of int
  | Forget of int
  | Set of string * string

(* [change s step] is the runner's reply to [step], if [step] asks it anything:
   a value set for an input no cell read asks nothing. *)
let change s step =
  let restore cell cells =
    s.cells <- cells;
    let reply = ask s.runner (Restore { cell; cells }) in
    (match reply with
    | Restored { kept; _ } -> run_from s kept
    | Replace _ ->
        close s.runner;
        s.runner <- spawn ~exe:s.exe ~observers:s.observers ();
        run_from s 0
    | _ -> failf "the runner did not answer Restore");
    Some reply
  in
  let at k f = List.concat (List.mapi (fun i c -> f (i + 1 = k) c) s.cells) in
  match step with
  | Edit (k, source) ->
      restore k (at k (fun here c -> [ (if here then source else c) ]))
  | Insert (k, source) ->
      restore k
        (if k > List.length s.cells then s.cells @ [ source ]
         else at k (fun here c -> if here then [ source; c ] else [ c ]))
  | Delete k -> restore k (at k (fun here c -> if here then [] else [ c ]))
  | Forget k -> Some (ask s.runner (Forget k))
  | Set (label, value) -> (
      s.values <- (label, value) :: List.remove_assoc label s.values;
      let reads = List.exists (fun (i : P.input) -> i.label = label) in
      match List.find_index reads s.read with
      | None -> None
      | Some i -> restore (i + 1) s.cells)

let describe = function
  | P.Restored { kept; moved } ->
      let why =
        match moved with
        | None -> ""
        | Some (Changed { name; bound; by }) ->
            Printf.sprintf ", %s of cell %d changed%s" name bound
              (match by with
              | None -> ""
              | Some c -> Printf.sprintf " by cell %d" c)
        | Some (Unobservable { name; bound }) ->
            Printf.sprintf ", %s of cell %d is unobservable" name bound
        | Some (Retyped { name; bound }) ->
            Printf.sprintf ", %s of cell %d was retyped" name bound
      in
      Printf.sprintf "kept %d%s" kept why
  | Replace why -> "replace: " ^ why
  | Forgot -> "forgot"
  | Ready _ | Mark _ | Input _ | Ran _ -> "out of turn"

let pp_step ppf = function
  | Edit (k, s) -> Format.fprintf ppf "edit %d: %S" k s
  | Insert (k, s) -> Format.fprintf ppf "insert %d: %S" k s
  | Delete k -> Format.fprintf ppf "delete %d" k
  | Forget k -> Format.fprintf ppf "forget above %d" k
  | Set (label, v) -> Format.fprintf ppf "set %s to %S" label v

(* [observers cells steps] are the observer settings a notebook runs under: with
   observers and, when it names the box or installs an observer, without. The
   runner without observers lacks only the box's, so a notebook that does
   neither runs the same in both. *)
let observers cells steps =
  let sources =
    cells
    @ List.filter_map
        (function Edit (_, s) | Insert (_, s) -> Some s | _ -> None)
        steps
  in
  let has sub s =
    let n = String.length sub in
    let rec at i =
      i + n <= String.length s && (String.sub s i n = sub || at (i + 1))
    in
    at 0
  in
  let observes s = has "Quill_test_box" s || has "#install_observer" s in
  if List.exists observes sources then [ true; false ] else [ true ]

(* Law 1: after each change, every cell's output is a fresh run's, given the
   same values of inputs. A session runs for each of [observers], all given the
   same changes, so that they share the fresh runs, which take most of the time.
   A fresh run is spawned only for cells and values that no fresh run has run
   yet: an observed session's first run, or its run in the runner that replaced
   its own, is one. The result pairs each change with the runners' replies, if
   it asked them anything, in the order of [observers]. *)
let fresh_after ?exe ?(observers = [ true ]) cells steps =
  let rec sessions acc f = function
    | o :: os ->
        with_session ?exe ~observers:o cells (fun s -> sessions (s :: acc) f os)
    | [] -> f (List.rev acc)
  in
  let known = ref None in
  let expect started (s : session) =
    let key = (s.cells, s.values) in
    let v =
      match (!known, List.find_opt (fun s -> s.observers) started) with
      | Some (k, v), _ when k = key -> v
      | _, Some s -> s.views
      | _, None -> fresh ?exe ~values:s.values s.cells
    in
    known := Some (key, v);
    v
  in
  let replaced s = function Some (P.Replace _) -> [ s ] | _ -> [] in
  let check ss =
    let first = expect ss (List.hd ss) in
    List.iter (fun s -> equal ~msg:"the first run" views first s.views) ss;
    List.map
      (fun step ->
        let replies = List.map (fun s -> change s step) ss in
        let started = List.concat (List.map2 replaced ss replies) in
        let expected = expect started (List.hd ss) in
        let replied = Option.fold ~none:"no cell read it" ~some:describe in
        List.iter2
          (fun s reply ->
            equal
              ~msg:
                (Format.asprintf "after %a, %s%s" pp_step step (replied reply)
                   (if s.observers then "" else ", without observers"))
              views expected s.views)
          ss replies;
        (step, replies))
      steps
  in
  sessions [] check observers

(* Counterexamples *)

(* A closure that holds a box: the walk reads it by representation, and observes
   the box as one of its observer's instances. *)
let box_closure =
  "let g =\n\
  \  let b = Quill_test_box.make 0 in\n\
  \  fun n -> if n > 0 then Quill_test_box.set b n; Quill_test_box.get b"

type example = { name : string; cells : string list; steps : step list }

let examples =
  [
    {
      name = "another box below a ref, with as many sets";
      cells =
        [
          "let bw = ref (Quill_test_box.make 0)";
          "let () = bw := Quill_test_box.make (Quill_test_box.get !bw + 5)";
          "let bv = Quill_test_box.get !bw";
        ];
      steps =
        [
          Edit
            ( 2,
              "let () = bw := Quill_test_box.make (Quill_test_box.get !bw + 7)"
            );
        ];
    };
    {
      name = "a root that an earlier root reaches, changed through it";
      cells =
        [
          "let a : int ref list ref = ref []";
          "let b = ref 0";
          "let () = a := [ b ]";
          "let () = incr b";
          "let v = !b";
        ];
      steps = [ Edit (4, "let () = ()") ];
    };
    {
      name = "an unreadable root that an earlier root reaches";
      cells =
        [
          "let a : int Weak.t list ref = ref []";
          "let b = Weak.create 1";
          "let () = a := [ b ]";
          "let () = Weak.set b 0 (Some 1)";
          "let v = Weak.get b 0";
        ];
      steps = [ Edit (4, "let () = ()") ];
    };
    {
      name = "a wait its cell installed, which an edit of the cell removes";
      cells =
        [ "let w () = print_string \"w\";;\n#install_wait w"; "let n = 1" ];
      steps = [ Edit (1, "let w () = ()") ];
    };
    {
      name = "a value an installed wait reads, changed by a discarded run";
      cells =
        [
          "let r = ref 0\nlet show () = print_int !r;;\n#install_wait show";
          "let n = 1";
          "let () = incr r";
        ];
      steps = [ Edit (3, "let () = ()") ];
    };
    {
      name = "a float shadowed by a string";
      cells = [ "let x = 1.5"; "let y = x +. 1."; "let x = \"s\"" ];
      steps = [ Edit (2, "let y = x +. 2.") ];
    };
    {
      name = "a list shadowed by an int";
      cells = [ "let x = [10; 20]"; "let y = List.hd x"; "let x = 3" ];
      steps = [ Edit (2, "let y = List.hd x + 1") ];
    };
    {
      name = "a name shadowed twice";
      cells =
        [
          "let a = 1";
          "let a = a + 1";
          "let a = string_of_int a\nlet b = a ^ \"!\"";
        ];
      steps = [ Edit (2, "let a = a + 10"); Edit (1, "let a = 100") ];
    };
    {
      name = "a printer installed below a value";
      cells =
        [
          "type t = A | B\n\
           let pp ppf x = Format.fprintf ppf \"%s!\" (match x with A -> \"a\" \
           | B -> \"b\")";
          "let x = A";
          "#install_printer pp";
          "let y = B";
        ];
      steps = [ Edit (3, "let z = 1") ];
    };
    {
      name = "a weak type fixed by a write";
      cells =
        [ "let r = ref []"; "let () = r := [1.5]"; "let n = List.length !r" ];
      steps = [ Edit (2, "let s : string = List.hd !r") ];
    };
    {
      name = "an include and an open shadowed";
      cells =
        [
          "include struct let x = 1.5 end";
          "open struct let o = [1; 2] end\nlet y = x +. 1.\nlet p = o";
          "include struct let x = \"s\" end\nopen struct let o = 3 end";
        ];
      steps =
        [
          Edit
            ( 2,
              "open struct let o2 = [5] end\nlet y = x +. 2.\nlet p = List.hd o"
            );
        ];
    };
    {
      name = "polymorphic and weak values";
      cells =
        [
          "let id x = x\nlet pair = (id 1, id \"a\")";
          "let l = List.map id [1.5]\nlet f = List.map id";
          "let _ = f [1]";
        ];
      steps =
        [
          Edit (2, "let l = List.map id [\"s\"]\nlet f = List.map id");
          Edit (3, "let _ = f [\"t\"]");
        ];
    };
    {
      name = "a warning disabled";
      cells =
        [
          "let f = function Some x -> x";
          "[@@@warning \"-8\"]";
          "let g = function Some x -> x";
        ];
      steps = [ Edit (2, "let unit = ()") ];
    };
    {
      name = "a write before a failure";
      cells =
        [
          "let r = ref []";
          "let () = r := [1.5]; failwith \"boom\"";
          "let s : string = List.hd !r\nlet n = String.length s";
        ];
      steps = [ Edit (2, "let () = ()") ];
    };
    {
      name = "a weak type unified through a module";
      cells =
        [
          "module M = struct let r = ref [] end\nlet s = ref []";
          "let k = 1";
          "let () = M.r := [1.5]; s := !M.r";
          "let n = List.length !s";
        ];
      steps =
        [
          Edit (3, "let () = M.r := [\"a\"]; s := [\"b\"]");
          Edit (4, "let n = List.length !s + 1");
        ];
    };
    {
      name = "an array and a table written";
      cells =
        [
          "let a = Array.make 2 0\nlet h = Hashtbl.create 1";
          "let () = a.(0) <- 5; Hashtbl.replace h \"k\" 1";
          "let s = a.(0) + Hashtbl.length h";
        ];
      steps = [ Edit (2, "let unit = ()") ];
    };
    {
      name = "the default Random state";
      cells =
        [
          "let () = Random.init 7";
          "let a = Random.int 1000";
          "let b = Random.int 1000";
        ];
      steps = [ Edit (3, "let b = Random.int 1000") ];
    };
    {
      name = "the margin of the standard formatter";
      cells =
        [
          "let () = Format.set_margin 80";
          "let () = Format.set_margin 20";
          "let l = List.init 12 (fun i -> i * 1000)";
        ];
      steps = [ Edit (2, "let unit = ()") ];
    };
    {
      name = "an opened module's weak type";
      cells =
        [
          "module M = struct let r = ref [] let x = 1.5 end";
          "open M\nlet y = x +. 1.";
          "let () = r := [1.5]\nlet x = \"s\"";
          "let n = List.length !r";
        ];
      steps =
        [
          Edit (2, "open M\nlet y = x +. 2."); Edit (3, "let () = r := [\"a\"]");
        ];
    };
    {
      name = "a ref and its alias";
      cells =
        [
          "let a = ref 0";
          "let b = a";
          "let () = a := 1";
          "let s = !b";
          "let () = a := 0";
        ];
      steps = [ Edit (1, "let a = ref (0)"); Edit (4, "let s = !b + 0") ];
    };
    {
      name = "a write that restores the value";
      cells = [ "let a = ref 0"; "let () = incr a"; "let s = !a" ];
      steps = [ Edit (3, "let s = !a + 0"); Edit (1, "let a = ref 1") ];
    };
    {
      name = "a weak array";
      cells =
        [
          "let w = Weak.create 1\nlet k = ref 0";
          "let () = Weak.set w 0 (Some k)";
          "let s = Weak.check w 0";
        ];
      steps = [ Edit (2, "let () = ()") ];
    };
    {
      name = "Hashtbl randomized";
      cells =
        [ "let () = Hashtbl.randomize ()"; "let r = Hashtbl.is_randomized ()" ];
      steps = [ Edit (1, "let () = ()") ];
    };
    {
      name = "a forced lazy";
      cells =
        [
          "let a = ref 0\nlet l = lazy (incr a; !a)";
          "let v = Lazy.force l";
          "let s = !a";
        ];
      steps = [ Edit (2, "let v = 0") ];
    };
    {
      name = "a Printexc printer";
      cells =
        [
          "let () = Printexc.register_printer (fun _ -> Some \"custom\")";
          "let s = Printexc.to_string Not_found";
        ];
      steps = [ Edit (1, "let () = ()") ];
    };
    {
      name = "a type redefined";
      cells = [ "type t = A"; "let x = A"; "let s = match x with A -> \"a\"" ];
      steps = [ Edit (1, "type t = A | B") ];
    };
    {
      name = "a counter in a closure";
      cells =
        [
          "let gen = let n = ref 0 in fun () -> incr n; !n";
          "let a = gen ()";
          "let b = gen ()";
        ];
      steps = [ Edit (3, "let b = gen () + 0") ];
    };
    {
      name = "a Printexc printer that writes a ref";
      cells =
        [
          "let a = ref 0";
          "let () = Printexc.register_printer (fun _ -> incr a; None)";
          "let s = Printexc.to_string Exit";
          "let n = !a";
        ];
      steps = [ Edit (2, "let () = ()") ];
    };
    {
      name = "a later write to a table";
      cells =
        [
          "let t = Hashtbl.create 8\nlet () = Hashtbl.replace t 1 \"one\"";
          "let x = 3";
          "let n = Hashtbl.length t";
          "let () = Hashtbl.replace t 2 \"two\"";
        ];
      steps = [ Edit (2, "let x = 4") ];
    };
    {
      name = "a weak type fixed through a weak array";
      cells =
        [
          "let w = Weak.create 1\nlet k = ref 0";
          "let () = Weak.set w 0 (Some k)";
          "let n = 0";
        ];
      steps =
        [
          Edit (2, "let () = ()");
          Edit
            ( 3,
              "let s = match Weak.get w 0 with Some r -> String.length r | \
               None -> -1" );
        ];
    };
    {
      name = "a field swapped for another ref";
      cells =
        [
          "type t = { mutable r : int ref }\nlet a = ref 0";
          "let h = { r = a }";
          "let () = h.r <- ref 0";
          "let s = h.r == a";
        ];
      steps = [ Edit (3, "let () = ()") ];
    };
    {
      name = "a field swapped, then the old ref written";
      cells =
        [
          "type t = { mutable r : int ref }\nlet a = ref 0";
          "let h = { r = a }";
          "let () = h.r <- ref 0";
          "let x = 1";
          "let () = a := 5";
          "let s = !(h.r)";
        ];
      steps = [ Edit (3, "let () = ()"); Edit (4, "let x = 2") ];
    };
    {
      name = "an input channel";
      cells =
        [
          "let ic = open_in \"data.txt\"";
          "let l1 = input_line ic";
          "let l2 = input_line ic";
        ];
      steps = [ Edit (3, "let l2 = input_line ic ^ \"\"") ];
    };
    {
      name = "a module alias, forgotten above";
      cells =
        [
          "module M = struct let x = ref 1 end";
          "module N = M";
          "module M = struct end";
          "let () = incr N.x";
          "let y = !N.x";
        ];
      steps =
        [ Forget 4; Edit (5, "let y = !N.x + 0"); Edit (4, "let () = ()") ];
    };
    {
      name = "a forced lazy, collected";
      cells =
        [
          "let l = let l = lazy (Sys.opaque_identity 41 + 1) in ignore \
           (Lazy.force l); l";
          "let () = Gc.minor ()";
          "let w = 1";
        ];
      steps = [ Edit (2, "let () = Gc.minor (); ()") ];
    };
    {
      name = "a forced lazy float";
      cells =
        [
          "let l = let l = lazy (Sys.opaque_identity 41.5 +. 1.) in ignore \
           (Lazy.force l); l";
          "let () = ()";
          "let w = 1";
        ];
      steps = [ Edit (2, "let () = ()") ];
    };
    {
      name = "a deleted write";
      cells =
        [ "let a = ref 0"; "let () = incr a"; "let () = incr a"; "let s = !a" ];
      steps = [ Delete 2 ];
    };
    {
      name = "a closure's ref swapped";
      cells =
        [
          "let a = ref 0";
          "let f = let r = ref a in fun () -> r";
          "let () = (f ()) := ref 0";
          "let s = !(f ()) == a";
        ];
      steps = [ Edit (3, "let () = ()") ];
    };
    {
      name = "a domain-local slot";
      cells =
        [
          "let k = Domain.DLS.new_key (fun () -> 0)";
          "let () = Domain.DLS.set k 5";
          "let v = Domain.DLS.get k";
        ];
      steps = [ Edit (2, "let () = ()") ];
    };
    {
      name = "a forced lazy in a record, collected";
      cells =
        [
          "type t = { mutable n : int; l : int Lazy.t }\n\
           let r = { n = 0; l = lazy (Sys.opaque_identity 1) }\n\
           let () = ignore (Lazy.force r.l)";
          "let () = Gc.minor ()";
          "let w = 1";
        ];
      steps = [ Edit (3, "let w = 2") ];
    };
    {
      name = "a printer that reads a ref";
      cells =
        [
          "let cfg = ref 3";
          "let pp f (_ : Buffer.t) = Format.pp_print_string f (string_of_int \
           !cfg);;\n\
           #install_printer pp";
          "let () = cfg := 9";
          "let b = Buffer.create 1";
        ];
      steps = [ Edit (3, "let () = ()") ];
    };
    {
      name = "a box set";
      cells =
        [
          "let bx = Quill_test_box.make 0";
          "let () = Quill_test_box.set bx 1";
          "let v = Quill_test_box.get bx";
        ];
      steps =
        [
          Edit (3, "let v = Quill_test_box.get bx + 0"); Edit (2, "let () = ()");
        ];
    };
    {
      name = "a box in a closure, set";
      cells = [ box_closure; "let s = g 1"; "let v = g 0" ];
      steps = [ Edit (3, "let v = g 0 + 0"); Edit (2, "let s = 0") ];
    };
    {
      name = "an immutable value replaced in a ref";
      cells =
        [
          "let r = ref ([1], ref 0)";
          "let () = r := ([2], snd !r)";
          "let v = List.hd (fst !r)";
        ];
      steps = [ Edit (2, "let () = ()") ];
    };
    {
      name = "an immutable value replaced in an array";
      cells =
        [
          "let a = [| (1, ref 0) |]";
          "let () = a.(0) <- (5, snd a.(0))";
          "let v = fst a.(0)";
        ];
      steps = [ Edit (2, "let () = ()") ];
    };
    {
      name = "a Printexc printer that reads a ref";
      cells =
        [
          "let a = ref 0";
          "let () = Printexc.register_printer (fun _ -> Some (string_of_int \
           !a))";
          "let () = incr a";
          "let s = Printexc.to_string Exit";
        ];
      steps = [ Edit (3, "let () = ()") ];
    };
    {
      name = "a name bound twice in a cell";
      cells =
        [
          "let bx = Quill_test_box.make 0\nlet bx = ref 1";
          "let () = incr bx";
          "let n = !bx";
        ];
      steps = [ Edit (2, "let () = ()") ];
    };
    {
      name = "a constant constructor in a ref";
      cells =
        [
          "type st = A | B\nlet s = ref A"; "let () = s := B"; "let v = !s = A";
        ];
      steps = [ Edit (2, "let () = ()") ];
    };
    {
      name = "a recursive value in a ref and an array";
      cells =
        [
          "type nat = Z | S of nat\nlet n = ref Z\nlet a = [| Z |]";
          "let () = n := S Z; a.(0) <- S Z";
          "let v = (!n, a.(0))";
        ];
      steps = [ Edit (2, "let () = ()") ];
    };
    {
      name = "a module an include binds, shadowed";
      cells =
        [
          "include struct module M = struct let x = 1 end end";
          "let y = M.x";
          "include struct module M = struct end end";
        ];
      steps = [ Edit (3, "let z = M.x") ];
    };
    {
      name = "a recursive module, shadowed";
      cells =
        [
          "module rec M : sig val x : int end = struct let x = 1 end";
          "let y = M.x";
          "module rec M : sig end = struct end";
        ];
      steps = [ Edit (3, "let z = M.x") ];
    };
    {
      name = "a weak variable the user named";
      cells = [ "let r : 'a list ref = ref []"; "let n = List.length !r" ];
      steps = [ Edit (2, "let n = 0") ];
    };
    {
      (* The first cell loads Shape's unit; a restore that undoes the cell keeps
         the unit loaded, which a fresh run has not. *)
      name = "a sibling's constructor after a restore keeps its unit loaded";
      cells =
        [
          "let s = Quill_test_paths.Shape.Square";
          "Quill_test_paths.Canvas.first";
        ];
      steps =
        [
          Edit (0, "let s = 0");
          Edit (0, "let s = Quill_test_paths.Shape.Circle");
        ];
    };
    {
      name = "#show, an exception and a shadowing cell, each edited away";
      cells =
        [
          "#show Quill_test_paths.Canvas";
          "let e = (Failure \"x\", Some Quill_test_paths.Canvas.first)";
          "exception E of Quill_test_paths.Shape.t\n\
           let () = raise (E Quill_test_paths.Canvas.first)";
          "module Quill_test_paths = struct module Shape = struct type t = int \
           end end\n\
           let f = Quill_test_paths__.Canvas.area";
        ];
      steps =
        [ Edit (0, "let n = 0"); Edit (3, "let n = 1"); Edit (1, "let e = 0") ];
    };
    {
      name = "a library's type answered across a cell that shadows the library";
      cells =
        [
          "let a = Quill_test_paths.Canvas.area";
          "module Quill_test_paths = struct module Shape = struct type t = int \
           end end";
          "a";
        ];
      steps =
        [
          Edit (1, "let n = 0");
          Edit
            ( 1,
              "module Quill_test_paths = struct module Shape = struct type t = \
               int end end" );
        ];
    };
    {
      name = "a library's domain-local value";
      cells = [ "let x = 1"; "let v = Quill_test_box.local ()" ];
      steps = [ Edit (1, "let x = 2") ];
    };
  ]

let counterexamples =
  cases
    "every output is a fresh run's on the counterexamples, and without \
     observers on those that observe"
    ~id:(fun e -> e.name)
    examples
    (fun e ->
      ignore
        (fresh_after ~observers:(observers e.cells e.steps) e.cells e.steps))

(* The restore point *)

type point = {
  what : string;
  observers : bool;
  notebook : string list;
  before : step list;
  step : step;
  expected : string;
}

let point ?(observers = true) ?(before = []) what notebook step expected =
  { what; observers; notebook; before; step; expected }

let points =
  [
    point "an edit keeps the checkpoint above it"
      [ "let a = 1"; "let b = 2"; "let c = a + b" ]
      (Edit (3, "let c = a * b"))
      "kept 2";
    point "an insertion keeps the checkpoint above it"
      [ "let a = ref 0"; "let b = 2" ]
      (Insert (2, "let c = !a"))
      "kept 1";
    point "an appended cell keeps the last checkpoint"
      [ "let a = ref 0"; "let () = incr a" ]
      (Insert (3, "let c = !a"))
      "kept 2";
    point "a deletion keeps the checkpoint above it"
      [ "let a = ref 0"; "let () = incr a"; "let s = !a" ]
      (Delete 3) "kept 2";
    point "a value written below the checkpoint moves it before its cell"
      [ "let a = ref 0"; "let () = incr a"; "let s = !a" ]
      (Edit (2, "let () = ()"))
      "kept 0, a of cell 1 changed by cell 2";
    point "a value written but not read below does not move it"
      [ "let a = ref 0"; "let b = ref 0"; "let () = incr a"; "let s = !b" ]
      (Edit (3, "let () = ()"))
      "kept 2";
    point "a value read through a closure moves it"
      [ "let a = ref 0"; "let f () = !a"; "let () = incr a"; "let s = f ()" ]
      (Edit (3, "let () = ()"))
      "kept 0, a of cell 1 changed by cell 3";
    point "a value an installed printer reads moves it"
      [
        "let cfg = ref 3";
        "let pp f (_ : Buffer.t) = Format.pp_print_string f (string_of_int \
         !cfg);;\n\
         #install_printer pp";
        "let () = cfg := 9";
        "let b = Buffer.create 1";
      ]
      (Edit (3, "let () = ()"))
      "kept 0, cfg of cell 1 changed by cell 3";
    point "a weak array is unobservable"
      [ "let w = Weak.create 1"; "let n = 1"; "let s = Weak.length w" ]
      (Edit (3, "let s = 0 + Weak.length w"))
      "kept 0, w of cell 1 is unobservable";
    point "a weak type fixed below the checkpoint moves it"
      [ "let r = ref []"; "let () = ignore (!r = [1.5])"; "let n = 1" ]
      (Edit (2, "let () = ()"))
      "kept 0, r of cell 1 was retyped";
    point "a weak type an instance stood for, fixed below, moves it"
      [
        "let wl = ref []";
        "let wn = List.length !wl";
        "let () = ignore (!wl = [ 2.5 ])";
      ]
      (Insert (3, "let n = 1"))
      "kept 0, wl of cell 1 was retyped";
    point "a weak type fixed above the checkpoint does not move it"
      [ "let r = ref []"; "let () = ignore (!r = [1.5])"; "let n = 1" ]
      (Edit (3, "let n = 2"))
      "kept 2";
    point "an observed value set below the checkpoint moves it"
      [
        "let bx = Quill_test_box.make 0";
        "let () = Quill_test_box.set bx 1";
        "let v = Quill_test_box.get bx";
      ]
      (Edit (2, "let () = ()"))
      "kept 0, bx of cell 1 changed by cell 2";
    point "an observed value left alone does not move it"
      [
        "let bx = Quill_test_box.make 0";
        "let () = Quill_test_box.set bx 1";
        "let v = Quill_test_box.get bx";
      ]
      (Edit (3, "let v = Quill_test_box.get bx + 0"))
      "kept 2";
    point ~observers:false "without its observer, a value is unobservable"
      [
        "let bx = Quill_test_box.make 0";
        "let () = Quill_test_box.set bx 1";
        "let v = Quill_test_box.get bx";
      ]
      (Edit (3, "let v = Quill_test_box.get bx + 0"))
      "kept 0, bx of cell 1 is unobservable";
    point "an instance in a closure left alone does not move it"
      [ box_closure; "let () = ignore (g 1)"; "let v = g 0" ]
      (Edit (3, "let v = g 0 + 0"))
      "kept 2";
    point "an instance in a closure set below the checkpoint moves it"
      [ box_closure; "let () = ignore (g 1)"; "let v = g 0" ]
      (Edit (2, "let () = ()"))
      "kept 0, g of cell 1 changed by cell 2";
    point ~observers:false "without its observer, an instance is unobservable"
      [ box_closure; "let () = ignore (g 1)"; "let v = g 0" ]
      (Edit (3, "let v = g 0 + 0"))
      "kept 0, g of cell 1 is unobservable";
    point "a module's observed value left alone does not move it"
      [
        "module M = struct let bx = Quill_test_box.make 0 end";
        "let () = ignore (Quill_test_box.get M.bx)";
        "let v = Quill_test_box.get M.bx";
      ]
      (Edit (3, "let v = Quill_test_box.get M.bx + 0"))
      "kept 2";
    point "a module's observed value set below the checkpoint moves it"
      [
        "module M = struct let bx = Quill_test_box.make 0 end";
        "let () = Quill_test_box.set M.bx 1";
        "let v = Quill_test_box.get M.bx";
      ]
      (Edit (2, "let () = ()"))
      "kept 0, M of cell 1 changed by cell 2";
    point "a value after a module's other components, set below, moves it"
      [
        "module M = struct\n\
        \  external id : 'a -> 'a = \"%identity\"\n\
        \  exception E\n\
        \  let n = 1\n\
        \  module N = struct let bx = Quill_test_box.make 0 end\n\
        \  class c = object end\n\
        \  let r = ref 0\n\
         end";
        "let () = incr M.r";
        "let v = !M.r + Quill_test_box.get M.N.bx";
      ]
      (Edit (2, "let () = ()"))
      "kept 0, M of cell 1 changed by cell 2";
    point "Hashtbl randomized since the checkpoint replaces the runner"
      [ "let () = Hashtbl.randomize ()"; "let r = Hashtbl.is_randomized ()" ]
      (Edit (1, "let () = ()"))
      "replace: Hashtbl was randomized";
    point "Hashtbl randomized above the checkpoint keeps it"
      [ "let () = Hashtbl.randomize ()"; "let r = Hashtbl.is_randomized ()" ]
      (Edit (2, "let r = 1"))
      "kept 1";
    point
      "a Printexc printer registered since the checkpoint replaces the runner"
      [ "let () = Printexc.register_printer (fun _ -> None)"; "let n = 1" ]
      (Edit (1, "let () = ()"))
      "replace: a printer was registered with Printexc";
    point ~before:[ Forget 3 ]
      "Forget above keeps the checkpoint the cell starts from"
      [ "let a = 1"; "let b = 2"; "let c = 3" ]
      (Edit (3, "let c = 4"))
      "kept 2";
    point ~before:[ Forget 3 ]
      "an edit above a forgotten cell replaces the runner"
      [ "let a = 1"; "let b = 2"; "let c = 3" ]
      (Edit (2, "let b = 4"))
      "replace: the checkpoint the change needs was forgotten by Forget above";
    point "a name rebound in its cell is read under its last binding"
      [
        "let bx = Quill_test_box.make 0\n\
         let m = Quill_test_box.get bx\n\
         let bx = \"s\"";
        "let n = m + String.length bx";
      ]
      (Edit (2, "let n = 0 + m + String.length bx"))
      "kept 1";
    point "a library's domain-local value keeps the checkpoint"
      [ "let x = 1"; "let v = Quill_test_box.local ()" ]
      (Edit (1, "let x = 2"))
      "kept 0";
    point "a domain-local value notebook code set replaces the runner"
      [
        "let k = Domain.DLS.new_key (fun () -> 0)";
        "let () = Domain.DLS.set k 5";
        "let v = Domain.DLS.get k";
      ]
      (Edit (2, "let () = ()"))
      "replace: domain-local state that notebook code made changed";
    point "a domain joined in its cell keeps the checkpoint"
      [ "let v = Domain.join (Domain.spawn (fun () -> 1))"; "let w = v + 1" ]
      (Edit (2, "let w = v + 2"))
      "kept 1";
    point "a domain still running replaces the runner"
      [
        "let m = Mutex.create ()\nlet () = Mutex.lock m";
        "let d = Domain.spawn (fun () -> Mutex.lock m)";
        "let n = 1";
      ]
      (Edit (3, "let n = 2"))
      "replace: another domain is running, so the runner cannot read the \
       notebook's state";
  ]

let restore_points =
  cases "the restore point"
    ~id:(fun p -> p.what)
    points
    (fun p ->
      with_session ~observers:p.observers p.notebook (fun s ->
          List.iter (fun step -> ignore (change s step)) p.before;
          match change s p.step with
          | Some reply -> equal string p.expected (describe reply)
          | None -> failf "%a asks the runner nothing" pp_step p.step))

(* Stop *)

(* Stop is SIGINT, and a test knows that the cell runs when the cell writes to a
   fifo: Windows has neither. *)
let posix () =
  if Sys.win32 then
    skip ~reason:"Stop is SIGINT, which Windows does not send" ()

(* [stop_running r] runs a cell that writes to a fifo then loops, and stops it
   once it wrote. *)
let stop_running r =
  let dir = Filename.temp_dir "quill-stop" "" in
  let fifo = Filename.concat dir "running" in
  Unix.mkfifo fifo 0o600;
  Fun.protect
    ~finally:(fun () ->
      Unix.unlink fifo;
      Unix.rmdir dir)
    (fun () ->
      let source =
        Printf.sprintf
          "let () =\n\
          \  n := 1;\n\
          \  Quill_test_box.later (fun () -> print_string \"waited\");\n\
          \  let oc = open_out %S in\n\
          \  output_char oc 'x';\n\
          \  close_out oc;\n\
          \  while true do incr n done"
          fifo
      in
      start_cell r (cell source);
      let ic = open_in fifo in
      ignore (input_char ic);
      close_in ic;
      Unix.kill r.pid Sys.sigint;
      ended r)

(* [answered r ~within] waits at most [within] seconds for the runner's next
   reply, so that a cell that never stops fails the test and is killed. *)
let answered r ~within =
  let fd = Unix.descr_of_in_channel r.replies in
  match Unix.select [ fd ] [] [] within with
  | [], _, _ -> failf "the runner did not answer within %gs" within
  | _ -> ()

(* [stop_typing r] runs a one-phrase cell that loops, and delivers Stop while
   the runner is held before typing it, after it checked for a Stop. *)
let stop_typing r =
  let dir = temp_dir () in
  let signal = Filename.concat dir "signal"
  and until = Filename.concat dir "until" in
  Unix.mkfifo signal 0o600;
  Unix.mkfifo until 0o600;
  ignore
    (run_cell r
       (Printf.sprintf "let () = Quill_test_box.hold ~signal:%S ~until:%S"
          signal until));
  (* A writer, so that the runner's open of [until] returns and its read
     waits. *)
  let gate = Unix.openfile until [ O_RDWR; O_CLOEXEC ] 0 in
  Fun.protect ~finally:(fun () -> Unix.close gate) @@ fun () ->
  start_cell r (cell "let () = while true do incr n done");
  In_channel.with_open_bin signal (fun ic -> ignore (input_char ic));
  Unix.kill r.pid Sys.sigint;
  ignore (Unix.write_substring gate "x" 0 1);
  answered r ~within:10.;
  ended r

let stops =
  group "Stop"
    [
      test "stops a phrase as its code starts, when Stop lands as it is typed"
        (fun () ->
          posix ();
          with_runner (fun r ->
              ignore (run_cell r "let n = ref 0");
              let o = stop_typing r in
              equal bool true o.stopped;
              equal (option string)
                (Some "File \"nb.md\", line 1, characters 0-34:\nInterrupted.\n")
                o.error;
              let after = run_cell r "let ran = !n > 0" in
              equal string "val ran : bool = false\n" (view after).text));
      test "stops a phrase as it is typed in a cell that took SIGALRM"
        (fun () ->
          posix ();
          with_runner (fun r ->
              ignore
                (run_cell r
                   "let n = ref 0\n\
                    let () = Sys.set_signal Sys.sigalrm (Sys.Signal_handle \
                    (fun _ -> ()))");
              equal bool true (stop_typing r).stopped));
      test "stops a running cell, which keeps what it computed" (fun () ->
          posix ();
          with_runner (fun r ->
              ignore (run_cell r "let n = ref 0");
              let o = stop_running r in
              equal bool true o.stopped;
              equal (option string)
                (Some
                   "File \"nb.md\", lines 1-7, characters 0-27:\nInterrupted.\n")
                o.error;
              equal string "waited" (view o).text;
              let after = run_cell r "let ran = !n > 0" in
              equal string "val ran : bool = true\n" (view after).text;
              equal bool false after.stopped;
              equal string "kept 2"
                (describe (ask r (Restore { cell = 3; cells = [] })))));
      test "stops a cell whose wait keeps raising" (fun () ->
          posix ();
          with_runner (fun r ->
              let fifo = Filename.concat (temp_dir ()) "waiting" in
              Unix.mkfifo fifo 0o600;
              start_cell r
                (cell
                   (Printf.sprintf
                      "let first = ref true\n\
                       let w () : unit =\n\
                      \  if !first then begin\n\
                      \    first := false;\n\
                      \    close_out (open_out %S)\n\
                      \  end;\n\
                      \  failwith \"x\";;\n\
                       #install_wait w"
                      fifo));
              In_channel.with_open_bin fifo (fun ic ->
                  ignore (In_channel.input_all ic));
              Unix.kill r.pid Sys.sigint;
              answered r ~within:2.;
              let o = ended r in
              equal bool true o.stopped;
              let reports =
                String.split_on_char '\n' (Option.value ~default:"" o.error)
                |> List.filter (( <> ) "")
              in
              equal (list string)
                [ "Exception: Failure \"x\"." ]
                (List.sort_uniq String.compare reports)));
      test "stops the next cell when Stop lands between cells" (fun () ->
          posix ();
          with_runner (fun r ->
              ignore (run_cell r "let a = 1");
              (* The reply to [Forget] comes after the previous cell ended, so
                 the SIGINT lands while the runner waits between cells. *)
              equal string "forgot" (describe (ask r (Forget 1)));
              Unix.kill r.pid Sys.sigint;
              equal string "forgot" (describe (ask r (Forget 1)));
              let o = view (run_cell r "let b = a + 1") in
              equal views [ { text = ""; error = None; stopped = true } ] [ o ];
              let after = view (run_cell r "let b = a + 1") in
              equal views
                [
                  { text = "val b : int = 2\n"; error = None; stopped = false };
                ]
                [ after ]));
      test "a run that unstops forgets a Stop that landed between cells"
        (fun () ->
          posix ();
          with_runner (fun r ->
              ignore (run_cell r "let a = 1");
              equal string "forgot" (describe (ask r (Forget 1)));
              Unix.kill r.pid Sys.sigint;
              start_cell ~unstop:true r (cell "let b = a + 1");
              equal views
                [
                  { text = "val b : int = 2\n"; error = None; stopped = false };
                ]
                [ view (ended r) ]));
    ]

(* Displays *)

let opened at id data = P.Opened { at; mime = "text/plain"; id; data }
let shown id data text = P.Display { mime = "text/plain"; id; data; text }

let pp_output ppf = function
  | P.Text s -> Format.fprintf ppf "Text %S" s
  | Display { id; data; text; _ } ->
      Format.fprintf ppf "Display (%S, %S, %S)" id data text

let outputs_t = list (Testable.make ~pp:pp_output ~equal:( = ))

(* Captures and their marks, with what a cell shows of them. *)
let cuts =
  [
    ( "a display with an earlier display's id takes its place",
      ("a[1]b[2]c", [ opened 1 "p" "1"; P.Closed 4; opened 5 "p" "2"; Closed 8 ]),
      [ P.Text "a"; shown "p" "2" "[2]"; Text "b"; Text "c" ] );
    ( "an empty id replaces nothing",
      ("[1][2]", [ opened 0 "" "1"; Closed 3; opened 3 "" "2"; Closed 6 ]),
      [ shown "" "1" "[1]"; shown "" "2" "[2]" ] );
    ( "displays of other ids stay",
      ("[1][2]", [ opened 0 "p" "1"; Closed 3; opened 3 "q" "2"; Closed 6 ]),
      [ shown "p" "1" "[1]"; shown "q" "2" "[2]" ] );
    ( "a display takes the line feed after it",
      ( "[1]\n[2]\nend\n",
        [ opened 0 "p" "1"; Closed 3; opened 4 "p" "2"; Closed 7 ] ),
      [ shown "p" "2" "[2]"; Text "end\n" ] );
    ( "a display takes the CRLF after it",
      ("[1]\r\nend\r\n", [ opened 0 "" "1"; Closed 3 ]),
      [ shown "" "1" "[1]"; Text "end\r\n" ] );
    ( "the text before a display drops the blanks that end it",
      ( "a \t[1] b \n  [2]\n",
        [ opened 3 "" "1"; Closed 6; opened 12 "" "2"; Closed 15 ] ),
      [ P.Text "a"; shown "" "1" "[1]"; Text " b \n"; shown "" "2" "[2]" ] );
    ( "blanks alone before a display are no text",
      ("  [1]", [ opened 2 "" "1"; Closed 5 ]),
      [ shown "" "1" "[1]" ] );
    ( "marks past the capture's end are ignored",
      ("ab", [ opened 1 "p" "1"; P.Closed 2; opened 5 "p" "2" ]),
      [ P.Text "a"; shown "p" "1" "b" ] );
    ( "a tag still open runs to the end",
      ("a[1", [ opened 1 "p" "1" ]),
      [ P.Text "a"; shown "p" "1" "[1" ] );
  ]

(* A simpler cutter, the reference of the streaming one: it cuts the whole
   capture at its reached marks, then puts each named display in the place of
   the first of its id. *)
let reference text marks =
  let len = String.length text in
  let marks =
    List.filter
      (function P.Opened { at; _ } -> at <= len | Closed at -> at <= len)
      marks
  in
  let sub a b = String.sub text a (b - a) in
  let add_text acc a b = if b > a then P.Text (sub a b) :: acc else acc in
  let rec unblank from e =
    if e > from && (text.[e - 1] = ' ' || text.[e - 1] = '\t') then
      unblank from (e - 1)
    else e
  in
  let rec outside acc from = function
    | [] -> List.rev (add_text acc from len)
    | P.Closed _ :: rest -> outside acc from rest
    | Opened { at; mime; id; data } :: rest ->
        inside (add_text acc from (unblank from at)) (at, mime, id, data) 0 rest
  and inside acc ((at, mime, id, data) as o) depth = function
    | [] -> List.rev (P.Display { mime; id; data; text = sub at len } :: acc)
    | Opened _ :: rest -> inside acc o (depth + 1) rest
    | Closed stop :: rest when depth = 0 ->
        let rest_text = String.sub text stop (len - stop) in
        let feed =
          if String.starts_with ~prefix:"\n" rest_text then 1
          else if String.starts_with ~prefix:"\r\n" rest_text then 2
          else 0
        in
        outside
          (P.Display { mime; id; data; text = sub at stop } :: acc)
          (stop + feed) rest
    | Closed _ :: rest -> inside acc o (depth - 1) rest
  in
  let cut = outside [] 0 marks in
  let named = function
    | P.Display { id; _ } when id <> "" -> Some id
    | _ -> None
  in
  let latest id =
    List.fold_left
      (fun l o -> if named o = Some id then o else l)
      P.(Text "")
      cut
  in
  let rec keep seen = function
    | [] -> []
    | o :: rest -> (
        match named o with
        | None -> o :: keep seen rest
        | Some id when List.mem id seen -> keep seen rest
        | Some id -> latest id :: keep (id :: seen) rest)
  in
  keep [] cut

(* A capture as what a cell printed: text, and displays with their own text,
   which may hold a display. *)
type piece = Plain of string | Shown of string * string * piece list

let rec pp_piece ppf = function
  | Plain s -> Format.fprintf ppf "%S" s
  | Shown (id, data, inner) ->
      Format.fprintf ppf "[%s=%s %a]" id data
        (Format.pp_print_list pp_piece)
        inner

(* [capture pieces ~open_last] is the text and marks of [pieces], whose last
   display is left open when [open_last]. *)
let capture pieces ~open_last =
  let b = Buffer.create 64 and marks = ref [] in
  let rec put ~last = function
    | Plain s -> Buffer.add_string b s
    | Shown (id, data, inner) ->
        marks :=
          P.Opened { at = Buffer.length b; mime = "text/plain"; id; data }
          :: !marks;
        List.iter (put ~last:false) inner;
        if not (last && open_last) then
          marks := P.Closed (Buffer.length b) :: !marks
  in
  let n = List.length pieces in
  List.iteri (fun i p -> put ~last:(i = n - 1) p) pieces;
  (Buffer.contents b, List.rev !marks)

let text_gen =
  Gen.map (String.concat "")
    (Gen.list ~size:(Gen.int_range 0 3)
       (Gen.of_list [ "a"; " "; "\n"; "\r\n" ]))

let id_gen = Gen.of_list [ ""; "p"; "q" ]

let piece_gen =
  let leaf = Gen.map (fun s -> Plain s) text_gen in
  let display inner =
    Gen.map
      (fun ((id, data), inner) -> Shown (id, data, inner))
      (Gen.pair (Gen.pair id_gen (Gen.of_list [ "1"; "2"; "3" ])) inner)
  in
  Gen.with_pp pp_piece
    (Gen.frequency
       [
         (2, leaf);
         (3, display (Gen.list ~size:(Gen.int_range 0 2) leaf));
         ( 1,
           display
             (Gen.list ~size:(Gen.int_range 0 2)
                (Gen.frequency
                   [
                     (2, leaf);
                     (1, display (Gen.list ~size:(Gen.int_range 0 1) leaf));
                   ])) );
       ])

let streams =
  prop "a capture read as it grows shows what cutting what it reached shows"
    (Gen.triple
       (Gen.list ~size:(Gen.int_range 0 8) piece_gen)
       Gen.bool
       (Gen.list ~size:(Gen.int_range 0 6) (Gen.int_range 0 4)))
  @@ fun (pieces, open_last, steps) ->
  let text, marks = capture pieces ~open_last in
  let len = String.length text in
  cover "two displays share an id"
    (List.length
       (List.filter
          (function P.Opened { id; _ } -> id = "p" | _ -> false)
          marks)
    >= 2);
  cover "a line feed follows a display"
    (List.exists
       (function
         | P.Closed stop -> stop < len && text.[stop] = '\n' | _ -> false)
       marks);
  cover "a CRLF follows a display"
    (List.exists
       (function
         | P.Closed stop -> stop + 1 < len && text.[stop] = '\r' | _ -> false)
       marks);
  cover "blanks precede a display"
    (List.exists
       (function
         | P.Opened { at; _ } -> at > 0 && text.[at - 1] = ' ' | _ -> false)
       marks);
  cover "a display holds a display"
    (List.exists
       (function
         | Shown (_, _, inner) ->
             List.exists (function Shown _ -> true | _ -> false) inner
         | _ -> false)
       pieces);
  cover "a display is left open"
    (open_last && List.exists (function Shown _ -> true | _ -> false) pieces);
  let c = P.cut () in
  List.iter (P.mark c) marks;
  let fed = ref 0 in
  let feed upto =
    let upto = min upto (String.length text) in
    P.feed c (String.sub text !fed (upto - !fed));
    fed := upto;
    equal
      ~msg:(Printf.sprintf "after %d bytes" upto)
      outputs_t
      (reference (String.sub text 0 upto) marks)
      (P.shown c)
  in
  List.iter (fun step -> feed (!fed + step)) steps;
  feed (String.length text)

(* Cells that install a printer displaying a [w] as its [n] letters. *)
let display_printer =
  [
    {|type w = W of int
let pp ppf (W n) =
  Format.pp_open_stag ppf (Format.String_tag "quill.display\ntext/plain\n\nw");
  Format.pp_print_string ppf (String.make n 'w');
  Format.pp_close_stag ppf ()|};
    "#install_printer pp";
  ]

(* Wider than a toplevel's margin, so that an answer breaks before it. *)
let wide = 100
let ws n = shown "" "w" (String.make n 'w')

(* Cells, with what they show once [display_printer] ran. *)
let answers =
  [
    ("an answer on one line", "let v = W 3", [ P.Text "val v : w ="; ws 3 ]);
    ( "an answer that breaks before its value",
      Printf.sprintf "let v = W %d" wide,
      [ P.Text "val v : w =\n"; ws wide ] );
    ( "two answers",
      "let a = W 1\nlet b = W 2",
      [ P.Text "val a : w ="; ws 1; Text "val b : w ="; ws 2 ] );
    ( "a display inside a line",
      {|let () = Format.printf "a %a b@." pp (W 3)|},
      [ P.Text "a"; ws 3; Text " b\n" ] );
    ( "a display at the end of a cell",
      {|let () = Format.printf "a %a" pp (W 3)|},
      [ P.Text "a"; ws 3 ] );
  ]

(* More text than a cut keeps before it drops what it cut. *)
let long_text = 70_000

let compacts =
  test "a capture longer than a cut keeps shows what cutting it shows"
  @@ fun () ->
  let text, marks =
    capture ~open_last:true
      [
        Shown ("p", "1", [ Plain "[1]" ]);
        Plain ("\n" ^ String.make long_text 'a' ^ "\n");
        Shown ("q", "2", [ Plain "[2]" ]);
        Plain (String.make long_text 'b');
        Shown ("p", "3", [ Plain "[3]" ]);
        Plain "\n";
        Shown ("q", "4", [ Plain "[4" ]);
      ]
  in
  let c = P.cut () in
  List.iter (P.mark c) marks;
  let step = 9_999 in
  let rec feed fed =
    let upto = min (fed + step) (String.length text) in
    P.feed c (String.sub text fed (upto - fed));
    equal
      ~msg:(Printf.sprintf "after %d bytes" upto)
      outputs_t
      (reference (String.sub text 0 upto) marks)
      (P.shown c);
    if upto < String.length text then feed upto
  in
  feed 0

(* Memory *)

(* The bytes of each figure a loop draws again. *)
let figure_bytes = 16_384
let gc_rounds = 3

let live_words () =
  for _ = 1 to gc_rounds do
    Gc.full_major ()
  done;
  (Gc.stat ()).live_words

let redraws =
  test "a figure drawn again keeps only its last data" @@ fun () ->
  let c = P.cut () in
  let fed = ref 0 in
  let redraw () =
    P.mark c
      (Opened
         {
           at = !fed;
           mime = "image/svg+xml";
           id = "f";
           data = String.make figure_bytes 'x';
         });
    P.feed c "[f]";
    P.mark c (Closed (!fed + 3));
    P.feed c "\n";
    fed := !fed + 4;
    equal int 1 (List.length (P.shown c))
  in
  redraw ();
  let before = live_words () in
  for _ = 1 to 1000 do
    redraw ()
  done;
  let after = live_words () in
  less int ~than:(4 * figure_bytes / (Sys.word_size / 8)) (after - before);
  (* [c] is still live when the words are counted. *)
  equal int 1 (List.length (P.shown c))

let displays =
  group "Displays"
    [
      cases "a cell's capture is cut at its marks"
        ~id:(fun (n, _, _) -> n)
        cuts
        (fun (_, (text, marks), expected) ->
          equal outputs_t expected (P.outputs text marks));
      streams;
      compacts;
      redraws;
      test "a display tag's lines are its MIME type, its id and its bytes"
        (fun () ->
          with_runner (fun r ->
              let o =
                run_cell r
                  "let () =\n\
                  \  Format.printf \"a@{<quill.display\\ntext/plain\\nloss\\n\\\n\
                  \                   0.5>loss@}@.\""
              in
              equal outputs_t
                [
                  P.Text "a";
                  Display
                    {
                      mime = "text/plain";
                      id = "loss";
                      data = "0.5";
                      text = "loss";
                    };
                ]
                o.outputs));
      cases "a toplevel's displays leave no blanks around them"
        ~id:(fun (n, _, _) -> n)
        answers
        (fun (_, source, expected) ->
          with_runner (fun r ->
              List.iter
                (fun cell -> equal (option string) None (run_cell r cell).error)
                display_printer;
              equal outputs_t expected (run_cell r source).outputs));
    ]

(* Forget *)

let forgets =
  test "Forget above frees a value only the forgotten checkpoints hold"
    (fun () ->
      with_runner (fun r ->
          let cells =
            [
              "let big = Array.make 100_000 0";
              "let w = Weak.create 1\nlet () = Weak.set w 0 (Some big)";
              "let big = 0";
            ]
          in
          ignore (run_all r cells);
          let alive () =
            (view
               (run_cell r
                  "let () = Gc.full_major ()\nlet alive = Weak.check w 0"))
              .text
          in
          equal string "val alive : bool = true\n" (alive ());
          equal string "forgot" (describe (ask r (Forget 4)));
          equal string "val alive : bool = false\n" (alive ())))

(* Answers *)

let answers =
  cases "an expression's answer shows its value"
    ~id:(fun (source, _) -> source)
    [
      ("1 + 1", "- : int = 2\n");
      ("let _ = 1 + 1", "- : int = 2\n");
      ("let x = 1;;\nx + 1", "val x : int = 1\n- : int = 2\n");
      ("[]", "- : 'a list = []\n");
    ]
    (fun (source, expected) ->
      with_runner (fun r ->
          equal string expected (view (run_cell r source)).text))

(* Type paths *)

(* Canvas's interface names Quill_test_paths__.Shape, the path through dune's
   alias module, which the library's main module makes public as
   Quill_test_paths.Shape. Hidden is a private module: no public module names
   it, so its path stays as the compiler prints it, and a cell cannot read its
   interface, so its value is <abstr>. A cell's own Quill_test_paths shadows the
   library's, so Quill_test_paths.Shape no longer names the sibling and the path
   stays, in a later cell as in the cell that shadows. Each case is the last
   cell's output and error. *)
let type_paths =
  let shadow =
    "module Quill_test_paths = struct module Shape = struct type t = int end \
     end"
  in
  cases "answers name a public module for its alias module's path"
    ~id:(fun (cells, _) -> String.concat " ;; " cells)
    [
      ( [ "Quill_test_paths.Canvas.area" ],
        "- : Quill_test_paths.Shape.t -> float = <fun>\n" );
      ( [ "Quill_test_paths.Canvas.first" ],
        "- : Quill_test_paths.Shape.t = Quill_test_paths.Shape.Square\n" );
      ( [ "Quill_test_paths.Canvas.unit" ],
        "- : Quill_test_paths.Shape.size = {Quill_test_paths.Shape.side = 1.}\n"
      );
      ( [ "Quill_test_paths.Canvas.secret" ],
        "- : Quill_test_paths__.Hidden.t -> int = <fun>\n" );
      ( [ "Quill_test_paths.Canvas.token" ],
        "- : Quill_test_paths__.Hidden.t = <abstr>\n" );
      ( [ "raise Quill_test_paths.(Canvas.Bad Shape.Circle)" ],
        "File \"nb.md\", line 1, characters 0-48:\n\
         Exception: Quill_test_paths.Canvas.Bad Quill_test_paths.Shape.Circle.\n"
      );
      ( [ "#show Quill_test_paths.Canvas" ],
        "module Canvas = Quill_test_paths.Canvas\n\
         module Canvas = Quill_test_paths.Canvas\n\
         module Canvas :\n\
        \  sig\n\
        \    val area : Quill_test_paths.Shape.t -> float\n\
        \    val first : Quill_test_paths.Shape.t\n\
        \    val unit : Quill_test_paths.Shape.size\n\
        \    val secret : Quill_test_paths__.Hidden.t -> int\n\
        \    val token : Quill_test_paths__.Hidden.t\n\
        \    exception Bad of Quill_test_paths.Shape.t\n\
        \    type Quill_test_paths.Shape.ext += Triangle\n\
        \  end\n" );
      ( [ "Quill_test_paths.Canvas.area 1." ],
        "File \"nb.md\", line 1, characters 29-31:\n\
         Error: The constant 1. has type float but an expression was expected \
         of type\n\
        \         Quill_test_paths.Shape.t = Quill_test_paths.Shape.t\n" );
      ( [ "let e = (Failure \"x\", Some Quill_test_paths.Canvas.first)" ],
        "val e : exn * Quill_test_paths.Shape.t option =\n\
        \  (Failure \"x\", Some Quill_test_paths.Shape.Square)\n" );
      ( [
          "exception E of Quill_test_paths.Shape.t\n\
           let () = raise (E Quill_test_paths.Canvas.first)";
        ],
        "exception E of Quill_test_paths.Shape.t\n\
         File \"nb.md\", line 2, characters 0-48:\n\
         Exception: E Quill_test_paths.Shape.Square.\n" );
      ( [
          shadow
          ^ "\n\
             let f = Quill_test_paths__.Canvas.area\n\
             let g = (Quill_test_paths__.Canvas.first : \
             Quill_test_paths__.Shape.t)";
        ],
        "module Quill_test_paths : sig module Shape : sig type t = int end end\n\
         val f : Quill_test_paths__.Shape.t -> float = <fun>\n\
         val g : Quill_test_paths__.Shape.t = Quill_test_paths__.Shape.Square\n"
      );
      ( [ "let a = Quill_test_paths.Canvas.area"; shadow; "a" ],
        "- : Quill_test_paths__.Shape.t -> float = <fun>\n" );
    ]
    (fun (cells, expected) ->
      with_runner (fun r ->
          let last = List.nth (run_all r cells) (List.length cells - 1) in
          equal string expected (last.text ^ Option.value ~default:"" last.error)))

(* Weak type names *)

let weak_names =
  cases "answers name weak type variables"
    ~id:(fun (source, _) -> source)
    [
      ("let r = ref []", "val r : '_weak1 list ref = {contents = []}\n");
      ( "let r : 'a list ref = ref []",
        "val r : '_a list ref = {contents = []}\n" );
    ]
    (fun (source, expected) ->
      with_runner (fun r ->
          equal string expected (view (run_cell r source)).text))

(* Waits *)

let waits =
  cases "every cell ends with the waits"
    ~id:(fun (what, _, _) -> what)
    [
      ( "output of work in flight belongs to its cell",
        "let () = Quill_test_box.later (fun () -> print_string \"done\")",
        { text = "done"; error = None; stopped = false } );
      ( "a failure of work in flight fails its cell",
        "let () = Quill_test_box.later (fun () -> failwith \"later\")",
        {
          text = "";
          error = Some "Exception: Failure \"later\".\n";
          stopped = false;
        } );
      ( "every failure of work in flight fails its cell, oldest first",
        "let () = Quill_test_box.later (fun () -> failwith \"one\")\n\
         let () = Quill_test_box.later (fun () -> print_string \"between\")\n\
         let () = Quill_test_box.later (fun () -> failwith \"two\")",
        {
          text = "between";
          error =
            Some "Exception: Failure \"one\".\nException: Failure \"two\".\n";
          stopped = false;
        } );
      ( "a cell's own failure comes first, then its work's",
        "let () = Quill_test_box.later (fun () -> failwith \"later\")\n\
         let () = failwith \"now\"",
        {
          text = "";
          error =
            Some
              "File \"nb.md\", line 2, characters 0-23:\n\
               Exception: Failure \"now\".\n\
               Exception: Failure \"later\".\n";
          stopped = false;
        } );
    ]
    (fun (_, source, expected) ->
      with_runner (fun r ->
          equal views [ expected ] [ view (run_cell r source) ];
          equal views
            [ { text = "val x : int = 1\n"; error = None; stopped = false } ]
            [ view (run_cell r "let x = 1") ]))

(* Where a failure is *)

(* A failure names the bytes of the cell its first location names: what the type
   checker or the parser points at, the phrase that raised, or the refused
   directive. A [.fails] cell's locations are the toplevel's own, and still name
   its bytes. *)
let error_spans =
  cases "A failure names the bytes of the cell it is in"
    ~id:(fun (n, _, _, _) -> n)
    [
      ("a type error", false, "let y : string = 1", Some (17, 18));
      ( "a type error in a .fails cell",
        true,
        "let y : string = 1",
        Some (17, 18) );
      ( "a type error on a later line",
        false,
        "let a = 1\nlet b : string =\n  a",
        Some (29, 30) );
      ("an unbound value", false, "let a = 1\nlet b = c", Some (18, 19));
      ( "an exception",
        false,
        "let a = 1\nlet () = failwith \"no\"",
        Some (10, 32) );
      ("a refused directive", false, "#load \"x.cma\"", Some (0, 13));
      ("a syntax error", false, "let a = 1\nlet b = )", Some (18, 19));
      ( "a type error after multi-byte text",
        false,
        "let s = \"\xc3\xa9\"\nlet y : string = 1",
        Some (30, 31) );
      ("a cell that ran", false, "let a = 1", None);
    ]
  @@ fun (_, fails, source, expected) ->
  with_runner @@ fun r ->
  start_cell r { (cell source) with fails };
  let o = ended r in
  equal
    ~msg:(Option.value ~default:"no error" o.error)
    (option (pair int int))
    expected o.at

(* Directives *)

let not_ready exe =
  let r, ready = launch exe ~observers:true in
  close r;
  match ready with Ok _ -> failf "the runner got ready" | Error e -> e

let near_misses_text =
  "Quill_test_near_top.of_int: an observer has type t -> int for an abstract \
   type t, and int is not abstract\n\
   Quill_test_near_top.of_int_box: an observer takes every instance of its \
   type, as 'a t -> int, and this one takes int Quill_test_near_top.box\n\
   Quill_test_near_top.count: an observer has type t -> int, and this one has \
   type int\n\
   Quill_test_near_top.second: Quill_test_near_top.box has the observer \
   Quill_test_near_top.first already\n\
   Quill_test_near_top.until: a wait has type unit -> unit, and this one has \
   type int -> unit"

let late_text =
  "Quill_test_near_top initialized before the runner, whose directives it may \
   call: link the runner, and the library that calls Quill_runner.init, before \
   every LIB.top"

let near_misses =
  test "a .top library's observer or wait of another type stops the runner"
  @@ fun () -> equal string near_misses_text (not_ready near)

let late =
  test "a .top library linked before the runner stops it" @@ fun () ->
  equal string late_text (not_ready near_late)

(* The .top library's directives reach the runner, and fail as they do in
   [near], only when quill.runner.boot initialized it first. *)
let boot_first =
  test "quill.runner.boot listed first initializes the runner before a .top"
  @@ fun () -> equal string near_misses_text (not_ready near_boot)

let boot_late =
  test "quill.runner.boot listed after a .top library stops the runner"
  @@ fun () -> equal string late_text (not_ready near_boot_late)

let unlinked =
  test "interfaces refuses a program linked without -linkall" @@ fun () ->
  equal string
    "PROGRAM: linked without -linkall, so it cannot tell the runner's units \
     from the offered ones"
    (In_channel.with_open_bin "near/unlinked.txt" In_channel.input_all)

(* A runner that links .top libraries links the toplevel, which it does not
   offer. Maindriver is a unit of it that only [-linkall] links. *)
let toplevel_hidden =
  cases "a cell cannot name the toplevel its runner links"
    ~id:(fun (exe, unit) -> exe ^ ", " ^ unit)
    [ (nx, "Toploop"); (nx, "Maindriver"); (printers, "Toploop") ]
  @@ fun (exe, unit) ->
  match fresh ~exe [ "module T = " ^ unit ] with
  | [ v ] ->
      contains ~sub:("Unbound module " ^ unit)
        (Option.value ~default:"no error" v.error)
  | vs -> failf "%d cells ran" (List.length vs)

(* A cell sees a library as its installed toplevel does: its private modules are
   unbound and their types abstract, whether the runner offers the library or
   links it only because an offered one requires it. *)
let private_types =
  cases "a type a library's private module defines prints as abstract"
    ~id:Fun.id
    [ "Quill_test_box.seal 1"; "Quill_test_box.inner 1" ]
  @@ fun source ->
  match fresh [ source ] with
  | [ v ] -> contains ~sub:"= <abstr>" v.text
  | vs -> failf "%d cells ran" (List.length vs)

let private_names =
  cases "a cell cannot name a library's private module"
    ~id:(fun (exe, unit) -> exe ^ ", " ^ unit)
    [
      (box, "Quill_test_box__Secret");
      (box, "Quill_test_inner__Hidden");
      (nx, "Rig__Def");
      (nx, "Nx_array__Shape");
    ]
  @@ fun (exe, unit) ->
  match fresh ~exe [ "module M = " ^ unit ] with
  | [ v ] ->
      contains ~sub:("Unbound module " ^ unit)
        (Option.value ~default:"no error" v.error)
  | vs -> failf "%d cells ran" (List.length vs)

(* Code compiled against the library with its private modules hidden ([-H]) sees
   through their types; a cell does not. *)
let private_fields =
  cases "a cell cannot reach into a type a private module defines" ~id:Fun.id
    [
      "(Quill_test_box.seal 1).Quill_test_box__Secret.hidden";
      "fun (s : Quill_test_box.sealed) -> s.hidden";
      "fun (s : Quill_test_box.inner) -> s.inside";
    ]
  @@ fun source ->
  match fresh [ source ] with
  | [ v ] -> contains ~sub:"Unbound" (Option.value ~default:"no error" v.error)
  | vs -> failf "%d cells ran" (List.length vs)

let private_modules =
  group "a library's private modules"
    [ private_types; private_names; private_fields ]

(* A module whose abstract type reaches a weak array, which a cell observes. *)
let weak_module =
  "module C : sig type t val make : unit -> t val count : t -> int end = \
   struct type t = int Weak.t let make () = Weak.create 1 let count _ = 0 end"

let in_cells =
  cases "a cell's directives"
    ~id:(fun (what, _, _) -> what)
    [
      ( "an observer of the wrong type fails the cell",
        [ "let f (x : int) = x;;\n#install_observer f"; "let n = 1" ],
        [
          {
            text = "val f : int -> int = <fun>\n";
            error =
              Some
                "File \"nb.md\", line 2, characters 18-19:\n\
                 Error: f: an observer has type t -> int for an abstract type \
                 t, and int is not abstract\n";
            stopped = false;
          };
          { text = "val n : int = 1\n"; error = None; stopped = false };
        ] );
      ( "an observer of a weak type fails the cell",
        [
          "module B : sig type 'a t end = struct type 'a t = 'a end\n\
           let f = (fun () -> fun (_ : 'a B.t) -> 0) ();;\n\
           #install_observer f";
        ],
        [
          {
            text =
              "module B : sig type 'a t end\nval f : '_a B.t -> int = <fun>\n";
            error =
              Some
                "File \"nb.md\", line 3, characters 18-19:\n\
                 Error: f: an observer takes every instance of its type, as 'a \
                 t -> int, and this one takes '_a B.t\n";
            stopped = false;
          };
        ] );
      ( "instances of the wrong type fail the cell",
        [ "let l (x : int) = [ x ];;\n#install_instances l" ],
        [
          {
            text = "val l : int -> int list = <fun>\n";
            error =
              Some
                "File \"nb.md\", line 2, characters 19-20:\n\
                 Error: l: instances have type unit -> t list, and these have \
                 type int -> int list\n";
            stopped = false;
          };
        ] );
      ( "instances of a type with no observer fail the cell",
        [ weak_module ^ "\nlet l () = [ C.make () ];;\n#install_instances l" ],
        [
          {
            text =
              "module C : sig type t val make : unit -> t val count : t -> int \
               end\n\
               val l : unit -> C.t list = <fun>\n";
            error =
              Some
                "File \"nb.md\", line 3, characters 19-20:\n\
                 Error: l: C.t has no observer: install one first\n";
            stopped = false;
          };
        ] );
      ( "an unbound wait fails the cell",
        [ "#install_wait nowhere" ],
        [
          {
            text = "";
            error =
              Some
                "File \"nb.md\", line 1, characters 14-21:\n\
                 Error: nowhere is unbound\n";
            stopped = false;
          };
        ] );
      ( "a wait that cannot return fails the cell",
        [ "let w () = failwith \"no\";;\n#install_wait w" ],
        [
          {
            text = "val w : unit -> 'a = <fun>\n";
            error =
              Some
                "File \"nb.md\", line 2, characters 14-15:\n\
                 Error: w: a wait returns, and one of type unit -> 'a can only \
                 raise or never return\n";
            stopped = false;
          };
        ] );
      ( "a wait of a weak type is fixed to unit",
        [
          "let r = ref [] let w x = r := x :: !r;;\n#install_wait w";
          "let fixed = (r : unit list ref) == r";
        ],
        [
          {
            text =
              "val r : '_weak1 list ref = {contents = []}\n\
               val w : '_weak1 -> unit = <fun>\n";
            error = None;
            stopped = false;
          };
          { text = "val fixed : bool = true\n"; error = None; stopped = false };
        ] );
      ( "a rejected wait of a weak type keeps it weak",
        [
          "let r = ref None let w x = r := Some x; 0;;\n#install_wait w";
          "let s = r";
        ],
        [
          {
            text =
              "val r : '_weak1 option ref = {contents = None}\n\
               val w : '_weak1 -> int = <fun>\n";
            error =
              Some
                "File \"nb.md\", line 2, characters 14-15:\n\
                 Error: w: a wait has type unit -> unit, and this one has type \
                 '_weak -> int\n";
            stopped = false;
          };
          {
            text = "val s : '_weak1 option ref = {contents = None}\n";
            error = None;
            stopped = false;
          };
        ] );
      ( "a primitive wait fails the cell",
        [ "#install_wait ignore" ],
        [
          {
            text = "";
            error =
              Some
                "File \"nb.md\", line 1, characters 14-20:\n\
                 Error: ignore is a primitive: name a function that calls it\n";
            stopped = false;
          };
        ] );
      ( "a primitive observer fails the cell",
        [
          "module B : sig type 'a t end = struct type 'a t = 'a end\n\
           external f : 'a B.t -> int = \"%identity\";;\n\
           #install_observer f";
        ],
        [
          {
            text =
              "module B : sig type 'a t end\n\
               external f : 'a B.t -> int = \"%identity\"\n";
            error =
              Some
                "File \"nb.md\", line 3, characters 18-19:\n\
                 Error: f is a primitive: name a function that calls it\n";
            stopped = false;
          };
        ] );
      ( "a wait ends every cell after its own",
        [
          "let q = Queue.create ()\n\
           let flush () = Queue.iter print_string q; Queue.clear q;;\n\
           #install_wait flush";
          "let () = Queue.add \"a\" q";
        ],
        [
          {
            text =
              "val q : '_weak1 Queue.t = <abstr>\n\
               val flush : unit -> unit = <fun>\n";
            error = None;
            stopped = false;
          };
          { text = "a"; error = None; stopped = false };
        ] );
    ]
    (fun (_, cells, expected) -> equal views expected (fresh cells))

(* A module whose values reach weak arrays, with an observer and a list of the
   values made, which a cell installs as instances; [all] is the list's body.
   The module reaches the values it made: without instances, it is unobservable
   itself. *)
let listing ?(instances = true) all =
  "module D : sig type t val make : unit -> t val count : t -> int val all : \
   unit -> t list end = struct type t = int Weak.t let made = ref [] let make \
   () = let w = Weak.create 1 in made := w :: !made; w let count _ = 0 let all \
   () = " ^ all ^ " end;;\n#install_observer D.count"
  ^ if instances then ";;\n#install_instances D.all" else ""

let listed =
  [ "let g = let d = D.make () in fun () -> D.count d"; "let v = g ()" ]

let observed_by_cells =
  cases "a cell's observer"
    ~id:(fun p -> p.what)
    [
      point "makes its type's values observable"
        [
          weak_module ^ ";;\n#install_observer C.count";
          "let c = C.make ()";
          "let v = 1";
        ]
        (Edit (3, "let v = 2"))
        "kept 2";
      point "installed again by a cell that runs again does nothing"
        [
          weak_module ^ ";;\n#install_observer C.count";
          "let c = C.make ()";
          "let v = 1";
        ]
        (Edit (1, weak_module ^ ";;\n#install_observer C.count"))
        "kept 0";
      point "'s instances make a closure that holds one observable"
        (listing "!made" :: listed)
        (Edit (3, "let v = g () + 0"))
        "kept 2";
      point
        "'s instances listed by a function that raises are read by \
         representation"
        (listing "failwith \"no list\"" :: listed)
        (Edit (3, "let v = g () + 0"))
        "kept 0, D of cell 1 is unobservable";
      point "'s instances installed again by a cell that runs again do nothing"
        (listing "!made" :: listed)
        (Edit (1, listing "!made"))
        "kept 0";
    ]
    (fun p ->
      match fresh_after p.notebook [ p.step ] with
      | [ (_, [ Some reply ]) ] -> equal string p.expected (describe reply)
      | _ -> failf "one change gives one reply")

let removed_instances =
  test "a restore above a cell's instances removes them" @@ fun () ->
  match
    fresh_after
      (listing "!made" :: listed)
      [
        Edit (1, listing ~instances:false "!made"); Edit (3, "let v = g () + 0");
      ]
  with
  | [ (_, [ Some first ]); (_, [ Some second ]) ] ->
      equal (list string)
        [ "kept 0"; "kept 0, D of cell 1 is unobservable" ]
        [ describe first; describe second ]
  | _ -> failf "each change gives one reply"

(* nx *)

(* [closing name] binds [f], a closure over an array on the software device
   [name]: [f true] closes the device, and [f false] reads the array. *)
let closing name =
  Printf.sprintf
    "let f =\n\
    \  let d = Result.get_ok (Rig.software %S) in\n\
    \  let module G = (val Nx.devices [ d ]) in\n\
    \  let x = Nx.place G.on (Nx.arange Nx.float32 0 4 1) in\n\
    \  fun close -> if close then (Rig.close d; 0.) else Nx.item [ 1 ] (Nx.add \
     x x)"
    name

let nx_points =
  cases "nx's values through nx.top's observer"
    ~id:(fun p -> p.what)
    [
      point "an edit of the last cell keeps the checkpoint before it"
        [
          "#require \"nx\"";
          "let x = Nx.create Nx.float32 [| 3 |] [| 1.; 2.; 3. |]";
          "let y = Nx.add x x";
        ]
        (Edit (3, "let y = Nx.mul x x"))
        "kept 2";
      point "a value donated below the checkpoint moves it before its cell"
        [
          "#require \"nx\"";
          "let f x = Nx.add x x";
          "let x = Nx.create Nx.float32 [| 2 |] [| 1.; 2. |]";
          "let n = 1";
          "let y = f (Nx.donate x)";
        ]
        (Edit (5, "let y = Nx.neg (f (Nx.donate x))"))
        "kept 2, x of cell 3 changed by cell 5";
      point "another array below a ref moves the restore point"
        [
          "#require \"nx\"";
          "let w = ref (Nx.zeros Nx.float32 [| 1 |])";
          "let () = w := Nx.add !w (Nx.ones Nx.float32 [| 1 |])";
          "let () = Nx.print !w";
        ]
        (Edit (3, "let () = w := Nx.add !w (Nx.full Nx.float32 [| 1 |] 2.)"))
        "kept 1, w of cell 2 changed by cell 3";
      point "a module holding a value, edited below, keeps the checkpoint"
        [
          "#require \"nx\"";
          "module M = struct let t = Nx.create Nx.float32 [| 2 |] [| 1.; 2. |] \
           end";
          "let s = Nx.add M.t M.t";
        ]
        (Edit (3, "let s = Nx.mul M.t M.t"))
        "kept 2";
      point "keys, arrays under a private type, are observed as arrays"
        [
          "#require \"nx\"";
          "let keys = Nx.Rng.split (Nx.Rng.key 0)";
          "let w = Nx.Rng.to_tensor keys.(0)";
        ]
        (Edit (3, "let w = Nx.Rng.to_tensor keys.(1)"))
        "kept 2";
      point "a set's module, its placement and its closure, is observed"
        [
          "#require \"nx\"";
          "module G = (val Nx.devices [ Result.get_ok (Rig.software \"g0\") ])";
          "let x = Nx.place G.on (Nx.arange Nx.float32 0 4 1)";
          "let y = Nx.place (G.split ~axis:0) (Nx.add x x)";
        ]
        (Edit (4, "let y = Nx.place (G.split ~axis:0) (Nx.mul x x)"))
        "kept 3";
      point "a closure holding an array, edited below, keeps the checkpoint"
        [
          "#require \"nx\"";
          "let f =\n\
          \  let x = Nx.create Nx.float32 [| 2 |] [| 1.; 2. |] in\n\
          \  fun () -> Nx.add x x";
          "let y = f ()";
        ]
        (Edit (3, "let y = Nx.mul (f ()) (f ())"))
        "kept 2";
      point
        "an abstract record holding an array, edited below, keeps the \
         checkpoint"
        [
          "#require \"nx\"";
          "module M : sig\n\
          \  type t\n\
          \  val v : t\n\
          \  val get : t -> Nx.host Nx.float32_t\n\
           end = struct\n\
          \  type t = { x : Nx.host Nx.float32_t }\n\
          \  let v = { x = Nx.ones Nx.float32 [| 2 |] }\n\
          \  let get r = r.x\n\
           end";
          "let r = M.v";
          "let y = Nx.add (M.get r) (M.get r)";
        ]
        (Edit (4, "let y = Nx.mul (M.get r) (M.get r)"))
        "kept 3";
      point "a device a closure reaches, lost below, moves the checkpoint"
        [
          "#require \"nx\"";
          "let f =\n\
          \  let d = Result.get_ok (Rig.software \"lost0\") in\n\
          \  let module G = (val Nx.devices [ d ]) in\n\
          \  let x = Nx.place G.on (Nx.arange Nx.float32 0 4 1) in\n\
          \  fun lose ->\n\
          \    if lose then Rig.lose d \"gone\";\n\
          \    Nx.item [ 1 ] (Nx.add x x)";
          "let z = try f true with Rig.Lost _ -> 0.";
          "let y = f false";
        ]
        (Edit (3, "let z = 0."))
        "kept 1, f of cell 2 changed by cell 3";
      point "a device a closure reaches, closed below, moves the checkpoint"
        [
          "#require \"nx\"";
          closing "closed0";
          "let z = f true";
          "let y = try f false with Rig.Lost _ -> 0.";
        ]
        (Edit (3, "let z = 0."))
        "kept 1, f of cell 2 is unobservable";
      point "a device that took a closed device's slot is observed"
        [
          "#require \"nx\"";
          "let () = Rig.close (Result.get_ok (Rig.software \"reused0\"))";
          "let g =\n\
          \  let d = Result.get_ok (Rig.software \"reused1\") in\n\
          \  let module G = (val Nx.devices [ d ]) in\n\
          \  let x = Nx.place G.on (Nx.arange Nx.float32 0 4 1) in\n\
          \  fun () -> Nx.item [ 1 ] (Nx.add x x)";
          "let n = 1";
          "let y = g ()";
        ]
        (Edit (5, "let y = g () +. 0."))
        "kept 4";
      point "a set minted again prints as a fresh run's"
        [
          "#require \"nx\"";
          "let d = Result.get_ok (Rig.software \"g1\")";
          "module G = (val Nx.devices [ d ])";
          "let x = Nx.place G.on (Nx.arange Nx.float32 0 4 1)";
        ]
        (Edit (3, "module G = (val Nx.devices [ d ]) (* again *)"))
        "kept 2";
    ]
    (fun p ->
      match fresh_after ~exe:nx p.notebook [ p.step ] with
      | [ (_, [ Some reply ]) ] -> equal string p.expected (describe reply)
      | _ -> failf "one change gives one reply")

let nx_checks =
  test "a check pending on a set raises in its cell, every failure there"
  @@ fun () ->
  with_runner ~exe:nx @@ fun r ->
  let errors =
    run_all r
      [
        "#require \"nx\"";
        "module S = (val Nx.devices [ Result.get_ok (Rig.software \"m0\") ])";
        "let () =\n\
        \  let ok = Nx.place S.on (Nx.create Nx.bool [| 2 |] [| true; false \
         |]) in\n\
        \  Nx.check Nx.Ptree.unit ok () (fun i () -> Failure (string_of_int \
         i.(0)));\n\
        \  Nx.check Nx.Ptree.unit ok () (fun _ () -> Failure \"again\")";
        "let x = 1";
      ]
    |> List.map (fun (v : view) -> v.error)
  in
  equal
    (list (option string))
    [
      None;
      None;
      Some "Exception: Failure \"1\".\nException: Failure \"again\".\n";
      None;
    ]
    errors

(* Inputs *)

let lr = "let lr = Quill.Input.float ~min:0. ~max:1. ~default:0.5 \"lr\""

let read_lr ?refused value =
  read
    {
      label = "lr";
      control = Float { min = 0.; max = 1.; step = None };
      default = "0.5";
      value;
      refused;
    }

(* A cell reads an input as the value set for its label when the input takes it,
   and as its default otherwise. *)
let input_values =
  let row name source values text = (name, source, values, text) in
  cases "an input is the value set, if it takes it, or its default"
    ~id:(fun (name, _, _, _) -> name)
    [
      row "a float without a value" lr []
        ("val lr : float = 0.5\n" ^ read_lr "0.5");
      row "a float set" lr
        [ ("lr", "0.25") ]
        ("val lr : float = 0.25\n" ^ read_lr "0.25");
      row "a float set to its bound" lr
        [ ("lr", "1") ]
        ("val lr : float = 1.\n" ^ read_lr "1");
      row "a float set above its range" lr
        [ ("lr", "1.5") ]
        ("val lr : float = 0.5\n" ^ read_lr ~refused:"1.5" "0.5");
      row "a float set to nan" lr
        [ ("lr", "nan") ]
        ("val lr : float = 0.5\n" ^ read_lr ~refused:"nan" "0.5");
      row "a float set to text" lr
        [ ("lr", "fast") ]
        ("val lr : float = 0.5\n" ^ read_lr ~refused:"fast" "0.5");
      row "another label set" lr
        [ ("mu", "0.25") ]
        ("val lr : float = 0.5\n" ^ read_lr "0.5");
      row "a float by steps"
        "let lr = Quill.Input.float ~step:0.25 ~min:0. ~max:1. ~default:0.5 \
         \"lr\""
        [ ("lr", "0.75") ]
        "val lr : float = 0.75\n\
         [read lr = \"0.75\", default \"0.5\", float 0 1 by 0.25]";
      row "an exact float"
        "let lr = Quill.Input.float ~min:0. ~max:1. ~default:0.1 \"lr\"" []
        "val lr : float = 0.1\n[read lr = \"0.1\", default \"0.1\", float 0 1]";
      row "an int set" "let n = Quill.Input.int ~min:1 ~max:9 ~default:3 \"n\""
        [ ("n", "7") ]
        "val n : int = 7\n[read n = \"7\", default \"3\", int 1 9]";
      row "an int set below its range"
        "let n = Quill.Input.int ~min:1 ~max:9 ~default:3 \"n\""
        [ ("n", "0") ]
        "val n : int = 3\n\
         [read n = \"3\", default \"3\", int 1 9, refused \"0\"]";
      row "an int set to a float"
        "let n = Quill.Input.int ~min:1 ~max:9 ~default:3 \"n\""
        [ ("n", "7.5") ]
        "val n : int = 3\n\
         [read n = \"3\", default \"3\", int 1 9, refused \"7.5\"]";
      row "a bool set" "let b = Quill.Input.bool ~default:false \"b\""
        [ ("b", "true") ]
        "val b : bool = true\n[read b = \"true\", default \"false\", bool]";
      row "a choice set"
        "let o = Quill.Input.choice ~default:\"sgd\" [ \"sgd\"; \"adam\" ] \
         \"o\""
        [ ("o", "adam") ]
        "val o : string = \"adam\"\n\
         [read o = \"adam\", default \"sgd\", choice sgd|adam]";
      row "a choice set to another string"
        "let o = Quill.Input.choice ~default:\"sgd\" [ \"sgd\"; \"adam\" ] \
         \"o\""
        [ ("o", "lion") ]
        "val o : string = \"sgd\"\n\
         [read o = \"sgd\", default \"sgd\", choice sgd|adam, refused \"lion\"]";
      row "a text set" "let t = Quill.Input.text ~default:\"\" \"t\""
        [ ("t", "two\nlines") ]
        "val t : string = \"two\\nlines\"\n\
         [read t = \"two\\nlines\", default \"\", text]";
      row "an input read twice in a cell"
        "let a = Quill.Input.int ~min:1 ~max:9 ~default:3 \"n\"\n\
         let b = Quill.Input.int ~min:1 ~max:9 ~default:3 \"n\""
        [ ("n", "4") ]
        "val a : int = 4\n\
         val b : int = 4\n\
         [read n = \"4\", default \"3\", int 1 9]";
    ]
    (fun (_, source, values, text) ->
      with_runner (fun r ->
          equal string text (view (run_cell ~values r source)).text))

(* A label names one input: declared again with another kind, range or default,
   it fails the cell; declared again alike, it reads the input. *)
let declarations =
  let float_lr = lr in
  let int_lr = "let lr = Quill.Input.int ~min:0 ~max:1 ~default:0 \"lr\"" in
  let wider_lr =
    "let lr = Quill.Input.float ~min:0. ~max:2. ~default:0.5 \"lr\""
  in
  cases "a label names one input"
    ~id:(fun (name, _, _) -> name)
    [
      ("the same declaration", [ float_lr; float_lr ], None);
      ("another kind", [ float_lr; int_lr ], Some "Invalid_argument");
      ("another range", [ float_lr; wider_lr ], Some "Invalid_argument");
      ( "another default",
        [
          float_lr;
          "let lr = Quill.Input.float ~min:0. ~max:1. ~default:0.25 \"lr\"";
        ],
        Some "Invalid_argument" );
      ( "another step",
        [
          float_lr;
          "let lr = Quill.Input.float ~step:0.1 ~min:0. ~max:1. ~default:0.5 \
           \"lr\"";
        ],
        Some "Invalid_argument" );
      ( "another label",
        [ float_lr; "let mu = Quill.Input.int ~min:0 ~max:1 ~default:0 \"mu\"" ],
        None );
    ]
    (fun (_, cells, error) ->
      match fresh cells with
      | [ first; second ] -> (
          equal ~msg:"the first declaration" (option string) None first.error;
          match error with
          | None -> equal ~msg:"the second" (option string) None second.error
          | Some sub -> contains ~sub (Option.value ~default:"" second.error))
      | vs -> failf "%d cells ran" (List.length vs))

(* A read reaches quill as it happens, so that a cell whose runner dies after
   the read still shows it. *)
let streamed_reads =
  test "a read reaches quill as it happens, before the runner dies" @@ fun () ->
  with_runner @@ fun r ->
  start_cell
    ~values:[ ("lr", "0.5") ]
    r
    (cell
       "let lr = Quill.Input.float ~min:0. ~max:1. ~default:0.001 \"lr\"\n\
        let () = print_string \"after\"; exit 0");
  match reply r with
  | P.Input i -> equal string "lr = 0.5" (i.label ^ " = " ^ i.value)
  | other -> failf "the runner answered %s" (describe other)

(* The labels declared are part of a checkpoint: a restore above a declaration
   forgets the label, and one below it keeps it. *)
let declared_labels =
  let int_lr = "let lr = Quill.Input.int ~min:0 ~max:1 ~default:0 \"lr\"" in
  cases "a restore puts back the labels declared"
    ~id:(fun (name, _, _) -> name)
    [
      ("above the declaration", Edit (1, int_lr), (0, None));
      ("below the declaration", Edit (2, int_lr), (1, Some "Invalid_argument"));
    ]
    (fun (_, step, (kept, error)) ->
      with_session [ lr; "let x = 1" ] (fun s ->
          (match change s step with
          | Some (P.Restored r) -> equal ~msg:"kept" int kept r.kept
          | Some reply -> failf "the runner answered %s" (describe reply)
          | None -> failf "the edit asked nothing");
          let changed = List.nth s.views kept in
          match error with
          | None ->
              equal ~msg:"the edited cell" (option string) None changed.error
          | Some sub -> contains ~sub (Option.value ~default:"" changed.error)))

(* A value set runs from the first cell that read its input, from the checkpoint
   above it, and a value set for an input no cell read runs nothing. A read
   counts whatever the cell did to the formatters. *)
let input_changes =
  let reading =
    [
      "let a = 1";
      "let f () = Quill.Input.int ~min:0 ~max:9 ~default:3 \"n\"";
      "let b = f ()";
      "let c = f () * 2";
    ]
  in
  let untagged =
    [
      "let () = Format.pp_set_mark_tags Format.std_formatter false";
      "let n = Quill.Input.int ~min:0 ~max:9 ~default:3 \"n\"";
    ]
  in
  cases "a value set runs from the first cell that read its input"
    ~id:(fun (name, _, _, _) -> name)
    [
      ("the first reader", reading, Set ("n", "5"), Some "kept 2");
      ("an input no cell read", reading, Set ("m", "5"), None);
      ( "a reader that stopped marking tags",
        untagged,
        Set ("n", "5"),
        Some "kept 1" );
    ]
    (fun (_, cells, step, expected) ->
      with_session cells (fun s ->
          let reply = change s step in
          equal (option string) expected (Option.map describe reply);
          equal views (fresh ~values:s.values s.cells) s.views))

(* Random notebooks *)

(* What a notebook exercises: the phrases that bind its names, and phrases that
   read and write them. [r] is every theme's but the focuses'. *)
type theme = { setup : string list; uses : string list }

let refs =
  {
    setup = [ "let r = ref 0" ];
    uses =
      [
        "let () = incr r";
        "let f () = incr r; !r";
        "let x = f ()";
        "let n = !r";
        "let q = r";
        "let q = ref !r";
        "let () = incr q";
        "let qv = !q";
        "let () = incr r; failwith \"boom\"";
      ];
  }

let themes =
  [
    {
      setup = [ "let cap : int ref list ref = ref []"; "let cb = ref 0" ];
      uses =
        [
          "let () = cap := [ cb ]";
          "let () = incr cb";
          "let cv = !cb";
          "let () = cap := []";
        ];
    };
    {
      setup =
        [ "let cw : int Weak.t list ref = ref []"; "let wb = Weak.create 1" ];
      uses =
        [
          "let () = cw := [ wb ]";
          "let () = Weak.set wb 0 (Some 1)";
          "let wg = Weak.get wb 0";
        ];
    };
    {
      setup = [ "let wq = ref 0" ];
      uses =
        [
          "let wt () = print_int !wq;;\n#install_wait wt;;";
          "let () = incr wq";
          "#install_observer Quill_test_box.observe;;";
        ];
    };
    {
      setup = [ "let hooks = ref []" ];
      uses =
        [
          "let () = hooks := (fun () -> !r) :: !hooks";
          "let hs = List.map (fun g -> g ()) !hooks";
        ];
    };
    {
      setup = [ "let h = Hashtbl.create 4" ];
      uses =
        [
          "let () = Hashtbl.replace h \"k\" !r";
          "let hv = Hashtbl.find_opt h \"k\"";
          "let hn = Hashtbl.length h";
        ];
    };
    {
      setup = [ "exception E of int ref\nlet e = E r" ];
      uses =
        [
          "let () = match e with E q -> incr q | _ -> ()";
          "let ev = match e with E q -> !q | _ -> -1";
        ];
    };
    {
      setup =
        [
          "module type S = sig val c : int ref end\n\
           let m = (module struct let c = ref 0 end : S)";
        ];
      uses =
        [
          "let () = let module M = (val m) in incr M.c";
          "let mc = let module M = (val m) in !M.c";
        ];
    };
    {
      setup =
        [
          "let lz = lazy (incr r; !r)";
          "let sq = Seq.memoize (Seq.map (fun i -> incr r; i) (List.to_seq [ \
           1; 2 ]))";
        ];
      uses = [ "let lv = Lazy.force lz"; "let sl = List.of_seq sq" ];
    };
    {
      setup = [ "let s1 = ref 0\nlet s2 = s1" ];
      uses =
        [
          "let s2 = ref !s1";
          "let () = incr s1";
          "let same = s1 == s2";
          "let sv = !s2";
        ];
    };
    {
      setup = [ "module M = struct let c = ref 0 end"; "module N = M" ];
      uses =
        [
          "open M";
          "let () = incr c";
          "let () = incr N.c";
          "let mv = !M.c";
          "module M = struct end";
          "include struct module M = struct let c = ref 5 end end";
          "module rec M : sig end = struct end";
        ];
    };
    {
      setup =
        [
          "module B = struct\n\
          \  external id : 'a -> 'a = \"%identity\"\n\
          \  exception E\n\
          \  let n = 1\n\
          \  module I = struct let bx = Quill_test_box.make 0 let c = ref 0 end\n\
          \  let br = ref 0\n\
           end";
        ];
      uses =
        [
          "let () = incr B.br";
          "let () = Quill_test_box.set B.I.bx 1";
          "let () = incr B.I.c";
          "let bv = (!B.br, Quill_test_box.get B.I.bx, !B.I.c)";
        ];
    };
    {
      setup = [ "let nr = ref ([ 1 ], ref 0)\nlet na = [| (1, ref 0) |]" ];
      uses =
        [
          "let () = nr := ([ 2 ], snd !nr)";
          "let nv = List.hd (fst !nr)";
          "let () = na.(0) <- (5, snd na.(0))";
          "let nav = fst na.(0)";
        ];
    };
    {
      setup =
        [
          "type st = A | B\n\
           type nat = Z | S of nat\n\
           let sr = ref A\n\
           let so = ref (Some A)\n\
           let sa = [| A |]\n\
           let zr = ref Z\n\
           let za = [| Z |]";
        ];
      uses =
        [
          "let () = sr := B; so := Some B; sa.(0) <- B";
          "let () = zr := S !zr; za.(0) <- S za.(0)";
          "let sv = (!sr = A, !so = Some A, sa.(0) = A)";
          "let zv = (!zr = Z, za.(0) = Z)";
        ];
    };
    {
      setup =
        [
          "type t = A | B\nlet pp ppf (_ : t) = Format.fprintf ppf \"<%d>\" !r";
          "#install_printer pp";
        ];
      uses = [ "#remove_printer pp"; "#install_printer pp"; "let a = A" ];
    };
    {
      setup =
        [
          "let () = Printexc.register_printer (fun _ -> Some (string_of_int \
           !r))";
        ];
      uses = [ "let es = Printexc.to_string Exit" ];
    };
    {
      setup =
        [
          "let rb = Quill_test_box.make 0\n\
           let rm = Quill_test_box.get rb\n\
           let rb = ref 1";
        ];
      uses = [ "let () = incr rb"; "let rn = rm + !rb" ];
    };
    {
      setup = [ "let ic = open_in \"data.txt\"" ];
      uses =
        [
          "let line = input_line ic";
          "let si = try input_line stdin with End_of_file -> \"eof\"";
        ];
    };
    {
      setup = [ "let bx = Quill_test_box.make 0" ];
      uses =
        [
          "let () = Quill_test_box.set bx (Quill_test_box.get bx + 1)";
          "let bv = Quill_test_box.get bx";
          "let () = Quill_test_box.later (fun () -> incr r)";
          "let () = Quill_test_box.later (fun () -> failwith \"later\")";
        ];
    };
    {
      setup = [ "let k = Domain.DLS.new_key (fun () -> 0)" ];
      uses =
        [
          "let ri = Random.int 1000";
          "let () = Random.init 3";
          "let () = Format.set_margin 30";
          "let big = List.init 12 (fun i -> i * 1000)";
          "[@@@warning \"-8\"]";
          "let g = function Some x -> x";
          "let () = Domain.DLS.set k 5";
          "let kv = Domain.DLS.get k";
          "let lv = Quill_test_box.local ()";
        ];
    };
  ]

(* Inputs, read where they are declared, through a closure and a lazy value, and
   declared again with another range. *)
let inputs =
  {
    setup = [ lr ];
    uses =
      [
        "let () = r := !r + int_of_float (10. *. lr)";
        "let n = Quill.Input.int ~min:0 ~max:9 ~default:3 \"n\"";
        "let fb () = Quill.Input.bool ~default:false \"b\"";
        "let ib = fb ()";
        "let nl = lazy (Quill.Input.int ~min:0 ~max:9 ~default:3 \"n\")";
        "let nv = Lazy.force nl + 1";
        "let n = Quill.Input.int ~min:0 ~max:5 ~default:3 \"n\"";
      ];
  }

(* The values a change sets: in an input's range, out of it, and its default. *)
let values =
  [
    ("lr", "0.25");
    ("lr", "0.75");
    ("lr", "0.5");
    ("lr", "2");
    ("n", "7");
    ("b", "true");
  ]

(* A focus is a theme whose binding comes first and one of whose phrases, its
   key, a cell below holds; an insertion between the two then moves the restore
   point for the focus's reason: a write, an unreadable value, a weak type
   fixed, randomization. *)
type focus = { theme : theme; key : string }

let focuses =
  [
    { theme = { setup = []; uses = [] }; key = "let () = incr r" };
    {
      theme =
        {
          setup = [ "let w = Weak.create 1" ];
          uses = [ "let () = Weak.set w 0 None"; "let wn = Weak.length w" ];
        };
      key = "let wc = Weak.check w 0";
    };
    {
      theme =
        {
          setup = [ "let wl = ref []" ];
          uses = [ "let ws : string list = !wl"; "let wn = List.length !wl" ];
        };
      key = "let () = ignore (!wl = [ 2.5 ])";
    };
    {
      theme =
        {
          setup = [];
          uses =
            [
              "let hr = Hashtbl.is_randomized ()";
              "let () = Printexc.register_printer (fun _ -> None)";
            ];
        };
      key = "let () = Hashtbl.randomize ()";
    };
  ]

type notebook = { first : string list; changes : step list }

let pp_notebook ppf nb =
  Format.fprintf ppf "@[<v>%a@,%a@]"
    (Format.pp_print_list (fun ppf c -> Format.fprintf ppf "%%%% cell@,%s" c))
    nb.first
    (Format.pp_print_list pp_step)
    nb.changes

let ( let+ ), ( and+ ), ( let* ) = Gen.(( let+ ), ( and+ ), ( let* ))

let notebook =
  let* focus =
    Gen.frequency
      [ (4, Gen.map Option.some (Gen.of_list focuses)); (1, Gen.constant None) ]
  in
  let* others = Gen.list ~size:(Gen.int_range 0 2) (Gen.of_list themes) in
  let* read = Gen.bool in
  let focused = Option.to_list (Option.map (fun f -> f.theme) focus) in
  let chosen =
    focused
    @ (refs :: (if read then [ inputs ] else []))
    @ List.sort_uniq compare others
  in
  let setup = List.concat_map (fun t -> t.setup) chosen in
  let uses = List.concat_map (fun t -> t.uses) chosen in
  let cell pool =
    Gen.map (String.concat "\n")
      (Gen.list ~size:(Gen.int_range 1 2) (Gen.of_list pool))
  in
  (* A position is reduced modulo the notebook's length when the change applies,
     so that it shrinks independently of the cells. Only a notebook with inputs
     sets values. *)
  let change =
    let+ kind = Gen.int_range 0 (if read then 11 else 9)
    and+ at = Gen.int_range 1 12
    and+ source = Gen.frequency [ (4, cell uses); (1, cell setup) ]
    and+ label, value = Gen.of_list values in
    match kind with
    | 0 | 1 | 2 | 3 | 4 -> Edit (at, source)
    | 5 | 6 -> Insert (at, source)
    | 7 | 8 -> Delete at
    | 9 -> Forget at
    | _ -> Set (label, value)
  in
  let+ used = Gen.list ~size:(Gen.int_range 1 4) (cell uses)
  and+ key_at = Gen.nat
  and+ insert_at = Gen.nat
  and+ inserted = cell uses
  and+ changes = Gen.list ~size:(Gen.int_range 1 2) change
  and+ label, value = Gen.of_list values in
  (* A notebook with inputs sets one last. *)
  let set = if read then [ Set (label, value) ] else [] in
  match focus with
  | None -> { first = setup @ used; changes = changes @ set }
  | Some f ->
      (* The key is cell [s + k + 1] of the notebook, below the [s] cells of
         setup and [k] used cells; the insertion is at or above it. *)
      let s = List.length setup and k = key_at mod (List.length used + 1) in
      let used = take k used @ (f.key :: drop k used) in
      let at = s + 1 + (insert_at mod (k + 1)) in
      {
        first = setup @ used;
        changes = (Insert (at, inserted) :: List.tl changes) @ set;
      }

(* [within n step] is [step] at a cell of a notebook of [n] cells. *)
let within n = function
  | Edit (k, s) -> if n = 0 then Insert (1, s) else Edit (1 + ((k - 1) mod n), s)
  | Insert (k, s) -> Insert (1 + ((k - 1) mod (n + 1)), s)
  | Delete k -> if n = 0 then Forget 1 else Delete (1 + ((k - 1) mod n))
  | Forget k -> Forget (1 + ((k - 1) mod (n + 1)))
  | Set _ as step -> step

let length_after n = function
  | Edit _ | Forget _ | Set _ -> n
  | Insert _ -> n + 1
  | Delete _ -> n - 1

(* Each case starts a runner per change. Eighty cases reach every covered label
   in all but about one run in a million, and take about 8 s on a quiet machine,
   which a loaded one can triple; [--prop-count] runs more. *)
let random_notebooks =
  prop ~count:80 ~timeout:120.
    "every output is a fresh run's on random notebooks"
    (Gen.with_pp pp_notebook notebook) (fun nb ->
      let _, steps =
        List.fold_left
          (fun (n, steps) step ->
            let step = within n step in
            (length_after n step, step :: steps))
          (List.length nb.first, [])
          nb.changes
      in
      let changes =
        let steps = List.rev steps in
        fresh_after ~observers:(observers nb.first steps) nb.first steps
      in
      let replies =
        List.concat_map (fun (_, r) -> List.filter_map Fun.id r) changes
      in
      let any f = List.exists f replies in
      cover "a value set ran from a cell that read it"
        (List.exists
           (function Set _, [ Some (P.Restored _) ] -> true | _ -> false)
           changes);
      cover "kept the checkpoint above the change"
        (any (function P.Restored { moved = None; _ } -> true | _ -> false));
      cover "moved by a changed value"
        (any (function
          | P.Restored { moved = Some (Changed _); _ } -> true
          | _ -> false));
      cover "moved by an unobservable value"
        (any (function
          | P.Restored { moved = Some (Unobservable _); _ } -> true
          | _ -> false));
      cover "moved by a weak type"
        (any (function
          | P.Restored { moved = Some (Retyped _); _ } -> true
          | _ -> false));
      cover "replaced the runner"
        (any (function P.Replace _ -> true | _ -> false));
      classify "forgot" (any (function P.Forgot -> true | _ -> false)))

(* A Gaussian holds the structure its caller gave, which may hold a mutable
   place: a write there changes the Gaussian. *)
let norn_points =
  test "a write into a Gaussian's mean moves the restore point" @@ fun () ->
  let notebook =
    [
      "#require \"norn\"";
      "let u : (Nx.host Nx.float64_t ref, Nx.host) Nx.Ptree.t =\n\
      \  Nx.Ptree.v (fun c r -> ref (Nx.Ptree.Walk.tensor c !r))";
      "let g =\n\
      \  Norn.Gaussian.diagonal u Nx.float64\n\
      \    ~mean:(ref (Nx.zeros Nx.float64 [| 2 |]))\n\
      \    ~scale:(ref (Nx.ones Nx.float64 [| 2 |]))";
      "let m = !(Norn.Gaussian.mean u g)";
      "let () = Norn.Gaussian.mean u g := Nx.ones Nx.float64 [| 2 |]";
    ]
  in
  let step = Edit (4, "let m = Nx.neg !(Norn.Gaussian.mean u g)") in
  match fresh_after ~exe:norn notebook [ step ] with
  | [ (_, [ Some reply ]) ] ->
      equal string "kept 2, g of cell 3 changed by cell 5" (describe reply)
  | _ -> failf "one change gives one reply"

(* Printers *)

let figure_source =
  "Hugin.line ~y:(Hugin.num (Nx.create Nx.float64 [| 3 |] [| 1.; 3.; 2. |])) ()"

let figure =
  Hugin.line ~y:(Hugin.num (Nx.create Nx.float64 [| 3 |] [| 1.; 3.; 2. |])) ()

let table_source =
  "Talon.v [ (\"n\", Talon.Column.v Talon.Type.int64 [| 1; 2 |]) ]"

let table = Talon.v [ ("n", Talon.Column.v Talon.Type.int64 [| 1; 2 |]) ]

(* The data of the display tag [Hugin.pp] prints for [f]: the tag's lines are
   [quill.display], the type and the id, then the data. *)
let displayed f =
  let tag = ref "" in
  let ppf = Format.formatter_of_buffer (Buffer.create 64) in
  Format.pp_set_tags ppf true;
  Format.pp_set_formatter_stag_functions ppf
    {
      (Format.pp_get_formatter_stag_functions ppf ()) with
      mark_open_stag =
        (function
        | Format.String_tag s ->
            tag := s;
            ""
        | _ -> "");
    };
  Format.fprintf ppf "%a@." Hugin.pp f;
  let after s i = String.index_from s i '\n' + 1 in
  let start = after !tag (after !tag (after !tag 0)) in
  String.sub !tag start (String.length !tag - start)

(* A display's data compared by digest, so that a failure prints no SVG. *)
let digested =
  List.map (function
    | P.Display d ->
        P.Display { d with data = Digest.to_hex (Digest.string d.data) }
    | o -> o)

(* An answer the toplevel prints as [prefix] and a value [pp] formats in a
   vertical box: its lines start at the column [prefix] ends. *)
let answer prefix pp v =
  let lines = String.split_on_char '\n' (Format.asprintf "%a" pp v) in
  let indent = "\n" ^ String.make (String.length prefix) ' ' in
  prefix ^ String.concat indent lines ^ "\n"

let printed =
  group "A .top library's printers"
    [
      test "a cell whose value is a figure displays it" (fun () ->
          with_runner ~exe:printers (fun r ->
              let o = run_cell r ("let fig = " ^ figure_source) in
              equal outputs_t
                (digested
                   [
                     P.Text "val fig : Hugin.t =";
                     Display
                       {
                         mime = "image/svg+xml";
                         id = "";
                         data = displayed figure;
                         text = "Figure of line marks";
                       };
                   ])
                (digested o.outputs)));
      test "a cell whose value is a table prints it" (fun () ->
          with_runner ~exe:printers (fun r ->
              equal string
                (answer "val t : Talon.t = " Talon.pp table)
                (view (run_cell r ("let t = " ^ table_source))).text));
      test "a cell whose value is a query prints its plan" (fun () ->
          let source = "let q = Talon.Query.of_table (" ^ table_source ^ ")" in
          with_runner ~exe:printers (fun r ->
              equal string
                (answer "val q : Talon.Query.t = " Talon.Query.pp
                   (Talon.Query.of_table table))
                (view (run_cell r source)).text));
      (* The runner declares hugin and talon, and links the .top of each library
         they require: nx.top and rig.top, whose devices it observes wherever it
         reads a figure or a closure by representation. *)
      test "an array in a closure, edited below, keeps its checkpoint"
        (fun () ->
          let notebook =
            [
              "let f =\n\
              \  let x = Nx.create Nx.float32 [| 2 |] [| 1.; 2. |] in\n\
              \  fun () -> Nx.add x x";
              "let n = 1";
              "let y = f ()";
            ]
          in
          match
            fresh_after ~exe:printers notebook [ Edit (2, "let n = 2") ]
          with
          | [ (_, [ Some reply ]) ] -> equal string "kept 1" (describe reply)
          | _ -> failf "one change gives one reply");
      test "a figure, edited below, keeps its checkpoint" (fun () ->
          let notebook = [ "let fig = " ^ figure_source; "let n = 1"; "fig" ] in
          match
            fresh_after ~exe:printers notebook [ Edit (2, "let n = 2") ]
          with
          | [ (_, [ Some reply ]) ] -> equal string "kept 1" (describe reply)
          | _ -> failf "one change gives one reply");
    ]

let () =
  Out_channel.with_open_text "data.txt" (fun oc ->
      output_string oc "one\ntwo\nthree\n");
  exit
  @@ run "quill_runner"
       [
         counterexamples;
         error_spans;
         restore_points;
         stops;
         displays;
         forgets;
         answers;
         type_paths;
         weak_names;
         waits;
         near_misses;
         late;
         boot_first;
         boot_late;
         toplevel_hidden;
         private_modules;
         unlinked;
         in_cells;
         observed_by_cells;
         removed_instances;
         nx_points;
         nx_checks;
         norn_points;
         printed;
         input_values;
         declarations;
         declared_labels;
         input_changes;
         streamed_reads;
         random_notebooks;
       ]
