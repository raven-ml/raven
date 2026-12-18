(* Run each GPU suite in its own directory, under one Dune job slot. NAME=VALUE
   sets a variable for the following programs until -- restores the inherited
   environment. Report every failure after the last suite. *)

let name binding =
  match String.index_opt binding '=' with
  | Some i when i > 0 ->
      let key = String.sub binding 0 i in
      Some (if Sys.win32 then String.lowercase_ascii key else key)
  | _ -> None

let inherited = Array.to_list (Unix.environment ())

let environment set =
  let names = List.filter_map name set in
  let keep b =
    match name b with Some n -> not (List.mem n names) | None -> true
  in
  Array.of_list (set @ List.filter keep inherited)

let spawn prog env =
  let here = Sys.getcwd () in
  let exe =
    Filename.concat Filename.current_dir_name (Filename.basename prog)
  in
  Fun.protect ~finally:(fun () -> Sys.chdir here) @@ fun () ->
  Sys.chdir (Filename.dirname prog);
  Unix.create_process_env exe [| exe |] env Unix.stdin Unix.stdout Unix.stderr

let run_one set prog =
  Printf.eprintf "suites.exe: %s\n%!" (String.concat " " (set @ [ prog ]));
  let pid = spawn prog (environment set) in
  match snd (Unix.waitpid [] pid) with
  | WEXITED 0 -> None
  | WEXITED n -> Some (Printf.sprintf "%s exited %d" prog n)
  | WSIGNALED n -> Some (Printf.sprintf "%s killed by signal %d" prog n)
  | WSTOPPED n -> Some (Printf.sprintf "%s stopped by signal %d" prog n)

let rec run set failed = function
  | [] -> List.rev failed
  | "--" :: rest -> run [] failed rest
  | arg :: rest when Option.is_some (name arg) -> run (arg :: set) failed rest
  | prog :: rest ->
      let failed =
        match run_one set prog with
        | None -> failed
        | Some message -> message :: failed
      in
      run set failed rest

let () =
  let failed = run [] [] (List.tl (Array.to_list Sys.argv)) in
  List.iter (Printf.eprintf "suites.exe: %s\n") failed;
  exit (if failed = [] then 0 else 1)
