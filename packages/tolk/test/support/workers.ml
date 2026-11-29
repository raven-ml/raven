(* Whether the command line or its mirrors already say how the tests run:
   [-j], [--stream] or [--in-process]. A word only taken for one, such as a
   filter that reads [-j], leaves the run to windtrap's own defaults. *)
let shaped args =
  let flag = function
    | "-j" | "--jobs" | "-s" | "--stream" | "--in-process" -> true
    | arg -> String.starts_with ~prefix:"--jobs=" arg
  in
  let set var =
    match Sys.getenv_opt var with None | Some "" -> false | Some _ -> true
  in
  List.exists flag args || set "WINDTRAP_JOBS" || set "WINDTRAP_STREAM"

let run ~preferred ~one_domain suite tests =
  let program = Sys.argv.(0) in
  let args = List.tl (Array.to_list Sys.argv) in
  if shaped args then Windtrap.run suite tests
  else
    let jobs = min preferred (Domain.recommended_domain_count ()) in
    (* Each worker is the program started again, and reads [PARALLEL] as it
       starts, so the variable reaches every worker and the children they
       start. On Windows the tests run in this process, which read it
       already. *)
    let alone = one_domain && jobs > 1 && not Sys.win32 in
    if alone && Sys.getenv_opt "PARALLEL" = None then
      Unix.putenv "PARALLEL" "1";
    let argv = Array.of_list (program :: "-j" :: string_of_int jobs :: args) in
    Windtrap.run ~argv suite tests
