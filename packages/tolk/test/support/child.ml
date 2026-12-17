open Windtrap

let flag = "--tolk-child"

let play f =
  match Array.to_list Sys.argv with
  | _ :: arg :: args when arg = flag ->
      f args;
      exit 0
  | _ -> ()

type t = int * string * string

(* A test may change directory. On FreeBSD the runtime can give us the relative
   name the suite started under, such as ./test_compiler_cpu.exe. *)
let executable =
  if Filename.is_relative Sys.executable_name then
    Filename.concat (Sys.getcwd ()) Sys.executable_name
  else Sys.executable_name

let environment env =
  let unchanged binding =
    match String.index_opt binding '=' with
    | Some i -> not (List.mem_assoc (String.take_first i binding) env)
    | None -> true
  in
  let set =
    List.filter_map (fun (k, v) -> Option.map (fun v -> k ^ "=" ^ v) v) env
  in
  Array.of_list
    (set @ List.filter unchanged (Array.to_list (Unix.environment ())))

let start ?(env = []) ?stdin args =
  let argv = Array.of_list (executable :: flag :: args) in
  let out = temp_file () and err = temp_file () in
  let spawn input =
    Out_channel.with_open_bin out @@ fun stdout ->
    Out_channel.with_open_bin err @@ fun stderr ->
    Unix.create_process_env executable argv (environment env)
      (Unix.descr_of_in_channel input)
      (Unix.descr_of_out_channel stdout)
      (Unix.descr_of_out_channel stderr)
  in
  let pid =
    match stdin with
    | None -> spawn Stdlib.stdin
    | Some file -> In_channel.with_open_bin file spawn
  in
  (pid, out, err)

let finish (pid, out, err) =
  let _, status = Unix.waitpid [] pid in
  (* Text mode reads the child's CRLF on Windows as a newline. *)
  let file = if status = Unix.WEXITED 0 then out else err in
  (status, In_channel.with_open_text file In_channel.input_all)

let status =
  Testable.make
    ~pp:(fun ppf s ->
      match s with
      | Unix.WEXITED n -> Format.fprintf ppf "exited %d" n
      | Unix.WSIGNALED n -> Format.fprintf ppf "killed by signal %d" n
      | Unix.WSTOPPED n -> Format.fprintf ppf "stopped by signal %d" n)
    ~equal:( = )

let output ?env ?stdin args =
  let code, text = finish (start ?env ?stdin args) in
  equal ~msg:text status (Unix.WEXITED 0) code;
  text
