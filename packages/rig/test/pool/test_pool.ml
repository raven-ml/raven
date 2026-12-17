(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The suite of rig_pool.h, through the probes of rig_pool_probe_stubs.c. *)

open Windtrap
module P = Rig_pool_probe

let strf = Printf.sprintf

(* A process this executable starts, to see the pool under an affinity of its
   own. The variable holds the commands it runs, in order, and it writes what
   they read, a line each (see in_child). *)
let child_variable = "RIG_POOL_TEST_CHILD"

(* The threads of a job of [kind] in a child's [traits]: a blocking job's
   outnumber the cores, and a compute job's are at most the CPUs of the calling
   thread's affinity. *)
let child_threads = function
  | "blocking" -> P.cores () + 2
  | _ -> (
      match Array.length (P.mask ()) with
      | 0 -> P.cores ()
      | own -> min own (P.cores ()))

(* The threads of this process, from Linux's /proc/self/task. *)
let tasks () = Array.length (Sys.readdir "/proc/self/task")

let trait_of = function
  | "cpus" -> P.Cpus
  | "nice" -> P.Nice
  | "filtered" -> P.Filtered
  | "sandboxed" -> P.Sandboxed
  | trait -> failwith ("a trait " ^ trait)

let print_ints l = print_endline (String.concat " " (List.map string_of_int l))

(* [set ok rest] runs [rest] if the setting could be made, else writes
   "unavailable" and stops. *)
let rec set ok rest =
  if ok then run_commands rest else print_endline "unavailable"

and run_commands = function
  | [] -> ()
  | "cores" :: rest ->
      Printf.printf "%d\n" (P.cores ());
      run_commands rest
  | "performance" :: rest ->
      Printf.printf "%d\n" (P.performance_cores ());
      run_commands rest
  | "quota" :: rest ->
      Printf.printf "%d\n" (P.cgroup_cpus "");
      run_commands rest
  | "cores?" :: rest ->
      (match P.cores () with
      | n -> Printf.printf "%d\n" n
      | exception Invalid_argument m -> print_endline m);
      run_commands rest
  | "tasks" :: rest ->
      Printf.printf "%d\n" (tasks ());
      run_commands rest
  | "pinned" :: n :: rest ->
      (* A domain pins itself to one CPU, then runs a job of [n] chunks: the
         workers that ran it and the threads it made. Once joined, the domain's
         threads are waited out of the process, so that the threads it leaves
         count those of later jobs alone: OCaml's runtime keeps one more thread
         once a domain was spawned. *)
      let n = int_of_string n in
      let threads = tasks () in
      let workers, made, own =
        Domain.join
          (Domain.spawn (fun () ->
               if not (P.pin 1) then failwith "pin";
               let before = tasks () in
               let job =
                 P.record ~threads:n ~total:(Int64.of_int n)
                   ~chunks:(Int64.of_int n) ()
               in
               let made = tasks () - before in
               let workers =
                 List.map (fun (c : P.call) -> c.worker) job.calls
               in
               ( List.length (List.sort_uniq compare workers),
                 made,
                 Filename.basename (Unix.readlink "/proc/thread-self") )))
      in
      (* A job that made threads fails the test without the wait. *)
      let own = Filename.concat "/proc/self/task" own in
      while made = 0 && (Sys.file_exists own || tasks () > threads + 1) do
        Unix.sleepf 0.001
      done;
      Printf.printf "%d\n%d\n" workers made;
      run_commands rest
  | "thread-cores" :: rest ->
      Printf.printf "%d\n" (P.thread_cores ());
      run_commands rest
  | "calls" :: n :: rest ->
      (* The workers that ran a compute job of [n] chunks asked for [n]
         threads. *)
      let n = int_of_string n in
      let job =
        P.record ~threads:n ~total:(Int64.of_int n) ~chunks:(Int64.of_int n) ()
      in
      let workers = List.map (fun (c : P.call) -> c.worker) job.calls in
      Printf.printf "%d\n" (List.length (List.sort_uniq compare workers));
      run_commands rest
  | "lower" :: k :: rest ->
      (* The [k]th CPU of the affinity rates 1, below half of any other. *)
      let file = Filename.temp_file "rating" "" in
      Out_channel.with_open_text file (fun oc -> output_string oc "1\n");
      let lowered = P.lower_rating (int_of_string k) file in
      Sys.remove file;
      set lowered rest
  | "mask" :: rest ->
      print_ints (Array.to_list (P.mask ()));
      run_commands rest
  | "pin" :: n :: rest ->
      if not (P.pin (int_of_string n)) then failwith "pin";
      run_commands rest
  | "unpin" :: rest ->
      if not (P.unpin ()) then failwith "unpin";
      run_commands rest
  | "forbid" :: rest -> set (P.forbid_affinity ()) rest
  | "nice" :: n :: rest -> set (P.renice (int_of_string n)) rest
  | "filter" :: rest -> set (P.filter ()) rest
  | "sandbox" :: rest -> set (P.sandbox ()) rest
  | "wait" :: rest ->
      (* The test reads the line, changes this process, and answers. *)
      print_endline "ready";
      ignore (input_line stdin);
      run_commands rest
  | "traits" :: kind :: trait :: rest ->
      let kind' = if kind = "blocking" then P.Blocking else P.Compute in
      print_ints
        (Array.to_list
           (P.worker_traits ~kind:kind' (child_threads kind) (trait_of trait)));
      run_commands rest
  | "fork" :: rest -> (
      (* The child runs the commands left; this process ends as it does. *)
      flush stdout;
      match Unix.fork () with
      | 0 -> run_commands rest
      | pid -> (
          match Unix.waitpid [] pid with
          | _, Unix.WEXITED 0 -> ()
          | _ -> failwith "the child of fork failed"))
  | command :: _ -> failwith ("a child command " ^ command)

let in_child commands =
  (match String.split_on_char ' ' commands with
  | "under" :: n :: rest ->
      (* The program starts again, its first thread on [n] CPUs. *)
      if not (P.pin (int_of_string n)) then failwith "pin";
      let mine v = String.starts_with ~prefix:(child_variable ^ "=") v in
      let env =
        Array.map
          (fun v ->
            if mine v then child_variable ^ "=" ^ String.concat " " rest else v)
          (Unix.environment ())
      in
      let exe = Sys.executable_name in
      Unix.execve exe [| exe |] env
  | commands -> run_commands commands);
  exit 0

let () = Option.iter in_child (Sys.getenv_opt child_variable)
let cores = P.cores ()

(* Jobs by rig_pool.h *)

(* c, the chunks of a job. *)
let chunk_count ~total ~chunks =
  if total <= 0L then 0L else Int64.min (Int64.max chunks 1L) total

(* t, the most threads of a job: a compute job's are bounded by the cores, a
   blocking job's by its chunks alone. *)
let thread_bound kind ~threads ~total ~chunks =
  let c = chunk_count ~total ~chunks in
  let most =
    match kind with
    | P.Compute -> Int64.min (Int64.of_int cores) c
    | P.Blocking -> c
  in
  Int64.to_int (Int64.min (Int64.of_int (max threads 1)) most)

(* With total = q c + r, chunk i is [i q + min (i, r), (i + 1) q + min (i + 1,
   r)). *)
let partition ~total ~chunks =
  let c = chunk_count ~total ~chunks in
  if c = 0L then []
  else
    let q = Int64.div total c and r = Int64.rem total c in
    let bound i = Int64.(add (mul i q) (min i r)) in
    List.init (Int64.to_int c) (fun i ->
        let i = Int64.of_int i in
        (bound i, bound (Int64.succ i)))

(* The bounds of the chunks, i q + min (i, r) for 0 <= i <= c. *)
let chunk_bounds ~total ~chunks =
  match partition ~total ~chunks with
  | [] -> []
  | chunks -> 0L :: List.map snd chunks

(* The bounds in units of the strips of a job on [t] > 1 threads: with total =
   share t + extra, strip k begins at the chunk that holds unit k share + min
   (k, extra), and the last ends at the total. *)
let strip_bounds ~total ~chunks ~t =
  let c = chunk_count ~total ~chunks in
  let q = Int64.div total c and r = Int64.rem total c in
  let bound i = Int64.(add (mul i q) (min i r)) in
  let t = Int64.of_int t in
  let share = Int64.div total t and extra = Int64.rem total t in
  (* The start of the last chunk that starts at or before [u], by bisection over
     bound lo <= u < bound hi. *)
  let holding u =
    let rec within lo hi =
      if Int64.sub hi lo <= 1L then bound lo
      else
        let mid = Int64.(add lo (div (sub hi lo) 2L)) in
        if bound mid <= u then within mid hi else within lo mid
    in
    if bound c <= u then bound c else within 0L c
  in
  List.init
    (Int64.to_int t + 1)
    (fun k ->
      let k = Int64.of_int k in
      holding Int64.(add (mul k share) (min k extra)))

(* [cut bounds ranges] is each of [ranges] cut at the [bounds] strictly inside
   it. Disjoint ranges of whole chunks that cover the units cut into the chunks,
   each once; a range that ends inside a chunk, or is empty, leaves a piece that
   is no chunk, and ranges that overlap leave a chunk twice. *)
let cut bounds ranges =
  let bounds = Array.of_list bounds in
  let n = Array.length bounds in
  (* The index of the first bound above [x]. *)
  let rec above x lo hi =
    if lo >= hi then lo
    else
      let mid = (lo + hi) / 2 in
      if bounds.(mid) > x then above x lo mid else above x (mid + 1) hi
  in
  let rec pieces i start hi =
    if i < n && bounds.(i) < hi then
      (start, bounds.(i)) :: pieces (i + 1) bounds.(i) hi
    else [ (start, hi) ]
  in
  List.concat_map (fun (lo, hi) -> pieces (above lo 0 n) lo hi) ranges

(* Whether a job makes one call a chunk, fewer than 16 t chunks (rig_pool.h).
   The covers draw past it, where threads claim runs of chunks. *)
let single_runs ~t c = Int64.to_int c < 16 * t

let chunks_ran (job : P.job) =
  List.sort compare (List.map (fun (c : P.call) -> (c.lo, c.hi)) job.calls)

let distinct l = List.sort_uniq compare l

(* Cores *)

let test_core_bounds () =
  let fast = P.performance_cores () in
  at_least ~msg:"cores" int ~than:1 cores;
  at_least ~msg:"performance cores" int ~than:1 fast;
  at_most ~msg:"performance cores" int ~than:cores fast

let test_macos_cores () =
  let physical = P.sysctl "hw.physicalcpu" in
  if physical < 0 then skip ~reason:"the host has no hw.physicalcpu" ();
  equal ~msg:"cores" int physical cores;
  let fast = P.sysctl "hw.perflevel0.physicalcpu" in
  if fast < 0 then skip ~reason:"the host has cores of one kind" ();
  equal ~msg:"performance cores" int fast (P.performance_cores ())

let test_other_performance_cores () =
  if P.sysctl "hw.perflevel0.physicalcpu" >= 0 then
    skip ~reason:"the host reports its performance cores" ();
  if Sys.file_exists "/sys/devices/system/cpu/cpu0/cpu_capacity" then
    skip ~reason:"the host reports its CPUs' capacities" ();
  if Sys.file_exists "/sys/devices/system/cpu/cpu0/acpi_cppc/highest_perf" then
    skip ~reason:"the host rates its CPUs' highest performance" ();
  equal int cores (P.performance_cores ())

(* Whether the host is Linux, as its kernel names itself. *)
let linux () =
  Sys.os_type = "Unix"
  &&
  match
    In_channel.with_open_text "/proc/sys/kernel/ostype" In_channel.input_all
  with
  | ostype -> String.trim ostype = "Linux"
  | exception Sys_error _ -> false

(* The CPUs of this process's affinity, from Linux's /proc/self/status, the list
   its "Cpus_allowed_list:" line holds, such as "0-5,8". *)
let affinity () =
  if not (linux ()) then skip ~reason:"the host is not Linux" ();
  let path = "/proc/self/status" in
  let prefix = "Cpus_allowed_list:" in
  let line =
    match
      In_channel.with_open_text path In_channel.input_lines
      |> List.find_opt (String.starts_with ~prefix)
    with
    | Some line -> line
    | None -> failf "%s has no %s line" path prefix
  in
  let list =
    String.trim
      (String.sub line (String.length prefix)
         (String.length line - String.length prefix))
  in
  String.split_on_char ',' list
  |> List.concat_map (fun range ->
      match String.split_on_char '-' range with
      | [ a ] -> [ int_of_string a ]
      | [ a; b ] ->
          let a = int_of_string a in
          List.init (int_of_string b - a + 1) (fun i -> a + i)
      | _ -> failf "an affinity range %S" range)

(* The bound RIG_CORES sets on this process, [max_int] where it is unset. *)
let env_bound () =
  match Sys.getenv_opt "RIG_CORES" with
  | None -> max_int
  | Some v -> int_of_string v

let test_linux_cores () =
  let cpus = affinity () in
  let q = P.cgroup_cpus "" in
  let a = List.length cpus in
  equal ~msg:"min (a, ceil q, RIG_CORES), a without a quota" int
    (min (env_bound ()) (if q < 0 then a else min a q))
    cores

let test_linux_performance_cores () =
  let cpus = Array.of_list (affinity ()) in
  let fast = P.performance_cpus "" cpus in
  equal ~msg:"the rated performance cores, at most the cores" int
    (if fast < 0 then cores else min cores fast)
    (P.performance_cores ())

let test_windows_cores () =
  let active = P.active_processors () in
  if active < 0 then skip ~reason:"the host has no processor groups" ();
  equal ~msg:"cores" int active cores

(* A cgroup tree as Linux shows it to a process: proc/self/cgroup's lines,
   proc/self/mountinfo's mounts, and the quota files under the mount points, all
   under one directory. [cpus] is ceil q of rig_pool.h: the least ceil (quota /
   period) over the cgroups and their ancestors up to their mounts. *)
type tree = {
  name : string;
  cgroup : string list;
  mounts : string list;
  limits : (string * string) list;
  cpus : int;
}

let mount ?(root = "/") point =
  String.concat " "
    [ "35 24 0:30"; root; point; "rw,nosuid shared:9 - cgroup2 cgroup2 rw" ]

let host_mount = mount "/sys/fs/cgroup"
let session = "/user.slice/user-1000.slice/session-2.scope"
let cpu_max cgroup = "sys/fs/cgroup" ^ cgroup ^ "/cpu.max"
let quota q = strf "%d 100000\n" q
let no_quota = "max 100000\n"

(* cgroup v1's hierarchy of the cpu controller, mounted at [point]. *)
let v1_mount point =
  String.concat " "
    [ "36 24 0:31"; "/"; point; "rw shared:10 - cgroup cgroup rw,cpu,cpuacct" ]

let v1_point = "/sys/fs/cgroup/cpu,cpuacct"
let v1_line = "4:cpu,cpuacct:" ^ session

(* cgroup v1's quota files of [cgroup], a quota of [q] microseconds a period of
   100 ms. *)
let cfs cgroup q =
  let dir = String.sub v1_point 1 (String.length v1_point - 1) ^ cgroup in
  [
    (dir ^ "/cpu.cfs_quota_us", strf "%d\n" q);
    (dir ^ "/cpu.cfs_period_us", "100000\n");
  ]

let trees =
  let on_host ~name limits cpus =
    {
      name;
      cgroup = [ "0::" ^ session ];
      mounts = [ host_mount ];
      limits;
      cpus;
    }
  in
  [
    on_host ~name:"no quota on the path"
      [ (cpu_max session, no_quota); (cpu_max "/user.slice", no_quota) ]
      (-1);
    on_host ~name:"a quota of 1.5 CPUs" [ (cpu_max session, quota 150000) ] 2;
    on_host ~name:"a quota under one CPU" [ (cpu_max session, quota 50000) ] 1;
    on_host ~name:"a quota of whole CPUs" [ (cpu_max session, quota 300000) ] 3;
    on_host ~name:"the tightest of the cgroup and its ancestors"
      [
        (cpu_max session, quota 400000);
        (cpu_max "/user.slice/user-1000.slice", quota 250000);
        (cpu_max "/user.slice", quota 800000);
      ]
      3;
    on_host ~name:"a cgroup without cpu.max"
      [ (cpu_max "/user.slice/user-1000.slice", quota 200000) ]
      2;
    on_host ~name:"a file above the mount point"
      [ ("sys/fs/cpu.max", quota 100000); (cpu_max session, no_quota) ]
      (-1);
    {
      name = "the root of a cgroup namespace";
      cgroup = [ "0::/" ];
      mounts = [ host_mount ];
      limits = [ ("sys/fs/cgroup/cpu.max", quota 150000) ];
      cpus = 2;
    };
    {
      name = "a mount of a cgroup below the hierarchy's root";
      cgroup = [ "0::/kubepods/pod1/c1" ];
      mounts = [ mount ~root:"/kubepods" "/sys/fs/cgroup" ];
      limits = [ ("sys/fs/cgroup/pod1/c1/cpu.max", quota 200000) ];
      cpus = 2;
    };
    {
      name = "a mount that does not hold the cgroup";
      cgroup = [ "0::" ^ session ];
      mounts = [ mount ~root:"/system.slice" "/mnt/system"; host_mount ];
      limits = [ ("mnt/system/cpu.max", quota 100000) ];
      cpus = -1;
    };
    {
      name = "the cgroup v2 line among v1 lines";
      cgroup = [ "12:cpu,cpuacct:/user.slice"; "0::" ^ session ];
      mounts = [ host_mount ];
      limits = [ (cpu_max session, quota 200000) ];
      cpus = 2;
    };
    {
      name = "cgroup v1's quota is not read";
      cgroup = [ v1_line ];
      mounts = [ v1_mount v1_point ];
      limits = cfs session 150000;
      cpus = -1;
    };
    {
      name = "a cpu.max under a cgroup v1 mount";
      cgroup = [ v1_line ];
      mounts = [ v1_mount v1_point ];
      limits =
        [ ("sys/fs/cgroup/cpu,cpuacct" ^ session ^ "/cpu.max", quota 100000) ];
      cpus = -1;
    };
    {
      name = "cgroup v2 beside a tighter cgroup v1 quota";
      cgroup = [ v1_line; "0::" ^ session ];
      mounts = [ v1_mount v1_point; mount "/sys/fs/cgroup/unified" ];
      limits =
        ("sys/fs/cgroup/unified" ^ session ^ "/cpu.max", quota 300000)
        :: cfs session 200000;
      cpus = 3;
    };
  ]

(* mountinfo quotes its path fields; proc/self/cgroup keeps the path's
   whitespace and backslashes. *)
let path_trees =
  let paths =
    [
      ( "a space in the mount point",
        "/",
        "/pool\\040space",
        "/job",
        "/pool space/job" );
      ( "a tab in the mount point",
        "/",
        "/pool\\011tab",
        "/job",
        "/pool\ttab/job" );
      ( "a newline in the mount point",
        "/",
        "/pool\\012line",
        "/job",
        "/pool\nline/job" );
      ( "a backslash in the mount point",
        "/",
        "/pool\\134slash",
        "/job",
        "/pool\\slash/job" );
      ( "spaces in the cgroup path",
        "/",
        "/pool",
        "/team one/job ",
        "/pool/team one/job " );
      ( "a tab in the cgroup path",
        "/",
        "/pool",
        "/team\tone/job",
        "/pool/team\tone/job" );
      ( "a literal octal sequence in the cgroup path",
        "/",
        "/pool",
        "/team\\040one/job",
        "/pool/team\\040one/job" );
      ( "a space in the mount root",
        "/team\\040one",
        "/pool",
        "/team one/job",
        "/pool/job" );
      ( "a tab in the mount root",
        "/team\\011one",
        "/pool",
        "/team\tone/job",
        "/pool/job" );
      ( "a backslash in the mount root",
        "/team\\134one",
        "/pool",
        "/team\\one/job",
        "/pool/job" );
      ( "an octal sequence decoded once",
        "/team\\134040one",
        "/pool",
        "/team\\040one/job",
        "/pool/job" );
    ]
  in
  List.map
    (fun (name, root, point, path, dir) ->
      {
        name;
        cgroup = [ "0::" ^ path ];
        mounts = [ mount ~root point ];
        limits =
          [
            (String.sub dir 1 (String.length dir - 1) ^ "/cpu.max", quota 150000);
          ];
        cpus = 2;
      })
    paths

(* [with_files files f] is [f dir], with each (path, contents) of [files]
   written under [dir], a directory of the test's own, which the runner removes
   as the test ends: the native and bytecode suites may run at once, and
   windtrap's workers do. *)
let with_files files f =
  let dir = temp_dir ~prefix:"cgroup" () in
  let rec make path =
    if not (Sys.file_exists path) then (
      make (Filename.dirname path);
      Sys.mkdir path 0o755)
  in
  List.iter
    (fun (path, contents) ->
      let file = Filename.concat dir path in
      make (Filename.dirname file);
      Out_channel.with_open_bin file (fun oc ->
          Out_channel.output_string oc contents))
    files;
  f dir

let test_cgroup tree =
  let lines l = String.concat "" (List.map (fun s -> s ^ "\n") l) in
  let files =
    ("proc/self/cgroup", lines tree.cgroup)
    :: ("proc/self/mountinfo", lines tree.mounts)
    :: tree.limits
  in
  equal ~msg:"ceil q, or -1 without a quota" int tree.cpus
    (with_files files P.cgroup_cpus)

(* The CPUs [cpus] of a tree whose CPU i has capacity [capacities.(i)] and ACPI
   CPPC highest performance [perfs.(i)], none where it is negative, and the
   other files [others]. [fast] is what rig_pool_performance_cpus counts. *)
type cpu_tree = {
  name : string;
  capacities : int array;
  perfs : int array;
  others : (string * string) list;
  cpus : int array;
  fast : int;
}

let cpu_trees =
  let all n = Array.init n Fun.id in
  let none n = Array.make n (-1) in
  let big_little = [| 1024; 1024; 1024; 1024; 446; 446; 446; 446 |] in
  let sized name capacities cpus fast =
    {
      name;
      capacities;
      perfs = none (Array.length capacities);
      others = [];
      cpus;
      fast;
    }
  in
  let rated name perfs cpus fast =
    {
      name;
      capacities = none (Array.length perfs);
      perfs;
      others = [];
      cpus;
      fast;
    }
  in
  (* An Intel Core Ultra 5 235 under Linux 6.12: no CPU has a capacity, CPPC
     rates performance cores 0-5 at 80 and efficiency cores 6-13 at 62, and the
     kernel lists the two kinds as the CPUs of the cpu_core and cpu_atom PMUs.
     The efficiency cores run compute at 0.9 of the performance cores' speed. *)
  let hybrid name cpus fast =
    {
      (rated name
         (Array.init 14 (fun cpu -> if cpu < 6 then 80 else 62))
         cpus fast)
      with
      others =
        [
          ("sys/devices/cpu_core/cpus", "0-5\n");
          ("sys/devices/cpu_atom/cpus", "6-13\n");
        ];
    }
  in
  [
    sized "cores of one size" (Array.make 4 1024) (all 4) 4;
    sized "big and little cores" big_little (all 8) 4;
    sized "three sizes, the middle one more than half the largest"
      [| 1024; 900; 900; 900; 280; 280; 280; 280 |]
      (all 8) 4;
    sized "a capacity of exactly half the largest" [| 1024; 512 |] (all 2) 1;
    sized "a capacity just over half the largest" [| 1024; 513 |] (all 2) 2;
    sized "an affinity of little cores" big_little [| 4; 5; 6; 7 |] 4;
    sized "an affinity of a big and a little core" big_little [| 1; 5 |] 1;
    sized "a CPU without a capacity" [| 1024; -1 |] (all 2) (-1);
    sized "no CPU" [||] [||] 0;
    hybrid "a hybrid CPU without capacities" (all 14) 14;
    hybrid "an affinity of a hybrid CPU's efficiency cores"
      [| 6; 7; 8; 9; 10; 11; 12; 13 |]
      8;
    hybrid "an affinity across a hybrid CPU's kinds of core"
      [| 4; 5; 6; 7; 8; 9 |] 6;
    {
      (hybrid "a hybrid CPU where one CPU has a capacity" (all 14) 14) with
      capacities = Array.init 14 (fun cpu -> if cpu = 0 then 1024 else -1);
    };
    rated "CPPC rates of half the largest or less"
      [| 80; 80; 80; 80; 40; 40; 30; 30 |]
      (all 8) 4;
    rated "a CPPC rate just over half the largest" [| 80; 41 |] (all 2) 2;
    rated "an affinity of slow cores by CPPC" [| 80; 80; 40; 40 |] [| 2; 3 |] 2;
    rated "a CPU with neither a capacity nor a CPPC rate" [| 80; -1 |] (all 2)
      (-1);
    {
      (sized "capacities before CPPC rates" big_little (all 8) 4) with
      perfs = Array.make 8 80;
    };
    {
      (sized "CPPC rates where a CPU has no capacity" [| 1024; -1 |] (all 2) 1) with
      perfs = [| 80; 40 |];
    };
  ]

let test_cpu_tree tree =
  let rating file cpu c =
    if c < 0 then None
    else Some (strf "sys/devices/system/cpu/cpu%d/%s" cpu file, strf "%d\n" c)
  in
  let ratings file a = Array.to_list (Array.mapi (rating file) a) in
  let files =
    List.filter_map Fun.id
      (ratings "cpu_capacity" tree.capacities
      @ ratings "acpi_cppc/highest_perf" tree.perfs)
    @ tree.others
  in
  equal ~msg:"the performance cores among the CPUs, or -1" int tree.fast
    (with_files files (fun root -> P.performance_cpus root tree.cpus))

(* Jobs *)

let pp_int64 ppf x = Format.fprintf ppf "%LdL" x

let int64_extremes =
  Int64.
    [
      min_int;
      succ min_int;
      -1L;
      0L;
      1L;
      div max_int 2L;
      succ (div max_int 2L);
      pred max_int;
      max_int;
    ]

(* A blocking job runs on as many threads as it asks, up to its chunks, so its
   draws stay within a few times the cores: every one is made. *)
let threads_gen kind =
  let most =
    match kind with
    | P.Compute -> Int32.(to_int max_int)
    | P.Blocking -> (2 * cores) + 8
  in
  Gen.frequency
    [
      (6, Gen.int_range (-2) (cores + 2));
      ( 1,
        Gen.of_list ~pp:Format.pp_print_int
          [ Int32.(to_int min_int); -1; 0; 1; most ] );
    ]

let total_gen =
  Gen.frequency
    [
      (4, Gen.int64_range (-2L) 300L);
      (2, Gen.int64_range 0L 100_000L);
      (2, Gen.of_list ~pp:pp_int64 int64_extremes);
    ]

let chunks_gen =
  Gen.frequency
    [
      (4, Gen.int64_range (-2L) 70L);
      (1, Gen.int64_range 0L 4096L);
      (1, Gen.of_list ~pp:pp_int64 int64_extremes);
    ]

let pp_job ppf (threads, total, chunks) =
  Format.fprintf ppf "threads %d, total %LdL, chunks %LdL" threads total chunks

let job_gen kind =
  Gen.with_pp pp_job (Gen.triple (threads_gen kind) total_gen chunks_gen)

(* A drawn job records its every call. *)
let max_drawn_chunks = 16_384L

let assume_recordable (_, total, chunks) =
  assume (chunk_count ~total ~chunks <= max_drawn_chunks)

(* The fifth, a job of more threads and chunks than cores, is one the generators
   seldom draw where the cores are many. *)
let job_examples =
  [
    (4, 0L, 3L);
    (3, -5L, 2L);
    (0, 10L, 0L);
    (cores + 3, 5L, 8L);
    (cores + 3, Int64.of_int (4 * (cores + 1)), Int64.of_int (cores + 1));
    (2, Int64.max_int, 3L);
    (2, 32L, 32L);
    (2, 33L, 33L);
    (1, 1000L, 7L);
  ]

(* Jobs of at least two threads and two chunks. *)
let several_gen kind =
  let most =
    match kind with P.Compute -> max 2 cores | P.Blocking -> (2 * cores) + 8
  in
  let at_least_two =
    List.filter (fun x -> x >= 2L) int64_extremes |> Gen.of_list ~pp:pp_int64
  in
  let total =
    Gen.frequency
      [
        (4, Gen.int64_range 2L 300L);
        (2, Gen.int64_range 2L 100_000L);
        (2, at_least_two);
      ]
  and chunks =
    Gen.frequency
      [
        (4, Gen.int64_range 2L 70L);
        (1, Gen.int64_range 2L 4096L);
        (1, at_least_two);
      ]
  in
  Gen.with_pp pp_job (Gen.triple (Gen.int_range 2 most) total chunks)

(* Every law of a job holds of both kinds. *)
let kinds = [ P.Compute; P.Blocking ]
let kind_name = function P.Compute -> "compute" | P.Blocking -> "blocking"

let test_bounds kind ((threads, total, chunks) as job) =
  assume_recordable job;
  let c = chunk_count ~total ~chunks
  and t = thread_bound kind ~threads ~total ~chunks in
  cover "no unit" (total <= 0L);
  cover "fewer than one chunk" (total > 0L && chunks < 1L);
  cover "more chunks than units" (total > 0L && chunks > total);
  cover "units times chunks past 64 bits"
    (c > 1L && total > Int64.div Int64.max_int c);
  cover "chunks of two sizes" (c > 1L && Int64.rem total c <> 0L);
  cover "fewer than one thread" (total > 0L && threads < 1);
  cover "more threads than cores" (c > Int64.of_int cores && threads > cores);
  cover "a job on one thread" (t = 1);
  if cores > 1 then cover "a job on several threads" (t > 1);
  if cores > 1 then
    cover "a job on several threads that may claim runs of several chunks"
      (t > 1 && not (single_runs ~t c));
  let ran = P.record ~kind ~threads ~total ~chunks () in
  let ranges = chunks_ran ran in
  let ran_chunks = cut (chunk_bounds ~total ~chunks) ranges in
  at_most ~msg:"calls" int ~than:(Int64.to_int c) ran.count;
  equal ~msg:"the calls' ranges cut at the chunk bounds"
    (list (pair int64 int64))
    (partition ~total ~chunks) ran_chunks;
  if c > 0L then begin
    equal ~msg:"the chunks' starts, each the end of the one before" (list int64)
      (0L :: List.map snd ran_chunks)
      (List.map fst ran_chunks @ [ total ]);
    (* q >= 1, as c <= total; q + 1 overflows for one chunk of max_int. *)
    let q = Int64.div total c in
    List.iter
      (fun (lo, hi) ->
        let size = Int64.sub hi lo in
        at_least ~msg:"a chunk's units" int64 ~than:q size;
        at_most ~msg:"a chunk's units past floor (total / c)" int64 ~than:1L
          (Int64.sub size q))
      ran_chunks
  end;
  if t = 1 then
    equal ~msg:"the calls of a job on one thread"
      (list (pair int64 int64))
      [ (0L, total) ]
      ranges
  else if t > 1 then begin
    equal ~msg:"the calls' ranges cut at the strip bounds"
      (list (pair int64 int64))
      ranges
      (cut (strip_bounds ~total ~chunks ~t) ranges);
    if single_runs ~t c then
      equal ~msg:"calls of a job of fewer than 16 chunks a thread" int
        (Int64.to_int c) ran.count
  end

(* Each thread's first call waits for the others' first, so each claimed once
   before any claimed twice: its first claim, from its own strip, which no other
   thread could reach yet, begins at the strip's first unit. *)
let test_strips kind (threads, total, chunks) =
  if kind = P.Compute then P.needs_two_cores ();
  let c = chunk_count ~total ~chunks
  and t = thread_bound kind ~threads ~total ~chunks in
  cover "chunks of two sizes" (Int64.rem total c <> 0L);
  cover "a job of fewer than 16 chunks a thread" (single_runs ~t c);
  cover "a job of at least 16 chunks a thread" (not (single_runs ~t c));
  let starts =
    Array.to_list (P.first_calls ~kind ~threads:t ~total ~chunks ())
  in
  let strips = strip_bounds ~total ~chunks ~t in
  equal ~msg:"each worker's first call's start, -1 for none" (list int64)
    (List.filteri (fun k _ -> k < t) strips)
    starts;
  let q = Int64.div total c and share = Int64.div total (Int64.of_int t) in
  List.iter2
    (fun lo hi ->
      let units = Int64.sub hi lo in
      at_least ~msg:"a strip's units" int64 ~than:1L units;
      at_least ~msg:"a strip's units past total / t" int64 ~than:(Int64.neg q)
        (Int64.sub units share);
      at_most ~msg:"a strip's units past total / t" int64 ~than:(Int64.succ q)
        (Int64.sub units share))
    starts
    (List.tl starts @ [ total ])

(* 16 chunks on two threads go one a call; 4096 start with a run of 256. *)
let test_balance chunks =
  P.needs_two_cores ();
  satisfies ~claim:"the other chunks ran while chunk 0's call lasted" bool
    Fun.id (P.balance chunks)

let top = Int64.max_int

let wide_jobs =
  [
    (top, 2L, [ (0L, 4611686018427387904L); (4611686018427387904L, top) ]);
    ( top,
      3L,
      [
        (0L, 3074457345618258603L);
        (3074457345618258603L, 6148914691236517205L);
        (6148914691236517205L, top);
      ] );
    ( Int64.pred top,
      7L,
      [
        (0L, 1317624576693539401L);
        (1317624576693539401L, 2635249153387078802L);
        (2635249153387078802L, 3952873730080618203L);
        (3952873730080618203L, 5270498306774157604L);
        (5270498306774157604L, 6588122883467697005L);
        (6588122883467697005L, 7905747460161236406L);
        (7905747460161236406L, Int64.pred top);
      ] );
    (5L, 8L, [ (0L, 1L); (1L, 2L); (2L, 3L); (3L, 4L); (4L, 5L) ]);
    (3L, top, [ (0L, 1L); (1L, 2L); (2L, 3L) ]);
  ]

let test_wide_job kind (total, chunks, expected) =
  let ran = chunks_ran (P.record ~kind ~threads:cores ~total ~chunks ()) in
  equal ~msg:"the calls' ranges cut at the stated bounds"
    (list (pair int64 int64))
    expected
    (cut (0L :: List.map snd expected) ran)

(* Bodies *)

let test_workers kind ((threads, total, chunks) as job) =
  assume_recordable job;
  let t = thread_bound kind ~threads ~total ~chunks in
  let ran = P.record ~kind ~threads ~total ~chunks () in
  let pairs =
    distinct (List.map (fun (c : P.call) -> (c.worker, c.thread)) ran.calls)
  in
  let workers = distinct (List.map fst pairs)
  and threads_used = distinct (List.map snd pairs) in
  cover "fewer than one thread" (total > 0L && threads < 1);
  cover "more threads than cores"
    (chunk_count ~total ~chunks > Int64.of_int cores && threads > cores);
  List.iter
    (fun w ->
      at_least ~msg:"a worker index" int ~than:0 w;
      less ~msg:"a worker index" int ~than:t w)
    workers;
  List.iter
    (fun (w, th) ->
      if th = 0 then equal ~msg:"the calling thread's worker" int 0 w)
    pairs;
  equal ~msg:"workers, each on one thread" (list int) workers
    (List.map fst pairs);
  equal ~msg:"threads, each one worker" (list int) threads_used
    (List.sort compare (List.map snd pairs));
  equal ~msg:"calls begun while another of their worker ran" int 0 ran.overlaps

let test_visibility kind =
  let bodies, caller = P.visibility ~kind ~jobs:2000 ~threads:cores () in
  equal ~msg:"values bodies read stale" int 0 bodies;
  equal ~msg:"values the caller read stale" int 0 caller

(* Jobs beside each other *)

let test_alone held ~threads =
  P.while_held ~kind:held (fun () ->
      let ran =
        P.finishes "the job" (fun () ->
            P.record ~kind:held ~threads ~total:100L ~chunks:10L ())
      in
      equal ~msg:"(lo, hi, worker, thread) of each call"
        (list (quad int64 int64 int int))
        [ (0L, 100L, 0, 0) ]
        (List.map
           (fun (c : P.call) -> (c.lo, c.hi, c.worker, c.thread))
           ran.calls))

let test_one_thread_at_once kind =
  P.needs_two_cores ();
  test_alone kind ~threads:1

let test_blocking_alone () =
  P.needs_two_cores ();
  test_alone P.Blocking ~threads:2

(* Each kind's job runs on two threads while the other kind's is held. *)
let test_beside (held, kind) =
  P.needs_two_cores ();
  P.while_held ~kind:held (fun () ->
      satisfies ~claim:"its two chunks ran at once" bool Fun.id
        (P.finishes "the job" (fun () -> P.meet kind)))

let test_nested kinds =
  let outer = 16 and inner = 8 in
  equal
    ~msg:
      "(outer units run, inner jobs not run in one call, misplaced inner \
       calls, inner units not run once)"
    (quad int int int int) (outer, 0, 0, 0)
    (P.finishes "a job whose bodies begin jobs" (fun () ->
         P.nested ~kinds ~threads:cores ~outer ~inner ()))

(* A job's chunks, each once, from either domain. Jobs of up to 96 chunks reach
   runs of several chunks on several threads, which need c >= 16 t: half the
   draws take two or three threads, whatever the cores. A program reaches them
   for each kind in at least 0.687 of programs on 10 cores and 0.705 on 14 (600
   programs each), and 0.737 on 2 (300), so 20 programs all miss with a
   probability below 7 10^-10 at the least one-sided 95% bound, 0.654 (412 of
   600 on 10 cores). Its time is the pool's: on 2 CPUs the two domains' compute
   jobs wait for each other while their threads spin. *)
let job_commands =
  let small_job =
    Gen.with_pp pp_job
      (Gen.triple
         (Gen.frequency
            [
              (2, Gen.int_range 2 3);
              (1, Gen.int_range (-1) 7);
              (1, Gen.int_range (-1) (cores + 1));
            ])
         (Gen.int64_range (-1L) 2000L)
         (Gen.frequency
            [ (1, Gen.int64_range (-1L) 96L); (1, Gen.int64_range 31L 96L) ]))
  in
  List.map
    (fun kind ->
      command (kind_name kind)
        (small_job @-> returns (list (pair int64 int64)))
        (fun (threads, total, chunks) ->
          let t = thread_bound kind ~threads ~total ~chunks
          and c = chunk_count ~total ~chunks in
          if cores > 1 then
            cover
              (kind_name kind
             ^ " job on several threads in runs of several chunks")
              (t > 1 && not (single_runs ~t c));
          partition ~total ~chunks)
        (fun (threads, total, chunks) ->
          let ran = P.record ~kind ~threads ~total ~chunks () in
          cut (chunk_bounds ~total ~chunks) (chunks_ran ran)))
    kinds

(* Affinity *)

(* The name of a variable of the environment, from its entry [name=value]. *)
let name v =
  match String.index_opt v '=' with Some i -> String.sub v 0 i | None -> v

(* This process's environment without the variables named in [unset]. *)
let inherited unset =
  Unix.environment () |> Array.to_list
  |> List.filter (fun v -> not (List.mem (name v) unset))
  |> Array.of_list

(* [spawn ?via ?env ?unset ?at_wait commands] runs a process of this executable
   on [commands] (see in_child), started by the command line [via] where given,
   whose environment is this process's without the variables of [unset] and of
   [env], with [env]. With [at_wait], once the process writes "ready" at [wait],
   [at_wait pid] changes the process [pid], and is whether it could, before the
   process reads on. It is the lines the process wrote, its status and what it
   wrote on its standard error. *)
let spawn ?(via = []) ?(env = []) ?(unset = []) ?at_wait commands =
  let env =
    Array.concat
      [
        inherited (unset @ List.map name env);
        Array.of_list env;
        [| child_variable ^ "=" ^ commands |];
      ]
  in
  let args = Array.of_list (via @ [ Sys.executable_name ]) in
  let ((out, into, err) as process) =
    Unix.open_process_args_full args.(0) args env
  in
  (* The child's lines end with CRLF on Windows. *)
  In_channel.set_binary_mode out false;
  (* The lines before "ready", and whether [at_wait] changed the process. *)
  let rec before change acc =
    match In_channel.input_line out with
    | Some "ready" ->
        let changed = change (Unix.process_full_pid process) in
        output_string into (if changed then "go\n" else "stop\n");
        flush into;
        (List.rev acc, changed)
    | Some line -> before change (line :: acc)
    | None -> (List.rev acc, true)
  in
  let early, changed =
    match at_wait with None -> ([], true) | Some change -> before change []
  in
  let lines = early @ In_channel.input_lines out in
  let errors = In_channel.input_all err in
  let status = Unix.close_process_full process in
  if not changed then failf "the child %S could not be changed" commands;
  (lines, status, errors)

(* [child] is [spawn]'s lines, failing the test unless the process exited 0. *)
let child ?via ?env ?unset ?at_wait commands =
  match spawn ?via ?env ?unset ?at_wait commands with
  | lines, Unix.WEXITED 0, _ -> lines
  | _, Unix.WEXITED c, errors ->
      failf "the child %S exited %d: %s" commands c errors
  | _, Unix.WSIGNALED s, _ -> failf "the child %S died of signal %d" commands s
  | _, Unix.WSTOPPED _, _ -> failf "the child %S stopped" commands

(* [available lines] is [lines], skipping the test where the child could not
   make a setting of its commands. *)
let available = function
  | "unavailable" :: _ -> skip ~reason:"the system lacks a setting" ()
  | lines -> lines

(* The cores of a process that may run on [n] CPUs: min (n, ceil q). *)
let bounded n =
  let q = P.cgroup_cpus "" in
  if q < 0 then n else min n q

(* The performance cores of a process of [k] cores counted on [cpus]. *)
let rated cpus k =
  let fast = P.performance_cpus "" (Array.of_list cpus) in
  if fast < 1 || fast > k then k else fast

let first n l = List.filteri (fun i _ -> i < n) l

(* [all_are ~msg v lines] checks that [lines] is a child's one line of [traits],
   which holds [v] for each thread of the job. *)
let all_are ~msg v = function
  | [ line ] ->
      let got = String.split_on_char ' ' line in
      equal ~msg (list string) (List.map (fun _ -> string_of_int v) got) got
  | lines -> failf "the child wrote %S" (String.concat "\n" lines)

(* A process started on [n] CPUs, fewer than this one's, widens the affinity of
   its first thread before it reads the counts. *)
let test_started_under n =
  let cpus = affinity () in
  if List.length cpus <= n then
    skip ~reason:(strf "the process may run on %d CPUs" (List.length cpus)) ();
  let k = bounded n in
  equal ~msg:"cores and performance cores read once the first thread widened"
    (list string)
    [ string_of_int k; string_of_int (rated (first n cpus) k) ]
    (child (strf "under %d unpin cores performance" n))

(* The process's first thread pins itself to one CPU before it reads the
   cores. *)
let test_pinned_reader () =
  ignore (affinity ());
  equal ~msg:"cores read on a thread pinned after the start" (list string)
    [ string_of_int cores ]
    (child "pin 1 cores")

(* A process started in a cgroup of its own whose quota pays for 2.5 CPUs reads
   that cgroup's quota, then the cores once its quota fell to one CPU. *)
let test_quota () =
  let cpus = List.length (affinity ()) in
  let unit = strf "rig-pool-test-%d" (Unix.getpid ()) in
  let scope ?(unit = []) () =
    [ "systemd-run"; "--user"; "--scope"; "--slice-inherit"; "--quiet" ]
    @ unit
    @ [ "-p"; "CPUQuota=250%"; "--" ]
  in
  let quiet = Filename.null in
  if
    Sys.command
      (Filename.quote_command ~stdout:quiet ~stderr:quiet "systemd-run"
         (List.tl (scope ()) @ [ "true" ]))
    <> 0
  then skip ~reason:"the system runs no process under a quota of its own" ();
  let lower _ =
    Sys.command
      (Filename.quote_command "systemctl"
         [
           "--user";
           "set-property";
           "--runtime";
           unit ^ ".scope";
           "CPUQuota=100%";
         ])
    = 0
  in
  equal ~msg:"the quota as the child started, then its cores" (list string)
    [ "3"; string_of_int (min cpus 3) ]
    (child
       ~via:(scope ~unit:[ "--unit=" ^ unit ] ())
       ~at_wait:lower "quota wait cores")

(* The parent's counts are read before the fork. *)
let test_fork_pinned () =
  ignore (affinity ());
  P.needs_fork ();
  equal ~msg:"performance cores, then the child's cores and performance cores"
    (list string)
    [ string_of_int (P.performance_cores ()); "1"; "1" ]
    (child "performance pin 1 fork cores performance")

(* A process started on two CPUs widens its affinity, then forks. The child
   counts on its widened affinity, never more than its parent. *)
let test_fork_widened () =
  let cpus = affinity () in
  if List.length cpus <= 2 then
    skip ~reason:(strf "the process may run on %d CPUs" (List.length cpus)) ();
  P.needs_fork ();
  let k = bounded 2 in
  let fast = rated (first 2 cpus) k in
  match child "under 2 performance unpin fork mask cores performance" with
  | [ parent; mask; child_cores; child_fast ] ->
      let mask = List.map int_of_string (String.split_on_char ' ' mask) in
      equal ~msg:"the parent's performance cores, the child's two counts"
        (list string)
        [
          string_of_int fast;
          string_of_int k;
          string_of_int (min fast (rated mask k));
        ]
        [ parent; child_cores; child_fast ]
  | lines -> failf "the child wrote %S" (String.concat "\n" lines)

(* A process started on two CPUs, the second of which rates below half the
   first, reads its performance cores, widens its affinity and forks. *)
let test_fork_rated () =
  let cpus = affinity () in
  if List.length cpus <= 2 then
    skip ~reason:(strf "the process may run on %d CPUs" (List.length cpus)) ();
  P.needs_fork ();
  if bounded 2 < 2 then skip ~reason:"the quota pays for one CPU" ();
  equal ~msg:"the parent's performance cores, the child's two counts"
    (list string) [ "1"; "2"; "1" ]
    (available
       (child "under 2 lower 1 performance unpin fork cores performance"))

(* Another process narrows every thread of the process to two CPUs after it
   started, before its first job of [kind]. Under [forbid], a filter kills the
   process at any sched_setaffinity. *)
let test_narrowed (kind, forbid) =
  let cpus = List.length (affinity ()) in
  if cpus <= 2 then skip ~reason:(strf "the process may run on %d CPUs" cpus) ();
  let commands =
    strf "%swait traits %s cpus"
      (if forbid then "forbid " else "")
      (kind_name kind)
  in
  all_are ~msg:"the CPUs of each thread's affinity" 2
    (available (child ~at_wait:(fun pid -> P.narrow pid 2) commands))

(* The process's first thread confines itself to [n] CPUs after the start, then
   asks for a compute job on every core, and for another once it widened its
   affinity again. *)
let test_confined n =
  let cpus = List.length (affinity ()) in
  if cpus <= n then skip ~reason:(strf "the process may run on %d CPUs" cpus) ();
  let ints = List.map int_of_string in
  (* The child reads the cores before it pins itself, so that the cores it
     counts are those of its start, whenever it counts them. *)
  match
    ints
      (child
         (strf "cores pin %d tasks calls %d tasks unpin calls %d tasks" n cores
            cores))
  with
  | [ counted; before; first; after; second; later ] ->
      equal ~msg:"the cores the child counted" int cores counted;
      at_most ~msg:"workers that ran the first job" int ~than:n first;
      at_most ~msg:"workers that ran the second job" int ~than:n second;
      equal ~msg:"threads the first job made, then the second" (pair int int)
        (n - 1, 0)
        (after - before, later - after)
  | lines -> failf "the child wrote %d lines" (List.length lines)

(* A process runs a job on every core, forks, and the child pins itself to one
   CPU before its first job. *)
let test_fork_confined () =
  ignore (affinity ());
  P.needs_two_cores ();
  P.needs_fork ();
  match
    List.map int_of_string
      (child (strf "calls %d fork pin 1 tasks calls %d tasks" cores cores))
  with
  | [ _; before; workers; after ] ->
      equal ~msg:"workers that ran the child's job" int 1 workers;
      equal ~msg:"threads the child's job made" int 0 (after - before)
  | lines -> failf "the child wrote %d lines" (List.length lines)

(* The first thread asks for its bound, as a long read of rig.disk does, then
   pins itself to one CPU before its first compute job. *)
let test_asked_then_pinned () =
  P.needs_two_cores ();
  if List.length (affinity ()) < 2 then
    skip ~reason:"the process may run on one CPU" ();
  match
    List.map int_of_string
      (child
         (strf "thread-cores pin 1 thread-cores tasks calls %d tasks" cores))
  with
  | [ asked; pinned; before; workers; after ] ->
      equal ~msg:"the bound before the pin, then after" (pair int int)
        (cores, 1) (asked, pinned);
      equal ~msg:"workers that ran the job, threads it made" (pair int int)
        (1, 0)
        (workers, after - before)
  | lines -> failf "the child wrote %d lines" (List.length lines)

(* rig_pool_threads may be called from a body, where it makes no workers. *)
let test_threads_in_body () =
  let in_body, after = P.threads_in_body cores in
  equal ~msg:"rig_pool_threads in a body, then after the job" (pair int int)
    (after, after) (in_body, after)

(* A domain pinned to one CPU runs a job on every core, then the first thread,
   which is not pinned, then another pinned domain. *)
let test_per_thread () =
  P.needs_two_cores ();
  if List.length (affinity ()) < 2 then
    skip ~reason:"the process may run on one CPU" ();
  match
    List.map int_of_string
      (child
         (strf "pinned %d tasks calls %d tasks pinned %d" cores cores cores))
  with
  | [ pinned; made; t1; _; t2; pinned_after; made_after ] ->
      equal ~msg:"workers that ran each pinned domain's job" (pair int int)
        (1, 1) (pinned, pinned_after);
      equal ~msg:"threads each pinned domain's job made" (pair int int) (0, 0)
        (made, made_after);
      equal ~msg:"threads the first thread's job made" int (cores - 1) (t2 - t1)
  | lines -> failf "the child wrote %d lines" (List.length lines)

(* A child started with RIG_CORES set to [v]. *)
let env_cores v = [ "RIG_CORES=" ^ v ]

let test_env_lowers () =
  P.needs_two_cores ();
  equal ~msg:"cores under RIG_CORES=1, then 2" (list string)
    [ "1"; string_of_int (min 2 cores) ]
    (child ~env:(env_cores "1") "cores" @ child ~env:(env_cores "2") "cores")

let test_env_above () =
  let host = child ~unset:[ "RIG_CORES" ] "cores" in
  let past = string_of_int (int_of_string (List.hd host) + 1) in
  equal ~msg:"cores under RIG_CORES past them" (list string) (host @ host)
    (child ~env:(env_cores past) "cores"
    @ child ~env:(env_cores "99999999999999999999999") "cores")

(* Values of RIG_CORES that are no positive integer. *)
let refused_values = [ "0"; ""; "-1"; "+2"; " 2"; "2 "; "two"; "2x"; "1.5" ]

let test_env_refused v =
  match child ~env:(env_cores v) "cores?" with
  | [ line ] -> starts_with ~msg:"the message" ~prefix:"RIG_CORES=" line
  | lines -> failf "the child wrote %S" (String.concat "\n" lines)

(* Under a refused RIG_CORES, a compute job that C begins before any OCaml reads
   the cores stops the process with a message naming the variable. *)
let test_env_refused_in_c () =
  P.needs_two_cores ();
  match spawn ~env:(env_cores "two") "calls 2" with
  | [], Unix.WEXITED c, errors when c <> 0 ->
      contains ~msg:"the message" ~sub:"RIG_CORES=two" errors
  | [], Unix.WSIGNALED _, errors ->
      contains ~msg:"the message" ~sub:"RIG_CORES=two" errors
  | lines, _, _ ->
      failf "the child went on, writing %S" (String.concat "\n" lines)

(* Settings of one thread a child makes on its first thread, the command, the
   trait it shows as, and its value there. *)
let settings =
  [
    ("nice 19", "nice", 19);
    ("filter", "filtered", 1);
    ("sandbox", "sandboxed", 1);
  ]

(* The process's first thread makes a setting on itself alone, then begins the
   first job of [kind]. *)
let test_inherited (kind, (setting, trait, v)) =
  ignore (affinity ());
  all_are
    ~msg:(strf "the %s of each thread" trait)
    v
    (available (child (strf "%s traits %s %s" setting (kind_name kind) trait)))

let filters =
  List.concat_map (fun kind -> [ (kind, false); (kind, true) ]) kinds

let filter_name (kind, forbid) =
  kind_name kind ^ if forbid then " under a filter of sched_setaffinity" else ""

let affinity_tests =
  group "affinity"
    [
      cases
        "on Linux the cores are counted on the affinity the program starts \
         with, and a later change is not seen"
        ~id:(strf "%d CPUs") [ 1; 2 ] test_started_under;
      test
        "on Linux a thread pinned after the program started reads the cores of \
         its start"
        test_pinned_reader;
      test
        "on Linux the cores are bounded by the quota the program starts with, \
         and a later change is not seen"
        test_quota;
      test
        "on Linux a child of fork counts the affinity of the thread that forked"
        test_fork_pinned;
      test "on Linux a child of fork counts no more cores than its parent"
        test_fork_widened;
      test
        "on Linux a child of fork counts no more performance cores than its \
         parent had counted"
        test_fork_rated;
      cases
        "on Linux the threads of a job made after every thread of the process \
         was narrowed run on the narrowed affinity"
        ~id:filter_name filters test_narrowed;
      cases
        "on Linux a compute job runs on at most the CPUs its thread had at its \
         first job, and makes no more workers"
        ~id:(strf "%d CPUs") [ 1; 2 ] test_confined;
      test
        "on Linux a child of fork reads the affinity of its thread again at \
         its first compute job"
        test_fork_confined;
      test "on Linux each thread's compute jobs are bounded by its own affinity"
        test_per_thread;
      test
        "on Linux a thread's bound follows its affinity until its first \
         compute job"
        test_asked_then_pinned;
      cases "on Linux a worker has the settings of the thread that made it"
        ~id:(fun (kind, (_, trait, _)) -> strf "%s %s" (kind_name kind) trait)
        (List.concat_map
           (fun kind -> List.map (fun s -> (kind, s)) settings)
           kinds)
        test_inherited;
    ]

let env_tests =
  group "RIG_CORES"
    [
      test "RIG_CORES lowers the cores" test_env_lowers;
      test "RIG_CORES past the cores leaves them" test_env_above;
      cases "a value of RIG_CORES that is no positive integer raises"
        ~id:(strf "%S") refused_values test_env_refused;
      test
        "a value of RIG_CORES that is no positive integer stops C that uses \
         the pool first"
        test_env_refused_in_c;
    ]

let cores_tests =
  group "cores"
    [
      test "the cores and the performance cores are within their bounds"
        test_core_bounds;
      test "rig_pool_threads in a body answers the pool's threads"
        test_threads_in_body;
      test
        "on macOS the cores are the physical cores and the performance cores \
         those of hw.perflevel0"
        test_macos_cores;
      test "where the host reports no performance cores, they are the cores"
        test_other_performance_cores;
      test "on Windows the cores are the active processors of every group"
        test_windows_cores;
      test
        "on Linux the cores are the least of the affinity's CPUs and the \
         cgroup bound"
        test_linux_cores;
      test
        "on Linux the performance cores are the affinity's rated more than \
         half the largest of theirs, at most the cores"
        test_linux_performance_cores;
      cases
        "Linux's cgroup bound is the least ceil (quota / period) up the \
         process's cgroup v2, read from any tree"
        ~id:(fun (t : tree) -> t.name)
        trees test_cgroup;
      cases "Linux's cgroup paths preserve their names"
        ~id:(fun (t : tree) -> t.name)
        path_trees
        (fun tree ->
          if Sys.win32 then
            skip ~reason:"Windows cannot represent these Linux path names" ();
          test_cgroup tree);
      cases
        "Linux's performance cores are the CPUs of capacity more than half the \
         largest of theirs, or without capacities of CPPC highest performance \
         more than half the largest of theirs, read from any tree"
        ~id:(fun (t : cpu_tree) -> t.name)
        cpu_trees test_cpu_tree;
    ]

let job_tests =
  group "jobs"
    (List.map
       (fun kind ->
         prop ~count:300 ~examples:job_examples
           (strf
              "a %s job calls ranges of whole chunks of the stated bounds that \
               cover its units once, one range on one thread, and nothing for \
               no unit"
              (kind_name kind))
           (job_gen kind) (test_bounds kind))
       kinds
    @ List.map
        (fun kind ->
          prop ~count:300
            (strf
               "a %s job on several threads gives each worker its own strip of \
                the stated bounds first, within a chunk of total / t units"
               (kind_name kind))
            (several_gen kind) (test_strips kind))
        kinds
    @ List.map
        (fun kind ->
          cases
            (strf
               "a %s job whose total times its chunks passes 64 bits, or of \
                more chunks than units, calls ranges of the stated chunks"
               (kind_name kind))
            ~id:(fun (total, chunks, _) ->
              strf "total %Ld, chunks %Ld" total chunks)
            wide_jobs (test_wide_job kind))
        kinds
    @ [
        cases
          "a thread that finishes early runs the chunks a slower one would \
           have, one at a time or in runs"
          ~id:(strf "%d chunks") [ 16; 4096 ] test_balance;
        cases
          "a job of one thread runs at once while another thread's job of its \
           kind runs"
          ~id:kind_name kinds test_one_thread_at_once;
        cases
          "a job begun from a body of a job of more than one thread runs at \
           once on the body's thread as worker 0, in one call"
          ~id:(fun (o, i) -> strf "%s in %s" (kind_name i) (kind_name o))
          (List.concat_map (fun o -> List.map (fun i -> (o, i)) kinds) kinds)
          test_nested;
        cases
          "bodies see the caller's writes made before the job, and the caller \
           the bodies' once it returns"
          ~id:kind_name kinds test_visibility;
      ])

let body_tests =
  group "bodies"
    (List.map
       (fun kind ->
         prop ~examples:job_examples
           (strf
              "in a %s job, a call's worker is below the job's threads, the \
               caller's 0, one per thread, and its calls never overlap"
              (kind_name kind))
           (job_gen kind) (test_workers kind))
       kinds)

let blocking_tests =
  group "blocking jobs"
    [
      cases
        "a job of either kind runs on two threads while another thread's job \
         of the other kind runs"
        ~id:(fun (held, kind) ->
          strf "%s beside %s" (kind_name kind) (kind_name held))
        [ (P.Compute, P.Blocking); (P.Blocking, P.Compute) ]
        test_beside;
      test
        "a blocking job of more than one thread runs at once on the calling \
         thread alone, in one call, while another thread's blocking job runs"
        test_blocking_alone;
    ]

(* Waits within a job *)

let pp_chain ppf (threads, steps, slow_every) =
  Format.fprintf ppf "%d threads, %d steps, every %d-th slow" threads steps
    slow_every

(* A third of the draws ask for two or three threads, which make several steps a
   thread in 58 of 65 draws, and a third for one or two more than the cores,
   whatever their number: 50 cases miss the first cover with a probability below
   3 10^-8, and the other below 2 10^-9. *)
let chain_gen =
  let open Gen in
  let* threads =
    one_of
      [
        int_range 2 3;
        int_range 2 (max 2 cores);
        int_range (cores + 1) (cores + 2);
      ]
  in
  let* steps = int_range 0 64 in
  let+ slow_every = one_of [ constant 0; int_range 4 16 ] in
  (threads, steps, slow_every)

let chain_gen = Gen.with_pp pp_chain chain_gen

(* Steps waiting each on the one before run in order and end, whatever the
   threads, including a waiter that sleeps through a slow step. *)
let law_chain (threads, steps, slow_every) =
  P.needs_two_cores ();
  cover "several steps a thread" (steps > 2 * threads);
  cover "a slow step with a waiter" (slow_every > 0 && steps > slow_every);
  cover "more threads than cores" (threads > cores);
  equal ~msg:"(progress, steps out of order)" (pair int int) (steps, 0)
    (P.finishes "the chain" (fun () -> P.chain ~threads ~steps ~slow_every))

(* Thread ends *)

(* Drops run in reverse order of registration, and a chain of drops each
   registering the next runs whole, after the others, however deep. *)
let law_at_thread_exit (drops, depth) =
  cover "a chain deeper than the system's destructor rounds" (depth > 4);
  let chain = List.init depth (fun i -> 1000 + depth - i) in
  let first, rest = match chain with [] -> ([], []) | c :: r -> ([ c ], r) in
  let order = first @ List.init drops (fun i -> drops - i) @ rest in
  equal ~msg:"(registered, the drops' records in order)"
    (pair int (array int))
    (drops + min depth 1, Array.of_list order)
    (P.at_thread_exit ~drops ~depth)

let thread_tests =
  group "threads"
    [
      prop ~count:50
        "a body's wait for steps that calls of its job claimed before it ends \
         once they are done, in order"
        chain_gen law_chain;
      prop ~count:50
        "a thread's drops run as it ends, in reverse order of registration, \
         those they register after them"
        Gen.(pair (int_range 0 16) (int_range 0 8))
        law_at_thread_exit;
    ]

let domain_tests =
  group "domains"
    [
      stateful ~domains:2 ~steps:0 ~count:20
        "jobs of both kinds from two domains each call their chunks once"
        job_commands;
    ]

let () =
  exit
    (run "rig_pool.h"
       [
         cores_tests;
         env_tests;
         affinity_tests;
         job_tests;
         body_tests;
         blocking_tests;
         thread_tests;
         domain_tests;
       ])
