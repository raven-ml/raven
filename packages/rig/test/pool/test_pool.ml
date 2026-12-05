(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The suite of rig_pool.h, through the probes of rig_pool_probe_stubs.c. *)

open Windtrap
module P = Rig_pool_probe

let strf = Printf.sprintf

(* A process this executable starts, to see the first call of rig_pool_cores
   under a pinned affinity. It must call nothing of the pool before, so this
   comes first. *)
let child_variable = "RIG_POOL_TEST_CHILD"

let () =
  match Sys.getenv_opt child_variable with
  | Some "affinity" ->
      let first, later = P.pinned_cores () in
      Printf.printf "%d %d\n%!" first later;
      exit 0
  | _ -> ()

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

(* A process of this executable pins itself to one CPU, reads the cores, then
   restores its affinity and reads them again. *)
let test_affinity () =
  let env =
    Array.append (Unix.environment ()) [| child_variable ^ "=affinity" |]
  in
  let exe = Sys.executable_name in
  let ((out, _, _) as process) =
    Unix.open_process_args_full exe [| exe |] env
  in
  (* The child's line ends with CRLF on Windows. *)
  In_channel.set_binary_mode out false;
  let line = In_channel.input_line out in
  ignore (Unix.close_process_full process);
  if line = Some "-1 -1" then skip ~reason:"the host has no affinity to pin" ();
  equal
    ~msg:"cores at the first call, on one CPU, and after the affinity returned"
    (option string) (Some "1 1") line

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

let test_linux_cores () =
  let cpus = affinity () in
  let q = P.cgroup_cpus "" in
  let a = List.length cpus in
  equal ~msg:"min (a, ceil q), a without a quota" int
    (if q < 0 then a else min a q)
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

let cores_tests =
  group "cores"
    [
      test "the cores and the performance cores are within their bounds"
        test_core_bounds;
      test
        "on macOS the cores are the physical cores and the performance cores \
         those of hw.perflevel0"
        test_macos_cores;
      test "where the host reports no performance cores, they are the cores"
        test_other_performance_cores;
      test "on Windows the cores are the active processors of every group"
        test_windows_cores;
      test
        "on Linux the cores are bounded by the affinity at the first call, and \
         a later change is not seen"
        test_affinity;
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
         job_tests;
         body_tests;
         blocking_tests;
         thread_tests;
         domain_tests;
       ])
