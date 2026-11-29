# System monitoring

A run records its machine beside its metrics: how busy the CPUs were, how
much memory the process held, what its GPUs drew. A reading reads such
facts now and gives them as pairs of a key and a number, and a session
samples readings on a schedule into its run. The `munin.sys` library makes
readings of the machine and of the process, and the program builds the
readings of its devices from what their library reports.

The examples on this page share one store:

```ocaml {.run}
#require "munin"
#require "munin.sys"
#require "unix"
```

```ocaml {.run}
(* This page runs against a store in a fresh temporary directory that is
   removed at exit, and its examples' temporary files go to the same
   directory. *)
let rec rm_rf path =
  if Sys.is_directory path then begin
    Array.iter (fun e -> rm_rf (Filename.concat path e)) (Sys.readdir path);
    Sys.rmdir path
  end
  else Sys.remove path

let () =
  let dir = Filename.temp_dir "munin-doc" "" in
  at_exit (fun () -> rm_rf dir);
  let tmp = Filename.concat dir "tmp" in
  Sys.mkdir tmp 0o700;
  Filename.set_temp_dir_name tmp;
  Unix.putenv "RAVEN_TRACKING_DIR" (Filename.concat dir "store")
```

```output
val rm_rf : string -> unit = <fun>
```

```ocaml {.run}
open Munin

let store = Store.open_ ()
```

```output
val store : Munin.Store.t = <abstr>
```

## Readings

A reading is a function, `unit -> (string * float) list`. Its keys follow
the rules of a metric's key, and in one run a key is a reading's or a
metric's, never both. `munin.sys` gives two kinds of fact
([`munin_sys.mli`](../lib/sys/munin_sys.mli), its preamble). A level is a
value at the call, such as the memory in use. A rate is a counter's change
per second over the window since the reading's previous call, such as the
bytes read from disk per second. The first call starts the window and
gives nothing:

```ocaml {.run}
let host = Munin_sys.host ()
```

```output
val host : unit -> (string * float) list = <fun>
```

```ocaml {.run}
host ()
```

```output
- : (string * float) list = []
```

```ocaml {.run}
Unix.sleepf 0.2;
let pairs = host () in
( List.mem_assoc "sys/mem_total_bytes" pairs,
  List.assoc "sys/interval_s" pairs > 0. )
```

```output
- : bool * bool = (true, true)
```

`Munin_sys.host ()` reads the machine and `Munin_sys.process ()` reads
this process. Their keys start with `sys/`, and the Machine and This
process sections of [`munin_sys.mli`](../lib/sys/munin_sys.mli) list each
key, its unit and the system it is read on. A key the system cannot read
is left out of the pairs, such as the load average on Windows. Linux,
macOS and Windows give the CPU, memory and disk keys and the process's
resident memory; another system, such as FreeBSD, gives the load average
and the process's CPU time alone.

Each reading keeps the counters of its previous call, so each one belongs
to one sampler.

## Sampling a run

`Session.sample s ~every readings` calls each reading now, then every
`every` seconds on a thread of its own, until the session finishes. Each
call's pairs become one `reading` record, at the time of the call and the
session's latest step, the step of its last metrics or resume, so that a
reader can align the machine's state with the training (the sampling
section of [`session.mli`](../lib/session.mli)).

```ocaml {.run}
let sampled =
  Session.within (Session.start ~store ~experiment:"monitoring" ()) @@ fun s ->
  Session.sample s ~every:0.1 [ Munin_sys.host (); Munin_sys.process () ];
  let loss = Session.metric s "train/loss" in
  for step = 0 to 4 do
    Unix.sleepf 0.1;
    Session.log loss ~step (Float.of_int (5 - step))
  done;
  s
```

```output
val sampled : Munin.Session.t = <abstr>
```

```ocaml {.run}
let h = History.read (Option.get (Store.run store (Session.id sampled))) in
( History.metrics h,
  List.for_all (String.starts_with ~prefix:"sys/") (History.readings h) )
```

```output
- : string list * bool = (["train/loss"], true)
```

A history keeps a reading's series and statistics as it keeps a metric's.
The greatest sample of `sys/proc_rss_bytes` is the process's peak resident
memory as sampled, and its series against the steps shows where in the
training it grew. Samples of readings are never orphans, since the machine
was in that state whatever a resume later did to the steps.

`finish` stops the samplers, waiting for a reading in progress. A reading
that raises `Sys_error` gives nothing that time, and the sampler goes on.
Any other exception stops the sampler, and `finish` raises it after
writing the run's end.

## Devices

munin reads no device. The program reads its devices through their own
library and gives what it read to `Munin_sys.device`, which turns a
`Munin_sys.device` record into pairs under `dev/<name>/`. A field that is
`None` gives no pair:

```ocaml {.run}
let gpu =
  Munin_sys.device "CUDA:0" (fun () ->
      {
        Munin_sys.unknown with
        used = Some 1_073_741_824;
        temperature = Some 61.;
      })
in
gpu ()
```

```output
- : (string * float) list =
[("dev/CUDA:0/used_bytes", 1073741824.); ("dev/CUDA:0/temperature_c", 61.)]
```

The Devices section of [`munin_sys.mli`](../lib/sys/munin_sys.mli) states
each field's quantity and key. Every device gives its quantities under the
same keys, whichever vendor made it.

A program that computes on a set of rig devices reads from rig what it
holds on each device and its budget there. This glue samples the machine,
the process and every device of a set `devices` every 15 seconds:

```ocaml
let every = 15.

let held d () : Munin_sys.device =
  match (Rig.allocated d, Rig.budget d) with
  | exception Rig.Lost (_, why) -> raise (Sys_error why)
  | allocated, budget ->
      {
        Munin_sys.unknown with
        allocated = Some allocated;
        budget = (if budget = max_int then None else Some budget);
      }

let monitor s devices =
  let reading d = Munin_sys.device (Rig.name d) (held d) in
  Session.sample s ~every
    (Munin_sys.host () :: Munin_sys.process ()
    :: List.map reading (Nx.Devices.to_list devices))
```

A device that the program closed, or that rig lost, raises `Rig.Lost`
from either call, and the glue turns it into `Sys_error`, so the sampler
skips that device that time and keeps sampling the others. rig gives a
device without a bound on its memory a budget of `max_int`, which the glue
records as no budget.

What every process holds on a GPU, and how busy it is, comes from the
GPU's driver. `Rig.capacity d` reads the device's memory and what its
driver would still give of it, on every driver that reports them, and is
`None` on the others, such as the host and Metal. The glue records the
total as `memory`, and the total less that free figure as `used`, which
errs where the driver's figure errs, as rig's interface of each driver
states. A program reads `memory d` in place of `held d` in `monitor`:

```ocaml
let memory d () : Munin_sys.device =
  match Rig.capacity d with
  | exception Rig.Lost (_, why) -> raise (Sys_error why)
  | None -> held d ()
  | Some c ->
      {
        (held d ()) with
        memory = Some c.total;
        used = Some (c.total - c.free);
      }
```

On NVIDIA's kernel driver, `Rig_nv_nvidia.usage` also reads how busy the
GPU's compute engine was over a window, by the GPU's index. A program
that opened GPU `i` as the device `d` adds it to `d`'s reading:

```ocaml
let nvidia i d () : Munin_sys.device =
  match Rig_nv_nvidia.usage ~window:every i with
  | Error why -> raise (Sys_error why)
  | Ok u -> { (memory d ()) with busy = u.busy }

let gpu_reading i d = Munin_sys.device (Rig.name d) (nvidia i d)
```

rig reads no device's activity, temperature or power, so those fields
stay `None`.

<!-- quill 2f8cde8b59f433c3ed6ab883115503c5 -->
