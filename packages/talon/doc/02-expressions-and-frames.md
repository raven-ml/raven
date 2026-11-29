# Expressions and frames

An expression computes values from the columns of a **frame**: the ordered
rows that a verb, or an enclosing expression, gives it. This page covers how
expressions are typed, how they treat nulls, the verbs that take them, and
the frames they run in.

The examples use a table of training losses, with one evaluation missing:

```ocaml {.run}
#require "talon"
```

```ocaml {.run}
open Talon

let losses =
  Talon.v
    [
      ("run", Column.v Type.string [| "a"; "a"; "a"; "a"; "b"; "b"; "b"; "b" |]);
      ("step", Column.v Type.int32 [| 100; 200; 300; 400; 100; 200; 300; 400 |]);
      ( "loss",
        Column.of_options Type.float64
          [| Some 2.31; Some 1.87; Some 1.98; Some 1.55;
             Some 2.40; None; Some 1.71; Some 1.52 |] );
    ]

let step = Col.int "step"
let loss = Col.float "loss"
```

```output
val losses : Talon.t =
  table 8 rows × 3 columns
   run     step   loss
   string  int32  float64
   a         100  2.31000
   a         200  1.87000
   a         300  1.98000
   a         400  1.55000
   b         100  2.40000
   b         200        ∅
   b         300  1.71000
   b         400  1.52000
val step : (int, Talon.Expr.row) Talon.Expr.t = <abstr>
val loss : (float, Talon.Expr.row) Talon.Expr.t = <abstr>
```

## Handles

A handle names a column and the kind its values read as: `Col.bool`,
`Col.int`, `Col.float`, `Col.string`, `Col.binary`, `Col.date`,
`Col.instant` and `Col.span`. `Col.v` takes any kind, as in
`Col.v (Kind.list Kind.int) "tokens"`.

A handle of a kind binds a column whose type that kind reads: `Col.int` binds
`int8` to `uint64`, and `Col.string` binds text and categorical columns. A
verb binds its handles when it is applied, and a missing column, or one of
another kind, is a problem that the verb reports.

## Types

Every expression has a column type once its verb binds it, and the verb
infers its output schema from them:

```ocaml {.run}
#install_printer Schema.pp;;

Query.of_table losses
|> Query.derive
     Expr.[
       "next" := step + int 100;
       "half" := loss /. float 2.;
       "one" := int 1;
     ]
|> Query.schema
```

```output
- : Talon.Schema.t =
run string, step int32, loss float64, next int32, half float64, one int64
```

- **Operands meet at a common type**, the one of their types that holds every
  value of the others: `int8` and `int16` meet at `int16`, and a categorical
  and a string at `string`. Types that do not meet, such as `int8` and
  `uint8`, are a problem: `cast` one first.
- **A literal takes the type of the operand it meets**, so `step + int 100`
  stays `int32`. The literal must fit that type. Where a literal meets no
  column, it takes its kind's default: `int64`, `float64`, `bool`, `string`,
  `date`, `datetime[ns, UTC]` or `duration[ns]`.
- **Results follow from operand types.** Integer arithmetic stays at the
  common type and wraps on overflow, `count` and `rows` are `int64`, and
  `mean`, `std` and `quantile` are `float64`.

`cast` converts between types. It is exact: a float with a fraction, or a
value outside the target's range, fails the run, and the error names the
value and the row.

## Nulls and comparisons

Elementwise operations are null where an operand is null. Integer division
and `mod` are also null where the divisor is zero.

Comparisons follow one total order, the order that sorting and grouping use.
Floats order from `neg_infinity` to `infinity`, then NaN; `-0.` equals `0.`,
and NaN equals NaN. A comparison with a null is null, and `&&`, `||` and `not`
treat null as unknown: `false && null` is `false`, and `true && null` is null.
`filter` keeps only the rows where its predicate is `true`.

These functions handle nulls explicitly:

| Expression | Value |
|---|---|
| `is_null x` | `true` where `x` is null, never null |
| `coalesce [ x; y ]` | the first of `x` and `y` that is not null |
| `if_ c a b` | `a` where `c` is `true`, `b` where it is `false` or null |
| `is_in [ v0; v1 ] x` | `true` where `x` is one of the values, `false` elsewhere, null `x` included |

```ocaml {.run}
let flags =
  Query.(
    of_table losses
    |> select
         Expr.[
           "loss" := loss;
           "high" := loss > float 2.;
           "level" := if_ (loss > float 2.) (string "high") (string "low");
           "filled" := coalesce [ loss; float 0. ];
         ])
```

```output
val flags : Talon.Query.t =
  query → loss float64, high bool, level string, filled float64
  select ["loss" := loss; "high" := loss > 2.;
          "level" := if_ (loss > 2.) "high" "low";
          "filled" := coalesce [loss; 0.]]
  └ table (3 columns, 8 rows)
```

```ocaml {.run}
Error.get_ok (Query.run flags)
```

```output
- : Talon.t =
table 8 rows × 4 columns
 loss     high   level   filled
 float64  bool   string  float64
 2.31000  true   high    2.31000
 1.87000  false  low     1.87000
 1.98000  false  low     1.98000
 1.55000  false  low     1.55000
 2.40000  true   high    2.40000
       ∅  ∅      low     0.00000
 1.71000  false  low     1.71000
 1.52000  false  low     1.52000
```

## Verbs

| Verb | Rows | Columns |
|---|---|---|
| `select os` | the input's | exactly the outputs `os` |
| `derive os` | the input's | the input's, then `os`; an output replaces the column of its name |
| `filter p` | those where `p` is `true` | the input's |
| `sort keys` | reordered, stably | the input's |
| `slice ~offset ~length` | a range; a negative `offset` counts from the end | the input's |
| `aggregate ~by os` | one per group | the keys, then `os` |
| `join ~on right` | pairs of matching rows | see [Joins](03-joins.md) |
| `append rest` | the input's, then `rest`'s | the input's, each at the common type |

Each verb states the order of its rows, and outputs of one verb read the
input's columns, never each other. Sort keys are `Order.asc` and
`Order.desc` of a column name. Nulls go last in both directions unless
`Order.nulls_first`.

`aggregate ~by` groups rows whose keys are the same, null being one key and
NaN another, and lists the groups in order of first appearance. With
`~by:[]` it makes one group of every row, so one row of output even from no
rows.

`Kit` holds compositions of the verbs, each documented by its definition:
`head`, `tail`, `top_k`, `distinct`, `count_by`, `value_counts`, `describe`,
`null_count`, `drop`, `rename`, `complete`, `one_hot`, `union`, `longer`,
`wider` and `categorize`:

```ocaml {.run}
let summary = Kit.describe (Query.of_table losses)
```

```output
val summary : Talon.Query.t =
  query → column string, count int64, nulls int64, mean float64, std float64, min float64, q25 float64, median float64, q75 float64, max float64
  append
  ├ aggregate ~by:[] ["column" := "step"; "count" := count step;
  │                   "nulls" := rows - count step; "mean" := mean step;
  │                   "std" := std step; "min" := cast float64 (min step);
  │                   "q25" := quantile 0.25 step; "median" := median step;
  │                   "q75" := quantile 0.75 step;
  │                   "max" := cast float64 (max step)]
  │ └ #1 table (3 columns, 8 rows)
  └ aggregate ~by:[] ["column" := "loss"; "count" := count loss;
                      "nulls" := rows - count loss; "mean" := mean loss;
                      "std" := std loss; "min" := cast float64 (min loss);
                      "q25" := quantile 0.25 loss; "median" := median loss;
                      "q75" := quantile 0.75 loss;
                      "max" := cast float64 (max loss)]
    └ #1
```

```ocaml {.run}
Error.get_ok (Query.run summary)
```

```output
- : Talon.t =
table 2 rows × 10 columns
 column  count  nulls  mean       std         min        q25        median     q75        max
 string  int64  int64  float64    float64     float64    float64    float64    float64    float64
 step        8      0  250.00000  119.522861  100.00000  175.00000  250.00000  325.00000  400.00000
 loss        7      1    1.90571    0.348370    1.52000    1.63000    1.87000    2.14500    2.40000
```

## Reshaping

`Kit.longer` turns columns into rows, keeping each cell with the name of its
column, and `Kit.wider` undoes it. The columns of `wider` are its key's
categorical dictionary, so its schema is known before any row is read:

```ocaml {.run}
let readings =
  Query.of_table
    (Talon.v
       [
         ("station", Column.v Type.string [| "a"; "a"; "b" |]);
         ( "element",
           Column.v
             (Type.categorical [| "tmax"; "tmin" |])
             [| "tmax"; "tmin"; "tmax" |] );
         ("value", Column.v Type.float64 [| 21.; 8.; 19. |]);
       ])

let wide = Kit.wider ~by:[ "station" ] ~key:"element" ~value:"value" readings
```

```output
val readings : Talon.Query.t =
  query → station string, element categorical["tmax", "tmin"], value float64
  table (3 columns, 3 rows)
val wide : Talon.Query.t =
  query → station string, tmax float64, tmin float64
  select [keep (names ["station"]); "tmax" := within value tmax;
          "tmin" := within value tmin]
  └ filter (not (is_null value))
    └ aggregate ~by:["station"] ["value" := pivot element value]
      └ table (3 columns, 3 rows)
```

```ocaml {.run}
Error.get_ok (Query.run wide)
```

```output
- : Talon.t =
table 2 rows × 3 columns
 station  tmax     tmin
 string   float64  float64
 a        21.0000  8.00000
 b        19.0000        ∅
```

`Kit.longer ~name:"element" ~value:"value" Sel.(names [ "tmax"; "tmin" ])
(wide)` has `readings`' rows back, a null `tmin` row added for `b`. A key whose
categories are not yet its type comes from `Kit.categorize`, in a run. Their
contracts are in [`talon.mli`](../lib/talon.mli), at `Kit.longer` and
`Kit.wider`, and at `Expr.pivot` for the cells a key may repeat or leave
empty.

## Reductions

An expression's type carries its **shape**: `row`, one value per row of the
frame, or `agg`, one value per frame. Handles are `row`, a reduction takes a
`row` expression to `agg`, and elementwise operations keep their operands'
shape, so `sum (w *. x) /. sum w` is `agg`. `select`, `derive` and `filter`
take `row` expressions, and `aggregate` takes `agg` ones. Passing the wrong
shape is a type error.

| Reduction | Value |
|---|---|
| `rows` | the frame's number of rows |
| `count x` | the number of non-null values |
| `sum x`, `mean x`, `std x`, `var x` | arithmetic over the non-null values |
| `min x`, `max x`, `median x`, `quantile p x` | order statistics |
| `first x`, `last x` | the first and last non-null values in frame order |
| `only x` | the one distinct non-null value; several fail the run |
| `n_unique x` | the number of distinct values, null counting as one |
| `arg_min x`, `arg_max x` | the position in the frame of the first extreme |

Reductions skip nulls, except `rows`, `count` and `n_unique`. Over no values,
`sum`, `count` and `n_unique` are `0` and the others are null.

```ocaml {.run}
let per_run =
  Query.(
    of_table losses
    |> aggregate ~by:[ "run" ]
         Expr.[
           "evals" := count loss;
           "best" := min loss;
           "improved" := last loss < first loss;
         ])
```

```output
val per_run : Talon.Query.t =
  query → run string, evals int64, best float64, improved bool
  aggregate ~by:["run"] ["evals" := count loss; "best" := min loss;
                         "improved" := last loss < first loss]
  └ table (3 columns, 8 rows)
```

```ocaml {.run}
Error.get_ok (Query.run per_run)
```

```output
- : Talon.t =
table 2 rows × 4 columns
 run     evals  best     improved
 string  int64  float64  bool
 a           4  1.55000  true
 b           3  1.52000  true
```

## Frames

A verb gives its expressions a frame: `select`, `derive` and `filter` their
input's rows, and `aggregate` each group's rows, in input order. `over`
evaluates an expression in a frame of its own and returns the results to the
rows:

- `over e` evaluates `e` over the whole enclosing frame. A reduction is
  broadcast to every row, so `loss -. over (mean loss)` centres the losses.
- `over ~by:[ "run" ] e` partitions the frame by the columns `by` and
  evaluates `e` in each partition.
- `over ~order:[ Order.asc "step" ] e` orders each partition first.

Two row expressions use the frame's order: `shift n x` is `x` from `n` rows
earlier, null past the edge, and `rank x` is `x`'s 1-based rank among the
frame's non-null values, ties taking the lowest rank.

```ocaml {.run}
let in_run e = Expr.over ~by:[ "run" ] ~order:[ Order.asc "step" ] e

let progress =
  Query.(
    of_table losses
    |> derive
         Expr.[
           "change" := loss -. in_run (shift 1 loss);
           "rank" := in_run (rank loss);
           "z" := (loss -. over (mean loss)) /. over (std loss);
         ])
```

```output
val in_run : ('a, 'b) Talon.Expr.t -> ('a, Talon.Expr.row) Talon.Expr.t =
  <fun>
val progress : Talon.Query.t =
  query → run string, step int32, loss float64, change float64, rank int64, z float64
  derive ["change" :=
            loss -. over ~by:["run"] ~order:[asc "step"] (shift 1 loss);
          "rank" := over ~by:["run"] ~order:[asc "step"] (rank loss);
          "z" := (loss -. over (mean loss)) /. over (std loss)]
  └ table (3 columns, 8 rows)
```

```ocaml {.run}
Error.get_ok (Query.run progress)
```

```output
- : Talon.t =
table 8 rows × 6 columns
 run     step   loss     change     rank   z
 string  int32  float64  float64    int64  float64
 a         100  2.31000          ∅      4   1.160506
 a         200  1.87000  -0.440000      2  -0.102518
 a         300  1.98000   0.110000      3   0.213238
 a         400  1.55000  -0.430000      1  -1.021081
 b         100  2.40000          ∅      3   1.418851
 b         200        ∅          ∅      ∅          ∅
 b         300  1.71000          ∅      2  -0.561799
 b         400  1.52000  -0.190000      1  -1.107196
```

The change at `b`, step 300 is null because the loss before it is null.

Frames nest. Inside `aggregate`, `over (min loss)` is the group's minimum on
each of the group's rows, so this is the step of each run's best loss:

```ocaml {.run}
let best_step =
  Query.(
    of_table losses
    |> aggregate ~by:[ "run" ]
         Expr.[ "best_step" := first (if_ (loss = over (min loss)) step null) ])
```

```output
val best_step : Talon.Query.t =
  query → run string, best_step int32
  aggregate ~by:["run"] ["best_step" :=
                           first (if_ (loss = over (min loss)) step null)]
  └ table (3 columns, 8 rows)
```

A whole-input `over` at the top of `derive` or `filter` needs every row
before it can return one, so that step holds its input in memory. The Frames
section of `Expr` in [`talon.mli`](../lib/talon.mli) states the rules of
`over`.

`window` reduces the rows around each row of a frame, and its Windows section
in `talon.mli` states which rows those are. A window to reuse is a function,
such as `let week r = window ~on:ts ~before:(span week) r`.

## Many columns at once

A selector chooses columns by name, type or kind, and a verb resolves it
against its input: `Sel.all`, `Sel.names`, `Sel.prefix`, `Sel.suffix`,
`Sel.of_kind` and `Sel.where`, combined with `+`, `-` and `Sel.inter`.

- `keep sel` outputs the selected columns unchanged.
- `across kind sel f` applies `f` to each selected column, read as `kind`.
- `each sel { column }` applies a function that works on a column of any
  type.

```ocaml {.run}
let standardize x = Expr.((x -. over (mean x)) /. over (std x))

let standardized =
  Query.(
    of_table losses
    |> derive
         Expr.[ across Kind.float Sel.(of_kind Kind.float) (fun n x -> n := standardize x) ])

let nulls =
  Query.(
    of_table losses
    |> aggregate ~by:[]
         Expr.[ each Sel.all { column = (fun n x -> n := rows - count x) } ])
```

```output
val standardize :
  (float, Talon.Expr.row) Talon.Expr.t ->
  (float, Talon.Expr.row) Talon.Expr.t = <fun>
val standardized : Talon.Query.t =
  query → run string, step int32, loss float64
  derive ["loss" := (loss -. over (mean loss)) /. over (std loss)]
  └ table (3 columns, 8 rows)
val nulls : Talon.Query.t =
  query → run int64, step int64, loss int64
  aggregate ~by:[] ["run" := rows - count run; "step" := rows - count step;
                    "loss" := rows - count loss]
  └ table (3 columns, 8 rows)
```

## OCaml functions

`const f $ x $ y` applies an OCaml function to each row's values, and is null
where an argument is. `option x` passes nulls as `None`, and `of_option`
turns `None` back into null. The result's type comes from what it meets, or
from `store`:

```ocaml {.run}
let labels =
  Query.(
    of_table losses
    |> select
         Expr.[
           "label" := store Type.string (const (Printf.sprintf "%s@%d") $ Col.string "run" $ step);
         ])
```

```output
val labels : Talon.Query.t =
  query → label string
  select ["label" := store string (<const> $ run $ step)]
  └ table (3 columns, 8 rows)
```

`nx { f }` applies an elementwise nx function to numeric values, as in
`nx { f = Nx.exp } x`. It runs inside talon's computation, at nx's speed.

## Text

`Expr.Str` works on text by Unicode scalar values: `length`, `slice`,
`matches`, `split`, `replace` and `find_all` over a pattern, `extract` of a
pattern's group, `lower` and `upper` by Unicode's full case mappings, and
`parse`, which reads text as a typed value. A pattern is a `literal`, a
`prefix`, a `suffix`, in-order `pieces` or a `regex`, a regular expression in
RE2 and Perl syntax with Unicode's character classes and simple case folding;
the [`Expr.Str`](../lib/talon.mli) section "Regular expressions" holds the
language and its promises. A regex reads whole Unicode scalars, so `\w+`
keeps a word with accented letters whole. A missing match or a group that
did not participate is null.

```ocaml {.run}
let lines =
  Talon.v
    [ ("line", Column.v Type.string
         [| "id=42 from raven"; "no id here"; "id=7"; "café id=1234 ok" |]) ]

let line = Col.string "line"

let ids =
  Query.(
    of_table lines
    |> select
         Expr.[
           "id" := Str.extract ~group:1 (Str.regex {|id=(\d+)|}) line;
           "words" := Str.find_all (Str.regex {|\w+|}) line;
           "masked" := Str.replace (Str.regex {|(\d)\d*|}) ~by:"$1…" line;
         ]
    |> run)

let () = Format.printf "%a@." Talon.pp (Error.get_ok ids)
```

```output
val lines : Talon.t =
  table 4 rows × 1 column
   line
   string
   id=42 from raven
   no id here
   id=7
   café id=1234 ok
val line : (string, Talon.Expr.row) Talon.Expr.t = <abstr>
val ids : (Talon.t, Talon.Error.t) result =
  Ok
   table 4 rows × 3 columns
    id      words                          masked
    string  list[string]                   string
    42      ["id"; "42"; "from"; "raven"]  id=4… from raven
    ∅       ["no"; "id"; "here"]           no id here
    7       ["id"; "7"]                    id=7…
    1234    ["café"; "id"; "1234"; "ok"]   café id=1… ok
table 4 rows × 3 columns
 id      words                          masked
 string  list[string]                   string
 42      ["id"; "42"; "from"; "raven"]  id=4… from raven
 ∅       ["no"; "id"; "here"]           no id here
 7       ["id"; "7"]                    id=7…
 1234    ["café"; "id"; "1234"; "ok"]   café id=1… ok
```

## Time

Dates read as `Time.date`, durations and times of day as `Time.span`, and
datetimes as one of two clocks: `Time.instant`, a point on the global timeline
counted in UTC, and `Time.wall`, a local reading on no particular zone. The two
never mix in a column or in an expression. `Expr.Temporal` computes with them:

```ocaml {.run}
let at s = Option.get (Time.of_s (Int64.of_int s))

let sessions =
  Talon.v
    [
      ("file", Column.v Type.string
         [| "sub-01_ses-01.nwb"; "sub-01_ses-02.nwb"; "sub-02_ses-01.nwb" |]);
      ("start", Column.v (Type.instant Type.Ms)
         [| at 1710495000; at 1710581523; at 1711010000 |]);
    ]

let file = Col.string "file"
let start = Col.instant "start"

let described =
  Query.(
    of_table sessions
    |> select
         Expr.[
           "parts" := Str.split (Str.literal "_") (Str.replace (Str.literal ".nwb") ~by:"" file);
           "weekday" := Temporal.(field `Weekday (wall Tz.utc start));
           "end" := Temporal.add start (span (Time.Span.minutes 90));
           "since" := Temporal.diff start (over (min start));
         ])
```

```output
val at : int -> 'a Talon.Time.stamp = <fun>
val sessions : Talon.t =
  table 3 rows × 2 columns
   file               start
   string             datetime[ms, UTC]
   sub-01_ses-01.nwb  2024-03-15T09:30:00Z
   sub-01_ses-02.nwb  2024-03-16T09:32:03Z
   sub-02_ses-01.nwb  2024-03-21T08:33:20Z
val file : (string, Talon.Expr.row) Talon.Expr.t = <abstr>
val start : (Talon.Time.instant, Talon.Expr.row) Talon.Expr.t = <abstr>
val described : Talon.Query.t =
  query → parts list[string], weekday int64, end datetime[ms, UTC], since duration[ms]
  select ["parts" :=
            Str.split (literal "_") (Str.replace (literal ".nwb") ~by:"" file);
          "weekday" := Temporal.field `Weekday (Temporal.wall "UTC" start);
          "end" := Temporal.add start 1h30m;
          "since" := Temporal.diff start (over (min start))]
  └ table (2 columns, 3 rows)
```

```ocaml {.run}
Error.get_ok (Query.run described)
```

```output
- : Talon.t =
table 3 rows × 4 columns
 parts                 weekday  end                   since
 list[string]          int64    datetime[ms, UTC]     duration[ms]
 ["sub-01"; "ses-01"]        5  2024-03-15T11:00:00Z  0s
 ["sub-01"; "ses-02"]        6  2024-03-16T11:02:03Z  24h2m3s
 ["sub-02"; "ses-01"]        4  2024-03-21T10:03:20Z  143h3m20s
```

`Temporal.floor` and `Temporal.offset` move wall clocks by `Time.step`s:
calendar months, weeks and days, or exact spans, which also move an instant.
`parse` and `format` read and write text in a `%Y-%m-%d`-style format.

A calendar needs a zone. `Temporal.field`, and a `floor` or `offset` by a
calendar step, read wall clocks, so an instant reaches them through
`Temporal.wall`, with the zone named: above, a session's weekday is the day in
UTC. `Temporal.localize` goes the other way, from a logger's wall clock to its
instant. A zone can repeat a reading (the hour set back each autumn) or skip
one (each spring), so `localize` takes `~ambiguous` and `~gap` policies:
`` `Earlier``, `` `Later``, `` `Null`` or `` `Fail``. When rows come in time
order, `Temporal.localize_ordered` reads the repeated hour from the order of
the rows, and the policies decide only what the order leaves open.

```ocaml {.run}
let readings =
  Talon.v
    [ ("logged", Column.v (Type.wall Type.S)
         [| at 1710495000; at 1710581523 |]) ]

let site_time =
  (* Local standard time, a fixed offset of a site, in seconds east of UTC. *)
  Query.(
    of_table readings
    |> select
         Expr.[
           "instant" :=
             Temporal.localize (Tz.fixed (-25_200)) ~ambiguous:`Fail
               ~gap:`Fail (Col.wall "logged");
         ])
```

```output
val readings : Talon.t =
  table 2 rows × 1 column
   logged
   datetime[s]
   2024-03-15T09:30:00
   2024-03-16T09:32:03
val site_time : Talon.Query.t =
  query → instant datetime[s, UTC]
  select ["instant" :=
            Temporal.localize "-07:00" ~ambiguous:`Fail ~gap:`Fail logged]
  └ table (1 column, 2 rows)
```

## How a query runs

`Query.run` optimizes the plan first, and `Query.optimize` shows the result:

- filters move toward the files, past the steps that keep the rows they see,
  and a file applies those it can, as Parquet does with row group statistics;
- each file reads only the columns that some step reads;
- `sort` followed by `slice` from the start sorts only the rows it keeps;
- literal arithmetic is computed once, and equal subplans run once.

The rewrites never change a result. A run fails at the first row, in plan
order, where a step fails, whatever the batches or the number of cores, so
the same query over the same data gives the same rows and the same error.

`Query.fold` runs a query batch by batch, for results that need not fit in
memory at once, and `Query.run` folds the batches into one table.

The examples [03-expressions](../examples/03-expressions/README.md),
[07-features](../examples/07-features/README.md),
[08-text-and-time](../examples/08-text-and-time/README.md) and
[09-many-columns](../examples/09-many-columns/README.md) run expressions like
these, and [11-nested-columns](../examples/11-nested-columns/README.md) builds
list, tensor, record and extension columns.

<!-- quill 3164ea861b1acbe0dc20f3a9be1f32b1 -->
