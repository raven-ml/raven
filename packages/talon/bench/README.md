# Talon Benchmarks

## Fixtures

At startup, `bench_talon.exe` builds two tables for the filter, group,
join and sort rows. `fixtures.ml` draws them from Nx's generator with key
`20240127`.

- `customers` holds 1,500 customers with segments, regions and loyalty scores.
- `transactions` holds 40,000 purchases linked to customers. Each has a
  category, channel, discount and amount.

The categorical columns use dictionaries sorted in byte order.

`data/nulls.parquet` holds 2^20 rows of a nullable float64 and a nullable bool
column, 10% nulls each, for the `Talon_parquet/read-nullable` row. pyarrow
writes it, so that the read row does not depend on talon's writer, and the
file is committed. Its SHA-256
is `dd79afb8ddec9ff50870181e2b9a01979ca2edacee17c1b3fbfa6de251579b14`; the
check writes it again and compares both files' digests with that one:

```bash
uv run packages/talon/bench/queries/nulls_data.py packages/talon/bench/data/nulls.parquet
uv run packages/talon/bench/queries/nulls_data.py --check
```

`Talon_arrow/read-nullable` and `write-nullable` run over the 2^20 rows of
`nulls.parquet`, encoded in memory as an Arrow file.

`data/text.parquet` holds 2^18 rows of a text column without nulls, words of 8
to 27 bytes drawn from 100, dictionary-encoded, for the
`Talon_parquet/read-text` row. pyarrow writes it too, with the SHA-256
`0f6c1c95ce0ee1052c02a7fe1e0a154a5db877c9869a7c36b53e33deb023cadf`:

```bash
uv run packages/talon/bench/queries/text_data.py packages/talon/bench/data/text.parquet
uv run packages/talon/bench/queries/text_data.py --check
```

`data/keys.parquet` holds 2^17 rows of two int64 columns without nulls, the
same ascending keys each repeated 1 to 7 times, one dictionary-encoded and
one PLAIN, for the `Talon_parquet/read-keys` row. pyarrow writes it too, with
the SHA-256 `afab11e078f1bf5142c689d176785baec0fbb85fcb074f7a794b9f7a8bade385`:

```bash
uv run packages/talon/bench/queries/keys_data.py packages/talon/bench/data/keys.parquet
uv run packages/talon/bench/queries/keys_data.py --check
```

`Talon_parquet/head-16-of-512-images` reads the first 16 rows of one row
group of 512 images of 4 x 64 x 64 `float32`s, 32 MiB that the bench writes
in memory with talon's writer, declared as tensors: the read needs the group's
first page alone.

`Talon_parquet/filter-text` reads `data/text.parquet` filtered by one of its
words. `Talon_parquet/write-nullable` and `Talon_parquet/write-text` write the
tables that `read-nullable` and `read-text` read to a sink, in the default
format.

The `Talon/Nulls/*` rows run over a table of 2^20 rows that the bench draws
from a seeded key, with nulls in five of its seven columns.

`Talon/Join/spikes_in_trials` joins 1000 trial windows of one second with
2^20 spike times in order over an hour, the trials on the left; a recording
holds about 10^7 spikes. `Talon/Join/keyed_inequality` joins 2^16 rows with
2^10 on a key of 100 values and `ge`, neither side in order.
`Talon/Join/asof-1M-64k` takes, for each of 2^20 rows, the last of 2^16 rows
at or before it within a key of 100 values, neither side in order, with
`Kit.join_asof`.
`Talon/List/per-list-sum-64k-32` reduces with `Expr.per_list`, over 2^16 rows
of 0 to 64 float64 elements, each element times the row's factor.

`Talon_csv/read-mixed` and `Talon_json/read-ndjson` read 2^16 records from
memory. Both use the same integer ids and prices, with 5% of prices missing.
CSV labels include quoted commas and doubled quotes. JSON labels include
escaped quotes. Each trial builds its input before measurement.

## Running the benchmarks

```bash
dune build --profile release @packages/talon/bench/bench
```

Before measuring, the executable checks row counts and amounts for the
filter, group, customer lookup and sort against values computed with pandas.
`talon.thumper` holds the per-machine baselines.
