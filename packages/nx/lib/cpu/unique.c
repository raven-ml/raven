/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Numbering.

   A numbering hands each new key the next number as it meets the key's
   first row, so keys come numbered in order of first appearance as they
   are found. Each key found keeps its words, its hash, its first row and
   its count of rows (a group).

   Keys find their group in a hash table of linear probing, a slot a word:
   the group's number plus one below ID_BITS, 0 for an empty slot, and above
   it TAG bits of the key's hash, which turn most probes away before they
   read the group's words. The table doubles past a quarter full. A row of the
   previous row's key, as in keys sorted or in runs, takes its group with
   neither. Keys of at most DIRECT_WORDS words whose columns' spans multiply
   to a small range find their group in a direct table instead, at the
   key's place in that range, as a mixed-radix number of the columns'
   offsets from their least.

   On several threads, the threads claim blocks of consecutive rows, more
   blocks than threads (nx_cpu_blocks), and each block's keys are numbered
   on their own, up to a key in FEW of its rows. Where no block holds
   more, the keys are few: the first block's table takes the other blocks'
   groups as rows of their keys, block by block, so that a key new to it
   takes the next number in order of first appearance, and a pass maps each
   block's numbers to those.

   Where a block holds more, the keys are many, and a table of them all
   would outgrow the caches. The rows then move, in order, to partitions by
   the top bits of their hashes, about PART_ROWS rows a partition, which
   holds every row of its keys: a thread numbers it in row order alone, its
   table in the caches. A key's number is its first row's rank among every
   key's first rows, read from a bit per row set at each first row, and a
   pass moves each row's number back to its row, writing each key's first
   row and count as it meets them, in order.

   The hash is keyed by a seed drawn once a process from the system's
   random source (nx_cpu.ml), so that no keys chosen in advance share their
   hashes and make the probes long. The numbers follow first appearance
   alone, so the results are the same under any seed. */

#include <stdlib.h>
#include <string.h>

#include <caml/alloc.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

#include "cpu.h"

/* A slot's group number plus one takes its low ID_BITS bits, its key's
   hash the rest: numberings of fewer than 2^40 rows. */
#define ID_BITS 40
#define ID_MASK ((1ull << ID_BITS) - 1)

/* Fibonacci hashing's multiplier, 2^64 over the golden ratio; SplitMix64's
   finishing multiplier; wyhash's first prime, the multiplier of its
   folded products. */
#define GOLDEN 0x9E3779B97F4A7C15ull
#define FINISH 0xBF58476D1CE4E5B9ull
#define WYP0 0xA0761D6478BD642Full

/* The hash's keys: its first state, the word its finish mixes in, and
   SECRETS secrets its words take in turn. */
#define SECRETS 4
#define KEYS (2 + SECRETS)

/* A table's first slots, and a block's first room for groups. */
#define FIRST_LOG 10
#define FIRST_ROOM 256

/* A table's slots a group, at least: past half full, a probe takes a
   second slot on about two rows in five, and mispredicts there; past a
   quarter, on about one in six (1M rows of 1000 keys: 1.10 ms against
   0.76, 2026-12-21). */
#define SPREAD 4

/* Keys of at most DIRECT_WORDS words take a direct table where their
   columns' spans multiply to at most DIRECT_SLOTS values, and to at most
   twice a block's rows past DIRECT_FEW, so that filling the table costs
   less than the rows it serves. */
#define DIRECT_WORDS 4
#define DIRECT_SLOTS (1 << 20)
#define DIRECT_FEW 1024

/* A block's least rows: fewer would merge more groups than they number. */
#define BLOCK_ROWS 16384

/* Keys are few where no block holds more than one in FEW of its rows past
   FIRST_ROOM: their blocks' groups merge on one thread in less time than
   the blocks take. A partition's rows, when keys are many: its table then
   takes at most about 384 KB, and the threads share 256 partitions of a
   million rows more evenly than 64 (4.9 ms against 5.9, 2026-12-20). */
#define FEW 16
#define PART_ROWS 4096

/* The rows a block's pass takes between looks at whether its answer is
   known: once a block passes its cap, or its keys' span the direct limit,
   every block stops. Looks every 1024 rows made unique of 1M int32,
   float16 and float32 keys of 1000 values take 1.05 times as long; every
   16384, 1.00 to 1.04, with a later stop. */
#define LOOK_ROWS 4096

/* What a row takes (cpu.h, Calls and jobs): its key's hash, a probe and
   its id, ROW_COST, and WORD_COST a word of key, the least squares' line
   through rows of 1, 2, 4 and 8 words of 1000 keys, 8192 to 65536 rows
   (mochi, 2026-12-19): 110, 519, 863 and 980. Rows each of its own key
   took 1110 at one word. Past CACHED_ROWS rows, a row of its own key
   probes a table the caches do not hold: each takes NX_CPU_LINE more. */
#define ROW_COST 205
#define WORD_COST 110
#define CACHED_ROWS 65536

typedef struct {
  int w, pre, log; /* words a key, partition bits, log2 of the slots */
  int64_t k, room, cap; /* groups, room for them, the most it may hold */
  uint64_t *key;   /* each group's words */
  uint64_t *hash;  /* each group's hash */
  int64_t *first;  /* each group's first row */
  int64_t *count;  /* each group's rows */
  uint64_t *slot;  /* tag | number + 1, 0 empty */
  int32_t *direct; /* each value's number, -1 none */
} groups;

typedef struct {
  const uint64_t *x; /* the keys' first element */
  int64_t n, w, s0, s1;
  int64_t *ids;
  int blocks, pb, failed, many;
  int direct, wide; /* by a direct table; a span past the limit */
  uint64_t lo[DIRECT_WORDS], radix[DIRECT_WORDS];
  int64_t values, limit; /* a direct table's values, and the most */
  groups *g;        /* each block's, then each partition's */
  uint16_t *part;   /* each row's partition */
  int64_t *at;      /* each block's rows' place in moved, a partition each */
  int64_t row;      /* at's words a block, a page at least */
  int64_t *from;    /* each partition's first place in moved */
  uint64_t *moved;  /* the rows by partition: their words, then the row */
  int64_t *num;     /* each moved row's number */
  uint64_t *bits;   /* a bit per row, set at each first row */
  int64_t *below;   /* the bits set before each word of bits */
  int64_t m;
  int64_t *first_out, *counts_out;
  uint64_t *span;   /* each block's least and greatest of each column */
  uint64_t key[KEYS]; /* the hash's keys (Hashes) */
} numbering;

/* Hashes */

/* The seed's keys (KEYS): key[0] the state a hash starts from, key[1]
   the word its finish mixes in, the rest the secrets of its words.

   Each word folds in as wyhash's: h = mum(h ^ k ^ s, WYP0), mum(a, b) the
   high and low halves of the 128-bit product a b xored. The fold is no
   bijection, so a difference in one word's bits does not pass through it
   as a fixed difference: the product's carries depend on every bit of
   h ^ k ^ s, which the secrets hide. A multiply and xor-shift step passed
   the difference of a word's top bit through unchanged for every input,
   whatever the seed, so rows of many words could cancel it word by word
   and share their hash under every seed. */
static uint64_t seed_key[KEYS];

static inline uint64_t mum(uint64_t a, uint64_t b) {
  unsigned __int128 p = (unsigned __int128)a * b;
  return (uint64_t)(p >> 64) ^ (uint64_t)p;
}

static inline uint64_t mix(const uint64_t *key, uint64_t h, int j,
                           uint64_t k) {
  return mum(h ^ k ^ key[2 + (j & (SECRETS - 1))], WYP0);
}

/* A bijection of the state: equal hashes are equal states. */
static inline uint64_t finish(uint64_t h, uint64_t end) {
  h = (h ^ end) * FINISH;
  return h ^ (h >> 31);
}

/* The hash of the [w] words [row], [s] apart, under the hash's keys [key]. */
static inline __attribute__((always_inline)) uint64_t hash_of(
    const uint64_t *key, const uint64_t *row, int w, int64_t s) {
  uint64_t h = key[0];
  for (int j = 0; j < w; j++) h = mix(key, h, j, row[j * s]);
  return finish(h, key[1]);
}

/* Sets the seed: its keys are SplitMix64's next KEYS outputs from it. */
value nx_cpu_unique_seed(value v) {
  uint64_t x = (uint64_t)Int64_val(v);
  for (int i = 0; i < KEYS; i++) {
    x += GOLDEN;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * FINISH;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    __atomic_store_n(&seed_key[i], z ^ (z >> 31), __ATOMIC_RELAXED);
  }
  return Val_unit;
}

static void keys_now(uint64_t *key) {
  for (int i = 0; i < KEYS; i++)
    key[i] = __atomic_load_n(&seed_key[i], __ATOMIC_RELAXED);
}

/* The hash's state after the words of the OCaml int64 array [vw], under
   the seed: rows whose words leave one state hash alike. */
value nx_cpu_unique_state(value vw) {
  CAMLparam1(vw);
  uint64_t key[KEYS];
  keys_now(key);
  uint64_t h = key[0];
  for (mlsize_t j = 0; j < Wosize_val(vw); j++)
    h = mix(key, h, (int)j, (uint64_t)Int64_val(Field(vw, j)));
  CAMLreturn(caml_copy_int64((int64_t)h));
}

/* Groups */

static void drop(groups *g) {
  free(g->key);
  free(g->hash);
  free(g->first);
  free(g->count);
  free(g->slot);
  free(g->direct);
}

/* A table of [w]-word keys, partitioned by [pre] bits, with room for
   [keys] keys before its groups grow, its slots growing with them from
   FIRST_LOG; [values] slots of a direct table where above 0. Answers -1
   where memory runs out. */
static int start(groups *g, int w, int pre, int64_t values, int64_t keys) {
  memset(g, 0, sizeof *g);
  g->w = w;
  g->pre = pre;
  g->cap = INT64_MAX;
  g->log = FIRST_LOG;
  g->room = keys > FIRST_ROOM ? keys : FIRST_ROOM;
  g->key = malloc((size_t)(g->room * w) * sizeof *g->key);
  g->hash = malloc((size_t)g->room * sizeof *g->hash);
  g->first = malloc((size_t)g->room * sizeof *g->first);
  g->count = malloc((size_t)g->room * sizeof *g->count);
  if (values > 0) {
    g->direct = malloc((size_t)values * sizeof *g->direct);
    if (g->direct != NULL)
      memset(g->direct, 0xFF, (size_t)values * sizeof *g->direct);
  } else
    g->slot = calloc((size_t)1 << g->log, sizeof *g->slot);
  int table = values > 0 ? g->direct != NULL : g->slot != NULL;
  int ok = g->key != NULL && g->hash != NULL && g->first != NULL &&
           g->count != NULL && table;
  return ok ? 0 : -1;
}

static inline uint64_t place_of(const groups *g, uint64_t h) {
  return (h << g->pre) >> (64 - g->log);
}

/* Doubles [g]'s slots and puts its groups back by their hashes. */
static int rehash(groups *g) {
  int log = g->log + 1;
  uint64_t *slot = calloc((size_t)1 << log, sizeof *slot);
  if (slot == NULL) return -1;
  free(g->slot);
  g->slot = slot;
  g->log = log;
  uint64_t mask = (1ull << log) - 1;
  for (int64_t q = 0; q < g->k; q++) {
    uint64_t h = g->hash[q], at = place_of(g, h);
    while (slot[at] != 0) at = (at + 1) & mask;
    slot[at] = h << ID_BITS | (uint64_t)(q + 1);
  }
  return 0;
}

static int widen(void **p, int64_t n, size_t size) {
  void *q = realloc(*p, (size_t)n * size);
  if (q == NULL) return -1;
  *p = q;
  return 0;
}

/* A new group of [row], hashing to [h], first at [first]: its number, -1
   where memory runs out, or -2 where [g] holds its cap. */
static __attribute__((noinline)) int64_t fresh(groups *g, uint64_t h,
                                               const uint64_t *row,
                                               int64_t first) {
  if (g->k == g->cap) return -2;
  if (g->k == g->room) {
    int64_t room = 2 * g->room;
    if (widen((void **)&g->key, room * g->w, sizeof *g->key) ||
        widen((void **)&g->hash, room, sizeof *g->hash) ||
        widen((void **)&g->first, room, sizeof *g->first) ||
        widen((void **)&g->count, room, sizeof *g->count))
      return -1;
    g->room = room;
  }
  int64_t q = g->k++;
  /* A key of one word, as most are, is one store, where memcpy's call of a
     size known only here costs several times it. */
  if (g->w == 1) g->key[q] = row[0];
  else memcpy(g->key + q * g->w, row, (size_t)g->w * sizeof *row);
  g->hash[q] = h;
  g->first[q] = first;
  g->count[q] = 0;
  return q;
}

/* A new group of [row] at the empty slot [at] of [g], hashing to [h]: its
   number, or fresh's answer below 0. */
static __attribute__((noinline)) int64_t added(groups *g, uint64_t at,
                                               uint64_t h, const uint64_t *row,
                                               int64_t first) {
  int64_t q = fresh(g, h, row, first);
  if (q < 0) return q;
  g->slot[at] = h << ID_BITS | (uint64_t)(q + 1);
  if (SPREAD * g->k > ((int64_t)1 << g->log) - 1 && rehash(g)) return -1;
  return q;
}

/* Blocks */

/* The rows of block [b], of [u]'s blocks. */
static void rows_of(const numbering *u, int64_t b, int64_t *lo, int64_t *hi) {
  *lo = u->n * b / u->blocks;
  *hi = u->n * (b + 1) / u->blocks;
}

/* Row [i]'s [w] words of the keys [x], rows [s0] and words [s1] apart: in
   place where they lie side by side, else copied into [buf]. Its caller
   passes them from locals: read through [u], they would be read again for
   each row, as a store of ids could alias them. */
static inline __attribute__((always_inline)) const uint64_t *row_at(
    const uint64_t *x, int64_t s0, int64_t s1, int w, int64_t i,
    uint64_t *buf) {
  const uint64_t *r = x + i * s0;
  if (s1 == 1 || w == 1) return r;
  for (int j = 0; j < w; j++) buf[j] = r[j * s1];
  return buf;
}

/* Numbers rows [lo, hi) into [g] by its direct table, keys of [w] words,
   writing each row's number at ids: 0, or fresh's answer below 0. Its
   groups need no hash. The loop keeps what it reads in locals: its stores
   of ids and counts could otherwise alias them. */
static inline __attribute__((always_inline)) int direct_rows(
    const numbering *u, groups *g, int64_t lo, int64_t hi, int w,
    uint64_t *buf) {
  const uint64_t *x = u->x;
  int64_t s0 = u->s0, s1 = u->s1, *ids = u->ids, *count = g->count;
  int32_t *direct = g->direct;
  uint64_t least[DIRECT_WORDS], radix[DIRECT_WORDS];
  for (int j = 0; j < w; j++) {
    least[j] = u->lo[j];
    radix[j] = u->radix[j];
  }
  for (int64_t i = lo; i < hi; i++) {
    const uint64_t *r = x + i * s0;
    uint64_t at = (r[0] - least[0]) * radix[0];
    for (int j = 1; j < w; j++) at += (r[j * s1] - least[j]) * radix[j];
    int64_t q = direct[at];
    if (q < 0) {
      const uint64_t *row = row_at(x, s0, s1, w, i, buf);
      q = fresh(g, 0, row, i);
      if (q < 0) return (int)q;
      direct[at] = (int32_t)q;
      count = g->count;
    }
    ids[i] = q;
    count[q]++;
  }
  return 0;
}

/* Numbers rows [lo, hi) into [g] by its hash table, keys of [w] words,
   writing each row's number at ids: 0, or fresh's answer below 0. Its
   table is in locals that a new group refreshes. The hash's keys and the
   rows' steps are locals too, which no store of ids or counts can alias. */
static inline __attribute__((always_inline)) int hashed_rows(
    const numbering *u, groups *g, int64_t lo, int64_t hi, int w,
    uint64_t *buf) {
  const uint64_t *x = u->x;
  int64_t s0 = u->s0, s1 = u->s1, *ids = u->ids, *count = g->count;
  uint64_t seed[KEYS];
  memcpy(seed, u->key, sizeof seed);
  const uint64_t *slot = g->slot, *key = g->key;
  uint64_t mask = (1ull << g->log) - 1;
  int pre = g->pre, shift = 64 - g->log;
  /* The previous row's group and first word: a row of its key, as in keys
     sorted or in runs, takes its number without a hash or a probe. */
  int64_t last = -1;
  uint64_t lead = 0;
  for (int64_t i = lo; i < hi; i++) {
    const uint64_t *row = row_at(x, s0, s1, w, i, buf);
    if (row[0] == lead && last >= 0) {
      const uint64_t *k = key + last * w;
      int j = 1;
      while (j < w && k[j] == row[j]) j++;
      if (j == w) {
        ids[i] = last;
        count[last]++;
        continue;
      }
    }
    uint64_t h = hash_of(seed, row, w, 1), tag = h << ID_BITS;
    uint64_t at = (h << pre) >> shift;
    int64_t q = -1;
    for (;; at = (at + 1) & mask) {
      uint64_t e = slot[at];
      if (e == 0) break;
      if ((e & ~ID_MASK) != tag) continue;
      const uint64_t *k = key + ((int64_t)(e & ID_MASK) - 1) * w;
      int j = 0;
      while (j < w && k[j] == row[j]) j++;
      if (j == w) {
        q = (int64_t)(e & ID_MASK) - 1;
        break;
      }
    }
    if (q < 0) {
      q = added(g, at, h, row, i);
      if (q < 0) return (int)q;
      count = g->count;
      slot = g->slot;
      key = g->key;
      mask = (1ull << g->log) - 1;
      shift = 64 - g->log;
    }
    ids[i] = q;
    count[q]++;
    last = q;
    lead = row[0];
  }
  return 0;
}

static int number_rows(const numbering *u, groups *g, int64_t lo, int64_t hi) {
  uint64_t *buf = malloc((size_t)u->w * sizeof *buf);
  if (buf == NULL) return -1;
  int e, w = (int)u->w;
  if (u->direct && w == 1) e = direct_rows(u, g, lo, hi, 1, buf);
  else if (u->direct && w == 2) e = direct_rows(u, g, lo, hi, 2, buf);
  else if (u->direct) e = direct_rows(u, g, lo, hi, w, buf);
  else if (w == 1) e = hashed_rows(u, g, lo, hi, 1, buf);
  else if (w == 2) e = hashed_rows(u, g, lo, hi, 2, buf);
  else e = hashed_rows(u, g, lo, hi, w, buf);
  free(buf);
  return e;
}

/* Whether a pass's answer is known, at [flag]. */
static int known(int *flag) {
  return __atomic_load_n(flag, __ATOMIC_RELAXED);
}

/* Numbers each block's rows, up to its cap: where one passes it, the keys
   are many, and every block stops. */
static void block_units(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  numbering *u = ctx;
  for (int64_t b = lo; b < hi && !known(&u->many); b++) {
    int64_t r0, r1;
    rows_of(u, b, &r0, &r1);
    groups *g = &u->g[b];
    int e = start(g, (int)u->w, 0, u->direct ? u->values : 0, 0);
    g->cap = (r1 - r0) / FEW + FIRST_ROOM;
    for (int64_t i = r0; !e && i < r1 && !known(&u->many); i += LOOK_ROWS)
      e = number_rows(u, g, i, i + LOOK_ROWS < r1 ? i + LOOK_ROWS : r1);
    if (e == -2) __atomic_store_n(&u->many, 1, __ATOMIC_RELAXED);
    else if (e) __atomic_store_n(&u->failed, 1, __ATOMIC_RELAXED);
  }
}

/* Spans */

/* Each block's least and greatest word of each column, at span; where a
   block's span of a column passes the limit, the keys take no direct
   table, and every block stops. */
static void span_units(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  numbering *u = ctx;
  int64_t w = u->w;
  for (int64_t b = lo; b < hi; b++) {
    int64_t r0, r1;
    rows_of(u, b, &r0, &r1);
    uint64_t *s = u->span + 2 * w * b;
    for (int64_t j = 0; j < w; j++) {
      const uint64_t *c = u->x + j * u->s1;
      uint64_t least = ~0ull, most = 0;
      for (int64_t i0 = r0; i0 < r1 && !known(&u->wide); i0 += LOOK_ROWS) {
        int64_t i1 = i0 + LOOK_ROWS < r1 ? i0 + LOOK_ROWS : r1;
        for (int64_t i = i0; i < i1; i++) {
          uint64_t y = c[i * u->s0];
          least = y < least ? y : least;
          most = y > most ? y : most;
        }
        if (most - least >= (uint64_t)u->limit)
          __atomic_store_n(&u->wide, 1, __ATOMIC_RELAXED);
      }
      s[2 * j] = least;
      s[2 * j + 1] = most;
    }
  }
}

/* Whether the keys take a direct table: no block's span passed the limit,
   and their columns' spans multiply to at most it, written at values with
   each column's least and radix. */
static int directly(numbering *u) {
  int64_t w = u->w;
  if (u->wide) return 0;
  for (int64_t j = 0; j < w; j++) {
    uint64_t least = ~0ull, most = 0;
    for (int b = 0; b < u->blocks; b++) {
      const uint64_t *s = u->span + 2 * w * b + 2 * j;
      least = s[0] < least ? s[0] : least;
      most = s[1] > most ? s[1] : most;
    }
    u->lo[j] = least;
    u->radix[j] = most - least; /* the span, until the radices below */
  }
  uint64_t values = 1;
  for (int64_t j = w - 1; j >= 0; j--) {
    uint64_t span = u->radix[j];
    if (span >= (uint64_t)u->limit) return 0;
    u->radix[j] = values;
    values *= span + 1;
    if (values > (uint64_t)u->limit) return 0;
  }
  u->values = (int64_t)values;
  return 1;
}

/* Few keys */

/* The other blocks' groups into the first block's table, as rows of their
   keys, block by block: a key new to it takes the next number, in order of
   first appearance. A group's number there replaces its hash, which no
   table needs any more. Answers -1 where memory runs out. */
static int merged(numbering *u) {
  groups *t = &u->g[0];
  t->cap = INT64_MAX;
  for (int b = 1; b < u->blocks; b++) {
    groups *g = &u->g[b];
    numbering v = *u;
    v.x = g->key;
    v.s0 = u->w;
    v.s1 = 1;
    v.ids = (int64_t *)g->hash;
    int64_t k = t->k;
    if (number_rows(&v, t, 0, g->k)) return -1;
    /* Each group took its rows as one row at its own place. */
    for (int64_t q = k; q < t->k; q++) t->first[q] = g->first[t->first[q]];
    for (int64_t l = 0; l < g->k; l++) t->count[v.ids[l]] += g->count[l] - 1;
  }
  return 0;
}

/* Each later block's ids, made the first block's numbers. */
static void merged_units(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  numbering *u = ctx;
  for (int64_t b = lo > 1 ? lo : 1; b < hi; b++) {
    const int64_t *to = (const int64_t *)u->g[b].hash;
    int64_t r0, r1;
    rows_of(u, b, &r0, &r1);
    for (int64_t i = r0; i < r1; i++) u->ids[i] = to[u->ids[i]];
  }
}

/* Many keys */

/* Each block's rows' partitions, and its rows in each at at. The loops
   keep what they read in locals, which their stores cannot alias. */
static void part_units(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  numbering *u = ctx;
  const uint64_t *x = u->x;
  int64_t s0 = u->s0, s1 = u->s1;
  int w = (int)u->w, shift = 64 - u->pb;
  uint64_t seed[KEYS];
  memcpy(seed, u->key, sizeof seed);
  for (int64_t b = lo; b < hi; b++) {
    int64_t r0, r1, *at = u->at + b * u->row;
    rows_of(u, b, &r0, &r1);
    for (int64_t i = r0; i < r1; i++) {
      int p = (int)(hash_of(seed, x + i * s0, w, s1) >> shift);
      u->part[i] = (uint16_t)p;
      at[p]++;
    }
  }
}

/* Each block's rows moved to their partitions, in order, at at's places,
   which end past them. */
static void move_units(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  numbering *u = ctx;
  const uint64_t *x = u->x;
  const uint16_t *part = u->part;
  uint64_t *moved = u->moved;
  int64_t s0 = u->s0, s1 = u->s1;
  int w = (int)u->w;
  for (int64_t b = lo; b < hi; b++) {
    int64_t r0, r1, *at = u->at + b * u->row;
    rows_of(u, b, &r0, &r1);
    for (int64_t i = r0; i < r1; i++) {
      uint64_t *to = moved + at[part[i]]++ * (w + 1);
      for (int j = 0; j < w; j++) to[j] = x[i * s0 + j * s1];
      to[w] = (uint64_t)i;
    }
  }
}

/* Numbers each partition's rows, a group's first row its place there, and
   sets a bit at each group's first row. Its slots and keys go once it is
   numbered: the next partition's table takes their memory, whose pages
   are made. */
static void number_units(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  numbering *u = ctx;
  int w = (int)u->w;
  for (int64_t p = lo; p < hi; p++) {
    int64_t a = u->from[p], rows = u->from[p + 1] - a;
    groups *t = &u->g[u->blocks + p];
    numbering v = *u;
    v.x = u->moved + a * (w + 1);
    v.s0 = w + 1;
    v.s1 = 1;
    v.ids = u->num + a;
    v.direct = 0;
    if (start(t, w, u->pb, 0, rows) || number_rows(&v, t, 0, rows)) {
      __atomic_store_n(&u->failed, 1, __ATOMIC_RELAXED);
      continue;
    }
    for (int64_t q = 0; q < t->k; q++) {
      int64_t f = (int64_t)v.x[t->first[q] * (w + 1) + w];
      __atomic_fetch_or(&u->bits[f >> 6], 1ull << (f & 63), __ATOMIC_RELAXED);
    }
    free(t->slot);
    free(t->key);
    t->slot = NULL;
    t->key = NULL;
  }
}

/* The number of first rows before row [f]. */
static inline int64_t rank_of(const numbering *u, int64_t f) {
  uint64_t below = u->bits[f >> 6] & ((1ull << (f & 63)) - 1);
  return u->below[f >> 6] + __builtin_popcountll(below);
}

/* Each partition's rows' numbers, but at each group's first row its count,
   for back_units to write out in order where it meets the row: written
   here, by rank, the counts would land a line apart. */
static void rank_units(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  numbering *u = ctx;
  int64_t w = u->w;
  for (int64_t p = lo; p < hi; p++) {
    const groups *t = &u->g[u->blocks + p];
    int64_t a = u->from[p], *to = (int64_t *)t->hash, *num = u->num + a;
    for (int64_t q = 0; q < t->k; q++)
      to[q] = rank_of(u, (int64_t)u->moved[(a + t->first[q]) * (w + 1) + w]);
    for (int64_t j = 0; j < u->from[p + 1] - a; j++) num[j] = to[num[j]];
    for (int64_t q = 0; q < t->k; q++) num[t->first[q]] = t->count[q];
  }
}

/* Each block's rows' numbers, from the last, back from their places, which
   at ends past them; at a first row, its group's first row and count out. */
static void back_units(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  numbering *u = ctx;
  for (int64_t b = lo; b < hi; b++) {
    int64_t r0, r1, *at = u->at + b * u->row;
    rows_of(u, b, &r0, &r1);
    int64_t r = rank_of(u, r1);
    for (int64_t i = r1 - 1; i >= r0; i--) {
      int64_t v = u->num[--at[u->part[i]]];
      if (u->bits[i >> 6] >> (i & 63) & 1) {
        if (--r < u->m) {
          u->first_out[r] = i;
          u->counts_out[r] = v;
        }
        v = r;
      }
      u->ids[i] = v;
    }
  }
}

/* The number of [u]'s keys, by partitions: -1 where memory runs out. */
static int64_t parted(numbering *u, int64_t bytes, double cost) {
  int64_t parts = (int64_t)1 << u->pb, n = u->n, w = u->w;
  int64_t words = n / 64 + 1; /* rank_of takes n too */
  u->part = malloc((size_t)n * sizeof *u->part);
  u->row = parts > NX_CPU_PAGE_WORDS ? parts : NX_CPU_PAGE_WORDS;
  u->at = calloc((size_t)(u->blocks * u->row), sizeof *u->at);
  u->from = malloc((size_t)(parts + 1) * sizeof *u->from);
  u->moved = malloc((size_t)(n * (w + 1)) * sizeof *u->moved);
  u->num = malloc((size_t)n * sizeof *u->num);
  u->bits = calloc((size_t)words, sizeof *u->bits);
  u->below = malloc((size_t)words * sizeof *u->below);
  if (u->part == NULL || u->at == NULL || u->from == NULL ||
      u->moved == NULL || u->num == NULL || u->bits == NULL ||
      u->below == NULL)
    return -1;
  nx_cpu_job(u->blocks, bytes, cost / 8, part_units, u);
  /* Partition by partition, block by block. */
  int64_t s = 0;
  for (int64_t p = 0; p < parts; p++) {
    u->from[p] = s;
    for (int64_t b = 0; b < u->blocks; b++) {
      int64_t c = u->at[b * u->row + p];
      u->at[b * u->row + p] = s;
      s += c;
    }
  }
  u->from[parts] = s;
  nx_cpu_job(u->blocks, bytes, cost / 8, move_units, u);
  nx_cpu_job(parts, bytes, cost / 2, number_units, u);
  if (u->failed) return -1;
  int64_t set = 0;
  for (int64_t j = 0; j < words; j++) {
    u->below[j] = set;
    set += __builtin_popcountll(u->bits[j]);
  }
  nx_cpu_job(parts, bytes, cost / 8, rank_units, u);
  nx_cpu_job(u->blocks, bytes, cost / 8, back_units, u);
  return set;
}

/* The external */

/* Frees what [u] holds. */
static void freed(numbering *u, int tables) {
  for (int i = 0; i < tables; i++) drop(&u->g[i]);
  free(u->g);
  free(u->part);
  free(u->at);
  free(u->from);
  free(u->moved);
  free(u->num);
  free(u->bits);
  free(u->below);
  free(u->span);
}

/* Numbers [u]'s keys into its outputs: the number of keys, or -1 where
   memory runs out. */
static int64_t numbered(numbering *u, int64_t bytes, double cost) {
  int tables = u->blocks + (1 << u->pb);
  int64_t k = -1;
  u->g = calloc((size_t)tables, sizeof *u->g);
  int ok = u->g != NULL;
  if (ok && u->w <= DIRECT_WORDS) {
    u->span = malloc((size_t)(2 * u->w * u->blocks) * sizeof *u->span);
    ok = u->span != NULL;
    if (ok) {
      int64_t rows = (u->n + u->blocks - 1) / u->blocks;
      int64_t limit = 2 * rows + DIRECT_FEW;
      u->limit = limit < DIRECT_SLOTS ? limit : DIRECT_SLOTS;
      nx_cpu_job(u->blocks, bytes, cost / 16, span_units, u);
      u->direct = directly(u);
    }
  }
  if (ok) {
    nx_cpu_job(u->blocks, bytes, cost, block_units, u);
    ok = !u->failed;
  }
  if (ok && u->many) {
    /* The blocks' tables go before the partitions' come. */
    for (int b = 0; b < u->blocks; b++) drop(&u->g[b]);
    memset(u->g, 0, (size_t)u->blocks * sizeof *u->g);
    k = parted(u, bytes, cost);
  } else if (ok && merged(u) == 0) {
    nx_cpu_job(u->blocks, bytes, cost / 8, merged_units, u);
    const groups *g = &u->g[0];
    k = g->k;
    /* An output of no elements may have no memory, and memcpy takes no null
       pointer even for no bytes. */
    int64_t kept = k < u->m ? k : u->m;
    if (kept > 0) {
      memcpy(u->first_out, g->first, (size_t)kept * sizeof *g->first);
      memcpy(u->counts_out, g->count, (size_t)kept * sizeof *g->count);
    }
  }
  freed(u, u->g == NULL ? 0 : tables);
  return k;
}

value nx_cpu_unique(value vids, value vfirst, value vcounts, value vcount,
                    value vkeys) {
  CAMLparam5(vids, vfirst, vcounts, vcount, vkeys);
  int64_t kd[2 * NX_MAX_RANK], id[2 * NX_MAX_RANK], fd[2 * NX_MAX_RANK],
      cd[2 * NX_MAX_RANK], nd[2 * NX_MAX_RANK], off;
  int rk = nx_array_layout(vkeys, kd, &off);
  int ri = nx_array_layout(vids, id, &off);
  int rf = nx_array_layout(vfirst, fd, &off);
  int rc = nx_array_layout(vcounts, cd, &off);
  int rn = nx_array_layout(vcount, nd, &off);
  if (rk != 2 || ri != 1 || rf != 1 || rc != 1 || rn != 0 || id[0] != kd[0] ||
      fd[0] != cd[0])
    CAMLreturn(Val_int(NX_SHAPE));
  if (kd[0] >= (int64_t)ID_MASK) CAMLreturn(Val_int(NX_DECLINED));
  nx_operand in[5] = {{vids, NX_INT64, 1},
                      {vfirst, NX_INT64, 1},
                      {vcounts, NX_INT64, 1},
                      {vcount, NX_INT64, 1},
                      {vkeys, NX_INT64, 0}};
  nx_array a[5];
  int e = nx_read(5, in, a);
  if (e) CAMLreturn(Val_int(e));
  int64_t n = a[4].dim[0], w = a[4].dim[1], m = a[1].dim[0];
  numbering u = {.x = (const uint64_t *)a[4].base + a[4].offset,
                 .n = n,
                 .w = w,
                 .s0 = a[4].dim[2],
                 .s1 = a[4].dim[3],
                 .ids = (int64_t *)a[0].base + a[0].offset,
                 .blocks = 1,
                 .m = m,
                 .first_out = (int64_t *)a[1].base + a[1].offset,
                 .counts_out = (int64_t *)a[2].base + a[2].offset};
  keys_now(u.key);
  int64_t *count = (int64_t *)a[3].base + a[3].offset;
  int64_t bytes = n * (8 * w + 8) + 16 * m;
  double past = n > CACHED_ROWS ? (double)(n - CACHED_ROWS) : 0;
  double cost = (double)n * (ROW_COST + WORD_COST * (double)w) +
                past * NX_CPU_LINE + 16.0 * m;
  int released = nx_cpu_release(cost, 5, a);
  int64_t k;
  if (n == 0 || w == 0) {
    /* Every row one key. */
    for (int64_t i = 0; i < n; i++) u.ids[i] = 0;
    k = n > 0;
    if (k && m > 0) {
      u.first_out[0] = 0;
      u.counts_out[0] = n;
    }
  } else {
    int64_t threads = nx_cpu_threads(bytes, cost);
    u.blocks = threads > 1 ? (int)nx_cpu_blocks(n, BLOCK_ROWS) : 1;
    /* Four partitions a thread at least, PART_ROWS rows a partition at
       most, if no more than 2^16. */
    while (((1 << u.pb) < 4 * threads || ((int64_t)PART_ROWS << u.pb) < n) &&
           u.pb < 16)
      u.pb++;
    k = numbered(&u, bytes, cost);
  }
  if (k < 0) {
    nx_cpu_reacquire(released);
    nx_done(5, a);
    caml_raise_out_of_memory();
  }
  for (int64_t g = k; g < m; g++) {
    u.first_out[g] = n;
    u.counts_out[g] = 0;
  }
  *count = k;
  nx_cpu_reacquire(released);
  nx_done(5, a);
  CAMLreturn(Val_int(NX_OK));
}
