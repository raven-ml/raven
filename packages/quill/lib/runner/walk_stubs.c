/*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The walk behind Walk.fingerprints.

   quill_walk(values, shapes, channels, instances) hashes the graph each root
   reaches, one root after another, with one table of visited blocks for all
   of them. It first empties the minor heap, then allocates nothing on the
   OCaml heap and calls no OCaml code until the walk ends, so no block it
   holds moves or dies. It walks only while no other domain runs, which it reads once the
   minor heap is empty, holding the domain lock: no domain can start then but
   from this one. Otherwise every root is opaque. Its table and its stack are
   malloc'd.

   The hash is a pre-order encoding: an immediate is its word; a block met for
   the first time is its tag, its size and then its contents; a block met
   again is a reference to its first visit, as the root that visited it and
   its index among that root's blocks. A root's hash then changes when what it
   reaches changes, and when which blocks it shares with an earlier root
   changes, and not when an earlier root changes elsewhere.

   A shape says how to read a value, as walk.ml defines them:
   - Skip: nothing to read;
   - Repr: by representation, below;
   - Observe i: record the value for observer i, which OCaml calls after the
     walk, and read nothing below;
   - Fields tags: a block whose field j has shape tags.(tag).(j);
   - Elements s: an array whose elements have shape s.

   By representation:
   - an instance, a block that instances lists with an Observe shape: as that
     shape, by identity;
   - a scannable block: its fields; a forced lazy is its value, since the GC
     may replace a reference to one by its value;
   - a closure: its code pointers and closure information as words, then its
     environment;
   - strings, floats and float arrays: their bytes;
   - bigarrays: their kind, dimensions and bytes; boxed integers: their
     payload; the standard channels: which one;
   - any other custom block, Abstract_tag (weak arrays, ephemerons) and
     Cont_tag: unreadable, which makes the root opaque.

   A root that meets a block an earlier root visited first names that root:
   the block's contents and readability are in the earlier root's hash.

   The result is (ints, observed, names): ints holds h1, h2 and an opaque flag
   per root; observed holds root, observer and value per recorded value, in
   walk order; names holds a root and an earlier root it names, per pair, once
   each. Once the table or the stack cannot grow, the root being walked and
   every later one are opaque. */

#define CAML_NAME_SPACE
/* For caml_domain_alone, which domain.h declares only to the runtime. */
#define CAML_INTERNALS
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <caml/alloc.h>
#include <caml/bigarray.h>
#include <caml/custom.h>
#include <caml/domain.h>
#include <caml/memory.h>
#include <caml/minor_gc.h>
#include <caml/mlvalues.h>

/* Shapes */

#define Shape_skip Val_int(0)
#define Shape_repr Val_int(1)
#define Shape_observe 0
#define Shape_fields 1
#define Shape_elements 2

/* Hashing: two independent 64-bit states. */

typedef struct {
  uint64_t h1, h2;
} hash;

static const hash hash_seed = {0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL};

static inline uint64_t mix(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline void put(hash *h, uint64_t x) {
  h->h1 = mix(h->h1 ^ x) + 0x9e3779b97f4a7c15ULL;
  h->h2 = (h->h2 * 0x100000001b3ULL) ^ mix(x + 0x632be59bd9b4e019ULL);
}

static void put_bytes(hash *h, const unsigned char *p, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    memcpy(&w, p + i, 8);
    put(h, w);
  }
  uint64_t w = 0;
  if (i < n) memcpy(&w, p + i, n - i);
  put(h, w ^ ((uint64_t)n << 56));
}

/* What the encoding puts before each item. */
enum { Mark_immediate = 1, Mark_block, Mark_seen, Mark_observed };

/* Visited blocks: an open-addressing table from address to first visit,
   (root << 32) | index. */

typedef struct {
  uintptr_t *keys;
  uint64_t *visits;
  size_t cap, n;
} table;

static int table_init(table *t, size_t cap) {
  t->cap = cap;
  t->n = 0;
  t->keys = calloc(cap, sizeof(uintptr_t));
  t->visits = malloc(cap * sizeof(uint64_t));
  return t->keys != NULL && t->visits != NULL;
}

static void table_free(table *t) {
  free(t->keys);
  free(t->visits);
}

/* [table_visit t k visit] is the first visit of [k], or -1 after recording
   [visit] as it. */
static int64_t table_visit(table *t, uintptr_t k, uint64_t visit) {
  size_t mask = t->cap - 1;
  size_t i = mix(k) & mask;
  while (t->keys[i] != 0) {
    if (t->keys[i] == k) return (int64_t)t->visits[i];
    i = (i + 1) & mask;
  }
  t->keys[i] = k;
  t->visits[i] = visit;
  t->n++;
  return -1;
}

/* [table_reserve t] makes room for one more key: 0 if it cannot. */
static int table_reserve(table *t) {
  if (2 * (t->n + 1) <= t->cap) return 1;
  table bigger;
  if (!table_init(&bigger, 2 * t->cap)) {
    table_free(&bigger);
    return 0;
  }
  for (size_t i = 0; i < t->cap; i++)
    if (t->keys[i] != 0) table_visit(&bigger, t->keys[i], t->visits[i]);
  table_free(t);
  *t = bigger;
  return 1;
}

/* Instances: blocks by address, sorted, each with its Observe shape. They do
   not move while the walk runs. */

typedef struct {
  uintptr_t addr;
  value shape;
} instance;

static int instance_order(const void *a, const void *b) {
  uintptr_t x = ((const instance *)a)->addr, y = ((const instance *)b)->addr;
  return (x > y) - (x < y);
}

/* [instances_of a n] are the blocks of [a], which holds value then shape for
   each, sorted, and their number in [n]: NULL if they cannot be held. An
   immediate has no identity and is left out. */
static instance *instances_of(value a, size_t *n) {
  size_t pairs = Wosize_val(a) / 2;
  instance *t = malloc((pairs + 1) * sizeof(instance));
  *n = 0;
  if (t == NULL) return NULL;
  for (size_t i = 0; i < pairs; i++) {
    value v = Field(a, 2 * i);
    if (Is_block(v)) t[(*n)++] = (instance){(uintptr_t)v, Field(a, 2 * i + 1)};
  }
  qsort(t, *n, sizeof(instance), instance_order);
  return t;
}

/* Growable arrays of work and of recorded values. */

typedef struct {
  value v, shape;
} item;

typedef struct {
  value v;
  uint32_t root, observer;
} record;

typedef struct {
  void *p;
  size_t n, cap, size;
} vec;

static int vec_push(vec *s, const void *x) {
  if (s->n == s->cap) {
    size_t cap = s->cap ? 2 * s->cap : 256;
    void *p = realloc(s->p, cap * s->size);
    if (p == NULL) return 0;
    s->p = p;
    s->cap = cap;
  }
  memcpy((char *)s->p + s->n * s->size, x, s->size);
  s->n++;
  return 1;
}

/* The walk */

typedef struct {
  table seen;
  instance *instances;
  size_t n_instances;
  vec stack, records, names;
  uint32_t *named; /* per root, 1 + the last root that named it */
  value channels;
  hash h;
  uint32_t root;
  uint32_t index; /* blocks this root visited first */
  uint32_t observations;
  int opaque, failed;
} walk;

static void push(walk *w, value v, value shape) {
  item it = {v, shape};
  if (!vec_push(&w->stack, &it)) w->failed = 1;
}

/* [push_fields w v from to shapes] pushes fields [from, to) of [v] so that
   they pop in order, each with its shape, or [Shape_repr] when [shapes] is
   [Val_unit]. */
static void push_fields(walk *w, value v, mlsize_t from, mlsize_t to,
                        value shapes) {
  for (mlsize_t i = to; i > from; i--)
    push(w, Field(v, i - 1),
         shapes == Val_unit ? Shape_repr : Field(shapes, i - 1));
}

static int is_standard_channel(walk *w, value v) {
  for (mlsize_t i = 0; i < Wosize_val(w->channels); i++)
    if (Field(w->channels, i) == v) {
      put(&w->h, i);
      return 1;
    }
  return 0;
}

static void custom(walk *w, value v) {
  const char *id = Custom_ops_val(v)->identifier;
  put_bytes(&w->h, (const unsigned char *)id, strlen(id));
  if (strcmp(id, "_bigarr02") == 0) {
    struct caml_ba_array *b = Caml_ba_array_val(v);
    put(&w->h, b->flags & (CAML_BA_KIND_MASK | CAML_BA_LAYOUT_MASK));
    put(&w->h, b->num_dims);
    for (int i = 0; i < b->num_dims; i++) put(&w->h, b->dim[i]);
    put_bytes(&w->h, b->data, caml_ba_byte_size(b));
  } else if (strcmp(id, "_i") == 0) {
    put_bytes(&w->h, Data_custom_val(v), sizeof(int32_t));
  } else if (strcmp(id, "_j") == 0) {
    put_bytes(&w->h, Data_custom_val(v), sizeof(int64_t));
  } else if (strcmp(id, "_n") == 0) {
    put_bytes(&w->h, Data_custom_val(v), sizeof(intnat));
  } else if (strcmp(id, "_chan") != 0 || !is_standard_channel(w, v)) {
    w->opaque = 1;
  }
}

static void observe(walk *w, value v, value shape) {
  record r = {v, w->root, (uint32_t)Int_val(Field(shape, 0))};
  put(&w->h, Mark_observed);
  put(&w->h, w->observations++);
  if (!vec_push(&w->records, &r)) w->failed = 1;
}

/* [instance_shape w v] is the shape of the instance [v], or [Shape_repr]. */
static value instance_shape(walk *w, value v) {
  size_t lo = 0, hi = w->n_instances;
  while (lo < hi) {
    size_t mid = lo + (hi - lo) / 2;
    uintptr_t a = w->instances[mid].addr;
    if (a == (uintptr_t)v) return w->instances[mid].shape;
    if (a < (uintptr_t)v) lo = mid + 1;
    else hi = mid;
  }
  return Shape_repr;
}

/* [representation w v tag size] reads block [v] by representation. */
static void representation(walk *w, value v, tag_t tag, mlsize_t size) {
  value shape = instance_shape(w, v);
  if (shape != Shape_repr) {
    observe(w, v, shape);
    return;
  }
  switch (tag) {
  case Closure_tag: {
    mlsize_t env = Start_env_closinfo(Closinfo_val(v));
    for (mlsize_t i = 0; i < env; i++) put(&w->h, (uint64_t)Field(v, i));
    push_fields(w, v, env, size, Val_unit);
    break;
  }
  case String_tag:
    put_bytes(&w->h, (const unsigned char *)String_val(v),
              caml_string_length(v));
    break;
  case Double_tag:
  case Double_array_tag:
    put_bytes(&w->h, (const unsigned char *)v, size * sizeof(value));
    break;
  case Custom_tag:
    custom(w, v);
    break;
  case Abstract_tag:
  case Cont_tag:
    w->opaque = 1;
    break;
  default:
    if (tag < No_scan_tag) push_fields(w, v, 0, size, Val_unit);
    break;
  }
}

static void visit(walk *w, value v, value shape) {
  if (shape == Shape_skip) return;
  if (Is_long(v)) {
    put(&w->h, Mark_immediate);
    put(&w->h, (uint64_t)v);
    if (Is_block(shape) && Tag_val(shape) == Shape_observe) observe(w, v, shape);
    return;
  }

  /* A pointer inside a block of mutually recursive closures stands for that
     block at an offset. */
  value block = v;
  mlsize_t offset = 0;
  if (Tag_val(v) == Infix_tag) {
    offset = Infix_offset_val(v);
    block = v - offset;
  }
  if (Tag_val(block) == Forward_tag && shape == Shape_repr) {
    push(w, Field(block, 0), shape);
    return;
  }

  if (!table_reserve(&w->seen)) {
    w->failed = 1;
    return;
  }
  uint64_t here = ((uint64_t)w->root << 32) | w->index;
  int64_t first = table_visit(&w->seen, (uintptr_t)block, here);
  if (first >= 0) {
    put(&w->h, Mark_seen);
    put(&w->h, (uint64_t)first);
    put(&w->h, offset);
    uint32_t earlier = (uint32_t)((uint64_t)first >> 32);
    if (earlier != w->root && w->named[earlier] != w->root + 1) {
      uint32_t pair[2] = {w->root, earlier};
      w->named[earlier] = w->root + 1;
      if (!vec_push(&w->names, pair)) w->failed = 1;
    }
    return;
  }
  w->index++;

  header_t hd = Hd_val(block);
  tag_t tag = Tag_hd(hd);
  mlsize_t size = Wosize_hd(hd);
  put(&w->h, Mark_block);
  put(&w->h, tag);
  put(&w->h, size);
  put(&w->h, offset);

  if (shape == Shape_repr) {
    representation(w, block, tag, size);
    return;
  }
  switch (Tag_val(shape)) {
  case Shape_observe:
    observe(w, v, shape);
    return;
  case Shape_fields: {
    /* A block the type does not describe, as Obj.magic can make, is read by
       representation. */
    value tags = Field(shape, 0);
    if (tag < Wosize_val(tags) && Wosize_val(Field(tags, tag)) == size) {
      push_fields(w, block, 0, size, Field(tags, tag));
      return;
    }
    break;
  }
  case Shape_elements:
    if (tag == 0) {
      for (mlsize_t i = size; i > 0; i--)
        push(w, Field(block, i - 1), Field(shape, 0));
      return;
    }
    break;
  }
  representation(w, block, tag, size);
}

CAMLprim value quill_walk(value values, value shapes, value channels,
                          value instances) {
  CAMLparam4(values, shapes, channels, instances);
  CAMLlocal4(ints, observed, names, result);
  caml_minor_collection();

  mlsize_t roots = Wosize_val(values);
  uint64_t *out = malloc((roots + 1) * 3 * sizeof(uint64_t));
  walk w = {.channels = channels};
  w.stack.size = sizeof(item);
  w.records.size = sizeof(record);
  w.names.size = 2 * sizeof(uint32_t);
  w.named = calloc(roots + 1, sizeof(uint32_t));
  w.instances = instances_of(instances, &w.n_instances);
  w.failed = out == NULL || w.named == NULL || w.instances == NULL ||
             !table_init(&w.seen, 1024) || !caml_domain_alone();

  for (mlsize_t r = 0; r < roots && out != NULL; r++) {
    w.h = hash_seed;
    w.root = (uint32_t)r;
    w.index = 0;
    w.observations = 0;
    w.opaque = 0;
    push(&w, Field(values, r), Field(shapes, r));
    while (w.stack.n > 0 && !w.failed) {
      item it = ((item *)w.stack.p)[--w.stack.n];
      visit(&w, it.v, it.shape);
    }
    w.stack.n = 0;
    out[3 * r] = w.h.h1;
    out[3 * r + 1] = w.h.h2;
    out[3 * r + 2] = w.opaque || w.failed;
  }
  table_free(&w.seen);
  free(w.instances);
  free(w.stack.p);
  free(w.named);

  /* The recorded values are in the major heap, which no allocation moves,
     and the roots or the instances still reach them. */
  ints = caml_alloc(3 * roots, 0);
  for (mlsize_t r = 0; r < roots; r++) {
    int known = out != NULL;
    Store_field(ints, 3 * r, Val_long(known ? (intnat)(out[3 * r] >> 1) : 0));
    Store_field(ints, 3 * r + 1,
                Val_long(known ? (intnat)(out[3 * r + 1] >> 1) : 0));
    Store_field(ints, 3 * r + 2, Val_bool(!known || out[3 * r + 2]));
  }
  free(out);
  record *recs = w.records.p;
  observed = caml_alloc(3 * w.records.n, 0);
  for (size_t i = 0; i < w.records.n; i++) {
    Store_field(observed, 3 * i, Val_int(recs[i].root));
    Store_field(observed, 3 * i + 1, Val_int(recs[i].observer));
    Store_field(observed, 3 * i + 2, recs[i].v);
  }
  free(w.records.p);
  uint32_t *pairs = w.names.p;
  names = caml_alloc(2 * w.names.n, 0);
  for (size_t i = 0; i < 2 * w.names.n; i++)
    Store_field(names, i, Val_int(pairs[i]));
  free(w.names.p);
  result = caml_alloc_tuple(3);
  Store_field(result, 0, ints);
  Store_field(result, 1, observed);
  Store_field(result, 2, names);
  CAMLreturn(result);
}
