/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The rings' one writer: rig_amd_room and rig_amd_submit.
   No function here calls the OCaml runtime or blocks.

   A submission of value v places, on each queue it uses: its own prefix (a
   wait for v-1 on the timeline word where the other queue released v-1), the
   compute queue's foreign waits, the parts in array order, the slot signals
   and waits that order parts of two queues, and on the last queue the
   release of v into the word. The slot words lie at the start of the
   submission's run of the segment, one per part and one, W, which the
   compute queue signals once it passed the waits: the host writes each
   low32(v - 1) before the queues may read it, so a wait for low32(v) passes
   only once its signal wrote it, and the run is reused only once the word
   shows v. Each compute part follows a partial flush of
   the dispatches before it; the first, and any after a slot wait, also
   follows a cache acquire, and any other launch an invalidation of the
   caches above the L2, so that it reads what the dispatches before it
   wrote. A launch's arguments go in the argument plane (Arguments), the
   bytes its shaders alone read; what a queue reads or the GPU writes, in
   the segment. A submission without compute parts invalidates no cache:
   none of its work reads. It then flushes the host data path if the host
   wrote GPU memory through the BAR, and rings the doorbells.

   A timed value also places its stamps (rig_amd_stubs.h's Times). At open
   a device measures its clock with a stamp the compute queue writes
   between two readings of the host's clock, the closest pair of eight
   kept: against the host's clock without a source of its clock, and with
   one against the source's read, for the constant between them. */

#define _GNU_SOURCE

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include "rig_clock.h"
#include "rig_amd_stubs.h"

/* The alignment of launch arguments and AQL indirect buffers. */
#define SEGMENT_ALIGN 64

/* AQL packets: 16 words, the first of which holds the header (hsa.h). */
#define AQL_WORDS 16

#define LOW32(v) ((uint32_t)((v) & 0xffffffffu))

static uint64_t align_up(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }

/* [a + b], or UINT64_MAX past it: a submission's sums of its parts' sizes,
   each below 2^64, never wrap to a small count. */
static uint64_t add(uint64_t a, uint64_t b) {
  return a + b < a ? UINT64_MAX : a + b;
}

/* A copy of no bytes places nothing. */
static int is_copy(const struct rig_part *p) {
  return p->kind == RIG_COPY && p->copy.width > 0 && p->copy.rows > 0;
}

/* Small copies keep SDMA's lower dispatch cost. */
#define COPY_MIN_BYTES (2ULL << 20)

/* Whether the driver's copy kernel runs [p]: a copy of one row within this
   device's Device memory, large enough to pay for its dispatch. The kernel
   is linear, and reads its source. */
static int kernel_copies(const struct rig_amd *d, const struct rig_part *p) {
  return p->kind == RIG_COPY && !p->copy.fill && p->copy.rows == 1 &&
         p->copy.device_memory && p->copy.width >= COPY_MIN_BYTES &&
         d->copy_launch != NULL;
}

/* Decides the routes of [p]'s parts into [r]: a copy the kernel runs
   is on the compute ring, every other part, an empty one included, on its
   queue's. The part before each on its queue joins it where it ran on the
   other ring: every edge still points forward in array order. The route
   depends only on the parts and on the device's facts, so a room check and
   its submission decide alike. */
static void route(const struct rig_amd *d, struct rig_amd_route *r,
                  const struct rig_part *p, int n) {
  int previous[RIG_AMD_QUEUES] = {-1, -1};
  for (int i = 0; i < n; i++) {
    struct rig_amd_route *x = &r[i];
    int a = previous[p[i].queue];
    previous[p[i].queue] = i;
    x->kernel = (uint8_t)kernel_copies(d, &p[i]);
    x->ring = (uint8_t)(x->kernel ? RIG_AMD_COMPUTE : p[i].queue);
    x->named = 0;
    x->join = a >= 0 && r[a].ring != x->ring ? a : -1;
    if (x->join >= 0) r[a].named = 1;
    for (int j = 0; j < p[i].nafter; j++) {
      a = p[i].after[j];
      if (r[a].ring != x->ring) r[a].named = 1;
    }
  }
}

/* Templates */

static int words_of(const struct rig_amd *d, int t) {
  return d->templates[t].n;
}

/* Places [n] words on [q]: on a PM4 ring they wrap; on an SDMA ring they
   never do, and the ring's end is zeroed when they do not fit before it; on
   an AQL ring each packet's first word is stored last, with release order,
   since the queue may read a packet as soon as its header is valid. */
static void put_words(struct rig_amd_ring *q, const uint32_t *w, size_t n) {
  uint64_t mask = q->size - 1, at = q->put & mask;
  if (q->kind == RING_SDMA && at + n > q->size) {
    for (uint64_t i = at; i < q->size; i++) q->words[i] = 0;
    q->put += q->size - at;
    at = 0;
  }
  if (q->kind == RING_AQL)
    for (size_t p = 0; p < n; p += AQL_WORDS) {
      for (size_t i = 1; i < AQL_WORDS; i++)
        q->words[(at + p + i) & mask] = w[p + i];
      __atomic_store_n(&q->words[(at + p) & mask], w[p], __ATOMIC_RELEASE);
    }
  else
    for (size_t i = 0; i < n; i++) q->words[(at + i) & mask] = w[i];
  q->put += n;
}

/* Places template [t] on [q]. On an AQL ring the writer's PM4 words gather
   in the segment, from ib_at, until [flush] places them as one packet. */
static void emit(struct rig_amd *d, struct rig_amd_ring *q, int t,
                 uint64_t a0, uint64_t a1, uint64_t a2) {
  uint64_t args[3] = {a0, a1, a2};
  uint32_t w[RIG_AMD_TEMPLATE_WORDS];
  int n = rig_amd_fill(&d->templates[t], args, w);
  if (q->kind != RING_AQL) {
    put_words(q, w, (size_t)n);
    return;
  }
  struct rig_amd_segment *g = &d->segment;
  if (d->ib_n == 0) d->ib_at = g->put;
  memcpy(g->host + (d->ib_at + 4 * d->ib_n) % g->size, w, 4 * (size_t)n);
  d->ib_n += (size_t)n;
}

/* Places the PM4 words gathered for an AQL ring as one indirect buffer. */
static void flush(struct rig_amd *d, struct rig_amd_ring *q) {
  if (q->kind != RING_AQL || d->ib_n == 0) return;
  struct rig_amd_segment *g = &d->segment;
  uint64_t args[3] = {g->gpu + d->ib_at % g->size, d->ib_n, 0};
  uint32_t w[RIG_AMD_TEMPLATE_WORDS];
  int n = rig_amd_fill(&d->templates[A_IB], args, w);
  put_words(q, w, (size_t)n);
  g->put = d->ib_at + align_up(4 * d->ib_n, SEGMENT_ALIGN);
  d->ib_n = 0;
}

/* Room */

/* Takes back the room of the submissions the word shows reached. */
static uint64_t reclaim(struct rig_amd_marks *m, uint64_t free,
                        uint64_t word) {
  while (m->count > 0 && m->at[m->head].v <= word) {
    free = m->at[m->head].end;
    m->head = (m->head + 1) % RIG_AMD_MARKS;
    m->count--;
  }
  return free;
}

static void mark(struct rig_amd_marks *m, uint64_t v, uint64_t end) {
  m->at[(m->head + m->count) % RIG_AMD_MARKS] =
      (struct rig_amd_mark){v, end};
  m->count++;
}

static uint64_t ceil_div(uint64_t n, uint64_t k) { return (n + k - 1) / k; }

static uint64_t copies(const struct rig_amd *d, uint64_t bytes) {
  return ceil_div(bytes, d->max_copy);
}

/* A fill of [n] bytes at [dst] as the engine runs it: [*head] bytes up to
   a multiple of 4, [*body] bytes of whole dwords, then the [*tail] bytes
   left, at most three. CONST_FILL sets dwords; each end is a copy from four
   bytes of the segment that hold the byte. */
static void fill_split(uint64_t dst, uint64_t n, uint64_t *head,
                       uint64_t *body, uint64_t *tail) {
  uint64_t h = (4 - (dst & 3)) & 3;
  if (h > n) h = n;
  *head = h;
  *body = (n - h) & ~(uint64_t)3;
  *tail = n - h - *body;
}

/* The words of a COPY_LINEAR_SUB_WIND packet (ROCr's
   SDMA_PKT_COPY_LINEAR_RECT, 52 bytes, laid out alike from GC 12). */
#define WINDOW_WORDS 13

/* The largest element, 16 bytes, as its base-2 logarithm. */
#define WINDOW_ELEMENT 4

/* The base-2 logarithm of the element in which COPY_LINEAR_SUB_WIND packets
   copy the box [p], or -1 if each row takes linear copies, as one row does.
   A side is an address rounded down to 4 bytes and an offset of whole
   elements, and its pitch a multiple of 4 bytes (ROCr's
   BuildCopyRectCommand), so the element is the largest that divides the
   width, both pitches and both offsets, and the width and the pitches fit
   the packet's fields in elements. A side's offset plus the width is at
   most its pitch: ROCr refuses a rect past it ("Copy rect width out of
   range"), and nothing shows the engine running one. */
static int window_element(const struct rig_amd *d, const struct rig_part *p) {
  const struct rig_amd_window *w = &d->window;
  uint64_t width = p->copy.width, sp = p->copy.src_pitch;
  uint64_t dp = p->copy.dst_pitch;
  uint64_t src = p->copy.src + p->copy.src_offset;
  uint64_t dst = p->copy.dst + p->copy.dst_offset;
  if (p->copy.fill || width == 0 || p->copy.rows < 2 || sp % 4 != 0 ||
      dp % 4 != 0 || (src & 3) + width > sp || (dst & 3) + width > dp)
    return -1;
  uint64_t all = width | sp | dp | (src & 3) | (dst & 3);
  int e = 0;
  while (e < WINDOW_ELEMENT && (all >> e & 1) == 0) e++;
  if (width >> e > w->most_width || sp >> e > w->most_pitch ||
      dp >> e > w->most_pitch)
    return -1;
  return e;
}

/* The words the copy engine's packets for the copy part [p] take, and in
   [*args] the segment bytes a fill's ends copy from: [copy] places them. */
static uint64_t copy_words(const struct rig_amd *d, const struct rig_part *p,
                           uint64_t *args) {
  uint64_t width = p->copy.width, rows = p->copy.rows;
  *args = 0;
  if (width == 0 || rows == 0) return 0;
  if (p->copy.fill) {
    uint64_t head, body, tail;
    fill_split(p->copy.dst + p->copy.dst_offset, width, &head, &body, &tail);
    if (head + tail > 0) *args = SEGMENT_ALIGN;
    return (uint64_t)((head > 0) + (tail > 0)) * words_of(d, S_COPY) +
           ceil_div(body, d->max_fill) * words_of(d, S_FILL);
  }
  if (window_element(d, p) >= 0)
    return ceil_div(rows, d->window.most_rows) * WINDOW_WORDS;
  return rows * copies(d, width) * (uint64_t)words_of(d, S_COPY);
}

/* The bytes of launch [l]'s arguments: its parameters, and its function's
   arguments, implicit ones included. */
static uint64_t arguments(const struct rig_amd_launch *l, uint64_t params) {
  return params > l->kernarg ? params : l->kernarg;
}

/* The words part [p] places itself, and in [args] the bytes it takes of the
   segment's offsets, for arguments in the plane or a fill's ends in the
   segment; [kernel] says whether the copy kernel runs it. */
static uint64_t part_words(const struct rig_amd *d, const struct rig_part *p,
                           int kernel, uint64_t *args) {
  *args = 0;
  switch (p->kind) {
  case RIG_WORDS: return p->words.n;
  case RIG_LAUNCH: {
    const struct rig_amd_launch *l = p->launch.launch;
    *args = align_up(arguments(l, p->launch.args.params), SEGMENT_ALIGN);
    return (uint64_t)l->n + (l->packet ? 0 : words_of(d, T_INVALIDATE));
  }
  default:
    if (kernel) {
      const struct rig_amd_launch *l = d->copy_launch;
      *args = align_up(arguments(l, 3 * sizeof(uint64_t)), SEGMENT_ALIGN);
      return (uint64_t)l->n + (l->packet ? 0 : words_of(d, T_INVALIDATE));
    }
    return copy_words(d, p, args);
  }
}

/* What a submission takes of the device's room: words of the compute ring,
   words of the copy ring, and bytes of the segment's offsets, in the
   segment or the plane. On an AQL ring the writer's own PM4 words lie in
   the segment, each indirect buffer of them aligned. */
struct cost {
  uint64_t compute, copy, bytes;
};

static int aql(const struct rig_amd *d) {
  return d->rings[RIG_AMD_COMPUTE].kind == RING_AQL;
}

/* What a submission of [nwaits] waits takes besides its parts: on the
   compute ring its prefix, the waits, the scratch writes, its release and
   the stamps of its start and end, and on the copy ring its prefix, its two
   stamps, the fence after them and its release. */
static struct cost fixed_cost(const struct rig_amd *d, int nwaits) {
  uint64_t pm4 = words_of(d, T_WAIT) +
                 RIG_AMD_SCRATCH_WRITES * words_of(d, T_WRITE) +
                 (uint64_t)nwaits * words_of(d, T_WAIT64) +
                 words_of(d, T_SIGNAL) + words_of(d, T_WAIT) +
                 words_of(d, T_RELEASE) + 2 * words_of(d, T_STAMP);
  struct cost k = {
      .copy = 3 * words_of(d, S_POLL) + words_of(d, S_FENCE) +
              words_of(d, S_TRAP) + 2 * words_of(d, S_STAMP) +
              words_of(d, S_FENCE),
      .bytes = SEGMENT_ALIGN,
  };
  if (aql(d)) {
    k.compute = 2 * words_of(d, A_IB);
    k.bytes += 4 * pm4 + 2 * SEGMENT_ALIGN;
  } else
    k.compute = pm4;
  return k;
}

/* What a part routed to [ring] takes that places [w] words itself, takes
   [args] bytes of arguments, and waits for [joins] parts of the other
   ring. */
static struct cost part_cost(const struct rig_amd *d, int ring, uint64_t w,
                             uint64_t args, uint64_t joins) {
  struct cost k = {.bytes = args};
  if (ring == RIG_AMD_COPY) {
    k.copy = add(w, words_of(d, S_FENCE) + joins * words_of(d, S_POLL));
    return k;
  }
  uint64_t pm4 = words_of(d, T_FLUSH) + words_of(d, T_ACQUIRE) +
                 words_of(d, T_SIGNAL) + joins * words_of(d, T_WAIT);
  if (aql(d)) {
    k.compute = add(words_of(d, A_IB), w);
    k.bytes = add(k.bytes, 4 * pm4 + SEGMENT_ALIGN);
  } else
    k.compute = add(pm4, w);
  return k;
}

/* The most a submission may take of rings of [compute] and [copy] words
   and a segment of [bytes]: fewer words than the compute ring holds, and
   half the copy ring and half the segment, since a submission's SDMA
   packets and argument bytes never wrap. */
static struct cost room_in(uint64_t compute, uint64_t copy, uint64_t bytes) {
  return (struct cost){
      .compute = compute - 1, .copy = (copy - 1) / 2, .bytes = bytes / 2};
}

static struct cost room_of(const struct rig_amd *d) {
  return room_in(d->rings[RIG_AMD_COMPUTE].size, d->rings[RIG_AMD_COPY].size,
                 d->segment.size);
}

/* What a submission may take once [d]'s rings and segment grew: the
   largest rings the path makes, and a segment the size of the memory. */
static struct cost most_of(const struct rig_amd *d) {
  return room_in(d->rings[RIG_AMD_COMPUTE].most, d->rings[RIG_AMD_COPY].most,
                 UINT64_MAX);
}

/* The segment bytes of the slot words of a submission of [n] parts. */
static uint64_t slot_bytes(int n) {
  return align_up(8 * ((uint64_t)n + 1), SEGMENT_ALIGN);
}

/* Counters: what a bracket takes */

/* The bytes of a filter wave's arguments, in the plane. */
static uint64_t filter_bytes(const struct rig_amd_counting *c) {
  return align_up(arguments(&c->filter, 8), SEGMENT_ALIGN);
}

/* The segment bytes of a record of [values] samples. */
static uint64_t record_bytes(uint64_t values) {
  return align_up(RIG_AMD_RECORD_SAMPLES + 8 * values, SEGMENT_ALIGN);
}

/* The words of a filter wave, or of the write that stands in for it, and
   the flush that waits for it. */
static uint64_t filter_words(const struct rig_amd *d) {
  const struct rig_amd_launch *l = &d->counting->filter;
  uint64_t w = (uint64_t)l->n + words_of(d, T_INVALIDATE);
  uint64_t k = words_of(d, T_WRITE);
  return (w > k ? w : k) + words_of(d, T_FLUSH);
}

/* What the brackets of [launches] launches take, with a drain and a tail
   wave. A room check cannot tell whether the submission is timed, so a
   device that measures counters reserves them for every one. */
static struct cost counting_cost(const struct rig_amd *d, uint64_t launches) {
  const struct rig_amd_counting *c = d->counting;
  struct cost k = {0};
  if (c == NULL || launches == 0) return k;
  uint64_t f = filter_words(d), fb = filter_bytes(c);
  uint64_t each = f + (uint64_t)c->start.n + 2 * words_of(d, T_STAMP) +
                  (uint64_t)c->stop.n;
  uint64_t once = 2 * f + (uint64_t)c->drain_start.n + c->drain_stop.n;
  k.compute = launches * each + once;
  k.bytes = launches * (fb + record_bytes(c->values)) + fb +
            record_bytes(c->drain_values) + fb + SEGMENT_ALIGN;
  return k;
}

/* What a submission of the routed [parts] after [nwaits] waits takes. */
static struct cost need(const struct rig_amd *d, int nwaits,
                        const struct rig_amd_route *routes,
                        const struct rig_part *p, int n) {
  struct cost k = fixed_cost(d, nwaits);
  uint64_t launches = 0;
  for (int i = 0; i < n; i++) launches += p[i].kind == RIG_LAUNCH;
  struct cost b = counting_cost(d, launches);
  k.compute += b.compute;
  k.bytes += b.bytes + slot_bytes(n);
  for (int i = 0; i < n; i++) {
    const struct rig_amd_route *x = &routes[i];
    uint64_t args, w = part_words(d, &p[i], x->kernel, &args);
    uint64_t joins = (uint64_t)p[i].nafter + (x->join >= 0);
    struct cost c = part_cost(d, x->ring, w, args, joins);
    k.compute += c.compute;
    k.copy += c.copy;
    k.bytes += c.bytes;
  }
  return k;
}

/* Whether launch [p], whose block is in [args], runs: on the compute ring,
   in the form its ring reads, with the parameters its function reads, over
   a grid and groups of no empty axis, within its function's threads per
   group and shared memory; for an AQL packet, whose grid counts work-items
   in 32 bits, over fewer than 2^32 along each axis. */
static int launches(const struct rig_amd *d, const struct rig_part *p,
                    const uint8_t *args) {
  const struct rig_amd_launch *l = p->launch.launch;
  if (p->queue != RIG_AMD_COMPUTE || l == NULL || args == NULL ||
      l->packet != (d->rings[p->queue].kind == RING_AQL) ||
      p->launch.args.params < l->explicit_size)
    return 0;
  const struct rig_block *b = (const void *)(args + p->launch.args.block);
  uint64_t threads = 1;
  for (int k = 0; k < 3; k++) {
    if (b->groups[k] == 0 || b->threads[k] == 0 ||
        b->threads[k] > l->max_threads)
      return 0;
    if (l->packet && (uint64_t)b->groups[k] * b->threads[k] > UINT32_MAX)
      return 0;
    threads *= b->threads[k];
  }
  return threads <= l->max_threads && b->shared <= l->max_shared;
}

/* Whether a part is one the device runs. */
static int runs(const struct rig_amd *d, const struct rig_part *p, int i,
                const uint8_t *args) {
  if (p->queue != RIG_AMD_COMPUTE && p->queue != RIG_AMD_COPY) return 0;
  switch (p->kind) {
  case RIG_WORDS:
    if (d->rings[p->queue].kind == RING_AQL && p->words.n % AQL_WORDS)
      return 0;
    break;
  case RIG_COPY:
    if (is_copy(p) && p->queue != RIG_AMD_COPY) return 0;
    break;
  case RIG_LAUNCH:
    if (!launches(d, p, args)) return 0;
    break;
  default:
    return 0;
  }
  for (int j = 0; j < p->nafter; j++)
    if (p->after[j] < 0 || p->after[j] >= i) return 0;
  return 1;
}

/* Growth

   A growth (Rig_amd's grow) makes a larger segment, or new queues on larger
   rings, and hands them here. The next room whose parts need them, or every
   room once one did, installs them once the word shows the last value
   submitted, under rig's turn, so no room or submit runs meanwhile, and
   answers RIG_LATER until then: the device's work ends even while other
   threads submit. Installing at idle empties the segment and the rings of
   every value's work, so the marks, which bound the values in flight
   (Times), restart, and a new queue starts reading at position 0 of its
   ring, where the writer places its first word. A queue it replaces has
   read every packet, and the growth's side destroys it, and frees what it
   replaced, once that is neither installed nor handed. */

/* Copies the counters of every value up to [word] out of the segment
   (Counters). */
static void copy_out(struct rig_amd *d, uint64_t word);

/* Keeps the records of a timed value's launches (Counters). */
static struct rig_amd_counted *count(struct rig_amd *d, uint64_t v,
                                     const struct rig_part *parts, int n,
                                     const uint8_t *args);

/* The room of [d] once what [g] made is installed. */
static struct cost room_after(const struct rig_amd *d,
                              const struct rig_amd_grown *g) {
  uint64_t size[RIG_AMD_QUEUES];
  for (int q = 0; q < RIG_AMD_QUEUES; q++)
    size[q] = g->ring[q].size > 0 ? g->ring[q].size : d->rings[q].size;
  return room_in(size[RIG_AMD_COMPUTE], size[RIG_AMD_COPY],
                 g->size > 0 ? g->size : d->segment.size);
}

static int holds(const struct cost *room, const struct cost *k) {
  return k->compute <= room->compute && k->copy <= room->copy &&
         k->bytes <= room->bytes;
}

/* Installs what [g] made in [d], which reached every value submitted: the
   segment with its plane, and each ring with its queue, whose AQL
   descriptor takes the scratch the old one's last value left. */
static void install(struct rig_amd *d, const struct rig_amd_grown *g) {
  if (g->size > 0) {
    struct rig_amd_segment *s = &d->segment;
    s->host = g->host;
    s->gpu = g->gpu;
    s->size = g->size;
    s->plane = g->plane;
    s->plane_gpu = g->plane_gpu;
    s->put = s->free = 0;
    s->marks.head = s->marks.count = 0;
    d->installed[0] = g->gpu;
  }
  for (int q = 0; q < RIG_AMD_QUEUES; q++) {
    if (g->ring[q].size == 0) continue;
    struct rig_amd_ring *r = &d->rings[q];
    r->words = g->ring[q].words;
    r->size = g->ring[q].size;
    r->write = g->ring[q].write;
    r->doorbell = g->ring[q].doorbell;
    r->put = r->free = 0;
    r->marks.head = r->marks.count = 0;
    d->installed[1 + q] = g->ring[q].id;
  }
  if (g->desc != NULL) {
    memcpy(g->desc + RIG_AMD_DESC_SCRATCH, d->desc + RIG_AMD_DESC_SCRATCH,
           RIG_AMD_DESC_SCRATCH_BYTES);
    d->desc = g->desc;
    d->desc_gpu = g->desc_gpu;
  }
}

/* Installs what a growth handed, while [d] drains or if it holds [k], once
   [d] reached every value submitted: answers RIG_LATER until then, and
   RIG_FITS otherwise, having installed it or found none to install. */
static int switch_growth(struct rig_amd *d, const struct cost *k) {
  pthread_mutex_lock(&d->grown_mu);
  struct rig_amd_grown *g = d->grown;
  int r = RIG_FITS;
  struct cost room = g != NULL ? room_after(d, g) : room_of(d);
  /* A growth may have taken back all it handed (caml_rig_amd_unhand): the
     drain then waits for nothing. */
  if (g == NULL) d->draining = 0;
  if (g != NULL && (d->draining || holds(&room, k))) {
    uint64_t seen = atomic_load_explicit(d->word, memory_order_acquire);
    r = seen == atomic_load_explicit(&d->last, memory_order_relaxed)
            ? RIG_FITS
            : RIG_LATER;
    d->draining = r == RIG_LATER;
    if (r == RIG_FITS) {
      copy_out(d, seen);
      install(d, g);
      d->grown = NULL;
      free(g);
    }
  }
  pthread_mutex_unlock(&d->grown_mu);
  return r;
}

_Thread_local struct rig_amd_asked rig_amd_asked;

/* Records, for the growth rig asks next on this thread, the bytes the
   segment and each ring of [d] must have to hold [k], 0 for those that
   hold it. Each submission's growth makes what it needs, so another's
   growth never stands in for it. */
static void ask(const struct rig_amd *d, const struct cost *k) {
  struct cost room = room_of(d);
  rig_amd_asked.d = d;
  rig_amd_asked.bytes = k->bytes > room.bytes ? add(k->bytes, k->bytes) : 0;
  rig_amd_asked.rings[RIG_AMD_COMPUTE] =
      k->compute > room.compute ? 4 * (k->compute + 1) : 0;
  rig_amd_asked.rings[RIG_AMD_COPY] =
      k->copy > room.copy ? 4 * (2 * k->copy + 1) : 0;
}

int rig_amd_room(void *self, int nwaits, const struct rig_part *parts,
                 int n, void *routes, const uint8_t *args) {
  struct rig_amd *d = ((struct rig_amd_edge *)self)->d;
  for (int i = 0; i < n; i++)
    if (!runs(d, &parts[i], i, args)) return RIG_NEVER;
  route(d, routes, parts, n);
  struct cost k = need(d, nwaits, routes, parts, n), room = room_of(d);
  struct cost most = most_of(d);
  if (k.compute > most.compute || k.copy > most.copy) return RIG_NEVER;
  if (d->draining || !holds(&room, &k)) {
    if (switch_growth(d, &k) == RIG_LATER) return RIG_LATER;
    room = room_of(d);
    if (!holds(&room, &k)) {
      ask(d, &k);
      return RIG_GROW;
    }
  }
  struct rig_amd_ring *c = &d->rings[RIG_AMD_COMPUTE];
  struct rig_amd_ring *s = &d->rings[RIG_AMD_COPY];
  struct rig_amd_segment *g = &d->segment;
  uint64_t word = atomic_load_explicit(d->word, memory_order_acquire);
  /* The records go before the room under them: the copy reads them. */
  copy_out(d, word);
  c->free = reclaim(&c->marks, c->free, word);
  s->free = reclaim(&s->marks, s->free, word);
  g->free = reclaim(&g->marks, g->free, word);
  int full = c->marks.count == RIG_AMD_MARKS ||
             s->marks.count == RIG_AMD_MARKS ||
             g->marks.count == RIG_AMD_MARKS;
  if (full || c->put + k.compute - c->free > c->size ||
      s->put + 2 * k.copy - s->free > s->size ||
      g->put + 2 * k.bytes - g->free > g->size)
    return RIG_LATER;
  return RIG_FITS;
}

/* Submitting */

/* The state of one submission while it is placed. */
struct submission {
  struct rig_amd *d;
  const struct rig_amd_route *routes; /* its parts' */
  uint64_t v;
  int used[RIG_AMD_QUEUES];
  int last[RIG_AMD_QUEUES]; /* the queue's last part, or -1 */
  uint64_t slots;  /* the GPU address of its first slot word */
  int w;           /* the index of slot W, after the parts' */
  struct rig_amd_timed *timed; /* its slot, NULL unless it is timed */
  struct rig_amd_counted *counted; /* NULL unless its launches are measured */
  int launches;    /* the launches it bracketed */
};

static uint64_t slot_gpu(const struct submission *s, int i) {
  return s->slots + 8 * (uint64_t)i;
}

/* A new scratch: on an AQL queue, the pending writes to the queue's
   descriptor, placed once, by the queue, between submissions; on either,
   the address the launches from here on name. The one publisher holds the
   lock for a few stores, which the submit waits out: a kernel of this
   submission may need the scratch being published. */
static void scratch(struct submission *s, struct rig_amd_ring *r) {
  struct rig_amd *d = s->d;
  if (!atomic_load_explicit(&d->scratch_ready, memory_order_acquire)) return;
  int idle = 0;
  while (!atomic_compare_exchange_weak(&d->scratch_lock, &idle, 1)) idle = 0;
  if (atomic_load_explicit(&d->scratch_ready, memory_order_relaxed)) {
    for (int i = 0; i < d->scratch_n; i++)
      emit(d, r, T_WRITE, d->desc_gpu + d->scratch_at[i],
           d->scratch_value[i], 0);
    d->scratch_gpu = d->scratch_next;
    atomic_store_explicit(&d->scratch_ready, 0, memory_order_relaxed);
    atomic_store_explicit(&d->scratch_taken, s->v, memory_order_release);
  }
  atomic_store_explicit(&d->scratch_lock, 0, memory_order_release);
}

/* Times */

/* [ticks] of the clock, signed, as nanoseconds at the clock's rate. */
static int64_t clock_ns(const struct rig_amd *d, int64_t ticks) {
  int64_t hz = (int64_t)d->clock_hz, n = INT64_C(1000000000);
  return ticks / hz * n + ticks % hz * n / hz;
}

static uint64_t later(uint64_t a, uint64_t b) { return a > b ? a : b; }

/* The host's time at the clock's [ticks], along the line through the first
   and the latest measures once they lie RIG_AMD_RATE_BASE_NS apart, and at
   the clock's nominal rate from the latest before. */
static uint64_t host_ns(const struct rig_amd *d, uint64_t ticks) {
  const struct rig_amd_measure *a = &d->first, *b = &d->latest;
  int64_t dt = (int64_t)(ticks - b->ticks);
  if (b->host - a->host < RIG_AMD_RATE_BASE_NS)
    return b->host + (uint64_t)clock_ns(d, dt);
  double rate = (double)(int64_t)(b->host - a->host) /
                (double)(int64_t)(b->ticks - a->ticks);
  double dh = (double)dt * rate;
  return b->host + (uint64_t)(int64_t)(dh < 0 ? dh - 0.5 : dh + 0.5);
}

/* Reads [d]'s source into [*m], in the clock's counts, and the interval of
   its host readings into [*width]: 0, or -1 if the source could not. */
static int read_source(struct rig_amd *d, struct rig_amd_measure *m,
                       uint64_t *width) {
  if (d->source->read(d->source, &m->ticks, &m->host, width) != 0) return -1;
  m->ticks += (uint64_t)d->offset;
  return 0;
}

/* Takes [d]'s latest measure again from its source once it is
   RIG_AMD_MEASURE_NS old, dropping a read wider than RIG_AMD_READ_BOUND_NS,
   and replacing a first measure that was wider: 0, or -1 if the source
   could not be read. It never waits for the GPU. */
static int remeasure(struct rig_amd *d) {
  struct rig_amd_measure m;
  uint64_t width;
  if (d->source == NULL || rig_now_ns() - d->latest.host < RIG_AMD_MEASURE_NS)
    return 0;
  if (read_source(d, &m, &width) != 0) return -1;
  if (width > RIG_AMD_READ_BOUND_NS) return 0;
  d->latest = m;
  if (d->first_wide) {
    d->first = m;
    d->first_wide = 0;
  }
  return 0;
}

static const char unread[] = "the GPU's clock could not be read";
static const char unwritten[] = "a stamp of the GPU's work was never written";

/* Writes the times of slot [k]'s value, whose work has completed by the
   host's time [now] and which is the next to convert: the earliest of its
   queues' starts and its end, each no earlier than the end of the value
   converted before it, which completed first. Its times go, written or not;
   a stamp the work did not write is the device's failure. On a device with
   a source, a start before the value's submit or an end after [now], by
   more than RIG_AMD_MOVED_NS, leaves both times 0, as for work that cannot
   be timed: the clock moved against the source's counter, or a read of the
   source was late. */
static void convert(struct rig_amd *d, uint64_t k, uint64_t now) {
  struct rig_amd_timed *t = &d->timed[k];
  volatile const struct rig_amd_stamps *x = &d->stamps[k];
  uint64_t *times = t->times, start = UINT64_MAX;
  t->times = NULL;
  d->unconverted--;
  for (int q = 0; q < RIG_AMD_QUEUES; q++) {
    if (!(t->entered >> q & 1)) continue;
    if (x->start[q] == 0) {
      d->times_failure = unwritten;
      return;
    }
    uint64_t at = host_ns(d, x->start[q]);
    if (at < start) start = at;
  }
  if (x->end == 0) {
    d->times_failure = unwritten;
    return;
  }
  uint64_t end = host_ns(d, x->end);
  if (d->source != NULL && (start + RIG_AMD_MOVED_NS < t->submitted ||
                            end > now + RIG_AMD_MOVED_NS))
    return;
  start = later(start, d->last_end);
  end = later(end, start);
  d->last_end = end;
  times[0] = start;
  times[1] = end;
}

/* Writes, in value order, the times of every timed value up to [v] not
   yet written, whose work has completed with [v]'s by the host's time
   [now]. */
static void convert_upto(struct rig_amd *d, uint64_t v, uint64_t now) {
  uint64_t u = d->converted + 1;
  if (v >= RIG_AMD_STAMPS && u < v - RIG_AMD_STAMPS + 1)
    u = v - RIG_AMD_STAMPS + 1;
  for (; u <= v && d->unconverted > 0; u++) {
    uint64_t k = u % RIG_AMD_STAMPS;
    if (d->timed[k].times != NULL && d->timed[k].v == u) convert(d, k, now);
  }
  d->converted = later(d->converted, v);
}

/* The slot of [v], once the earlier value that held it, whose work has
   completed, and every earlier timed value have their times written; and,
   if [times], its records cleared and [v] kept with [times]. Answers the
   slot's host side if [times], NULL otherwise. While no timed value waits
   for its times, every value before [v] counts as converted, so that a
   conversion never walks values nobody timed. */
static struct rig_amd_timed *take_slot(struct rig_amd *d, uint64_t v,
                                       uint64_t *times) {
  uint64_t k = v % RIG_AMD_STAMPS;
  struct rig_amd_timed *t = &d->timed[k];
  if (t->times != NULL) {
    if (remeasure(d) != 0) d->times_failure = unread;
    convert_upto(d, t->v, rig_now_ns());
  }
  if (d->unconverted == 0) d->converted = v - 1;
  if (times == NULL) return NULL;
  memset((void *)&d->stamps[k], 0, sizeof d->stamps[k]);
  *t = (struct rig_amd_timed){v, times, 0, rig_now_ns()};
  d->unconverted++;
  return t;
}

/* The GPU's address of [t]'s records. */
static uint64_t records(const struct rig_amd *d,
                        const struct rig_amd_timed *t) {
  return d->stamps_gpu +
         (uint64_t)(t - d->timed) * sizeof(struct rig_amd_stamps);
}

/* Places a stamp at [address] on queue [q]. */
static void stamp(struct rig_amd *d, int q, uint64_t address) {
  emit(d, &d->rings[q], q == RIG_AMD_COMPUTE ? T_STAMP : S_STAMP, address, 0,
       0);
}

int rig_amd_settle(void *self, uint64_t v, const char **failure) {
  struct rig_amd *d = ((struct rig_amd_edge *)self)->d;
  if (remeasure(d) != 0) {
    *failure = unread;
    return RIG_FAILED;
  }
  convert_upto(d, v, rig_now_ns());
  if (d->times_failure == NULL) return RIG_OK;
  *failure = d->times_failure;
  return RIG_FAILED;
}

/* Places the queue's prefix once per submission: its own wait for v-1
   where the other queue released it, and on compute the waits. A timed
   value then stamps its start. */
static void enter(struct submission *s, int q, const struct rig_wait *waits,
                  int nwaits, int copy_parts) {
  struct rig_amd *d = s->d;
  struct rig_amd_ring *r = &d->rings[q];
  if (s->used[q]) return;
  s->used[q] = 1;
  if (q == RIG_AMD_COMPUTE) {
    if (r->released != s->v - 1) emit(d, r, T_WAIT, d->word_gpu, s->v - 1, 0);
    for (int i = 0; i < nwaits; i++)
      emit(d, r, T_WAIT64, waits[i].at, waits[i].value, 0);
    if (s->timed != NULL) {
      s->timed->entered |= 1 << q;
      stamp(d, q, records(d, s->timed));
    }
    if (nwaits > 0 && copy_parts)
      emit(d, r, T_SIGNAL, slot_gpu(s, s->w), s->v, 0);
    return;
  }
  if (r->released != s->v - 1) emit(d, r, S_POLL, d->word_gpu, s->v - 1, 0);
  if (nwaits > 0) emit(d, r, S_POLL, slot_gpu(s, s->w), s->v, 0);
  if (s->timed == NULL) return;
  s->timed->entered |= 1 << q;
  stamp(d, q, records(d, s->timed) + 8 * (uint64_t)q);
}

static void wait_slot(struct submission *s, int q, int j) {
  struct rig_amd *d = s->d;
  emit(d, &d->rings[q], q == RIG_AMD_COMPUTE ? T_WAIT : S_POLL,
       slot_gpu(s, j), s->v, 0);
}

/* Orders part [i] after what it follows on its queue: on compute, a partial
   flush of the dispatches before it (for the first part, those of v-1 where
   this queue released v-1; the own wait covers the other case), for the
   first part the pending scratch writes, which then change the descriptor
   while no dispatch runs, then its slot waits, then, for the first part or
   after a slot wait, the cache acquire, so that it reads what the host, the
   copy queue and other devices wrote. The first part's acquire is the one
   the argument plane rests on (Arguments). Answers whether it placed the
   acquire. */
static int prepare(struct submission *s, const struct rig_part *parts, int i,
                   int first) {
  struct rig_amd *d = s->d;
  const struct rig_amd_route *x = &s->routes[i];
  int q = x->ring;
  struct rig_amd_ring *r = &d->rings[q];
  int compute = q == RIG_AMD_COMPUTE, acquire = first;
  if (compute && (!first || r->released == s->v - 1))
    emit(d, r, T_FLUSH, 0, 0, 0);
  if (compute && first) scratch(s, r);
  if (x->join >= 0) {
    wait_slot(s, q, x->join);
    acquire = 1;
  }
  for (int j = 0; j < parts[i].nafter; j++)
    if (s->routes[parts[i].after[j]].ring != q) {
      wait_slot(s, q, parts[i].after[j]);
      acquire = 1;
    }
  if (compute && acquire) emit(d, r, T_ACQUIRE, 0, 0, 0);
  return compute && acquire;
}

static void signal_slot(struct submission *s, int q, int i) {
  struct rig_amd *d = s->d;
  struct rig_amd_ring *r = &d->rings[q];
  emit(d, r, q == RIG_AMD_COMPUTE ? T_SIGNAL : S_FENCE, slot_gpu(s, i),
       s->v, 0);
}

/* Places linear copies of the [n] bytes at [src] to [dst], at most
   max_copy each. */
static void copy_run(struct rig_amd *d, struct rig_amd_ring *r, uint64_t dst,
                     uint64_t src, uint64_t n) {
  for (uint64_t off = 0; off < n; off += d->max_copy) {
    uint64_t k = n - off;
    emit(d, r, S_COPY, dst + off, src + off, k < d->max_copy ? k : d->max_copy);
  }
}

/* Places the fill [p]: CONST_FILL over its dwords, at most max_fill bytes
   each, and its ends copied from four bytes of the segment that hold its
   byte. */
static void fill(struct submission *s, const struct rig_part *p) {
  struct rig_amd *d = s->d;
  struct rig_amd_ring *r = &d->rings[RIG_AMD_COPY];
  struct rig_amd_segment *g = &d->segment;
  uint64_t dst = p->copy.dst + p->copy.dst_offset, head, body, tail;
  fill_split(dst, p->copy.width, &head, &body, &tail);
  uint64_t word = UINT64_C(0x01010101) * p->copy.byte, ends = 0;
  if (head + tail > 0) {
    uint64_t at = g->put % g->size;
    memcpy(g->host + at, &(uint32_t){(uint32_t)word}, 4);
    ends = g->gpu + at;
    g->put += SEGMENT_ALIGN;
  }
  if (head > 0) emit(d, r, S_COPY, dst, ends, head);
  for (uint64_t off = 0; off < body; off += d->max_fill) {
    uint64_t k = body - off;
    emit(d, r, S_FILL, dst + head + off, word,
         k < d->max_fill ? k : d->max_fill);
  }
  if (tail > 0) emit(d, r, S_COPY, dst + head + body, ends, tail);
}

/* Places the box [p] as COPY_LINEAR_SUB_WIND packets of elements of 2^[e]
   bytes, each of at most most_rows rows. A pitch is a multiple of 4 bytes,
   so each packet's sides keep the box's offsets. */
static void windows(struct rig_amd *d, struct rig_amd_ring *r,
                    const struct rig_part *p, int e) {
  const struct rig_amd_window *w = &d->window;
  uint64_t dst = p->copy.dst + p->copy.dst_offset;
  uint64_t src = p->copy.src + p->copy.src_offset;
  uint64_t sp = p->copy.src_pitch, dp = p->copy.dst_pitch;
  uint64_t rows = p->copy.rows, width = (p->copy.width >> e) - 1;
  uint32_t k[WINDOW_WORDS] = {0};
  k[0] = w->header | (uint32_t)e << w->element;
  k[3] = (uint32_t)((src & 3) >> e) << w->src_x;
  k[4] = (uint32_t)((sp >> e) - 1) << w->src_pitch;
  k[8] = (uint32_t)((dst & 3) >> e) << w->dst_x;
  k[9] = (uint32_t)((dp >> e) - 1) << w->dst_pitch;
  for (uint64_t i = 0; i < rows; i += w->most_rows) {
    uint64_t n = rows - i < w->most_rows ? rows - i : w->most_rows;
    uint64_t a = (src + i * sp) & ~(uint64_t)3;
    uint64_t b = (dst + i * dp) & ~(uint64_t)3;
    k[1] = LOW32(a);
    k[2] = (uint32_t)(a >> 32);
    k[6] = LOW32(b);
    k[7] = (uint32_t)(b >> 32);
    k[11] = (uint32_t)width << w->width | (uint32_t)(n - 1) << w->rows;
    put_words(r, k, WINDOW_WORDS);
  }
}

/* Places the copy part [p]: a box in sub-windows where it fits them, else
   each row as linear copies. */
static void copy(struct submission *s, const struct rig_part *p) {
  struct rig_amd *d = s->d;
  struct rig_amd_ring *r = &d->rings[RIG_AMD_COPY];
  if (p->copy.fill) {
    fill(s, p);
    return;
  }
  int e = window_element(d, p);
  if (e >= 0) {
    windows(d, r, p, e);
    return;
  }
  uint64_t dst = p->copy.dst + p->copy.dst_offset;
  uint64_t src = p->copy.src + p->copy.src_offset;
  uint64_t width = p->copy.width, rows = p->copy.rows;
  uint64_t sp = p->copy.src_pitch, dp = p->copy.dst_pitch;
  for (uint64_t i = 0; i < rows; i++)
    copy_run(d, r, dst + i * dp, src + i * sp, width);
}

/* Stores the low [n] bytes of [v], for [n] 2, 4 or 8, at [p], in the
   host's byte order, which is the GPU's. */
static inline void store_le(uint8_t *p, uint64_t v, int n) {
  uint16_t h = (uint16_t)v;
  uint32_t w = (uint32_t)v;
  switch (n) {
  case 2: memcpy(p, &h, 2); break;
  case 4: memcpy(p, &w, 4); break;
  case 8: memcpy(p, &v, 8); break;
  default: break;
  }
}

/* Arguments

   A launch's arguments, the copy kernel's and a filter wave's go in the
   argument plane: memory of the segment's size, used at the segment's
   offsets, so that the segment's room, marks and growth serve it. Only
   shaders read the plane, and nothing on the GPU writes it, which a path
   may enforce by mapping it read-only. A byte that the GPU writes, or that
   the CP or SDMA reads, stays in the segment.

   The GPU's L2 may keep the plane's lines (Rig_amd's Host_read), so a
   dispatch reads the arguments the host wrote only if the run's plane
   lines in L2 are invalidated after the host's last write to them and
   before the run's first dispatch. The host writes a submission's
   arguments before its doorbell and never after, and the submission's
   first compute part follows the completion of every earlier value's
   dispatches, then an acquire that invalidates the L2 (prepare). A change
   that writes arguments after a doorbell, lets a dispatch run before its
   submission's acquire, or places a run's packets again without it,
   breaks this. */

/* Writes into [args] the implicit arguments [l] reads, of a launch of
   block [b]: its grid of whole groups starts at thread 0. */
static void implicit(const struct rig_amd_launch *l, const struct rig_block *b,
                     uint8_t *args) {
  uint64_t v[RIG_AMD_HIDDEN] = {0};
  uint64_t dims = 1;
  for (int k = 0; k < 3; k++) {
    if ((uint64_t)b->groups[k] * b->threads[k] > 1) dims = (uint64_t)k + 1;
    v[H_BLOCKS + k] = b->groups[k];
    v[H_GROUP + k] = b->threads[k];
  }
  v[H_DIMS] = dims;
  v[H_LDS] = b->shared;
  for (int i = 0; i < RIG_AMD_HIDDEN; i++)
    if (l->hidden[i] >= 0)
      store_le(args + l->hidden[i], v[i], rig_amd_hidden_bytes[i]);
}

/* Places [l]'s dispatch of block [b], whose arguments begin at plane offset
   [at], with its groups' LDS in their resources. A PM4 dispatch follows the
   invalidation, unless [acquired]; an AQL packet acquires at system scope
   and waits for the packets before it itself. */
static void dispatch(struct submission *s, const struct rig_amd_launch *l,
                     const struct rig_block *b, uint64_t at, int acquired) {
  struct rig_amd *d = s->d;
  struct rig_amd_ring *r = &d->rings[RIG_AMD_COMPUTE];
  struct rig_amd_segment *g = &d->segment;
  if (!acquired && !l->packet) emit(d, r, T_INVALIDATE, 0, 0, 0);
  uint64_t a[L_GRID] = {g->plane_gpu + at, d->scratch_gpu};
  for (int k = 0; k < 3; k++) {
    a[L_THREADS + k] = b->threads[k];
    a[L_GROUPS + k] = b->groups[k];
  }
  uint32_t w[RIG_AMD_LAUNCH_WORDS];
  put_words(r, w, (size_t)rig_amd_dispatch(l, a, b->shared, w));
}

static void launch(struct submission *s, const struct rig_part *p,
                   const uint8_t *args, const uint64_t *slots, int acquired) {
  struct rig_amd_segment *g = &s->d->segment;
  const struct rig_amd_launch *l = p->launch.launch;
  const struct rig_block *b = (const void *)(args + p->launch.args.block);
  uint64_t at = g->put % g->size;
  uint8_t *params = g->plane + at;
  rig_params(params, &p->launch.args, args, slots);
  implicit(l, b, params);
  g->put += align_up(arguments(l, p->launch.args.params), SEGMENT_ALIGN);
  dispatch(s, l, b, at, acquired);
}

/* 256 groups bound the resident work; the kernel strides over larger ranges.
   Each thread moves 16 aligned bytes, or bytes for unaligned addresses. */
#define COPY_THREADS 256
#define COPY_GROUPS 256
#define COPY_VECTOR_BYTES 16

static void copy_compute(struct submission *s, const struct rig_part *p,
                         int acquired) {
  struct rig_amd_segment *g = &s->d->segment;
  const struct rig_amd_launch *l = s->d->copy_launch;
  uint64_t width = COPY_THREADS * COPY_VECTOR_BYTES;
  uint64_t groups = (p->copy.width + width - 1) / width;
  struct rig_block b = {
      .groups = {groups < COPY_GROUPS ? (uint32_t)groups : COPY_GROUPS, 1, 1},
      .threads = {COPY_THREADS, 1, 1}};
  uint64_t at = g->put % g->size;
  uint64_t params[3] = {p->copy.dst + p->copy.dst_offset,
                        p->copy.src + p->copy.src_offset, p->copy.width};
  memcpy(g->plane + at, params, sizeof params);
  implicit(l, &b, g->plane + at);
  g->put += align_up(arguments(l, sizeof params), SEGMENT_ALIGN);
  dispatch(s, l, &b, at, acquired);
}

/* Counters: brackets

   A bracket's packets go on the compute ring, which reads PM4 packets on
   a device that measures counters (Rig_amd.make). Each record lies in the
   value's run of the segment. */

/* A record of [bytes] in the segment: its GPU address, and its host
   address in [*host]. */
static uint64_t carve(struct rig_amd *d, uint64_t bytes,
                      volatile uint8_t **host) {
  struct rig_amd_segment *g = &d->segment;
  uint64_t at = g->put % g->size;
  *host = g->host + at;
  g->put += bytes;
  return g->gpu + at;
}

/* Places program [p], its holes filled with the record at [base]. */
static void program(struct rig_amd *d, const struct rig_amd_program *p,
                    uint64_t base) {
  uint32_t *w = d->counting->scratch;
  memcpy(w, p->words, 4 * (size_t)p->n);
  rig_amd_holes(p->holes, p->nholes, &base, w);
  put_words(&d->rings[RIG_AMD_COMPUTE], w, (size_t)p->n);
}

/* Places a filter wave that stores its filter word at [address], or, if
   [forced] is not negative, a write of it, then a flush that waits for
   either. Answers 0, for the [acquired] of the dispatches after it. */
static int filter(struct submission *s, uint64_t address, int acquired,
                  int64_t forced) {
  struct rig_amd *d = s->d;
  struct rig_amd_counting *c = d->counting;
  struct rig_amd_ring *r = &d->rings[RIG_AMD_COMPUTE];
  struct rig_amd_segment *g = &d->segment;
  if (forced >= 0)
    emit(d, r, T_WRITE, address, (uint64_t)forced, 0);
  else {
    struct rig_block b = {.groups = {1, 1, 1}, .threads = {1, 1, 1}};
    uint64_t at = g->put % g->size;
    memcpy(g->plane + at, &address, sizeof address);
    implicit(&c->filter, &b, g->plane + at);
    g->put += filter_bytes(c);
    dispatch(s, &c->filter, &b, at, acquired);
  }
  emit(d, r, T_FLUSH, 0, 0, 0);
  return 0;
}

/* Places launch [p] in its bracket: at the value's first launch, while a
   VMID move is unresolved, a drain; a filter wave, the start program,
   stamps around the launch, the stop program; after its last launch, the
   tail's filter wave. */
static void bracket(struct submission *s, const struct rig_part *p,
                    const uint8_t *args, const uint64_t *slots,
                    int acquired) {
  struct rig_amd *d = s->d;
  struct rig_amd_counting *c = d->counting;
  struct rig_amd_counted *k = s->counted;
  if (s->launches == 0 && c->marked) {
    uint64_t at = carve(d, record_bytes(c->drain_values), &k->drain);
    int64_t forced = atomic_exchange(&c->forced, -1);
    acquired = filter(s, at + RIG_AMD_RECORD_FILTER, acquired, forced);
    program(d, &c->drain_start, at);
    program(d, &c->drain_stop, at);
  }
  uint64_t at = carve(d, record_bytes(c->values), &k->at[s->launches]);
  int64_t forced = atomic_exchange(&c->forced, -1);
  acquired = filter(s, at + RIG_AMD_RECORD_FILTER, acquired, forced);
  program(d, &c->start, at);
  stamp(d, RIG_AMD_COMPUTE, at + RIG_AMD_RECORD_START);
  launch(s, p, args, slots, acquired);
  stamp(d, RIG_AMD_COMPUTE, at + RIG_AMD_RECORD_END);
  program(d, &c->stop, at);
  if (++s->launches < k->n) return;
  uint64_t tail = carve(d, SEGMENT_ALIGN, &k->tail);
  filter(s, tail, 0, -1);
}

static void release(struct submission *s, int q) {
  struct rig_amd *d = s->d;
  struct rig_amd_ring *r = &d->rings[q];
  if (q == RIG_AMD_COMPUTE) {
    emit(d, r, T_RELEASE, d->word_gpu, s->v, 0);
    flush(d, r);
  } else {
    emit(d, r, S_FENCE, d->word_gpu, s->v, 0);
    emit(d, r, S_TRAP, 0, 0, 0);
  }
  r->released = s->v;
}

/* Hands the queues what was placed: the HDP flush another function's writes
   through the BAR need, read back so that it completed, then each queue's
   write position and doorbell. */
static void hand_over(struct submission *s) {
  struct rig_amd *d = s->d;
  if (atomic_load_explicit(&d->given, memory_order_acquire) > 0) {
    rig_amd_barrier();
    d->hdp[0] = 0;
    (void)d->hdp[0];
  }
  rig_amd_barrier();
  for (int q = 0; q < RIG_AMD_QUEUES; q++) {
    struct rig_amd_ring *r = &d->rings[q];
    if (!s->used[q]) continue;
    mark(&r->marks, s->v, r->put);
    uint64_t at = r->kind == RING_SDMA  ? 4 * r->put
                  : r->kind == RING_AQL ? r->put / AQL_WORDS
                                        : r->put;
    *r->write = at;
    rig_amd_barrier();
    *r->doorbell = r->kind == RING_AQL ? at - 1 : at;
  }
}

int rig_amd_submit(void *self, uint64_t v, const struct rig_wait *waits,
                   int nwaits, const struct rig_part *parts, int nparts,
                   void *routes, uint8_t *args,
                   const uint64_t *slots, int nslots, uint64_t *times,
                   const char **failure) {
  (void)nslots;
  (void)failure;
  struct rig_amd *d = ((struct rig_amd_edge *)self)->d;
  struct submission s = {
      .d = d, .routes = routes, .v = v, .last = {-1, -1}, .w = nparts};
  route(d, routes, parts, nparts);
  int copy_parts = 0;
  for (int i = 0; i < nparts; i++) {
    s.last[s.routes[i].ring] = i;
    copy_parts |= s.routes[i].ring == RIG_AMD_COPY;
  }
  int r = nparts > 0 ? s.routes[nparts - 1].ring : RIG_AMD_COMPUTE;
  if (r == RIG_AMD_COPY && LOW32(v) == 0) r = RIG_AMD_COMPUTE;

  /* The submission's segment bytes lie in one run, which never wraps, its
     slot words first. */
  uint64_t bytes = need(d, nwaits, s.routes, parts, nparts).bytes;
  struct rig_amd_segment *g = &d->segment;
  if (g->put % g->size + bytes > g->size) g->put += g->size - g->put % g->size;
  volatile uint32_t *slot = (volatile uint32_t *)(g->host + g->put % g->size);
  for (int i = 0; i <= nparts; i++) slot[2 * i] = LOW32(v - 1);
  s.slots = g->gpu + g->put % g->size;
  g->put += slot_bytes(nparts);

  struct rig_amd_ring *compute = &d->rings[RIG_AMD_COMPUTE];
  s.timed = take_slot(d, v, nparts > 0 ? times : NULL);
  if (s.timed != NULL) s.counted = count(d, v, parts, nparts, args);
  if (nwaits > 0) enter(&s, RIG_AMD_COMPUTE, waits, nwaits, copy_parts);
  int placed[RIG_AMD_QUEUES] = {0};
  for (int i = 0; i < nparts; i++) {
    const struct rig_part *p = &parts[i];
    const struct rig_amd_route *x = &s.routes[i];
    int q = x->ring;
    struct rig_amd_ring *ring = &d->rings[q];
    enter(&s, q, waits, nwaits, copy_parts);
    int acquired = prepare(&s, parts, i, !placed[q]++);
    flush(d, ring);
    if (p->kind == RIG_WORDS) put_words(ring, p->words.at, p->words.n);
    else if (p->kind == RIG_LAUNCH && s.counted != NULL)
      bracket(&s, p, args, slots, acquired);
    else if (p->kind == RIG_LAUNCH) launch(&s, p, args, slots, acquired);
    else if (x->kernel) copy_compute(&s, p, acquired);
    else copy(&s, p);
    if (x->named || (s.last[q] == i && r != q)) signal_slot(&s, q, i);
  }
  flush(d, compute);
  enter(&s, r, waits, nwaits, copy_parts);
  int o = 1 - r;
  if (s.last[o] >= 0) wait_slot(&s, r, s.last[o]);
  if (s.timed != NULL) {
    uint64_t at = records(d, s.timed);
    /* SDMA's timestamp follows its copies once a fence has waited for
       them. */
    if (r == RIG_AMD_COPY)
      emit(d, &d->rings[r], S_FENCE,
           at + offsetof(struct rig_amd_stamps, fence), v, 0);
    stamp(d, r, at + offsetof(struct rig_amd_stamps, end));
  }
  release(&s, r);
  mark(&g->marks, v, g->put);
  hand_over(&s);
  atomic_store_explicit(&d->last, v, memory_order_release);
  return RIG_COMMITTED;
}

/* Counters: records

   A measured value's records are copied out of the segment once the word
   shows it, before the room under them is taken back, in value order, and
   whatever they hold: a room check frees every reached value's room, so a
   room that waits for a value's room ends. The copy checks each launch's
   records (the guard):
   - SQ_WAVES, summed, is the launch's grid waves, else a context save and
     restore added its handler's waves, the GPU counted foreign waves under
     our filter, or another process started, reset or stopped counting
     while our waves started;
   - SQ_WAVES_SAVED, summed, is 0, else the GPU preempted the launch and
     saved its waves. Each restore under the filter adds a wave and its
     handler's instructions, and a VMID that moved and moved back between
     the two filter words lost the waves launched under the other VMID. In
     SQ_WAVES the gains may then cancel the losses, and the words are equal;
   - no value reads 2^32 - 1, at which a counter saturates;
   - its filter word is the next launch's, or the tail's for the last: if
     not, the VMID moved during or after its bracket, and the GPU may have
     counted another process's waves under the old filter for their life.
     The launch and every later one are unmeasured, and so is every value
     submitted before the copy saw it, until a value's drain, the counts of
     a start and a stop around no launch, reads nothing under its first
     launch's filter word. */

/* The 32 bits, or the 64 bits, the GPU wrote at [p]. */
static uint32_t word32(volatile const uint8_t *p) {
  return *(volatile const uint32_t *)p;
}

static uint64_t word64(volatile const uint8_t *p) {
  return *(volatile const uint64_t *)p;
}

/* Sample [j] of the record at [r]: a counter's 32 bits. */
static uint64_t sample(volatile const uint8_t *r, uint64_t j) {
  return word32(r + RIG_AMD_RECORD_SAMPLES + 8 * j);
}

/* Whether the drain at [r] counted nothing. */
static int drained(const struct rig_amd_counting *c,
                   volatile const uint8_t *r) {
  for (uint64_t j = 0; j < c->drain_values; j++)
    if (sample(r, j) != 0) return 0;
  return 1;
}

/* The records of [v]'s launches among [parts], kept in [d]'s table, or
   NULL if it has none, measures none or the host has no memory for them:
   its launches are then unmeasured. */
static struct rig_amd_counted *count(struct rig_amd *d, uint64_t v,
                                     const struct rig_part *parts, int n,
                                     const uint8_t *args) {
  struct rig_amd_counting *c = d->counting;
  if (c == NULL) return NULL;
  int launches = 0;
  for (int i = 0; i < n; i++) launches += parts[i].kind == RIG_LAUNCH;
  if (launches == 0) return NULL;
  if (c->ncounted == c->cap) {
    size_t cap = c->cap == 0 ? 64 : 2 * c->cap;
    void *m = realloc(c->counted, cap * sizeof *c->counted);
    if (m == NULL) return NULL;
    c->counted = m;
    c->cap = cap;
  }
  size_t row = 3 + c->values;
  struct rig_amd_counted *k =
      calloc(1, sizeof *k + (size_t)launches * (sizeof *k->at + 8 + 8 * row));
  if (k == NULL) return NULL;
  k->v = v;
  k->n = launches;
  k->at = (volatile uint8_t **)(k + 1);
  k->waves = (uint64_t *)(k->at + launches);
  k->rows = k->waves + launches;
  int j = 0;
  for (int i = 0; i < n; i++) {
    if (parts[i].kind != RIG_LAUNCH) continue;
    const struct rig_amd_launch *l = parts[i].launch.launch;
    const struct rig_block *b =
        (const void *)(args + parts[i].launch.args.block);
    uint64_t groups = 1, threads = 1, lanes = l->lanes;
    for (int a = 0; a < 3; a++) {
      groups *= b->groups[a];
      threads *= b->threads[a];
    }
    k->waves[j++] = groups * ((threads + lanes - 1) / lanes);
  }
  c->counted[c->ncounted++] = k;
  return k;
}

/* Copies [k]'s records out, checked by the guard. */
static void copy_one(struct rig_amd *d, struct rig_amd_counted *k) {
  struct rig_amd_counting *c = d->counting;
  size_t row = 3 + c->values;
  int stale = k->v <= c->stale, moved = 0;
  if (!stale && c->marked) {
    /* A drain's filter word other than the first launch's: the VMID moved
       again between them, so a drain that read nothing says nothing of the
       filter the launch loads. */
    if (k->drain != NULL && word32(k->drain + RIG_AMD_RECORD_FILTER) !=
                                word32(k->at[0] + RIG_AMD_RECORD_FILTER))
      moved = 1;
    else if (k->drain != NULL && drained(c, k->drain)) c->marked = 0;
    else stale = 1;
  }
  for (int i = 0; i < k->n; i++) {
    volatile const uint8_t *r = k->at[i];
    uint32_t next = word32(i + 1 < k->n ? k->at[i + 1] : k->tail);
    if (word32(r + RIG_AMD_RECORD_FILTER) != next) moved = 1;
    uint64_t start = word64(r + RIG_AMD_RECORD_START);
    uint64_t end = word64(r + RIG_AMD_RECORD_END);
    if (stale || moved || start == 0 || end == 0) continue;
    uint64_t *o = k->rows + (size_t)i * row, waves = 0, saved = 0;
    int whole = 1;
    for (uint64_t j = 0; j < c->values; j++) {
      uint64_t x = sample(r, j);
      whole &= x != UINT32_MAX;
      if (j < c->waves) waves += x;
      else if (j < c->waves + c->saved) saved += x;
      o[3 + j] = x;
    }
    if (!whole || waves != k->waves[i] || saved != 0) {
      memset(o, 0, 8 * row);
      continue;
    }
    o[0] = 1;
    o[1] = host_ns(d, start);
    o[2] = host_ns(d, end);
  }
  if (moved) {
    c->marked = 1;
    c->stale = atomic_load_explicit(&d->last, memory_order_relaxed);
  }
  k->copied = 1;
}

static void copy_out(struct rig_amd *d, uint64_t word) {
  struct rig_amd_counting *c = d->counting;
  if (c == NULL) return;
  size_t i = c->uncopied, j = i;
  for (; i < c->ncounted && c->counted[i]->v <= word; i++) {
    struct rig_amd_counted *k = c->counted[i];
    copy_one(d, k);
    if (k->dropped) free(k);
    else c->counted[j++] = k;
  }
  memmove(&c->counted[j], &c->counted[i],
          (c->ncounted - i) * sizeof *c->counted);
  c->ncounted -= i - j;
  c->uncopied = j;
}

/* The index of [v]'s records in [c]'s table, or its count if none. */
static size_t find(const struct rig_amd_counting *c, uint64_t v) {
  size_t lo = 0, hi = c->ncounted;
  while (lo < hi) {
    size_t mid = lo + (hi - lo) / 2;
    if (c->counted[mid]->v < v) lo = mid + 1;
    else hi = mid;
  }
  return lo < c->ncounted && c->counted[lo]->v == v ? lo : c->ncounted;
}

int rig_amd_measures(void *self, uint64_t v, uint64_t *out,
                     const char **failure) {
  (void)failure;
  struct rig_amd *d = ((struct rig_amd_edge *)self)->d;
  struct rig_amd_counting *c = d->counting;
  if (c == NULL) return RIG_OK;
  copy_out(d, atomic_load_explicit(d->word, memory_order_acquire));
  size_t i = find(c, v);
  if (i == c->ncounted) return RIG_OK;
  struct rig_amd_counted *k = c->counted[i];
  if (out != NULL) {
    if (k->copied)
      memcpy(out, k->rows, 8 * (size_t)k->n * (3 + c->values));
    return RIG_OK;
  }
  if (!k->copied) {
    k->dropped = 1;
    return RIG_OK;
  }
  free(k);
  memmove(&c->counted[i], &c->counted[i + 1],
          (c->ncounted - i - 1) * sizeof *c->counted);
  c->ncounted--;
  c->uncopied--;
  return RIG_OK;
}

void rig_amd_counting_free(struct rig_amd_counting *c) {
  if (c == NULL) return;
  struct rig_amd_program *p[4] = {&c->start, &c->stop, &c->drain_start,
                                  &c->drain_stop};
  for (int i = 0; i < 4; i++) {
    free(p[i]->words);
    free(p[i]->holes);
  }
  for (size_t i = 0; i < c->ncounted; i++) free(c->counted[i]);
  free(c->counted);
  free(c->scratch);
  free(c);
}

/* Calibration */

/* The calibrations kept from. */
#define CALIBRATIONS 8

/* Places a stamp into the calibration record on the compute queue and
   waits for it: the host's clock just before the doorbell into [*before],
   just after the stamp shows into [*after]. Answers 0 if none shows within
   a second. The segment's run of words never wraps, and they are marked
   as value 0's, which every room check reclaims. */
static int calibration(struct rig_amd *d, uint64_t *before, uint64_t *after) {
  struct submission s = {.d = d, .v = 0, .used = {1, 0}};
  struct rig_amd_ring *r = &d->rings[RIG_AMD_COMPUTE];
  struct rig_amd_segment *g = &d->segment;
  uint64_t bytes = SEGMENT_ALIGN + 4 * RIG_AMD_TEMPLATE_WORDS;
  if (g->put % g->size + bytes > g->size) g->put += g->size - g->put % g->size;
  *d->clock = 0;
  stamp(d, RIG_AMD_COMPUTE, d->clock_gpu);
  flush(d, r);
  mark(&d->segment.marks, 0, d->segment.put);
  *before = rig_now_ns();
  hand_over(&s);
  while (*d->clock == 0) {
    *after = rig_now_ns();
    if (*after - *before > 1000000000) return 0;
  }
  *after = rig_now_ns();
  return 1;
}

/* Measures [d]'s clock against the host's clock with stamps into [*m]:
   the closest pair of CALIBRATIONS. Answers 0 if a stamp never showed. */
static int round_trip(struct rig_amd *d, struct rig_amd_measure *m) {
  uint64_t best = UINT64_MAX;
  for (int i = 0; i < CALIBRATIONS; i++) {
    uint64_t before, after;
    if (!calibration(d, &before, &after)) return 0;
    if (after - before >= best) continue;
    best = after - before;
    *m = (struct rig_amd_measure){*d->clock, before + best / 2};
  }
  return 1;
}

/* Reads [d]'s source up to sixteen times, keeping in [*m] and [*best] the
   first read within RIG_AMD_READ_BOUND_NS, or the narrowest if it is
   narrower than [*best]. Answers 0, or -1 if the source could not be read. */
static int read_narrow(struct rig_amd *d, struct rig_amd_measure *m,
                       uint64_t *best) {
  struct rig_amd_measure r;
  uint64_t width;
  for (int i = 0; i < CALIBRATIONS * 2 && *best > RIG_AMD_READ_BOUND_NS;
       i++) {
    if (read_source(d, &r, &width) != 0) return -1;
    if (width >= *best) continue;
    *best = width;
    *m = r;
  }
  return 0;
}

int rig_amd_measure(struct rig_amd *d) {
  struct rig_amd_measure m, s;
  if (d->source == NULL) {
    if (!round_trip(d, &m)) return 0;
    d->first = d->latest = m;
    return 1;
  }
  /* The constant is taken against a read within the bound: reads before the
     round trip, and if none lies within it, reads after, the narrowest of
     all kept. Each lies under a millisecond from the stamps, so the
     nominal rate carries the source's count to the stamps' host time. */
  uint64_t best = UINT64_MAX;
  if (read_narrow(d, &m, &best) != 0 || !round_trip(d, &s) ||
      read_narrow(d, &m, &best) != 0)
    return 0;
  d->first_wide = best > RIG_AMD_READ_BOUND_NS;
  int64_t dt = (int64_t)(s.host - m.host);
  int64_t hz = (int64_t)d->clock_hz, n = INT64_C(1000000000);
  int64_t ticks = dt / n * hz + dt % n * hz / n;
  d->offset = (int64_t)(s.ticks - m.ticks) - ticks;
  m.ticks += (uint64_t)d->offset;
  d->first = d->latest = m;
  return 1;
}
