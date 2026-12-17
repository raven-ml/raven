/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The ring of a device's command buffers. Plain C: no Metal and no OCaml,
   so that a test drives it in any completion order. */

#include "rig_metal_ring.h"

#include <stdio.h>

#include "rig_clock.h"
#include "rig_edge.h"

enum { taken, done, failed };

void rig_metal_ring_init(struct rig_metal_ring *r,
                            struct rig_metal_slot *slots, int n,
                            uint64_t *word) {
  pthread_mutex_init(&r->mutex, NULL);
  rig_cond_init(&r->changed);
  r->slots = slots;
  r->nslots = (uint64_t)n;
  r->head = r->tail = 0;
  r->word = word;
  r->held = 0;
  r->drain = 0;
  atomic_init(&r->arena_freed, 0);
  r->failure[0] = '\0';
}

void rig_metal_ring_end(struct rig_metal_ring *r) {
  pthread_mutex_destroy(&r->mutex);
  pthread_cond_destroy(&r->changed);
}

int rig_metal_ring_take(struct rig_metal_ring *r) {
  pthread_mutex_lock(&r->mutex);
  while (r->tail - r->head == r->nslots)
    pthread_cond_wait(&r->changed, &r->mutex);
  int i = (int)(r->tail++ % r->nslots);
  struct rig_metal_slot *s = &r->slots[i];
  s->v = 0;
  s->start = s->end = s->first = NULL;
  s->state = taken;
  s->parts = 0;
  pthread_mutex_unlock(&r->mutex);
  return i;
}

void rig_metal_ring_complete(struct rig_metal_ring *r, int i,
                                const char *failure, uint64_t start,
                                uint64_t end) {
  struct rig_metal_slot *s = &r->slots[i];
  pthread_mutex_lock(&r->mutex);
  if (s->start) *s->start = start;
  if (s->end) *s->end = end;
  if (s->first) *s->first = start;
  s->state = failure ? failed : done;
  if (failure && r->failure[0] == '\0')
    snprintf(r->failure, sizeof r->failure, "%s", failure);
  while (r->head != r->tail) {
    struct rig_metal_slot *h = &r->slots[r->head % r->nslots];
    if (h->state == taken) break;
    if (h->state == failed) r->held = 1;
    /* The arena's bytes come back before the word shows the value, so a
       room that finds the value reached finds them too. */
    uint64_t e = atomic_load_explicit(&h->arena_end, memory_order_acquire);
    if (e > atomic_load_explicit(&r->arena_freed, memory_order_relaxed))
      atomic_store_explicit(&r->arena_freed, e, memory_order_release);
    if (h->v > 0 && !r->held) __atomic_store_n(r->word, h->v, __ATOMIC_RELEASE);
    r->head++;
  }
  if (r->drain && r->head == r->tail)
    __atomic_store_n(r->word, r->drain, __ATOMIC_RELEASE);
  pthread_cond_broadcast(&r->changed);
  pthread_mutex_unlock(&r->mutex);
}

int rig_metal_ring_taken(struct rig_metal_ring *r) {
  pthread_mutex_lock(&r->mutex);
  int n = (int)(r->tail - r->head);
  pthread_mutex_unlock(&r->mutex);
  return n;
}

const char *rig_metal_ring_failure(struct rig_metal_ring *r) {
  pthread_mutex_lock(&r->mutex);
  const char *failure = r->failure[0] ? r->failure : NULL;
  pthread_mutex_unlock(&r->mutex);
  return failure;
}

const char *rig_metal_ring_sleep(struct rig_metal_ring *r, uint64_t seen,
                                    int ms) {
  uint64_t until = rig_now_ns() + (uint64_t)ms * 1000000;
  pthread_mutex_lock(&r->mutex);
  while (*r->word == seen && r->failure[0] == '\0')
    if (rig_cond_wait_until(&r->changed, &r->mutex, until)) break;
  const char *failure = r->failure[0] ? r->failure : NULL;
  pthread_mutex_unlock(&r->mutex);
  return failure;
}

int rig_metal_ring_stop(struct rig_metal_ring *r, uint64_t last) {
  pthread_mutex_lock(&r->mutex);
  int idle = r->head == r->tail;
  if (idle)
    __atomic_store_n(r->word, last, __ATOMIC_RELEASE);
  else
    r->drain = last;
  pthread_mutex_unlock(&r->mutex);
  return idle;
}
