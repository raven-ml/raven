/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* An open device, as the stubs share it. Objective-C, on macOS only. */

#ifndef RIG_METAL_STUBS_H
#define RIG_METAL_STUBS_H

#import <Metal/Metal.h>

#include <stdatomic.h>

#include "rig_metal.h"
#include "rig_metal_ring.h"

/* The command buffers a device's queue holds, and its ring's slots. A
   queue holds 64 by default; a C call that splits once per kernel, as one
   profiling its kernels does, would then wait after 64 kernels. 1,024 lets
   such work run ahead of the host, at 32 bytes of ring per command buffer;
   past it, a submission waits for the oldest to complete. */
enum { ring_slots = 1024 };

struct rig_metal_run;

/* What a C call's [queue] points to: the open encoder first, as its function
   reads it, then the command buffer that holds it and its slot (-1 for
   none). */
struct rig_metal_queue {
  id<MTLComputeCommandEncoder> encoder;
  id<MTLCommandBuffer> buffer;
  int slot;
  struct rig_metal_run *r;
};

/* What a launch of a function reads, the [launch] of its entry: its
   pipeline, the most threads a threadgroup of it holds, and the most
   threadgroup memory a launch may add to what the function declares, in
   bytes; and the bytes of its parameters, -1 where Metal does not say.
   Made by the function's first entry, freed by its image's unload. */
struct rig_metal_entry {
  id<MTLComputePipelineState> pipeline;
  uint32_t threads, shared;
  int64_t params;
};

/* The pipelines that entries and builds hold, the buffers that regions hold
   and the run states alive, across devices, which a test counts. */
extern _Atomic intptr_t rig_metal_pipelines, rig_metal_buffers,
    rig_metal_runs;

/* What a device runs work with, from its open to its stop and the end of
   the work committed before it: each command buffer holds it until Metal
   releases the buffer's completion handler, and the device until its stop
   ([holds]). Its residency set has a mutex of its own, which no completion
   handler takes; [changed] says whether the set holds additions it has not
   committed. */
struct rig_metal_run {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLFence> fence;
  id<MTLResidencySet> set;
  pthread_mutex_t set_mutex;
  int changed;
  uint64_t last; /* the last value submit received */
  pthread_mutex_t open_mutex; /* held by a submit, a commit and a stop */
  struct rig_metal_queue open; /* the open command buffer, slot -1 for none */
  uint64_t open_v;             /* the last value whose work is encoded */
  _Atomic int open_values;     /* the values the open buffer ends */
  int open_parts;              /* the parts the open buffer holds */
  _Atomic int wanted;          /* a handler found the open mutex held */
  /* The GPU time per part, in nanoseconds, of the command buffer with parts
     whose handler stored last; 0 before one. */
  _Atomic uint64_t part_ns;
  _Atomic int holds; /* beside the fields handlers write */
  /* The parameter arena (rig_metal_queue.c): its buffer and host address,
     nil and NULL until a growth and after a trim, its bytes, the arena
     bytes taken since the open, the count its first byte holds, the growth
     room installs next, under [grown_mutex], and the device's longest
     buffer. */
  id<MTLBuffer> arena;
  uint8_t *arena_host;
  uint64_t arena_size, arena_put, arena_base;
  pthread_mutex_t grown_mutex;
  id<MTLBuffer> grown;
  uint64_t longest;
  struct rig_metal_ring ring;
  struct rig_metal_slot slots[ring_slots];
};

/* A device: its word, the one its open was given, and its run state, which
   goes at its stop, after which rig calls the C functions no more. */
struct rig_metal {
  const struct rig_driver *driver;
  uint64_t *at; /* the word */
  struct rig_metal_run *run; /* NULL once stopped */
};

/* The parameter arena's alignment of each launch's bytes: the largest
   "Minimum constant buffer offset alignment" of the Metal Feature Set
   Tables, 256 B on Mac2 (4 B on Apple GPUs). A growth makes an arena of at
   least ARENA_MIN bytes, which holds the parameters of 4,096 launches of
   at most 256 bytes each whose command buffers have not completed: a
   further launch waits (RIG_LATER). A decode step of a 24-layer model at
   48 launches a layer takes about 1,200. */
#define ARENA_ALIGN 256
#define ARENA_MIN (1 << 20)

/* The arena bytes the parts whose room answered RIG_GROW on this thread
   take (rig_metal_room). */
extern _Thread_local uint64_t rig_metal_asked;

/* Takes a hold of [r]'s, as a command buffer does. */
void rig_metal_hold(struct rig_metal_run *r);

/* Gives back a hold of [r]'s: the last frees it. */
void rig_metal_release(struct rig_metal_run *r);

/* The [split] of the device's capability record. */
int rig_metal_split(void *queue, uint64_t *start, uint64_t *end);

/* The C call's function Rig_metal.hold, for rig's tests (rig_metal_queue.c). */
int rig_metal_hold_c_call(void *queue, void *arg, uint64_t v);

/* Drops the open command buffer uncommitted, for a stop. */
void rig_metal_drop(struct rig_metal_run *r);

#endif
