/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* C calls, as compiled code would write them, and probes of Metal objects.
   A C call's argument is a bigarray's C memory. Objective-C on macOS;
   elsewhere no device opens and nothing here is called. Every stub holds
   the runtime: none blocks. */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "rig_edge.h"

#define CAML_NAME_SPACE
#include <caml/alloc.h>
#include <caml/bigarray.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

#define Ptr_val(v) ((void *)Nativeint_val(v))
#define Addr_val(v) ((void *)Long_val(v))

value rig_metal_test_macos(value unit) {
  (void)unit;
#ifdef __APPLE__
  return Val_true;
#else
  return Val_false;
#endif
}

/* The answer of the room of the device whose C state is [v_edge] for one
   launch, over one thread, of the function whose [launch] is [v_launch],
   with [v_params] bytes of parameters: RIG_FITS, RIG_LATER, RIG_NEVER or
   RIG_GROW. */
value rig_metal_test_room(value v_edge, value v_launch, value v_params) {
  uint64_t n = (uint64_t)Long_val(v_params);
  uint8_t *args = calloc(1, rig_block_bytes(n));
  if (args == NULL) caml_raise_out_of_memory();
  struct rig_block *b = (struct rig_block *)args;
  for (int k = 0; k < 3; k++) b->groups[k] = b->threads[k] = 1;
  struct rig_part p;
  memset(&p, 0, sizeof p);
  p.kind = RIG_LAUNCH;
  p.launch.launch = Ptr_val(v_launch);
  p.launch.args.params = (uint32_t)n;
  uint8_t scratch[RIG_SCRATCH];
  void *self = Ptr_val(v_edge);
  int r = rig_driver_of(self)->room(self, 0, &p, 1, scratch, args);
  free(args);
  return Val_int(r);
}

/* C calls */

#define Arg_val(v) Caml_ba_data_val(v)

/* [n] zeroed bytes of C memory as a bigarray, the argument of a C call: the
   suite hands it to rig as a host buffer. */
static value arg(size_t n) {
  value v = caml_ba_alloc_dims(CAML_BA_UINT8 | CAML_BA_C_LAYOUT, 1, NULL,
                               (intnat)n);
  memset(Caml_ba_data_val(v), 0, n);
  return v;
}

/* A C call that returns [code]. */
struct failing {
  int code;
};

static int failing(void *queue, void *arg, uint64_t v) {
  (void)queue, (void)v;
  return ((struct failing *)arg)->code;
}

value rig_metal_test_failing(value v_code) {
  CAMLparam1(v_code);
  CAMLlocal1(v);
  v = arg(sizeof(struct failing));
  ((struct failing *)Arg_val(v))->code = Int_val(v_code);
  CAMLreturn(v);
}

value rig_metal_test_failing_c_call(value unit) {
  (void)unit;
  return caml_copy_nativeint((intnat)failing);
}

#ifdef __APPLE__

#import <Metal/Metal.h>
#import <objc/runtime.h>

#define Object_val(v) ((id)(intptr_t)Nativeint_val(v))

/* A dispatch of [pipeline] over [groups] threadgroups of [threads] threads,
   with [buffer] at [offset] as kernel buffer 0, then [splits] splits, each
   writing its times at [times] and dispatching again. */
struct dispatch {
  id<MTLComputePipelineState> pipeline;
  id<MTLBuffer> buffer;
  uint64_t offset, groups, threads, splits;
  int (*split)(void *queue, uint64_t *start, uint64_t *end);
  uint64_t *times;
};

static void encode(id<MTLComputeCommandEncoder> e, struct dispatch *a) {
  [e setComputePipelineState:a->pipeline];
  [e setBuffer:a->buffer offset:a->offset atIndex:0];
  [e dispatchThreadgroups:MTLSizeMake(a->groups, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(a->threads, 1, 1)];
}

static int dispatch(void *queue, void *arg, uint64_t v) {
  (void)v;
  struct dispatch *a = arg;
  encode(*(id *)queue, a);
  for (uint64_t k = 0; k < a->splits; k++) {
    int rc = a->split(queue, a->times ? &a->times[2 * k] : NULL,
                      a->times ? &a->times[2 * k + 1] : NULL);
    if (rc != 0) return rc;
    encode(*(id *)queue, a);
  }
  return 0;
}

value rig_metal_test_dispatch(value v_pipeline, value v_buffer,
                                 value v_offset, value v_groups,
                                 value v_threads) {
  CAMLparam5(v_pipeline, v_buffer, v_offset, v_groups, v_threads);
  CAMLlocal1(v);
  v = arg(sizeof(struct dispatch));
  struct dispatch *a = Arg_val(v);
  a->pipeline = Object_val(v_pipeline);
  a->buffer = Object_val(v_buffer);
  a->offset = (uint64_t)Long_val(v_offset);
  a->groups = (uint64_t)Long_val(v_groups);
  a->threads = (uint64_t)Long_val(v_threads);
  CAMLreturn(v);
}

/* Makes the dispatch [v_arg] split [v_k] times through [v_split], writing
   the times at [v_times] unless it is 0. */
value rig_metal_test_split(value v_arg, value v_split, value v_k,
                              value v_times) {
  struct dispatch *a = Arg_val(v_arg);
  a->split = Ptr_val(v_split);
  a->splits = (uint64_t)Long_val(v_k);
  a->times = Addr_val(v_times);
  return Val_unit;
}

value rig_metal_test_dispatch_c_call(value unit) {
  (void)unit;
  return caml_copy_nativeint((intnat)dispatch);
}

/* The [n] commands of an indirect command buffer. */
struct execute {
  id<MTLIndirectCommandBuffer> icb;
  uint64_t n;
};

static int execute(void *queue, void *arg, uint64_t v) {
  (void)v;
  struct execute *a = arg;
  [*(id *)queue executeCommandsInBuffer:a->icb withRange:NSMakeRange(0, a->n)];
  return 0;
}

value rig_metal_test_execute(value v_icb, value v_n) {
  CAMLparam2(v_icb, v_n);
  CAMLlocal1(v);
  v = arg(sizeof(struct execute));
  struct execute *a = Arg_val(v);
  a->icb = Object_val(v_icb);
  a->n = (uint64_t)Long_val(v_n);
  CAMLreturn(v);
}

value rig_metal_test_execute_c_call(value unit) {
  (void)unit;
  return caml_copy_nativeint((intnat)execute);
}

/* [(arg, slot)]: a C call's argument of [n] bytes whose first field is the
   address of [slot], a zeroed [id] in C memory. */
static value slotted(size_t n) {
  CAMLparam0();
  CAMLlocal3(v, slot, r);
  id *p = calloc(1, sizeof(id));
  if (p == NULL) caml_raise_out_of_memory();
  v = arg(n);
  *(id **)Arg_val(v) = p;
  slot = caml_copy_nativeint((intnat)p);
  r = caml_alloc_tuple(2);
  Store_field(r, 0, v);
  Store_field(r, 1, slot);
  CAMLreturn(r);
}

/* A C call that encodes nothing and stores, at [*slot], a weak reference to
   its command buffer, which [buffer] (Rig_metal.command_buffer) answers.
   The slot is C memory never freed, since the runtime clears it when the
   command buffer goes. */
struct watching {
  id *slot;
  void *(*buffer)(void *queue);
};

static int watching(void *queue, void *arg, uint64_t v) {
  (void)v;
  struct watching *a = arg;
  objc_storeWeak(a->slot, (id)a->buffer(queue));
  return 0;
}

/* [(arg, slot)], [v_buffer] the address of Rig_metal.command_buffer. */
value rig_metal_test_watching(value v_buffer) {
  void *(*buffer)(void *) = Ptr_val(v_buffer);
  value r = slotted(sizeof(struct watching));
  ((struct watching *)Arg_val(Field(r, 0)))->buffer = buffer;
  return r;
}

value rig_metal_test_watching_c_call(value unit) {
  (void)unit;
  return caml_copy_nativeint((intnat)watching);
}

/* A C call that encodes nothing and keeps its encoder at [*slot], retained,
   so that no later object takes its address until the test gives it back.
   Two such C calls keep one encoder iff they ran in one command buffer. */
struct marking {
  id *slot;
};

static int marking(void *queue, void *arg, uint64_t v) {
  (void)v;
  id *slot = ((struct marking *)arg)->slot;
  [*slot release];
  *slot = [*(id *)queue retain];
  return 0;
}

/* [(arg, slot)]. */
value rig_metal_test_marking(value unit) {
  (void)unit;
  return slotted(sizeof(struct marking));
}

value rig_metal_test_marking_c_call(value unit) {
  (void)unit;
  return caml_copy_nativeint((intnat)marking);
}

/* The address of the encoder [v_slot] keeps, 0 before its C call ran. */
value rig_metal_test_marked(value v_slot) {
  return caml_copy_nativeint((intnat) * (id *)Ptr_val(v_slot));
}

/* Gives back the encoder [v_slot] keeps, and the slot. */
value rig_metal_test_unmark(value v_slot) {
  id *slot = Ptr_val(v_slot);
  [*slot release];
  free(slot);
  return Val_unit;
}

/* Sets the sizes of the indirect compute command [v_command]. */
value rig_metal_test_resize(value v_command, value v_groups,
                               value v_threads) {
  id<MTLIndirectComputeCommand> c = Object_val(v_command);
  [c concurrentDispatchThreadgroups:MTLSizeMake(Long_val(v_groups), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(Long_val(v_threads), 1, 1)];
  return Val_unit;
}

/* Objects */

/* A weak reference to [v_object], in C memory never freed. */
value rig_metal_test_weak(value v_object) {
  id *slot = calloc(1, sizeof(id));
  if (slot == NULL) caml_raise_out_of_memory();
  objc_storeWeak(slot, Object_val(v_object));
  return caml_copy_nativeint((intnat)slot);
}

value rig_metal_test_alive(value v_weak) {
  BOOL alive;
  @autoreleasepool {
    alive = objc_loadWeak(Ptr_val(v_weak)) != nil;
  }
  return Val_bool(alive);
}

/* The host clock of Metal's times, in nanoseconds. */
value rig_metal_test_uptime(value unit) {
  (void)unit;
  return Val_long((intnat)clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
}

#else

CAMLnoret static void no_metal(void) {
  caml_invalid_argument("Rig_metal_support: Metal exists on macOS only");
}

value rig_metal_test_dispatch(value a, value b, value c, value d, value e) {
  (void)a, (void)b, (void)c, (void)d, (void)e, no_metal();
}
value rig_metal_test_split(value a, value b, value c, value d) {
  (void)a, (void)b, (void)c, (void)d, no_metal();
}
value rig_metal_test_dispatch_c_call(value a) { (void)a, no_metal(); }
value rig_metal_test_execute(value a, value b) {
  (void)a, (void)b, no_metal();
}
value rig_metal_test_execute_c_call(value a) { (void)a, no_metal(); }
value rig_metal_test_watching(value a) { (void)a, no_metal(); }
value rig_metal_test_watching_c_call(value a) { (void)a, no_metal(); }
value rig_metal_test_resize(value a, value b, value c) {
  (void)a, (void)b, (void)c, no_metal();
}
value rig_metal_test_weak(value a) { (void)a, no_metal(); }
value rig_metal_test_alive(value a) { (void)a, no_metal(); }
value rig_metal_test_marking(value a) { (void)a, no_metal(); }
value rig_metal_test_marking_c_call(value a) { (void)a, no_metal(); }
value rig_metal_test_marked(value a) { (void)a, no_metal(); }
value rig_metal_test_unmark(value a) { (void)a, no_metal(); }
value rig_metal_test_uptime(value a) { (void)a, no_metal(); }

#endif

/* Whether this Mac is a virtual machine. */
#ifdef __APPLE__
#include <sys/sysctl.h>

value rig_metal_test_virtual(value unit) {
  (void)unit;
  int vm = 0;
  size_t n = sizeof vm;
  if (sysctlbyname("kern.hv_vmm_present", &vm, &n, NULL, 0) != 0) vm = 0;
  return Val_bool(vm);
}
#else
value rig_metal_test_virtual(value unit) {
  (void)unit;
  return Val_false;
}
#endif
