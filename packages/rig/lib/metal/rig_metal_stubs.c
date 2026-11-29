/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Opening, memory, images, indirect command buffers and the OCaml side of
   the timeline. Objective-C objects cross to OCaml as retained pointers in
   nativeints, pipelines in ints. A stub that waits or compiles releases the
   runtime without running pending signals, which run at the caller's next
   poll point; the others hold it, since none blocks. Off macOS no device
   opens, and the stubs that serve an open device are never called. */

#define _GNU_SOURCE

#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CAML_NAME_SPACE
#include <caml/alloc.h>
#include <caml/custom.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>
#include <caml/signals.h>

#include "rig_metal.h"

/* Why open fails, as rig_metal.ml reads it from a negative address. */
enum {
  not_macos = 1,
  no_device,
  before_15,
  no_family,
  no_residency,
  no_queue,
  no_fence,
  no_set,
  no_memory
};

#ifdef __APPLE__

#include <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/file.h>
#include <sys/stat.h>

#include "rig_metal_stubs.h"

/* Metal reads a constant's value from the first bytes of its word, and the
   image's words are little-endian. */
_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
               "rig_metal reads little-endian words in place");

#define Device_val(v) ((struct rig_metal *)Long_val(v))
#define Run_val(v) (Device_val(v)->run)
#define Object_val(v) ((id)(intptr_t)Nativeint_val(v))

static value object(id o) { return caml_copy_nativeint((intnat)o); }

_Atomic intptr_t rig_metal_pipelines, rig_metal_buffers, rig_metal_runs;

static value triple(value a, value b, value c) {
  CAMLparam3(a, b, c);
  CAMLlocal1(v);
  v = caml_alloc_tuple(3);
  Store_field(v, 0, a);
  Store_field(v, 1, b);
  Store_field(v, 2, c);
  CAMLreturn(v);
}

/* The shader cache */

/* Metal keeps the code it compiles in a shader cache on disk, by default
   <user cache>/<bundle id>/com.apple.metal for a process with a bundle and
   <user cache>/com.apple.metal for every process without one. A process's
   first compile opens the cache, hit or miss, and locks files of it with
   flock until the process exits; a first compile in another process that
   meets a held data file waits until no process holds it. So that no
   compile waits on another process, [own_cache] gives the process, at its
   first count or open, a directory that no other live process uses:
   <base>/<k>, for the least k whose <base>/<k>.lock it locks without
   waiting, where <base> is rig.metal beside Metal's own directory, as in
   <user cache>/<bundle id>/rig.metal/0. It is a sibling of Metal's
   directory, outside it, since how Metal cleans that directory is
   unknown.

   The lock's descriptor stays open for the life of the process, and an
   exec keeps it, as it keeps Metal's: on macOS 26.3.1, lsof of a
   /bin/sleep that a process started after its first compile, by
   posix_spawn or by fork and exec, lists the process's descriptors on
   functions.data and functions.list. Such a program holds Metal's locks
   on <base>/<k> while it lives, so it holds the directory's lock as long,
   and no later process takes the directory meanwhile. The lock goes when
   the last process that holds it ends, a crash included, and a later
   process takes the directory with what it holds.

   Metal.framework exports MTLGetShaderCachePath and MTLSetShaderCachePath,
   which no header declares; the signatures are DXMT's
   (src/winemetal/unix/cache.c). The setter moves the whole cache of the
   process when called before Metal has made a device in it, and the getter
   then answers the setter's argument. Called later, the setter changes
   nothing and the getter answers Metal's directory. The getter's first
   answer fixes the directory too, so [own_cache] finds <base> from the
   user cache and the bundle, as Metal does, and asks the getter only after
   the setter. Where a symbol is missing, a step fails, or the getter
   answers another directory, the process keeps Metal's cache and the call
   that asked goes on.

   A child of fork made before [own_cache] ran takes a directory of its own
   at its first count or open. One made after it inherits the once, Metal's
   directory and the lock's descriptor. flock's lock belongs to the open
   file, which both processes then hold, so no third process takes the
   directory while either lives. A device the child opens is its own (Rig's
   stops and forks), but Metal moves no cache once it has made a device,
   which the parent did, so the child compiles in its parent's directory
   and a first compile of one may wait on another. A program started by
   exec that opens Metal through rig takes a directory of its own: the lock
   it inherits is on another open file than the one it opens, so flock
   refuses it the directory it inherited. */

typedef NSString *(*cache_getter)(void);
typedef void (*cache_setter)(NSString *);

static cache_getter getter(void) {
  return (cache_getter)dlsym(RTLD_DEFAULT, "MTLGetShaderCachePath");
}

/* The descriptor of <base>/<k>.lock, holding its lock, for the least [k]
   whose lock no other process holds, with [*k] set; or -1 if a lock file
   cannot be opened or flock refuses it for another reason. */
static int take_slot(NSString *base, int *k) {
  for (int i = 0;; i++) {
    NSString *path = [base stringByAppendingFormat:@"/%d.lock", i];
    int fd = open(path.fileSystemRepresentation, O_RDWR | O_CREAT, 0644);
    if (fd < 0) return -1;
    if (flock(fd, LOCK_EX | LOCK_NB) == 0) {
      *k = i;
      return fd;
    }
    int held = errno == EWOULDBLOCK;
    close(fd);
    if (!held) return -1;
  }
}

/* <user cache>/<bundle id>/rig.metal for a process with a bundle, else
   <user cache>/rig.metal; nil if the system gives no user cache. */
static NSString *cache_base(void) {
  char dir[PATH_MAX];
  size_t n = confstr(_CS_DARWIN_USER_CACHE_DIR, dir, sizeof dir);
  if (n == 0 || n > sizeof dir) return nil;
  NSString *base = [NSString stringWithUTF8String:dir];
  NSString *bundle = NSBundle.mainBundle.bundleIdentifier;
  if (bundle.length > 0) base = [base stringByAppendingPathComponent:bundle];
  return [base stringByAppendingPathComponent:@"rig.metal"];
}

static void own_cache(void) {
  cache_getter get = getter();
  cache_setter set = (cache_setter)dlsym(RTLD_DEFAULT, "MTLSetShaderCachePath");
  NSString *base = cache_base();
  if (get == NULL || set == NULL || base == nil) return;
  if (![NSFileManager.defaultManager createDirectoryAtPath:base
                               withIntermediateDirectories:YES
                                                attributes:nil
                                                     error:NULL])
    return;
  int k, fd = take_slot(base, &k);
  if (fd < 0) return;
  NSString *dir = [base stringByAppendingFormat:@"/%d", k];
  if (mkdir(dir.fileSystemRepresentation, 0755) != 0 && errno != EEXIST) {
    close(fd);
    return;
  }
  set(dir);
  if (![get() isEqualToString:dir]) close(fd);
}

/* [own_cache], once in the process: the first count or open runs it, and
   one in another domain meanwhile waits until it has run. */
static void own_cache_once(void) {
  static dispatch_once_t once;
  dispatch_once(&once, ^{
    @autoreleasepool {
      own_cache();
    }
  });
}

/* The directory Metal keeps the process's code in, as its getter answers,
   or "" without the getter, for rig's tests. */
value caml_rig_metal_shader_cache(value unit) {
  (void)unit;
  cache_getter get = getter();
  @autoreleasepool {
    NSString *dir = get == NULL ? nil : get();
    return caml_copy_string(dir == nil ? "" : dir.UTF8String);
  }
}

value caml_rig_metal_count(value unit) {
  (void)unit;
  own_cache_once();
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  [device release];
  return Val_int(device != nil);
}

/* The highest Apple GPU family [device] supports (1 to 10), else 0 for
   the Mac2 family, else -1. */
static int family(id<MTLDevice> device) {
  for (int f = 10; f >= 1; f--)
    if ([device supportsFamily:(MTLGPUFamily)(MTLGPUFamilyApple1 + f - 1)])
      return f;
  return [device supportsFamily:MTLGPUFamilyMac2] ? 0 : -1;
}

/* The first Apple family with residency sets, by the Metal feature set
   tables' "Residency sets" row, which lists no Mac family. On a GPU without
   them newResidencySetWithDescriptor answers nil, but under Metal's API
   validation it aborts the process instead ("device does not support
   residency sets"), so open asks the family first. */
static const int residency_family = 6;

static const struct rig_driver driver = {
    rig_metal_room, rig_metal_submit, rig_metal_commit, NULL, NULL,
    rig_metal_trim};

/* A device whose word is the 8 bytes at [word], its values starting after
   theirs. */
static intnat open_device(_Atomic uint64_t *word) API_AVAILABLE(macos(15.0)) {
  own_cache_once();
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  if (device == nil) return -no_device;
  int f = family(device);
  if (f < 0 || (f > 0 && f < residency_family)) {
    [device release];
    return f < 0 ? -no_family : -no_residency;
  }
  struct rig_metal *d = calloc(1, sizeof *d);
  struct rig_metal_run *r = calloc(1, sizeof *r);
  if (d == NULL || r == NULL) {
    free(d), free(r);
    [device release];
    return -no_memory;
  }
  MTLResidencySetDescriptor *desc = [[MTLResidencySetDescriptor alloc] init];
  d->driver = &driver;
  r->device = device;
  r->longest = (uint64_t)device.maxBufferLength;
  r->queue = [device newCommandQueueWithMaxCommandBufferCount:ring_slots];
  r->fence = [device newFence];
  r->set = [device newResidencySetWithDescriptor:desc error:NULL];
  [desc release];
  int missing = !r->queue   ? no_queue
                : !r->fence ? no_fence
                : !r->set   ? no_set
                            : 0;
  if (missing) {
    [r->queue release], [r->fence release], [r->set release];
    [device release], free(r), free(d);
    return -missing;
  }
  [r->queue addResidencySet:r->set];
  pthread_mutex_init(&r->set_mutex, NULL);
  pthread_mutex_init(&r->open_mutex, NULL);
  pthread_mutex_init(&r->grown_mutex, NULL);
  r->open = (struct rig_metal_queue){nil, nil, -1, r};
  d->at = (uint64_t *)word;
  r->last = atomic_load_explicit(word, memory_order_acquire);
  rig_metal_ring_init(&r->ring, r->slots, ring_slots, d->at);
  r->holds = 1;
  atomic_fetch_add(&rig_metal_runs, 1);
  d->run = r;
  return (intnat)d;
}

void rig_metal_hold(struct rig_metal_run *r) {
  atomic_fetch_add_explicit(&r->holds, 1, memory_order_relaxed);
}

/* The last release frees [r]: no handler and no call of rig's uses it
   then. */
void rig_metal_release(struct rig_metal_run *r) {
  if (atomic_fetch_sub_explicit(&r->holds, 1, memory_order_acq_rel) != 1)
    return;
  [r->queue release], [r->fence release], [r->set release];
  [r->arena release], [r->grown release];
  pthread_mutex_destroy(&r->grown_mutex);
  [r->device release];
  pthread_mutex_destroy(&r->set_mutex);
  pthread_mutex_destroy(&r->open_mutex);
  rig_metal_ring_end(&r->ring);
  free(r);
  atomic_fetch_sub(&rig_metal_runs, 1);
}

/* Makes the arena the submission whose room answered RIG_GROW on this
   thread needs, for the next room to install: the least power of two from
   ARENA_MIN bytes that holds twice its parameters, at most the device's
   longest buffer. Growths of other submissions run beside it, so the
   arena handed to room is the largest one made, as NV's rings are
   (caml_rig_nv_hand): a growth that finds one as large made makes none,
   and one that makes a smaller one gives it back. The handed arena is read
   under [grown_mutex], since room installs and may release it meanwhile.
   The launches' parameters in it start on ARENA_ALIGN, which Apple does
   not document for a buffer's first byte, so an arena Metal places off it
   is given back. 0, the bytes Metal made no buffer of, or the negated
   address, GPU or host, of an arena placed off ARENA_ALIGN. */
value caml_rig_metal_grow(value v_d) {
  struct rig_metal_run *r = Run_val(v_d);
  uint64_t n = ARENA_MIN;
  while (n < 2 * rig_metal_asked) n *= 2;
  if (n > r->longest) n = r->longest;
  pthread_mutex_lock(&r->grown_mutex);
  int held = r->grown != nil && r->grown.length >= n;
  pthread_mutex_unlock(&r->grown_mutex);
  if (held) return Val_long(0);
  id<MTLBuffer> b =
      [r->device newBufferWithLength:n
                             options:MTLResourceStorageModeShared |
                                     MTLResourceHazardTrackingModeUntracked];
  if (b == nil) return Val_long((intnat)n);
  uint64_t at = b.gpuAddress, host = (uint64_t)(uintptr_t)b.contents;
  uint64_t off = 0;
  if (at % ARENA_ALIGN != 0) off = at;
  else if (host % ARENA_ALIGN != 0) off = host;
  if (off != 0) {
    [b release];
    return Val_long(-(intnat)off);
  }
  pthread_mutex_lock(&r->grown_mutex);
  id<MTLBuffer> lost = b;
  if (r->grown == nil || r->grown.length < n) {
    lost = r->grown;
    r->grown = b;
  }
  pthread_mutex_unlock(&r->grown_mutex);
  [lost release];
  return Val_long(0);
}

value caml_rig_metal_open(value v_word) {
  _Atomic uint64_t *word = (_Atomic uint64_t *)Nativeint_val(v_word);
  intnat d = -before_15;
  @autoreleasepool {
    if (@available(macOS 15, *)) d = open_device(word);
  }
  return Val_long(d);
}

/* Where [b] lies, a Rig_edge.location: [{ address = Some (b's GPU
   address); host = Some (b's host address); handle = b }]. */
static value location(id<MTLBuffer> b) {
  CAMLparam0();
  CAMLlocal3(address, host, handle);
  address = caml_alloc_some(Val_long((intnat)b.gpuAddress));
  host = caml_alloc_some(Val_long((intnat)b.contents));
  handle = object(b);
  CAMLreturn(triple(address, host, handle));
}

/* The GPU's cores, as the device's IORegistry entry states them in its
   "gpu-core-count", or 0 where it states none: no entry, no such property,
   or one that is not an integer of at least 1. Metal names the entry by
   the device's registryID. Only the entry's own property is read, since a
   parent's describes another object. MACH_PORT_NULL is IOKit's default
   main port. */
static intnat registry_cores(id<MTLDevice> device) {
  CFMutableDictionaryRef match = IORegistryEntryIDMatching(device.registryID);
  if (match == NULL) return 0;
  /* The lookup consumes [match]. */
  io_service_t entry = IOServiceGetMatchingService(MACH_PORT_NULL, match);
  if (entry == IO_OBJECT_NULL) return 0;
  CFTypeRef p = IORegistryEntryCreateCFProperty(
      entry, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
  IOObjectRelease(entry);
  if (p == NULL) return 0;
  int64_t n = 0;
  /* CFNumberGetValue is false for a value the type holds only roughly. */
  int exact = CFGetTypeID(p) == CFNumberGetTypeID() &&
              CFNumberGetValue((CFNumberRef)p, kCFNumberSInt64Type, &n);
  CFRelease(p);
  return exact && n >= 1 && n <= Max_long ? (intnat)n : 0;
}

/* The device's family, budget and cores (0 for none). */
value caml_rig_metal_facts(value v_d) {
  CAMLparam1(v_d);
  CAMLlocal1(v);
  id<MTLDevice> device = Device_val(v_d)->run->device;
  intnat budget = (intnat)device.recommendedMaxWorkingSetSize;
  intnat cores = registry_cores(device);
  v = caml_alloc_tuple(3);
  Store_field(v, 0, Val_int(family(device)));
  Store_field(v, 1, Val_long(budget));
  Store_field(v, 2, Val_long(cores));
  CAMLreturn(v);
}

/* Memory */

/* [Some (location b)], resident from the device's next submission, or
   [None] for nil. */
static value resident(struct rig_metal_run *r, id<MTLBuffer> b) {
  if (b == nil) return Val_none;
  atomic_fetch_add(&rig_metal_buffers, 1);
  /* Apple's documentation of MTLResidencySet's addAllocation, and of
     removeAllocation and commit in the free, names no exception. One Metal
     raises anyway reaches no handler on its way to OCaml and aborts the
     process. */
  pthread_mutex_lock(&r->set_mutex);
  [r->set addAllocation:b];
  r->changed = 1;
  pthread_mutex_unlock(&r->set_mutex);
  return caml_alloc_some(location(b));
}

value caml_rig_metal_alloc(value v_d, value v_n) {
  struct rig_metal_run *r = Run_val(v_d);
  return resident(r,
                  [r->device newBufferWithLength:(NSUInteger)Long_val(v_n)
                                         options:MTLResourceStorageModeShared]);
}

/* The pages holding the [v_n] bytes at [v_p], wrapped without a copy. */
value caml_rig_metal_map_host(value v_d, value v_p, value v_n) {
  struct rig_metal_run *r = Run_val(v_d);
  uintptr_t page = (uintptr_t)getpagesize(), p = (uintptr_t)Long_val(v_p);
  uintptr_t first = p & ~(page - 1);
  uintptr_t last = (p + (uintptr_t)Long_val(v_n) + page - 1) & ~(page - 1);
  return resident(
      r, [r->device newBufferWithBytesNoCopy:(void *)first
                                      length:last - first
                                     options:MTLResourceStorageModeShared
                                 deallocator:nil]);
}

/* Takes [v_buffer] out of the residency set at once, then releases it. A
   stopped device's set goes with its run state. The caller excludes the
   stop. */
value caml_rig_metal_free(value v_d, value v_buffer) {
  struct rig_metal_run *r = Run_val(v_d);
  if (r != NULL) {
    pthread_mutex_lock(&r->set_mutex);
    [r->set removeAllocation:Object_val(v_buffer)];
    [r->set commit];
    r->changed = 0;
    pthread_mutex_unlock(&r->set_mutex);
  }
  [Object_val(v_buffer) release];
  atomic_fetch_sub(&rig_metal_buffers, 1);
  return Val_unit;
}

/* Images */

/* The metallib of [v_b]'s bytes from [v_at], which makes no pipeline:
   [("", library, names)], or [(why, 0, [||])] if Metal loads no library of
   them or one of its functions is no compute kernel. Loading compiles
   nothing for the GPU. */
value caml_rig_metal_image(value v_d, value v_b, value v_at) {
  CAMLparam3(v_d, v_b, v_at);
  CAMLlocal3(names, why, lib);
  id<MTLDevice> device = Run_val(v_d)->device;
  size_t at = (size_t)Long_val(v_at);
  dispatch_data_t data =
      dispatch_data_create(String_val(v_b) + at, caml_string_length(v_b) - at,
                           NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
  char text[512] = "";
  @autoreleasepool {
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithData:data error:&error];
    NSArray<NSString *> *fs = library ? library.functionNames : @[];
    if (library == nil)
      snprintf(text, sizeof text, "loading the image: %s",
               error.localizedDescription.UTF8String ?: "no reason given");
    for (NSUInteger i = 0; i < fs.count && text[0] == '\0'; i++) {
      id<MTLFunction> f = [[library newFunctionWithName:fs[i]] autorelease];
      if (f.functionType != MTLFunctionTypeKernel)
        snprintf(text, sizeof text, "the function \"%s\" is no compute kernel",
                 fs[i].UTF8String);
    }
    if (text[0]) {
      [library release];
      library = nil;
      fs = @[];
    }
    names = caml_alloc_tuple(fs.count);
    for (NSUInteger i = 0; i < fs.count; i++)
      Store_field(names, i, caml_copy_string(fs[i].UTF8String));
    lib = object(library);
  }
  dispatch_release(data);
  why = caml_copy_string(text);
  CAMLreturn(triple(why, lib, names));
}

/* The bytes of parameters a function reads, as [reflection] binds them:
   the size of the struct at buffer 0; 0 with no buffer 0; -1 where buffer
   0 is no struct, such as a pointer to words, whose length the function
   does not state. */
static int64_t params_of(MTLComputePipelineReflection *reflection) {
  for (id<MTLBinding> b in reflection.bindings) {
    if (b.index != 0 || b.type != MTLBindingTypeBuffer) continue;
    id<MTLBufferBinding> buffer = (id<MTLBufferBinding>)b;
    MTLPointerType *p = buffer.bufferPointerType;
    if (p == nil || p.elementType != MTLDataTypeStruct) return -1;
    return (int64_t)buffer.bufferDataSize;
  }
  return 0;
}

/* A pipeline Metal builds while its caller goes on. The image's slot holds
   a reference, and the start another, which goes with the build's steps to
   its answer: the start's own refusal, or Metal's handler of the
   specialisation or the pipeline. The last to drop one frees the build,
   with its pipeline. The answer stores the pipeline, retained and counted,
   or the reason, then sets [answered] under [mutex] and wakes every
   waiter: the answer is a level, which no wait consumes. Nothing writes
   the fields after it, so a reader that saw [answered] under [mutex] reads
   them without it. An entry retains the pipeline in an entry of its own,
   which the build's last drop never frees. */
struct build {
  _Atomic int refs;
  pthread_mutex_t mutex;
  pthread_cond_t answer;
  int answered;
  id<MTLComputePipelineState> pipeline;
  int64_t params;
  char why[512];
};

/* Every build Metal has not answered, for [caml_rig_metal_settle]. */
static dispatch_group_t answering(void) {
  static dispatch_group_t group;
  static dispatch_once_t once;
  dispatch_once(&once, ^{ group = dispatch_group_create(); });
  return group;
}

/* The queue that every call of Metal's a build makes runs on, serial as
   the starts on their callers' threads were: the start's calls for the
   function, its constants and its specialisation or pipeline, and a
   specialised function's call for its pipeline, which the specialisation's
   handler queues. Metal may block such a call: the process's first compile
   waits while another live process holds the files of the shader cache it
   opens, which [own_cache] rules out unless Metal kept the process in its
   own cache or the process shares its parent's. On this queue a blocked
   call holds neither the build's caller, which waits for the answer in
   [caml_rig_metal_wait] and so returns to OCaml, nor the image's guard, nor
   a thread of Metal's. It keeps the queue's thread, and every call queued
   later waits behind it. A start runs at its caller's QoS, which dispatch
   carries to the block. */
static dispatch_queue_t starts(void) {
  static dispatch_queue_t queue;
  static dispatch_once_t once;
  dispatch_once(&once, ^{
    queue = dispatch_queue_create("rig_metal.starts", DISPATCH_QUEUE_SERIAL);
  });
  return queue;
}

/* The gate, for rig's tests ([caml_rig_metal_hold]): while it is closed,
   [starts] is suspended, so no step of a build that runs on it reaches
   Metal. A call of Metal's made before the gate closed is not held, and
   its answer arrives. [gate_closed] changes only under [gate_mutex]. */
static pthread_mutex_t gate_mutex = PTHREAD_MUTEX_INITIALIZER;
static int gate_closed;

static void drop(struct build *b) {
  if (atomic_fetch_sub(&b->refs, 1) != 1) return;
  if (b->pipeline != nil) {
    [b->pipeline release];
    atomic_fetch_sub(&rig_metal_pipelines, 1);
  }
  pthread_mutex_destroy(&b->mutex);
  pthread_cond_destroy(&b->answer);
  free(b);
}

/* Stores [b]'s answer, the pipeline [p], retained and counted, with
   [params] bytes of parameters, or for nil the refusal [why], and wakes every
   waiter; then drops the start's reference and leaves [answering]. */
static void answer(struct build *b, id<MTLComputePipelineState> p,
                   int64_t params, const char *why) {
  pthread_mutex_lock(&b->mutex);
  if (p != nil) {
    b->pipeline = [p retain];
    b->params = params;
    atomic_fetch_add(&rig_metal_pipelines, 1);
  } else
    snprintf(b->why, sizeof b->why, "%s", why);
  b->answered = 1;
  pthread_cond_broadcast(&b->answer);
  pthread_mutex_unlock(&b->mutex);
  drop(b);
  dispatch_group_leave(answering());
}

static const char *reason(NSError *error) {
  return error.localizedDescription.UTF8String ?: "no reason given";
}

/* Starts Metal's asynchronous build of [fn]'s pipeline on [device], one an
   indirect command buffer may run too, whose handler answers [b]. It runs
   inside an autorelease pool. */
static void build(id<MTLFunction> fn, id<MTLDevice> device, struct build *b) {
  MTLComputePipelineDescriptor *desc =
      [[[MTLComputePipelineDescriptor alloc] init] autorelease];
  if (desc == nil) {
    answer(b, nil, 0, "the host has no memory for a pipeline descriptor");
    return;
  }
  desc.computeFunction = fn;
  desc.supportIndirectCommandBuffers = YES;
  [device newComputePipelineStateWithDescriptor:desc
                                        options:MTLPipelineOptionBindingInfo
                              completionHandler:^(
                                  id<MTLComputePipelineState> p,
                                  MTLComputePipelineReflection *reflection,
                                  NSError *error) {
                                @autoreleasepool {
                                  if (p != nil)
                                    answer(b, p, params_of(reflection), "");
                                  else
                                    answer(b, nil, 0, reason(error));
                                }
                              }];
}

/* The types a word carries, with their ranges. A signed type, one whose
   range holds negatives, reads the word in two's complement, the others
   unsigned. */
static const struct {
  MTLDataType type;
  int64_t lo, hi;
} carried[] = {
    {MTLDataTypeBool, 0, 1},
    {MTLDataTypeChar, INT8_MIN, INT8_MAX},
    {MTLDataTypeUChar, 0, UINT8_MAX},
    {MTLDataTypeShort, INT16_MIN, INT16_MAX},
    {MTLDataTypeUShort, 0, UINT16_MAX},
    {MTLDataTypeInt, INT32_MIN, INT32_MAX},
    {MTLDataTypeUInt, 0, UINT32_MAX},
};

static const size_t n_carried = sizeof carried / sizeof *carried;

/* The values the [n] words [v] give [fn]'s function constants: 0 if [fn]
   declares none, 1 with [*values] made, or -1 with the refusal in [why].
   Word [k] is constant [k]'s value at the type [fn] declares. A constant
   past the words takes its default, unless it is required: Metal would
   then make a pipeline that stores nothing. A word its type cannot hold is
   refused, since Metal would truncate it, and so is a word for a type the
   words do not carry. */
static int specialise(id<MTLFunction> fn, const uint32_t *v, uint32_t n,
                      MTLFunctionConstantValues **values, char *why,
                      size_t len) {
  NSDictionary<NSString *, MTLFunctionConstant *> *cs =
      fn.functionConstantsDictionary;
  if (cs.count == 0) return 0;
  MTLFunctionConstantValues *vs =
      [[[MTLFunctionConstantValues alloc] init] autorelease];
  if (vs == nil) {
    snprintf(why, len, "the host has no memory for constant values");
    return -1;
  }
  for (MTLFunctionConstant *c in cs.allValues) {
    NSUInteger k = c.index;
    const char *name = c.name.UTF8String;
    if (k >= n && !c.required) continue;
    if (k >= n) {
      snprintf(why, len,
               "its required constant %s (%lu) is past the image's %u %s", name,
               (unsigned long)k, n, n == 1 ? "value" : "values");
      return -1;
    }
    size_t t = 0;
    while (t < n_carried && carried[t].type != c.type) t++;
    if (t == n_carried) {
      snprintf(why, len,
               "its constant %s (%lu) is of a type the image's values do not "
               "carry",
               name, (unsigned long)k);
      return -1;
    }
    int64_t x = carried[t].lo < 0 ? (int64_t)(int32_t)v[k] : (int64_t)v[k];
    if (x < carried[t].lo || x > carried[t].hi) {
      snprintf(why, len,
               "the value %lld lies outside the type of its constant %s (%lu)",
               (long long)x, name, (unsigned long)k);
      return -1;
    }
    [vs setConstantValue:&v[k] type:c.type atIndex:k];
  }
  *values = vs;
  return 1;
}

/* Starts [b], the build of the pipeline of the function [f] of [library],
   specialised by the [n] words [v]: on [starts], since each step is a
   call of Metal's that may wait. A function that declares constants is
   specialised by Metal's asynchronous call, whose handler queues the
   pipeline's build on [starts]; one the words refuse, or of which Metal
   makes no function, is answered with the refusal. It runs inside an
   autorelease pool. */
static void start_build(id<MTLLibrary> library, const char *f,
                        const uint32_t *v, uint32_t n, struct build *b) {
  NSString *name = [NSString stringWithUTF8String:f];
  id<MTLFunction> fn = [[library newFunctionWithName:name] autorelease];
  MTLFunctionConstantValues *values = nil;
  char why[sizeof b->why] = "";
  int k = -1;
  if (fn == nil)
    snprintf(why, sizeof why, "Metal made no function of the name");
  else
    k = specialise(fn, v, n, &values, why, sizeof why);
  if (k < 0)
    answer(b, nil, 0, why);
  else if (k == 0)
    build(fn, library.device, b);
  else
    [library newFunctionWithName:name
                  constantValues:values
               completionHandler:^(id<MTLFunction> g, NSError *error) {
                 if (g == nil) {
                   @autoreleasepool {
                     answer(b, nil, 0, reason(error));
                   }
                   return;
                 }
                 /* The pipeline's build is a call of Metal's that may
                    block, so it goes back on [starts], whatever thread
                    Metal answers on. The blocks retain [library], which
                    an unload may release while Metal specialises or the
                    build waits on [starts], and the queued one retains
                    [g]. */
                 dispatch_async(starts(), ^{
                   @autoreleasepool {
                     build(g, library.device, b);
                   }
                 });
               }];
}

/* Queues the start of the build of the pipeline of the function [v_f] of
   the library [v_lib], specialised by the little-endian 32-bit words of
   [v_values], on [starts], and returns: the caller makes none of Metal's
   calls, and waits for the answer only in [caml_rig_metal_wait]. The block
   retains [library], which an unload may release before the start runs.
   The result is the build as an int, or 0, having queued nothing, if the
   host has no memory for it. It allocates nothing on the OCaml heap and
   waits for nothing, so it holds the runtime. */
value caml_rig_metal_start(value v_lib, value v_f, value v_values) {
  id<MTLLibrary> library = Object_val(v_lib);
  uint32_t n = (uint32_t)(caml_string_length(v_values) / 4);
  char *f = strdup(String_val(v_f));
  uint32_t *v = n > 0 ? malloc(4 * (size_t)n) : NULL;
  struct build *b = calloc(1, sizeof *b);
  if (f == NULL || b == NULL || (n > 0 && v == NULL)) {
    free(f), free(v), free(b);
    return Val_long(0);
  }
  if (n > 0) memcpy(v, String_val(v_values), 4 * (size_t)n);
  atomic_init(&b->refs, 2);
  pthread_mutex_init(&b->mutex, NULL);
  pthread_cond_init(&b->answer, NULL);
  dispatch_group_enter(answering());
  dispatch_async(starts(), ^{
    @autoreleasepool {
      start_build(library, f, v, n, b);
    }
    free(f), free(v);
  });
  return Val_long((intnat)b);
}

static const uint64_t ns_per_ms = 1000000, ns_per_s = 1000000000;

/* Whether Metal answered the build [v_b], waiting with the runtime released
   until it did or [v_ms] milliseconds passed. The wait follows the
   monotonic clock, so a step of the wall clock neither lengthens nor cuts
   it. The caller's slot keeps the build alive across it. */
value caml_rig_metal_wait(value v_b, value v_ms) {
  struct build *b = (struct build *)Long_val(v_b);
  uint64_t ms = (uint64_t)Long_val(v_ms);
  uint64_t until = clock_gettime_nsec_np(CLOCK_MONOTONIC) + ms * ns_per_ms;
  caml_enter_blocking_section_no_pending();
  pthread_mutex_lock(&b->mutex);
  while (!b->answered) {
    uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    if (now >= until) break;
    uint64_t left = until - now;
    struct timespec t = {(time_t)(left / ns_per_s), (long)(left % ns_per_s)};
    pthread_cond_timedwait_relative_np(&b->answer, &b->mutex, &t);
  }
  int answered = b->answered;
  pthread_mutex_unlock(&b->mutex);
  caml_leave_blocking_section();
  return Val_bool(answered);
}

/* The entry of the build [v_b], as an int, the address of its C state, with
   the build's pipeline retained, or 0 for no build ([v_b] 0) or one Metal
   has not answered. The build keeps its own, so a take again after an
   exception that released the entry finds the pipeline. Raises [Failure]
   with Metal's reason if Metal made no pipeline, and [Out_of_memory] if the
   host has none for the entry; either way the build stays as it was. A
   threadgroup holds at most the pipeline's [maxTotalThreadsPerThreadgroup]
   threads, and at most the device's along each axis: their least bounds
   both. */
value caml_rig_metal_take(value v_b) {
  struct build *b = (struct build *)Long_val(v_b);
  if (b == NULL) return Val_long(0);
  pthread_mutex_lock(&b->mutex);
  int answered = b->answered;
  pthread_mutex_unlock(&b->mutex);
  if (!answered) return Val_long(0);
  id<MTLComputePipelineState> p = b->pipeline;
  if (p == nil) caml_failwith(b->why);
  struct rig_metal_entry *e = calloc(1, sizeof *e);
  if (e == NULL) caml_raise_out_of_memory();
  e->pipeline = [p retain];
  e->params = b->params;
  MTLSize axes = p.device.maxThreadsPerThreadgroup;
  NSUInteger n = p.maxTotalThreadsPerThreadgroup;
  n = MIN(n, MIN(axes.width, MIN(axes.height, axes.depth)));
  e->threads = (uint32_t)n;
  e->shared = (uint32_t)(p.device.maxThreadgroupMemoryLength -
                         p.staticThreadgroupMemoryLength);
  return Val_long((intnat)e);
}

/* Waits, with the runtime released, until Metal answered every build the
   process started, for rig's tests. */
value caml_rig_metal_settle(value unit) {
  (void)unit;
  dispatch_group_t group = answering();
  caml_enter_blocking_section_no_pending();
  dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
  caml_leave_blocking_section();
  return Val_unit;
}

/* Closes the gate if [v_held], else opens it, for rig's tests. Closing
   suspends [starts] and opening resumes it, only on a change, so the
   suspensions stay balanced. */
value caml_rig_metal_hold(value v_held) {
  int closing = Bool_val(v_held);
  pthread_mutex_lock(&gate_mutex);
  if (closing && !gate_closed) dispatch_suspend(starts());
  if (!closing && gate_closed) dispatch_resume(starts());
  gate_closed = closing;
  pthread_mutex_unlock(&gate_mutex);
  return Val_unit;
}

/* An entry, as the int [caml_rig_metal_take] answered: its pipeline, as an
   int, and its most threads per threadgroup. */
value caml_rig_metal_entry_code(value v_e) {
  struct rig_metal_entry *e = (struct rig_metal_entry *)Long_val(v_e);
  return Val_long((intnat)e->pipeline);
}

value caml_rig_metal_entry_threads(value v_e) {
  struct rig_metal_entry *e = (struct rig_metal_entry *)Long_val(v_e);
  return Val_long(e->threads);
}

/* An entry's bytes of parameters, or -1. */
value caml_rig_metal_entry_params(value v_e) {
  struct rig_metal_entry *e = (struct rig_metal_entry *)Long_val(v_e);
  return Val_long((intnat)e->params);
}

/* Releases the entry [e] and its hold of its build's pipeline, which the
   build counts. */
static void free_entry(struct rig_metal_entry *e) {
  [e->pipeline release];
  free(e);
}

value caml_rig_metal_release(value v_e) {
  free_entry((struct rig_metal_entry *)Long_val(v_e));
  return Val_unit;
}

/* Releases each entry of the array [v_entries] whose code is not 0, those an
   [entry] made, drops each build of the array [v_builds] that is not 0,
   those a [prepare] started, then releases the library [v_library]: an
   image's unload, in one call that allocates nothing and waits for nothing.
   A build not answered yet is freed by its answer, which its start's
   refusal or Metal's handler gives. */
value caml_rig_metal_unload(value v_entries, value v_builds,
                            value v_library) {
  for (mlsize_t k = 0; k < Wosize_val(v_entries); k++) {
    value v_e = Field(v_entries, k);
    if (Long_val(Field(v_e, 0)) == 0) continue;
    free_entry((struct rig_metal_entry *)Nativeint_val(Field(v_e, 1)));
  }
  for (mlsize_t k = 0; k < Wosize_val(v_builds); k++) {
    intnat b = Long_val(Field(v_builds, k));
    if (b != 0) drop((struct build *)b);
  }
  [Object_val(v_library) release];
  return Val_unit;
}

/* Indirect command buffers */

/* What an indirect command buffer's release frees: the buffer, its
   commands and the pipelines they hold, one per command. */
struct icb {
  id<MTLIndirectCommandBuffer> icb;
  pid_t process; /* the process that made it: a forked child calls no Metal */
  int n;
  id commands[];
};

static void free_icb(struct icb *b) {
  if (getpid() != b->process) return;
  for (int i = 0; i < 2 * b->n; i++) [b->commands[i] release];
  [b->icb release];
  free(b);
}

/* An indirect command buffer of one dispatch per pipeline of [v_pipelines],
   each after the one before, with [v_buffer] as kernel buffer 0; [v_sizes]
   gives each its offset, threadgroups per grid and threads per threadgroup,
   seven words, all checked by the caller. The result is the release, the
   buffer, then each command, or [[||]] if Metal made no buffer. */
value caml_rig_metal_icb(value v_d, value v_buffer, value v_pipelines,
                            value v_sizes) {
  CAMLparam4(v_d, v_buffer, v_pipelines, v_sizes);
  CAMLlocal2(objects, v);
  struct rig_metal_run *r = Run_val(v_d);
  id<MTLBuffer> args = Object_val(v_buffer);
  int n = (int)Wosize_val(v_pipelines);
  /* Allocate every OCaml result before acquiring native objects. */
  objects = caml_alloc_tuple(2 + (mlsize_t)n);
  for (mlsize_t i = 0; i < 2 + (mlsize_t)n; i++) {
    v = caml_copy_nativeint(0);
    Store_field(objects, i, v);
  }
  struct icb *b = calloc(1, sizeof *b + 2 * n * sizeof(id));
  if (b == NULL) caml_raise_out_of_memory();
  b->process = getpid();
  MTLIndirectCommandBufferDescriptor *desc =
      [[MTLIndirectCommandBufferDescriptor alloc] init];
  desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
  desc.inheritBuffers = NO;
  desc.inheritPipelineState = NO;
  desc.maxKernelBufferBindCount = 1;
  b->icb = [r->device newIndirectCommandBufferWithDescriptor:desc
                                             maxCommandCount:n > 0 ? n : 1
                                                     options:0];
  [desc release];
  if (b->icb == nil) {
    free(b);
    CAMLreturn(Atom(0));
  }
  b->n = n;
  /* Metal returns each command autoreleased: without a pool of its own,
     the calling thread's would keep it until the thread ends. */
  @autoreleasepool {
    for (int i = 0; i < n; i++) {
      id<MTLIndirectComputeCommand> c =
          [[b->icb indirectComputeCommandAtIndex:(NSUInteger)i] retain];
      id<MTLComputePipelineState> p =
          [(id)Long_val(Field(v_pipelines, i)) retain];
      intnat w[7];
      for (int k = 0; k < 7; k++) w[k] = Long_val(Field(v_sizes, 7 * i + k));
      [c setComputePipelineState:p];
      [c setKernelBuffer:args offset:(NSUInteger)w[0] atIndex:0];
      [c setBarrier];
      [c concurrentDispatchThreadgroups:MTLSizeMake(w[1], w[2], w[3])
                  threadsPerThreadgroup:MTLSizeMake(w[4], w[5], w[6])];
      b->commands[2 * i] = c;
      b->commands[2 * i + 1] = p;
    }
  }
  Nativeint_val(Field(objects, 0)) = (intnat)b;
  Nativeint_val(Field(objects, 1)) = (intnat)b->icb;
  for (int i = 0; i < n; i++)
    Nativeint_val(Field(objects, 2 + i)) = (intnat)b->commands[2 * i];
  CAMLreturn(objects);
}

value caml_rig_metal_icb_release(value v_icb) {
  free_icb((struct icb *)Nativeint_val(v_icb));
  return Val_unit;
}

/* The timeline */

intnat caml_rig_metal_signaled(intnat d) {
  return (intnat)__atomic_load_n(((struct rig_metal *)d)->at,
                                 __ATOMIC_ACQUIRE);
}

/* 0 once the word differs from [v_seen] or [v_ms] passed, 1 if a
   submission failed. Raises [Invalid_argument] once the device stopped. */
value caml_rig_metal_sleep(value v_d, value v_seen, value v_ms) {
  struct rig_metal_run *r = Run_val(v_d);
  if (r == NULL) caml_invalid_argument("Rig_metal.sleep: the device stopped");
  uint64_t seen = (uint64_t)Long_val(v_seen);
  int ms = Int_val(v_ms);
  caml_enter_blocking_section_no_pending();
  const char *why = rig_metal_ring_sleep(&r->ring, seen, ms);
  caml_leave_blocking_section();
  return Val_int(why != NULL);
}

/* The device's first failure. Raises [Invalid_argument] once the device
   stopped. */
value caml_rig_metal_failure(value v_d) {
  struct rig_metal_run *r = Run_val(v_d);
  if (r == NULL)
    caml_invalid_argument("Rig_metal.failure: the device stopped");
  const char *why = rig_metal_ring_failure(&r->ring);
  return caml_copy_string(why ? why : "");
}

/* Stops the device: the word shows its last value once its ring is
   empty. The run state goes with the device's hold: each command buffer
   holds it, and the command queue, until Metal releases the buffer's
   completion handler. */
value caml_rig_metal_stop(value v_d) {
  struct rig_metal *d = Device_val(v_d);
  struct rig_metal_run *r = d->run;
  d->run = NULL;
  rig_metal_drop(r);
  rig_metal_ring_stop(&r->ring, r->last);
  rig_metal_release(r);
  return Val_unit;
}

static int (*const split)(void *, uint64_t *, uint64_t *) = rig_metal_split;
static int (*const hold_fill)(void *, void *, uint64_t) = rig_metal_hold_fill;

/* The command buffer that holds a fill's [queue]'s encoder, for rig's
   tests. */
static void *queue_buffer(void *queue) {
  return (void *)((struct rig_metal_queue *)queue)->buffer;
}

static void *(*const command_buffer)(void *) = queue_buffer;

/* The pipelines and the buffers the process's devices hold, and their run
   states, for rig's tests. */
value caml_rig_metal_pipelines(value unit) {
  (void)unit;
  return Val_long((intnat)atomic_load(&rig_metal_pipelines));
}

value caml_rig_metal_buffers(value unit) {
  (void)unit;
  return Val_long((intnat)atomic_load(&rig_metal_buffers));
}

value caml_rig_metal_runs(value unit) {
  (void)unit;
  return Val_long((intnat)atomic_load(&rig_metal_runs));
}

/* The device's parameter arena, nil for none or once it stopped, for rig's
   tests, which read it while no submit runs. */
value caml_rig_metal_arena(value v_d) {
  struct rig_metal_run *r = Run_val(v_d);
  return object(r == NULL ? nil : r->arena);
}

/* A gate, for rig's tests: a shared event of a device's GPU, nil until
   made, which the custom block holds and its finalizer releases. Work held
   at the gate keeps the event too (rig_metal_hold_fill). */
#define Gate_val(v) (*(id<MTLSharedEvent> *)Data_custom_val(v))

static void gate_finalize(value v) { [Gate_val(v) release]; }

static struct custom_operations gate_ops = {
    "rig.metal.gate",           gate_finalize,
    custom_compare_default,     custom_hash_default,
    custom_serialize_default,   custom_deserialize_default,
    custom_compare_ext_default, custom_fixed_length_default};

value caml_rig_metal_gate(value v_d) {
  CAMLparam1(v_d);
  CAMLlocal1(v);
  v = caml_alloc_custom(&gate_ops, sizeof(id), 0, 1);
  Gate_val(v) = nil;
  struct rig_metal_run *r = Run_val(v_d);
  if (r == NULL) caml_invalid_argument("Rig_metal.gate: the device stopped");
  Gate_val(v) = [r->device newSharedEvent];
  if (Gate_val(v) == nil) caml_failwith("Rig_metal.gate: Metal made no event");
  CAMLreturn(v);
}

value caml_rig_metal_gate_handle(value v_g) { return object(Gate_val(v_g)); }

value caml_rig_metal_open_gate(value v_g) {
  Gate_val(v_g).signaledValue = 1;
  return Val_unit;
}

/* The holds of the device's run state, 0 once it stopped, for rig's tests. */
value caml_rig_metal_holds(value v_d) {
  struct rig_metal_run *r = Run_val(v_d);
  return Val_long(r == NULL ? 0 : atomic_load(&r->holds));
}

#else

value caml_rig_metal_count(value unit) {
  (void)unit;
  return Val_int(0);
}

value caml_rig_metal_shader_cache(value unit) {
  (void)unit;
  return caml_copy_string("");
}

value caml_rig_metal_open(value v_word) {
  (void)v_word;
  return Val_long(-not_macos);
}

/* Unreachable: off macOS no device opens, so nothing reaches a stub that
   serves one. */
CAMLnoret static void no_metal(void) { abort(); }

#define NO_METAL1(f) \
  value f(value a) { (void)a, no_metal(); }
#define NO_METAL2(f) \
  value f(value a, value b) { (void)a, (void)b, no_metal(); }
#define NO_METAL3(f) \
  value f(value a, value b, value c) { (void)a, (void)b, (void)c, no_metal(); }

NO_METAL1(caml_rig_metal_facts)
NO_METAL2(caml_rig_metal_alloc)
NO_METAL3(caml_rig_metal_map_host)
NO_METAL2(caml_rig_metal_free)
NO_METAL1(caml_rig_metal_release)
NO_METAL3(caml_rig_metal_image)
NO_METAL3(caml_rig_metal_start)
NO_METAL2(caml_rig_metal_wait)
NO_METAL1(caml_rig_metal_take)
NO_METAL1(caml_rig_metal_settle)
NO_METAL1(caml_rig_metal_hold)
NO_METAL1(caml_rig_metal_entry_code)
NO_METAL1(caml_rig_metal_entry_threads)
NO_METAL1(caml_rig_metal_entry_params)
NO_METAL3(caml_rig_metal_unload)
NO_METAL1(caml_rig_metal_icb_release)
NO_METAL3(caml_rig_metal_sleep)
NO_METAL1(caml_rig_metal_failure)
NO_METAL1(caml_rig_metal_stop)
NO_METAL1(caml_rig_metal_grow)
NO_METAL1(caml_rig_metal_arena)
NO_METAL1(caml_rig_metal_gate)
NO_METAL1(caml_rig_metal_gate_handle)
NO_METAL1(caml_rig_metal_open_gate)
NO_METAL1(caml_rig_metal_holds)

value caml_rig_metal_icb(value a, value b, value c, value d) {
  (void)a, (void)b, (void)c, (void)d, no_metal();
}

intnat caml_rig_metal_signaled(intnat a) { (void)a, no_metal(); }

static int (*const split)(void *, uint64_t *, uint64_t *) = NULL;
static int (*const hold_fill)(void *, void *, uint64_t) = NULL;
static void *(*const command_buffer)(void *) = NULL;

/* No device opens, so none holds a pipeline, a buffer or a run state. */
value caml_rig_metal_pipelines(value unit) {
  (void)unit;
  return Val_long(0);
}

value caml_rig_metal_buffers(value unit) {
  (void)unit;
  return Val_long(0);
}

value caml_rig_metal_runs(value unit) {
  (void)unit;
  return Val_long(0);
}

#endif

value caml_rig_metal_signaled_byte(value v_d) {
  return Val_long(caml_rig_metal_signaled(Long_val(v_d)));
}

/* The C entry rig_metal_split. */
value caml_rig_metal_split(value unit) {
  (void)unit;
  return caml_copy_nativeint((intnat)split);
}

/* The C entry rig_metal_hold_fill, for rig's tests. */
value caml_rig_metal_hold_fill(value unit) {
  (void)unit;
  return caml_copy_nativeint((intnat)hold_fill);
}

/* The C entry that answers a fill's command buffer, for rig's tests. */
value caml_rig_metal_command_buffer(value unit) {
  (void)unit;
  return caml_copy_nativeint((intnat)command_buffer);
}
