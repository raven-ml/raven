/*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* gen.py --sizes's timer: cold [-r] LIB WARM NAME[:VALUES]... loads the
   metallib LIB on the default GPU, builds WARM's pipeline untimed, then
   builds each NAME's pipeline, as rig builds one at a call's first launch,
   and prints the time each build took. A NAME alone is built once for each
   value of its function constants, which must be bools: one of another
   type exits 2, since its values are a plan's, which this file cannot
   list. Its values go from all false up, or with -r from all true down,
   so that a share of work one value's build leaves to the next shows in
   the spread of runs in both orders. NAME:VALUES is built once, at VALUES,
   indices and their values, "0=4096,1=256", read as rig reads a
   specialised metallib's: each constant the function declares takes the
   value of its index, a 32-bit word at the constant's type, and the
   values of other indices are ignored.

   It prints "device\t<name>", then "start\t<ms>", WARM's build, then for
   each build "<ms>\t<NAME>\t<values>\t<declared>", where <values> is
   VALUES as given, or, for a NAME alone, the values built, and <declared>
   the values of the constants the function declares; each is "-" for a
   function that declares no constant, else each constant's index and
   value, by index, "0=1,2=0". Any refusal of Metal's exits 1 with its
   reason.

   Each NAME[:VALUES] is built once: a second build in this process would
   come from Metal's cache. gen.py makes each run cold by giving this program a
   bundle identifier no run used before, whose cache starts empty. WARM
   takes the first build's start of Metal's compiler, which a call's other
   functions share. */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void refuse(const char *what, NSError *error) {
  const char *why = error.localizedDescription.UTF8String;
  fprintf(stderr, "cold: %s: %s\n", what, why ? why : "no reason given");
  exit(1);
}

static id<MTLComputePipelineState> pipeline(id<MTLDevice> device,
                                            id<MTLFunction> fn,
                                            const char *name) {
  MTLComputePipelineDescriptor *desc =
      [[MTLComputePipelineDescriptor alloc] init];
  desc.computeFunction = fn;
  desc.supportIndirectCommandBuffers = YES;
  NSError *error = nil;
  MTLComputePipelineReflection *reflection = nil;
  id<MTLComputePipelineState> p =
      [device newComputePipelineStateWithDescriptor:desc
                                            options:MTLPipelineOptionBindingInfo
                                         reflection:&reflection
                                              error:&error];
  if (p == nil) refuse(name, error);
  return p;
}

/* The constants of [fn], by index. */
static NSArray<MTLFunctionConstant *> *constants(id<MTLFunction> fn) {
  return [fn.functionConstantsDictionary.allValues
      sortedArrayUsingComparator:^(MTLFunctionConstant *a,
                                   MTLFunctionConstant *b) {
        return a.index < b.index ? NSOrderedAscending
               : a.index > b.index ? NSOrderedDescending
                                   : NSOrderedSame;
      }];
}

/* Builds [name]'s pipeline at the values [vs] give its constants, none
   where [vs] is nil, and prints the time from asking for the function to
   the pipeline, with [values], their text. */
static void timed(id<MTLLibrary> library, NSString *name,
                  MTLFunctionConstantValues *vs, const char *values,
                  const char *declared) {
  const char *n = name.UTF8String;
  uint64_t t = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
  id<MTLFunction> fn;
  if (vs == nil) {
    fn = [library newFunctionWithName:name];
  } else {
    NSError *error = nil;
    fn = [library newFunctionWithName:name constantValues:vs error:&error];
    if (fn == nil) refuse(n, error);
  }
  (void)pipeline(library.device, fn, n);
  uint64_t ns = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - t;
  printf("%.2f\t%s\t%s\t%s\n", (double)ns / 1e6, n, values, declared);
  fflush(stdout);
}

/* Builds [name], whose constants [cs] are bools, at each of their values,
   from all true down where [down]. */
static void each_bool(id<MTLLibrary> library, NSString *name,
                      NSArray<MTLFunctionConstant *> *cs, bool down) {
  for (MTLFunctionConstant *c in cs)
    if (c.type != MTLDataTypeBool) {
      fprintf(stderr, "cold: %s: constant %s (%lu) is no bool\n",
              name.UTF8String, c.name.UTF8String, (unsigned long)c.index);
      exit(2);
    }
  if (cs.count == 0) {
    timed(library, name, nil, "-", "-");
    return;
  }
  unsigned long sets = 1ul << cs.count;
  for (unsigned long k = 0; k < sets; k++) {
    unsigned long set = down ? sets - 1 - k : k;
    MTLFunctionConstantValues *vs = [[MTLFunctionConstantValues alloc] init];
    NSMutableString *text = [NSMutableString string];
    for (NSUInteger i = 0; i < cs.count; i++) {
      bool v = (set >> i) & 1;
      [vs setConstantValue:&v type:MTLDataTypeBool atIndex:cs[i].index];
      [text appendFormat:@"%s%lu=%d", i ? "," : "",
                         (unsigned long)cs[i].index, v];
    }
    timed(library, name, vs, text.UTF8String, text.UTF8String);
  }
}

/* Whether [t] is a type rig gives a constant's value at: a 32-bit word
   read as a bool, a char, a short or an int, signed or not. */
static bool word_type(MTLDataType t) {
  return t == MTLDataTypeBool || t == MTLDataTypeChar ||
         t == MTLDataTypeUChar || t == MTLDataTypeShort ||
         t == MTLDataTypeUShort || t == MTLDataTypeInt ||
         t == MTLDataTypeUInt;
}

/* Builds [name] at [values], "0=4096,1=256", as rig does: each of its
   constants [cs] at the value of its index, a 32-bit word set at its
   constant's type, and the values of indices it declares no constant at
   ignored. A constant without a value, or of a type rig gives none, exits
   2. It prints [values] as given, then the values of [cs]. */
static void given(id<MTLLibrary> library, NSString *name,
                  NSArray<MTLFunctionConstant *> *cs, const char *values) {
  const char *n = name.UTF8String;
  NSMutableDictionary<NSNumber *, NSNumber *> *by =
      [NSMutableDictionary dictionary];
  for (NSString *pair in [@(values) componentsSeparatedByString:@","]) {
    unsigned long k;
    uint32_t v;
    if (sscanf(pair.UTF8String, "%lu=%u", &k, &v) != 2) {
      fprintf(stderr, "cold: %s: no index and value in %s\n", n,
              pair.UTF8String);
      exit(2);
    }
    by[@(k)] = @(v);
  }
  MTLFunctionConstantValues *vs = [[MTLFunctionConstantValues alloc] init];
  NSMutableString *text = [NSMutableString string];
  for (NSUInteger i = 0; i < cs.count; i++) {
    NSNumber *got = by[@(cs[i].index)];
    if (got == nil || !word_type(cs[i].type)) {
      fprintf(stderr, "cold: %s: no value of constant %s (%lu) as rig gives\n",
              n, cs[i].name.UTF8String, (unsigned long)cs[i].index);
      exit(2);
    }
    uint32_t v = got.unsignedIntValue;
    [vs setConstantValue:&v type:cs[i].type atIndex:cs[i].index];
    [text appendFormat:@"%s%lu=%u", i ? "," : "", (unsigned long)cs[i].index,
                       v];
  }
  timed(library, name, vs, values, text.length ? text.UTF8String : "-");
}

int main(int argc, char **argv) {
  bool down = argc > 1 && strcmp(argv[1], "-r") == 0;
  if (down) {
    argv++;
    argc--;
  }
  if (argc < 3) {
    fprintf(stderr, "usage: cold [-r] LIB WARM NAME[:VALUES]...\n");
    return 2;
  }
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
      fprintf(stderr, "cold: no Metal device\n");
      return 1;
    }
    printf("device\t%s\n", device.name.UTF8String);
    NSData *bytes = [NSData dataWithContentsOfFile:@(argv[1])];
    if (bytes == nil) {
      fprintf(stderr, "cold: cannot read %s\n", argv[1]);
      return 1;
    }
    dispatch_data_t data = dispatch_data_create(
        bytes.bytes, bytes.length, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithData:data error:&error];
    if (library == nil) refuse(argv[1], error);
    uint64_t t = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    id<MTLFunction> warm = [library newFunctionWithName:@(argv[2])];
    if (warm == nil) {
      fprintf(stderr, "cold: no function %s\n", argv[2]);
      return 1;
    }
    (void)pipeline(device, warm, argv[2]);
    printf("start\t%.2f\n",
           (double)(clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - t) / 1e6);
    for (int i = 3; i < argc; i++) {
      @autoreleasepool {
        char *values = strchr(argv[i], ':');
        if (values != NULL) *values++ = '\0';
        NSString *name = @(argv[i]);
        id<MTLFunction> fn = [library newFunctionWithName:name];
        if (fn == nil) {
          fprintf(stderr, "cold: no function %s\n", argv[i]);
          return 1;
        }
        NSArray<MTLFunctionConstant *> *cs = constants(fn);
        if (values == NULL)
          each_bool(library, name, cs, down);
        else
          given(library, name, cs, values);
      }
    }
  }
  return 0;
}
