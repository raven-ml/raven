/*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* gen.py --sizes's timer: cold [-r] LIB WARM NAME... loads the metallib
   LIB on the default GPU, builds WARM's pipeline untimed, then builds each
   NAME's pipeline once for each value of its function constants, as rig
   builds one at a call's first launch, and prints the time each build
   took. A kernel's values go from all false up, or with -r from all true
   down, so that a share of work one value's build leaves to the next shows
   in the spread of runs in both orders.

   It prints "device\t<name>", then for each build "<ms>\t<NAME>\t<values>",
   where <values> is "-" for a function that declares no constant, else
   each constant's index and value, "0=1,2=0". A constant is a bool, which
   takes both values: one of another type exits 2, since its values are a
   plan's, which this file cannot list. Any refusal of Metal's exits 1
   with its reason.

   Each name is built once: a second build in this process would come from
   Metal's cache. gen.py makes each run cold by giving this program a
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

/* The bool constants of [fn], by index; exits 2 on one of another type. */
static NSArray<MTLFunctionConstant *> *constants(id<MTLFunction> fn,
                                                 const char *name) {
  NSArray<MTLFunctionConstant *> *cs = [fn.functionConstantsDictionary.allValues
      sortedArrayUsingComparator:^(MTLFunctionConstant *a,
                                   MTLFunctionConstant *b) {
        return a.index < b.index ? NSOrderedAscending
               : a.index > b.index ? NSOrderedDescending
                                   : NSOrderedSame;
      }];
  for (MTLFunctionConstant *c in cs)
    if (c.type != MTLDataTypeBool) {
      fprintf(stderr, "cold: %s: constant %s (%lu) is no bool\n", name,
              c.name.UTF8String, (unsigned long)c.index);
      exit(2);
    }
  return cs;
}

/* Builds [name]'s pipeline at the values the bits of [set] give its
   constants [cs], and prints the time from asking for the function to
   the pipeline. */
static void timed(id<MTLLibrary> library, NSString *name,
                  NSArray<MTLFunctionConstant *> *cs, unsigned long set) {
  const char *n = name.UTF8String;
  uint64_t t = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
  id<MTLFunction> fn;
  if (cs.count == 0) {
    fn = [library newFunctionWithName:name];
  } else {
    MTLFunctionConstantValues *vs = [[MTLFunctionConstantValues alloc] init];
    for (NSUInteger i = 0; i < cs.count; i++) {
      bool v = (set >> i) & 1;
      [vs setConstantValue:&v type:MTLDataTypeBool atIndex:cs[i].index];
    }
    NSError *error = nil;
    fn = [library newFunctionWithName:name constantValues:vs error:&error];
    if (fn == nil) refuse(n, error);
  }
  (void)pipeline(library.device, fn, n);
  uint64_t ns = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - t;
  printf("%.2f\t%s\t", (double)ns / 1e6, n);
  if (cs.count == 0) printf("-");
  for (NSUInteger i = 0; i < cs.count; i++)
    printf("%s%lu=%lu", i ? "," : "", (unsigned long)cs[i].index,
           (set >> i) & 1);
  printf("\n");
  fflush(stdout);
}

int main(int argc, char **argv) {
  bool down = argc > 1 && strcmp(argv[1], "-r") == 0;
  if (down) {
    argv++;
    argc--;
  }
  if (argc < 3) {
    fprintf(stderr, "usage: cold [-r] LIB WARM NAME...\n");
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
    id<MTLFunction> warm = [library newFunctionWithName:@(argv[2])];
    if (warm == nil) {
      fprintf(stderr, "cold: no function %s\n", argv[2]);
      return 1;
    }
    (void)pipeline(device, warm, argv[2]);
    for (int i = 3; i < argc; i++) {
      @autoreleasepool {
        NSString *name = @(argv[i]);
        id<MTLFunction> fn = [library newFunctionWithName:name];
        if (fn == nil) {
          fprintf(stderr, "cold: no function %s\n", argv[i]);
          return 1;
        }
        NSArray<MTLFunctionConstant *> *cs = constants(fn, argv[i]);
        unsigned long sets = 1ul << cs.count;
        for (unsigned long k = 0; k < sets; k++)
          timed(library, name, cs, down ? sets - 1 - k : k);
      }
    }
  }
  return 0;
}
