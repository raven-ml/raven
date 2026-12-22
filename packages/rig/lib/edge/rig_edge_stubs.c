/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The timeline words and the count of the locks a thread holds, which rig,
   its drivers and their C share. */

#include <stdint.h>

#include "rig_edge.h"

/* The array starts on 2 MiB, the huge page of 4 KiB pages and more than any
   host's page, so that its pages hold nothing else. Linux copies a huge page
   early at a fork if a driver locked any of it (rig_aligned.c), and a driver
   may lock these for the process's life. */
#define WORDS_ALIGN ((uintptr_t)1 << 21)

/* The process's zeroed data, resident once a word in a page is used. */
static char lines[RIG_WORDS_BYTES + WORDS_ALIGN];

_Atomic uint64_t *rig_words(void) {
  return (_Atomic uint64_t *)(((uintptr_t)lines + WORDS_ALIGN - 1) &
                              ~(WORDS_ALIGN - 1));
}

/* Locks */

static _Thread_local int holds;

int rig_holds(void) { return holds; }

int rig_hold(void) { return holds++; }

void rig_unhold(void) { holds--; }
