/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The timeline words and the count of the locks a thread holds, which rig,
   its drivers and their C share. */

#include <stdint.h>

#include "rig_edge.h"

/* The largest page a host has: the array starts on one, so that its pages
   hold nothing else whatever the host's page. */
#define MOST_PAGE ((uintptr_t)1 << 16)

/* The process's zeroed data, resident once a word in a page is used. */
static char lines[RIG_WORDS_BYTES + MOST_PAGE];

_Atomic uint64_t *rig_words(void) {
  return (_Atomic uint64_t *)(((uintptr_t)lines + MOST_PAGE - 1) &
                              ~(MOST_PAGE - 1));
}

/* Locks */

static _Thread_local int holds;

int rig_holds(void) { return holds; }

int rig_hold(void) { return holds++; }

void rig_unhold(void) { holds--; }
