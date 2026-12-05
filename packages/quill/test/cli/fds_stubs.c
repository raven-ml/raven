/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* dirfd is POSIX.1-2008, which glibc declares under -std=c11 only when
   asked. */
#if defined(__linux__)
#define _POSIX_C_SOURCE 200809L
#endif

#include <caml/alloc.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

#if defined(__linux__) || defined(__APPLE__)
#include <dirent.h>
#include <stdlib.h>
#elif !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

/* The descriptors above 2 this process holds, in no order. Linux lists them
   in /proc/self/fd and macOS in /dev/fd, without the directory's own. Other
   systems' /dev/fd may list only the first three, as FreeBSD's does without
   fdescfs: there each descriptor below the limit is one whose flags fcntl
   reads, a loop linear in the limit. Windows has no such descriptors, and the
   list is empty there. */
value quill_test_descriptors(value unit) {
  CAMLparam1(unit);
  CAMLlocal2(held, cell);
  held = Val_emptylist;
#if defined(__linux__) || defined(__APPLE__)
#if defined(__linux__)
  const char *path = "/proc/self/fd";
#else
  const char *path = "/dev/fd";
#endif
  DIR *dir = opendir(path);
  if (dir == NULL) caml_failwith("opendir of the descriptors' directory");
  int own = dirfd(dir);
  struct dirent *e;
  while ((e = readdir(dir)) != NULL) {
    char *end;
    long fd = strtol(e->d_name, &end, 10);
    if (end == e->d_name || *end != '\0' || fd <= 2 || fd == own) continue;
    cell = caml_alloc_small(2, Tag_cons);
    Field(cell, 0) = Val_long(fd);
    Field(cell, 1) = held;
    held = cell;
  }
  closedir(dir);
#elif !defined(_WIN32)
  long limit = sysconf(_SC_OPEN_MAX);
  if (limit < 0) caml_failwith("sysconf(_SC_OPEN_MAX) has no limit");
  for (long fd = limit - 1; fd > 2; fd--) {
    if (fcntl((int)fd, F_GETFD) == -1) continue;
    cell = caml_alloc_small(2, Tag_cons);
    Field(cell, 0) = Val_long(fd);
    Field(cell, 1) = held;
    held = cell;
  }
#endif
  CAMLreturn(held);
}
