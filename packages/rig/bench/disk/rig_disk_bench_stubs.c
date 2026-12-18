/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* What the disk bench's cold rows need: a descriptor of a file, its written
   bytes synced, and its pages dropped from the system's cache. A call that
   can block releases the runtime, as the disk's do. A failure crosses as a
   negated code: errno, or GetLastError on Windows. */

#define _GNU_SOURCE

#define CAML_NAME_SPACE
#include <caml/memory.h>
#include <caml/mlvalues.h>
#include <caml/threads.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(_WIN32)

static intnat open_path(const char *path, int writable) {
  HANDLE h =
      CreateFileA(path, writable ? GENERIC_READ | GENERIC_WRITE : GENERIC_READ,
                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
  BY_HANDLE_FILE_INFORMATION info;
  if (h == INVALID_HANDLE_VALUE)
    return -(intnat)GetLastError();
  if (!GetFileInformationByHandle(h, &info)) {
    intnat code = -(intnat)GetLastError();
    CloseHandle(h);
    return code;
  }
  return (intnat)h;
}

static intnat sync_handle(intnat h) {
  return FlushFileBuffers((HANDLE)h) ? 0 : -(intnat)GetLastError();
}

#else

static intnat open_path(const char *path, int writable) {
  int fd = open(path, (writable ? O_RDWR : O_RDONLY) | O_CLOEXEC);
  struct stat st;
  if (fd < 0)
    return -(intnat)errno;
  if (fstat(fd, &st) != 0) {
    intnat code = -(intnat)errno;
    close(fd);
    return code;
  }
  return fd;
}

/* The call the disk's barrier makes: on macOS, F_BARRIERFSYNC. */
static intnat sync_handle(intnat h) {
#if defined(__APPLE__)
  if (fcntl((int)h, F_BARRIERFSYNC) == 0)
    return 0;
#else
  if (fsync((int)h) == 0)
    return 0;
#endif
  return -(intnat)errno;
}

#endif

/* [open_ path writable] is a descriptor of the regular file [path], checked
   with a stat as the disk checks it, or a negated code. Releases the
   runtime. */
value rig_disk_bench_open(value v_path, value v_writable) {
  CAMLparam1(v_path);
  char *path = caml_stat_strdup(String_val(v_path));
  int writable = Bool_val(v_writable);
  caml_release_runtime_system();
  intnat h = open_path(path, writable);
  caml_acquire_runtime_system();
  caml_stat_free(path);
  CAMLreturn(Val_long(h));
}

/* [sync h] orders [h]'s written bytes as the disk's barrier does: 0, or a
   negated code. Releases the runtime. */
value rig_disk_bench_sync(value v_h) {
  caml_release_runtime_system();
  intnat r = sync_handle(Long_val(v_h));
  caml_acquire_runtime_system();
  return Val_long(r);
}

/* [evict h] drops [h]'s pages from the system's cache, so the next read
   reaches the storage device: 0, or a negated code. Only Linux evicts one
   file's pages without privileges; elsewhere it is [-1]. A page must be clean
   to be dropped: the caller syncs the file first. Releases the runtime. */
value rig_disk_bench_evict(value v_h) {
#if defined(__linux__)
  int fd = (int)Long_val(v_h);
  caml_release_runtime_system();
  int code = posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  caml_acquire_runtime_system();
  return Val_long(-(intnat)code);
#else
  (void)v_h;
  return Val_long(-1);
#endif
}

/* [evicts ()] is [true] iff [evict] drops pages here. */
value rig_disk_bench_evicts(value unit) {
  (void)unit;
#if defined(__linux__)
  return Val_true;
#else
  return Val_false;
#endif
}
