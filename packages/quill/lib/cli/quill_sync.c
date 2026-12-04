/*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* macOS's fsync reaches the drive, which may still reorder the writes
   (fsync(2)), so a rename after it could reach the disk first. A barrier
   orders them; a file system without one may take a full flush. */

#include <caml/mlvalues.h>

#ifdef __APPLE__
#include <caml/signals.h>
#include <caml/unixsupport.h>
#include <errno.h>
#include <fcntl.h>

static int refused(int code) {
  return code == ENOTSUP || code == ENOTTY || code == EINVAL;
}

static int fcntl_retrying(int fd, int cmd) {
  int r;
  do
    r = fcntl(fd, cmd);
  while (r == -1 && errno == EINTR);
  return r == -1 ? errno : 0;
}
#endif

/* [barrier fd] orders [fd]'s writes before later ones and is [true] on
   macOS, or is [false] where [Unix.fsync] does that. Raises
   [Unix.Unix_error] for ["fsync"]. */
value caml_quill_barrier(value v_fd) {
#ifdef __APPLE__
  int fd = Int_val(v_fd);
  caml_enter_blocking_section();
  int code = fcntl_retrying(fd, F_BARRIERFSYNC);
  if (refused(code)) code = fcntl_retrying(fd, F_FULLFSYNC);
  caml_leave_blocking_section();
  if (code == 0) return Val_true;
  if (!refused(code)) caml_unix_error(code, "fsync", Nothing);
#endif
  (void)v_fd;
  return Val_false;
}
