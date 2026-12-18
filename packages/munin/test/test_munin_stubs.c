/*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

#if defined(_WIN32) && (!defined(_WIN32_WINNT) || _WIN32_WINNT < 0x0600)
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif

#include <caml/mlvalues.h>
#include <caml/fail.h>
#include <caml/unixsupport.h>

#if defined(_WIN32) && !defined(FILE_SUPPORTS_POSIX_UNLINK_RENAME)
#define FILE_SUPPORTS_POSIX_UNLINK_RENAME 0x00000400
#endif

/* Ask the volume holding the notes, since the test directory can be on
   a file system without POSIX replacement even on a recent Windows. */
CAMLprim value munin_test_posix_rename(value fd) {
#ifdef _WIN32
  DWORD flags;
  if (!GetVolumeInformationByHandleW(Handle_val(fd), NULL, 0, NULL, NULL,
                                     &flags, NULL, 0)) {
    /* A network share may not answer volume queries. */
    DWORD err = GetLastError();
    if (err == ERROR_NOT_SUPPORTED || err == ERROR_INVALID_FUNCTION)
      return Val_false;
    caml_failwith("GetVolumeInformationByHandleW failed");
  }
  return Val_bool((flags & FILE_SUPPORTS_POSIX_UNLINK_RENAME) != 0);
#else
  (void)fd;
  return Val_true;
#endif
}
