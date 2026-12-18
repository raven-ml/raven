/*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Windows can replace a file while readers that share deletion have it
   open. Unix.rename uses MoveFileEx, which cannot request this behaviour. */
#ifdef _WIN32
#if !defined(_WIN32_WINNT) || _WIN32_WINNT < 0x0600
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif
#include <windows.h>
#include <stddef.h>
#endif

#include <caml/mlvalues.h>
#include <caml/memory.h>
#include <caml/osdeps.h>
#include <caml/signals.h>

#ifdef _WIN32
/* Older SDKs give FILE_RENAME_INFO a boolean instead of the flags used
   with FileRenameInfoEx. Its other fields have the same layout. */
struct replacement {
  DWORD flags;
  HANDLE root;
  DWORD bytes;
  WCHAR path[1];
};
enum { rename_info_ex = 22, replace_existing = 1, posix_semantics = 2 };

static int replace_open(const WCHAR *tmp, const WCHAR *dst) {
  /* A file must never replace a directory, even an empty one. */
  DWORD attrs = GetFileAttributesW(dst);
  if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_DIRECTORY))
    return 0;

  DWORD n = GetFullPathNameW(dst, 0, NULL, NULL);
  if (n == 0 || n > (MAXDWORD - sizeof(struct replacement)) / sizeof(WCHAR))
    return 0;
  DWORD size = (DWORD)(sizeof(struct replacement) + n * sizeof(WCHAR));
  struct replacement *name = malloc(size);
  if (name == NULL) return 0;
  DWORD len = GetFullPathNameW(dst, n, name->path, NULL);
  int ok = 0;
  if (len > 0 && len < n) {
    name->flags = replace_existing | posix_semantics;
    name->root = NULL;
    name->bytes = len * sizeof(WCHAR);
    HANDLE file = CreateFileW(tmp, DELETE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
        OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (file != INVALID_HANDLE_VALUE) {
      ok = SetFileInformationByHandle(
          file, (FILE_INFO_BY_HANDLE_CLASS)rename_info_ex, name, size);
      CloseHandle(file);
    }
  }
  free(name);
  return ok;
}
#endif

/* Called only after Unix.rename has checked both paths and refused the
   replacement. Leave its error to the caller if this system cannot do it. */
CAMLprim value caml_munin_replace_open(value tmp, value dst) {
#ifdef _WIN32
  CAMLparam2(tmp, dst);
  wchar_t *src = caml_stat_strdup_noexc_to_utf16(String_val(tmp));
  if (src == NULL) CAMLreturn(Val_false);
  wchar_t *path = caml_stat_strdup_noexc_to_utf16(String_val(dst));
  if (path == NULL) {
    caml_stat_free(src);
    CAMLreturn(Val_false);
  }
  /* A pending handler can raise. Run it only after freeing both paths. */
  caml_enter_blocking_section_no_pending();
  int ok = replace_open(src, path);
  caml_stat_free(path);
  caml_stat_free(src);
  caml_leave_blocking_section();
  CAMLreturn(Val_bool(ok));
#else
  (void)tmp;
  (void)dst;
  return Val_false;
#endif
}
