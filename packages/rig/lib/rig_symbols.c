/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The process's symbols, which linked code refers to. No POSIX option
   states a search of the process's global scope: each system that has one
   is named. */

/* RTLD_DEFAULT is no POSIX name, which -std=c11 hides in glibc's headers:
   _GNU_SOURCE asks for it. */
#define _GNU_SOURCE

#define CAML_NAME_SPACE
#include <caml/mlvalues.h>

#if defined(_WIN32)
#include <windows.h>
/* After windows.h, which it needs. */
#include <tlhelp32.h>
#elif defined(__APPLE__) || defined(__linux__) || defined(__FreeBSD__)
#include <dlfcn.h>
#endif

/* The address of [name] in the libraries the process loaded into its
   global scope, or NULL. */

#if defined(_WIN32)

static void *symbol(const char *name) {
  void *a = NULL;
  HANDLE modules = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, 0);
  if (modules == INVALID_HANDLE_VALUE) return NULL;
  MODULEENTRY32 m;
  m.dwSize = sizeof m;
  for (BOOL more = Module32First(modules, &m); more && a == NULL;
       more = Module32Next(modules, &m))
    a = (void *)GetProcAddress(m.hModule, name);
  CloseHandle(modules);
  return a;
}

#elif defined(__APPLE__) || defined(__linux__) || defined(__FreeBSD__)

static void *symbol(const char *name) { return dlsym(RTLD_DEFAULT, name); }

#else

static void *symbol(const char *name) {
  (void)name;
  return NULL;
}

#endif

/* The address of the symbol [name] that linked code refers to and does not
   define: its definition in the libraries the process loaded into its global
   scope; 0 if none defines it. */
value caml_rig_host_symbol(value v_name) {
  return Val_long((intnat)symbol(String_val(v_name)));
}
