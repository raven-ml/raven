/* The C library's SIGRTMIN, which it gives only at run time, so that OCaml,
   which has no name for it, can read it. */

#define _POSIX_C_SOURCE 200809L

#include <signal.h>

#include <caml/alloc.h>
#include <caml/mlvalues.h>

value tolk_test_sigrtmin(value unit) {
  (void)unit;
#ifdef SIGRTMIN
  return caml_alloc_some(Val_int(SIGRTMIN));
#else
  return Val_none;
#endif
}
