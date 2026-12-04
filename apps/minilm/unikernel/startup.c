/* The program's entry: Unikraft calls main, which starts OCaml. */

#include <caml/callback.h>

int main(int argc, char **argv) {
  (void)argc;
  caml_startup(argv);
  return 0;
}
