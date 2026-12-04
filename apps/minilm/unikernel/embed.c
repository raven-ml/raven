/* The tokenizer and the corpus, embedded in read-only data at build time. */

#include <caml/alloc.h>
#include <caml/mlvalues.h>

#if defined(__APPLE__)
#define SECTION ".const"
#define SYMBOL(s) "_" s
#else
#define SECTION ".section .rodata"
#define SYMBOL(s) s
#endif

/* Defines [name] and [name]_end around the bytes of [file], a path from
   this directory in _build, and the primitive [name]_string, which copies
   them into a string. */
#define EMBED(name, file)                                                      \
  __asm__(SECTION "\n.globl " SYMBOL(#name) "\n" SYMBOL(#name)                 \
                  ":\n.incbin \"" file "\"\n.globl " SYMBOL(#name "_end")      \
                  "\n" SYMBOL(#name "_end") ":\n.text\n");                     \
  extern const char name[], name##_end[];                                      \
  value name##_string(value unit) {                                            \
    (void)unit;                                                                \
    return caml_alloc_initialized_string(name##_end - name, name);             \
  }

EMBED(minilm_tokenizer, "../test/tiny/tokenizer.json")
EMBED(minilm_corpus, "../test/tiny/texts.txt")
