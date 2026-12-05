/* The checkpoint, the tokenizer and the corpus, embedded in read-only data at
   build time. */

#include <caml/alloc.h>
#include <caml/bigarray.h>
#include <caml/mlvalues.h>

#if defined(__APPLE__)
#define SECTION ".const"
#define SYMBOL(s) "_" s
#else
#define SECTION ".section .rodata"
#define SYMBOL(s) s
#endif

/* Defines [name] and [name]_end around the bytes of [file], a path from this
   directory in _build. They start at a multiple of 64 bytes, so the arrays of
   a SafeTensors file that nx.io borrows, each at an offset aligned to its
   elements, lie at addresses aligned for nx.cpu. */
#define EMBED(name, file)                                                      \
  __asm__(SECTION "\n.balign 64\n.globl " SYMBOL(#name) "\n" SYMBOL(#name)     \
                  ":\n.incbin \"" file "\"\n.globl " SYMBOL(#name "_end")      \
                  "\n" SYMBOL(#name "_end") ":\n.text\n");                     \
  extern const char name[], name##_end[];

/* The primitive [name]_string, which copies the bytes into a string. */
#define STRING(name)                                                           \
  value name##_string(value unit) {                                            \
    (void)unit;                                                                \
    return caml_alloc_initialized_string(name##_end - name, name);             \
  }

/* The primitive [name]_bytes, a uint8 bigarray over the bytes, without a
   copy. Nothing may write it: Unikraft maps the image writable, and the host
   faults. */
#define BYTES(name)                                                            \
  value name##_bytes(value unit) {                                             \
    (void)unit;                                                                \
    return caml_ba_alloc_dims(CAML_BA_UINT8 | CAML_BA_C_LAYOUT |               \
                                  CAML_BA_EXTERNAL,                            \
                              1, (void *)name, (intnat)(name##_end - name));   \
  }

EMBED(minilm_model, "../test/tiny/model.safetensors")
EMBED(minilm_config, "../test/tiny/config.json")
EMBED(minilm_tokenizer, "../test/tiny/tokenizer.json")
EMBED(minilm_corpus, "../test/tiny/texts.txt")

BYTES(minilm_model)
STRING(minilm_config)
STRING(minilm_tokenizer)
STRING(minilm_corpus)
