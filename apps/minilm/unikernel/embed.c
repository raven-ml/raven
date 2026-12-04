/* The files the unikernel computes on, embedded in the image's .rodata at
   build time, and exposed to OCaml as bigarrays over that memory, without a
   copy. dune passes each file's path as a string literal, relative to this
   directory in _build: a path stringified from a macro would have its words
   expanded first, and GNU C predefines [linux] and [unix]. */

#include <caml/bigarray.h>
#include <caml/mlvalues.h>

/* Defines [name] and [name]_end around the bytes of [file], a string. */
#define EMBED(name, file)                                                      \
  __asm__(".section .rodata\n.balign 64\n.globl " #name "\n" #name             \
          ":\n.incbin \"" file "\"\n.globl " #name "_end\n" #name              \
          "_end:\n.text\n");                                                   \
  extern const char name[], name##_end[];

EMBED(minilm_model, MINILM_MODEL)
EMBED(minilm_config, MINILM_CONFIG)
EMBED(minilm_tokenizer, MINILM_TOKENIZER)
EMBED(minilm_corpus, MINILM_CORPUS)

/* The bytes of the file [file], a constant constructor of Main's [file], as
   a bigarray of unsigned bytes. The memory is writable: Unikraft's QEMU
   backend, built without paging, maps the whole image read-write, so a
   write through the bigarray changes the bytes for the rest of the run,
   without an error. Nothing may write it. */
value minilm_embedded(value file) {
  const char *first, *last;
  switch (Int_val(file)) {
  case 0: first = minilm_model; last = minilm_model_end; break;
  case 1: first = minilm_config; last = minilm_config_end; break;
  case 2: first = minilm_tokenizer; last = minilm_tokenizer_end; break;
  default: first = minilm_corpus; last = minilm_corpus_end; break;
  }
  return caml_ba_alloc_dims(CAML_BA_UINT8 | CAML_BA_C_LAYOUT |
                                CAML_BA_EXTERNAL,
                            1, (void *)first, (intnat)(last - first));
}
