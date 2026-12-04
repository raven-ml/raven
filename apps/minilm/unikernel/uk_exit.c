/* The status a run reports to the host. QEMU's own status does not say
   what the unikernel did: 0 when the guest stops, 1 when QEMU fails, as on
   a missing image or a bad flag. */

#include <stdint.h>

#include <caml/mlvalues.h>

/* Writes [code] to QEMU's isa-debug-exit port (iobase 0xf4), which stops
   QEMU with status (code << 1) | 1. Without that device the write does
   nothing and the program goes on. */
value minilm_debug_exit(value code) {
#if defined(__x86_64__)
  uint32_t v = (uint32_t)Int_val(code);
  __asm__ volatile("outl %0, %1" : : "a"(v), "Nd"((uint16_t)0xf4));
#endif
  return Val_unit;
}
