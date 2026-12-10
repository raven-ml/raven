# tolk D27 D88 D342 golden=881d57d67ee8a9469004f46934976e3e
#define INFINITY (__builtin_inff())
#define NAN (__builtin_nanf(""))
typedef long unsigned int size_t;
#define half _Float16
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);
typedef half half4 __attribute__((ext_vector_type(4)));
static inline __attribute__((device)) half4 make_half4(half x, half y, half z, half w) { return { x, y, z, w }; }
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 4))) E_4_4(half* data0_16, half* data1_16) {
  int lidx0 = __ockl_get_local_id(0); /* 4 */
  int alu0 = (lidx0<<2);
  half4 val0 = (*((half4*)((data1_16+alu0))));
  half alu1 = ((val0.x<((half)(-1.0f)))?__builtin_bit_cast(half, (unsigned short)(0x7e00u)):val0.x);
  half alu2 = ((((half)(({float z = ((half)(0.0f)); __asm__("" : "+v"(z)); z;})))<val0.x)?val0.x:((half)(INFINITY)));
  half alu3 = ((val0.x<((half)(1.0f)))?((half)(-INFINITY)):val0.x);
  half alu4 = ((val0.y<((half)(-1.0f)))?__builtin_bit_cast(half, (unsigned short)(0x7e00u)):val0.y);
  half alu5 = ((((half)(({float z = ((half)(0.0f)); __asm__("" : "+v"(z)); z;})))<val0.y)?val0.y:((half)(INFINITY)));
  half alu6 = ((val0.y<((half)(1.0f)))?((half)(-INFINITY)):val0.y);
  half alu7 = ((val0.z<((half)(-1.0f)))?__builtin_bit_cast(half, (unsigned short)(0x7e00u)):val0.z);
  half alu8 = ((((half)(({float z = ((half)(0.0f)); __asm__("" : "+v"(z)); z;})))<val0.z)?val0.z:((half)(INFINITY)));
  half alu9 = ((val0.z<((half)(1.0f)))?((half)(-INFINITY)):val0.z);
  half alu10 = ((val0.w<((half)(-1.0f)))?__builtin_bit_cast(half, (unsigned short)(0x7e00u)):val0.w);
  half alu11 = ((((half)(({float z = ((half)(0.0f)); __asm__("" : "+v"(z)); z;})))<val0.w)?val0.w:((half)(INFINITY)));
  half alu12 = ((val0.w<((half)(1.0f)))?((half)(-INFINITY)):val0.w);
  *((half4*)((data0_16+alu0))) = make_half4((alu2+alu1+alu3),(alu5+alu4+alu6),(alu8+alu7+alu9),(alu11+alu10+alu12));
}
