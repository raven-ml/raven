# tolk D482 golden=fe1a13ec21951e185d966499df50c1b6
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.u8 [0] ParamArg(slot=0, dtype=dtypes.u8)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.CAST dtypes.i32 [0] dtypes.i32
5 Ops.SHRINK dtypes.u8 [1, 3, 4]
6 Ops.CAST dtypes.u8 [2] dtypes.u8
7 Ops.CONST dtypes.weakint [] 1
8 Ops.CAST dtypes.u8 [7] dtypes.u8
9 Ops.STACK dtypes.u8 [6, 8, 8, 6]
10 Ops.STORE dtypes.void [5, 9]
11 Ops.SINK dtypes.void [10, 10, 10, 10] KernelInfo(name="E", optimized=True)
12 Ops.SINK dtypes.void [10, 10, 10, 10] KernelInfo(name="E", estimates=Estimates(lds=4, mem=4), optimized=True)
13 Ops.LINEAR dtypes.void [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]
14 Ops.SOURCE dtypes.void [] "typedef unsigned int uint;\n#define INFINITY (__int_as_float(0x7f800000))\n#define NAN (__int_as_float(0x7fffffff))\ntemplate <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }\nextern \"C\" __global__ void __launch_bounds__(1) E(unsigned char* data0_4) {\n  *((uint*)((data0_4+0))) = ((uint)((((uint)(((unsigned char)(0u))))<<0u)|(((uint)(((unsigned char)(1u))))<<8u)|(((uint)(((unsigned char)(1u))))<<16u)|(((uint)(((unsigned char)(0u))))<<24u)));\n}"
15 Ops.PROGRAM dtypes.void [12, 13, 14] ProgramInfo(params=(%1,), globals=(0,), outs=(0,), target=Target(device="CUDA", renderer="CUDA", arch="sm_89"))
16 Ops.SINK dtypes.void [11, 15]

