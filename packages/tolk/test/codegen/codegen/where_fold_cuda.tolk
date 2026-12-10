# tolk D88 golden=2e152e7a3ec400d87dbfc407ab60acf7
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 4
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx0"
5 Ops.ADD dtypes.i32 [4, 3]
6 Ops.INDEX dtypes.f32 [1, 5]
7 Ops.CONST dtypes.weakfloat [] 2.0
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.CONST dtypes.weakint [] 0
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SPECIAL dtypes.i32 [3] "gidx1"
12 Ops.CMPLT dtypes.bool [10, 11]
13 Ops.CONST dtypes.weakint [] 2
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.CMPLT dtypes.bool [11, 14]
16 Ops.AND dtypes.bool [12, 15]
17 Ops.CONST dtypes.weakfloat [] 0.0
18 Ops.CAST dtypes.f32 [17] dtypes.f32
19 Ops.LOAD dtypes.f32 [6, 18, 16]
20 Ops.CMPNE dtypes.bool [19, 18]
21 Ops.AND dtypes.bool [16, 20]
22 Ops.STORE dtypes.void [6, 8, 21]
23 Ops.SINK dtypes.void [22] KernelInfo(name="E_4_4", optimized=True)
24 Ops.STORE dtypes.void [6, 8]
25 Ops.SINK dtypes.void [24] KernelInfo(name="E_4_4", estimates=Estimates(ops=80, lds=128, mem=128), optimized=True)
26 Ops.IF dtypes.void [21, 6]
27 Ops.ENDIF dtypes.void [26]
28 Ops.LINEAR dtypes.void [0, 1, 2, 3, 4, 11, 5, 6, 17, 18, 9, 10, 13, 14, 15, 12, 16, 19, 7, 8, 20, 21, 26, 24, 27, 25]
29 Ops.SOURCE dtypes.void [] "typedef unsigned int uint;\n#define INFINITY (__int_as_float(0x7f800000))\n#define NAN (__int_as_float(0x7fffffff))\ntemplate <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }\n__device__ __forceinline__ float tg_opaque(float z) { asm(\"\" : \"+f\"(z)); return z; }\n__device__ __forceinline__ double tg_opaque(double z) { asm(\"\" : \"+d\"(z)); return z; }\nextern \"C\" __global__ void __launch_bounds__(1) E_4_4(float* data0_16) {\n  int gidx0 = blockIdx.x; /* 4 */\n  int gidx1 = blockIdx.y; /* 4 */\n  bool alu0 = ((0<gidx1)&(gidx1<2));\n  float val0 = (alu0?*(data0_16+(gidx0+4)):0.0f);\n  if ((alu0&(val0!=tg_opaque(0.0f)))) {\n    *(data0_16+(gidx0+4)) = 2.0f;\n  }\n}"
30 Ops.PROGRAM dtypes.void [25, 28, 29] ProgramInfo(global_size=(4, 4, 1), params=(%1,), globals=(0,), outs=(0,), ins=(0,), target=Target(device="CUDA", renderer="CUDA", arch="sm_89"))
31 Ops.SINK dtypes.void [23, 30]

