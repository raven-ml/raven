# tolk D88 D482 golden=0f626e100cabe503e574dc74f98293e9
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 16
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.SHRINK dtypes.u8 [2, 8, 4]
10 Ops.CONST dtypes.weakfloat [] 0.0
11 Ops.CAST dtypes.f32 [10] dtypes.f32
12 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
13 Ops.SHRINK dtypes.f32 [12, 8, 4]
14 Ops.LOAD dtypes.f32 [13]
15 Ops.CONST dtypes.weakint [] 0
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.INDEX dtypes.f32 [14, 16]
18 Ops.CMPLT dtypes.bool [11, 17]
19 Ops.PARAM dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32)
20 Ops.SHRINK dtypes.f32 [19, 8, 4]
21 Ops.LOAD dtypes.f32 [20]
22 Ops.INDEX dtypes.f32 [21, 16]
23 Ops.CONST dtypes.weakfloat [] 1.0
24 Ops.CAST dtypes.f32 [23] dtypes.f32
25 Ops.CMPLT dtypes.bool [22, 24]
26 Ops.AND dtypes.bool [18, 25]
27 Ops.PARAM dtypes.f32 [1] ParamArg(slot=3, dtype=dtypes.f32)
28 Ops.SHRINK dtypes.f32 [27, 8, 4]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.INDEX dtypes.f32 [29, 16]
31 Ops.CONST dtypes.weakfloat [] 0.5
32 Ops.CAST dtypes.f32 [31] dtypes.f32
33 Ops.CMPEQ dtypes.bool [30, 32]
34 Ops.OR dtypes.bool [26, 33]
35 Ops.CAST dtypes.u8 [34] dtypes.u8
36 Ops.CONST dtypes.weakint [] 1
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.INDEX dtypes.f32 [14, 37]
39 Ops.CMPLT dtypes.bool [11, 38]
40 Ops.INDEX dtypes.f32 [21, 37]
41 Ops.CMPLT dtypes.bool [40, 24]
42 Ops.AND dtypes.bool [39, 41]
43 Ops.INDEX dtypes.f32 [29, 37]
44 Ops.CMPEQ dtypes.bool [43, 32]
45 Ops.OR dtypes.bool [42, 44]
46 Ops.CAST dtypes.u8 [45] dtypes.u8
47 Ops.INDEX dtypes.f32 [14, 7]
48 Ops.CMPLT dtypes.bool [11, 47]
49 Ops.INDEX dtypes.f32 [21, 7]
50 Ops.CMPLT dtypes.bool [49, 24]
51 Ops.AND dtypes.bool [48, 50]
52 Ops.INDEX dtypes.f32 [29, 7]
53 Ops.CMPEQ dtypes.bool [52, 32]
54 Ops.OR dtypes.bool [51, 53]
55 Ops.CAST dtypes.u8 [54] dtypes.u8
56 Ops.CONST dtypes.weakint [] 3
57 Ops.CAST dtypes.i32 [56] dtypes.i32
58 Ops.INDEX dtypes.f32 [14, 57]
59 Ops.CMPLT dtypes.bool [11, 58]
60 Ops.INDEX dtypes.f32 [21, 57]
61 Ops.CMPLT dtypes.bool [60, 24]
62 Ops.AND dtypes.bool [59, 61]
63 Ops.INDEX dtypes.f32 [29, 57]
64 Ops.CMPEQ dtypes.bool [63, 32]
65 Ops.OR dtypes.bool [62, 64]
66 Ops.CAST dtypes.u8 [65] dtypes.u8
67 Ops.STACK dtypes.u8 [35, 46, 55, 66]
68 Ops.STORE dtypes.void [9, 67]
69 Ops.AFTER dtypes.void [0, 68]
70 Ops.SINK dtypes.void [69] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
71 Ops.SINK dtypes.void [69] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=80, lds=208, mem=208), optimized=True)
72 Ops.LINEAR dtypes.void [1, 2, 12, 19, 27, 3, 4, 5, 6, 7, 8, 13, 14, 20, 21, 28, 29, 0, 9, 10, 11, 15, 16, 17, 18, 22, 23, 24, 25, 26, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 71]
73 Ops.SOURCE dtypes.void [] "typedef unsigned int uint;\n#define INFINITY (__int_as_float(0x7f800000))\n#define NAN (__int_as_float(0x7fffffff))\ntemplate <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }\n__device__ __forceinline__ float tg_opaque(float z) { asm(\"\" : \"+f\"(z)); return z; }\n__device__ __forceinline__ double tg_opaque(double z) { asm(\"\" : \"+d\"(z)); return z; }\nextern \"C\" __global__ void __launch_bounds__(4) E_4_4(unsigned char* data0_16, float* data1_16, float* data2_16, float* data3_16) {\n  int lidx0 = threadIdx.x; /* 4 */\n  int alu0 = (lidx0<<2);\n  float4 val0 = (*((float4*)((data1_16+alu0))));\n  float4 val1 = (*((float4*)((data2_16+alu0))));\n  float4 val2 = (*((float4*)((data3_16+alu0))));\n  *((uint*)((data0_16+alu0))) = ((uint)((((uint)(((unsigned char)((((tg_opaque(0.0f)<val0.x)&(val1.x<1.0f))|(val2.x==0.5f))))))<<0u)|(((uint)(((unsigned char)((((tg_opaque(0.0f)<val0.y)&(val1.y<1.0f))|(val2.y==0.5f))))))<<8u)|(((uint)(((unsigned char)((((tg_opaque(0.0f)<val0.z)&(val1.z<1.0f))|(val2.z==0.5f))))))<<16u)|(((uint)(((unsigned char)((((tg_opaque(0.0f)<val0.w)&(val1.w<1.0f))|(val2.w==0.5f))))))<<24u)));\n}"
74 Ops.PROGRAM dtypes.void [71, 72, 73] ProgramInfo(local_size=(4, 1, 1), params=(%2, %12, %19, %27), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="CUDA", renderer="CUDA", arch="sm_89"))
75 Ops.SINK dtypes.void [70, 74]

