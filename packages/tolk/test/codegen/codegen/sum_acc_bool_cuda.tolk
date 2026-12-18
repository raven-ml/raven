# tolk D89 D342 golden=5c1817e5bef3c6d5593adcd2649cb7ab
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.i32 [1, 3]
5 Ops.BUFFER dtypes.i32 [0] ParamArg(slot=1, dtype=dtypes.i32, addrspace=AddrSpace.REG)
6 Ops.INDEX dtypes.i32 [5, 3]
7 Ops.STORE dtypes.void [6, 3]
8 Ops.CONST dtypes.weakint [] 3
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.RANGE dtypes.i32 [9] (AxisType.WEAK, 0)
11 Ops.AFTER dtypes.i32 [5, 7, 10]
12 Ops.INDEX dtypes.i32 [11, 3]
13 Ops.LOAD dtypes.i32 [12]
14 Ops.CAST dtypes.u32 [13] dtypes.u32
15 Ops.PARAM dtypes.u8 [8] ParamArg(slot=1, dtype=dtypes.u8)
16 Ops.INDEX dtypes.u8 [15, 10]
17 Ops.LOAD dtypes.u8 [16]
18 Ops.CAST dtypes.u8 [2] dtypes.u8
19 Ops.CMPNE dtypes.bool [17, 18]
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.CAST dtypes.u32 [20] dtypes.u32
22 Ops.ADD dtypes.u32 [14, 21]
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.STORE dtypes.void [12, 23]
25 Ops.END dtypes.void [24, 10]
26 Ops.AFTER dtypes.i32 [5, 25]
27 Ops.INDEX dtypes.i32 [26, 3]
28 Ops.LOAD dtypes.i32 [27]
29 Ops.STORE dtypes.void [4, 28]
30 Ops.SINK dtypes.void [29] KernelInfo(name="r_3", optimized=True)
31 Ops.SINK dtypes.void [29] KernelInfo(name="r_3", estimates=Estimates(ops=6, lds=7, mem=7), optimized=True)
32 Ops.LINEAR dtypes.void [0, 1, 8, 15, 5, 2, 3, 6, 9, 18, 7, 10, 11, 12, 13, 16, 17, 14, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 4, 29, 31]
33 Ops.SOURCE dtypes.void [] "typedef unsigned int uint;\n#define INFINITY (__int_as_float(0x7f800000))\n#define NAN (__int_as_float(0x7fffffff))\ntemplate <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }\nextern \"C\" __global__ void __launch_bounds__(1) r_3(int* data0_1, unsigned char* data1_3) {\n  int buf0[1];\n  *(buf0+0) = 0;\n  for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n    unsigned char val0 = (*(data1_3+Lidx0));\n    *(buf0+0) = ((int)((((uint)((*(buf0+0))))+((uint)(((int)((val0!=((unsigned char)(0u))))))))));\n  }\n  *(data0_1+0) = (*(buf0+0));\n}"
34 Ops.PROGRAM dtypes.void [31, 32, 33] ProgramInfo(params=(%1, %15), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CUDA", renderer="CUDA", arch="sm_89"))
35 Ops.SINK dtypes.void [30, 34]

