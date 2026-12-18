# tolk D89 golden=2182f6846184bea46f1c6b38e823990e
0 Ops.CONST dtypes.weakint [] 8
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.RANGE dtypes.i32 [2] (AxisType.LOOP, 0)
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 5
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.CMPLT dtypes.bool [3, 6]
8 Ops.CONST dtypes.weakint [] 1
9 Ops.BUFFER dtypes.f32 [8] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
10 Ops.AFTER dtypes.f32 [9, 3]
11 Ops.CONST dtypes.weakint [] 0
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.INDEX dtypes.f32 [10, 12]
14 Ops.CONST dtypes.weakfloat [] 0.0
15 Ops.CAST dtypes.f32 [14] dtypes.f32
16 Ops.STORE dtypes.void [13, 15]
17 Ops.CONST dtypes.weakint [] 32
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.WHERE dtypes.i32 [7, 18, 12]
20 Ops.AFTER dtypes.i32 [19, 3]
21 Ops.RANGE dtypes.i32 [20] (AxisType.WEAK, 1)
22 Ops.AFTER dtypes.f32 [9, 16, 21]
23 Ops.INDEX dtypes.f32 [22, 12]
24 Ops.LOAD dtypes.f32 [23]
25 Ops.CONST dtypes.weakint [] 256
26 Ops.PARAM dtypes.f32 [25] ParamArg(slot=0, dtype=dtypes.f32)
27 Ops.SHL dtypes.i32 [3, 6]
28 Ops.ADD dtypes.i32 [27, 21]
29 Ops.INDEX dtypes.f32 [26, 28]
30 Ops.LOAD dtypes.f32 [29]
31 Ops.ADD dtypes.f32 [24, 30]
32 Ops.STORE dtypes.void [23, 31]
33 Ops.END dtypes.void [32, 21]
34 Ops.AFTER dtypes.f32 [9, 33]
35 Ops.INDEX dtypes.f32 [34, 12]
36 Ops.LOAD dtypes.f32 [35]
37 Ops.WHERE dtypes.f32 [7, 36, 15]
38 Ops.STORE dtypes.void [4, 37]
39 Ops.END dtypes.void [38, 3]
40 Ops.SINK dtypes.void [39] KernelInfo(name="uniform_gate_reduce", optimized=True)
41 Ops.SINK dtypes.void [39] KernelInfo(name="uniform_gate_reduce", estimates=Estimates(ops=264, lds=1056, mem=1056), optimized=True)
42 Ops.LINEAR dtypes.void [25, 26, 0, 1, 8, 9, 2, 5, 6, 11, 12, 14, 15, 17, 18, 3, 7, 10, 13, 19, 20, 27, 16, 21, 22, 23, 24, 28, 29, 30, 31, 32, 33, 34, 35, 36, 4, 37, 38, 39, 41]
43 Ops.SOURCE dtypes.void [] "typedef unsigned int uint;\n#define INFINITY (__int_as_float(0x7f800000))\n#define NAN (__int_as_float(0x7fffffff))\ntemplate <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }\nextern \"C\" __global__ void __launch_bounds__(1) uniform_gate_reduce(float* data0_256, float* data1_8) {\n  float buf0[1];\n  for (int Lidx0 = 0; Lidx0 < 8; Lidx0++) {\n    bool alu0 = (Lidx0<5);\n    int alu1 = (alu0?32:0);\n    *(buf0+0) = 0.0f;\n    for (int Lidx1 = 0; Lidx1 < alu1; Lidx1++) {\n      float val0 = (*(data0_256+((Lidx0<<5)+Lidx1)));\n      *(buf0+0) = ((*(buf0+0))+val0);\n    }\n    float alu5 = (alu0?(*(buf0+0)):0.0f);\n    *(data1_8+Lidx0) = alu5;\n  }\n}"
44 Ops.PROGRAM dtypes.void [41, 42, 43] ProgramInfo(params=(%26, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="CUDA", renderer="CUDA", arch="sm_89"))
45 Ops.SINK dtypes.void [40, 44]

