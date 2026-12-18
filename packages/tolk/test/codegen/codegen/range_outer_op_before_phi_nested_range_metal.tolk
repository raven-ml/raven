# tolk D89 golden=18a176bcfc5c348e1ffee93223e575f0
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] 0.0
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.STORE dtypes.void [6, 8]
10 Ops.CONST dtypes.weakint [] 2
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.RANGE dtypes.i32 [11] (AxisType.WEAK, 0)
13 Ops.AFTER dtypes.f32 [5, 9, 12]
14 Ops.INDEX dtypes.f32 [13, 3]
15 Ops.LOAD dtypes.f32 [14]
16 Ops.PARAM dtypes.f32 [10] ParamArg(slot=1, dtype=dtypes.f32)
17 Ops.INDEX dtypes.f32 [16, 12]
18 Ops.LOAD dtypes.f32 [17]
19 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
20 Ops.INDEX dtypes.f32 [19, 3]
21 Ops.LOAD dtypes.f32 [20]
22 Ops.ADD dtypes.f32 [18, 21]
23 Ops.ADD dtypes.f32 [15, 22]
24 Ops.STORE dtypes.void [14, 23]
25 Ops.END dtypes.void [24, 12]
26 Ops.AFTER dtypes.f32 [5, 25]
27 Ops.INDEX dtypes.f32 [26, 3]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.CONST dtypes.weakfloat [] 3.0
30 Ops.CAST dtypes.f32 [29] dtypes.f32
31 Ops.MUL dtypes.f32 [28, 30]
32 Ops.ADD dtypes.f32 [31, 21]
33 Ops.STORE dtypes.void [4, 32]
34 Ops.SINK dtypes.void [33] KernelInfo(name="r_2", optimized=True)
35 Ops.CONST dtypes.weakint [] 24
36 Ops.PARAM dtypes.u8 [35] ParamArg(slot=0, dtype=dtypes.u8, name="args")
37 Ops.BITCAST dtypes.u64 [36] dtypes.u64
38 Ops.INDEX dtypes.u64 [37, 3]
39 Ops.LOAD dtypes.u64 [38]
40 Ops.REFPARAM dtypes.f32 [0, 39] ParamArg(slot=0, dtype=dtypes.f32)
41 Ops.INDEX dtypes.f32 [40, 3]
42 Ops.CAST dtypes.i32 [0] dtypes.i32
43 Ops.INDEX dtypes.u64 [37, 42]
44 Ops.LOAD dtypes.u64 [43]
45 Ops.REFPARAM dtypes.f32 [10, 44] ParamArg(slot=1, dtype=dtypes.f32)
46 Ops.INDEX dtypes.f32 [45, 12]
47 Ops.LOAD dtypes.f32 [46]
48 Ops.INDEX dtypes.u64 [37, 11]
49 Ops.LOAD dtypes.u64 [48]
50 Ops.REFPARAM dtypes.f32 [0, 49] ParamArg(slot=2, dtype=dtypes.f32)
51 Ops.INDEX dtypes.f32 [50, 3]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.ADD dtypes.f32 [47, 52]
54 Ops.ADD dtypes.f32 [15, 53]
55 Ops.STORE dtypes.void [14, 54]
56 Ops.END dtypes.void [55, 12]
57 Ops.AFTER dtypes.f32 [5, 56]
58 Ops.INDEX dtypes.f32 [57, 3]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.MUL dtypes.f32 [59, 30]
61 Ops.ADD dtypes.f32 [60, 52]
62 Ops.STORE dtypes.void [41, 61]
63 Ops.SINK dtypes.void [62] KernelInfo(name="r_2", estimates=Estimates(ops=6, lds=16, mem=16), optimized=True)
64 Ops.LINEAR dtypes.void [35, 36, 0, 5, 37, 42, 43, 44, 10, 11, 48, 49, 2, 3, 50, 51, 52, 6, 7, 8, 45, 9, 12, 13, 14, 15, 46, 47, 53, 54, 55, 56, 38, 39, 57, 58, 59, 40, 41, 29, 30, 60, 61, 62, 63]
65 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_2(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  float val2 = (*(((device float*)(val1))+0));\n  *(buf0+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 2; Lidx0++) {\n    float val3 = (*(((device float*)(val0))+Lidx0));\n    *(buf0+0) = ((*(buf0+0))+(val3+val2));\n  }\n  unsigned long val4 = (*(((device unsigned long*)(args_24))+0));\n  *(((device float*)(val4))+0) = (((*(buf0+0))*3.0f)+val2);\n}"
66 Ops.PROGRAM dtypes.void [63, 64, 65] ProgramInfo(params=(%1, %16, %19), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
67 Ops.SINK dtypes.void [34, 66]

