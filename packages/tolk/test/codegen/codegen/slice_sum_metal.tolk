# tolk D743 golden=1f918e544f23d7d7095221745bc489e4
0 Ops.CONST dtypes.weakint [] 8
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
7 Ops.AFTER dtypes.f32 [6, 3]
8 Ops.CONST dtypes.weakint [] 0
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.INDEX dtypes.f32 [7, 9]
11 Ops.CONST dtypes.weakfloat [] 0.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.STORE dtypes.void [10, 12]
14 Ops.AFTER dtypes.f32 [7, 13]
15 Ops.INDEX dtypes.f32 [14, 9]
16 Ops.CONST dtypes.weakint [] 16
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.RANGE dtypes.i32 [17] (AxisType.LOOP, 1)
19 Ops.AFTER dtypes.f32 [14, 18]
20 Ops.INDEX dtypes.f32 [19, 9]
21 Ops.LOAD dtypes.f32 [20]
22 Ops.CONST dtypes.weakint [] 128
23 Ops.PARAM dtypes.f32 [22] ParamArg(slot=1, dtype=dtypes.f32)
24 Ops.CONST dtypes.weakint [] 4
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.SHL dtypes.i32 [3, 25]
27 Ops.ADD dtypes.i32 [18, 26]
28 Ops.INDEX dtypes.f32 [23, 27]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.ADD dtypes.f32 [21, 29]
31 Ops.STORE dtypes.void [15, 30]
32 Ops.END dtypes.void [31, 18]
33 Ops.AFTER dtypes.f32 [14, 32]
34 Ops.INDEX dtypes.f32 [33, 9]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.STORE dtypes.void [4, 35]
37 Ops.SINK dtypes.void [1, 36] KernelInfo(name="slice_sum_8_16", optimized=True)
38 Ops.PARAM dtypes.u8 [16] ParamArg(slot=0, dtype=dtypes.u8, name="args")
39 Ops.BITCAST dtypes.u64 [38] dtypes.u64
40 Ops.INDEX dtypes.u64 [39, 9]
41 Ops.LOAD dtypes.u64 [40]
42 Ops.REFPARAM dtypes.f32 [0, 41] ParamArg(slot=0, dtype=dtypes.f32)
43 Ops.INDEX dtypes.f32 [42, 3]
44 Ops.CAST dtypes.i32 [5] dtypes.i32
45 Ops.INDEX dtypes.u64 [39, 44]
46 Ops.LOAD dtypes.u64 [45]
47 Ops.REFPARAM dtypes.f32 [22, 46] ParamArg(slot=1, dtype=dtypes.f32)
48 Ops.INDEX dtypes.f32 [47, 27]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.ADD dtypes.f32 [21, 49]
51 Ops.STORE dtypes.void [15, 50]
52 Ops.END dtypes.void [51, 18]
53 Ops.AFTER dtypes.f32 [14, 52]
54 Ops.INDEX dtypes.f32 [53, 9]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.STORE dtypes.void [43, 55]
57 Ops.SINK dtypes.void [42, 56] KernelInfo(name="slice_sum_8_16", estimates=Estimates(ops=128, lds=544, mem=544), optimized=True)
58 Ops.LINEAR dtypes.void [16, 38, 5, 6, 39, 44, 45, 46, 0, 8, 9, 2, 3, 7, 10, 11, 12, 13, 14, 15, 17, 22, 47, 24, 25, 26, 18, 19, 20, 21, 27, 48, 49, 50, 51, 52, 40, 41, 53, 54, 55, 42, 43, 56, 57]
59 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void slice_sum_8_16(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  int gidx0 = gid.x; /* 8 */\n  *(buf0+0) = 0.0f;\n  for (int Lidx1 = 0; Lidx1 < 16; Lidx1++) {\n    float val1 = (*(((device float*)(val0))+(Lidx1+(gidx0<<4))));\n    *(buf0+0) = ((*(buf0+0))+val1);\n  }\n  unsigned long val2 = (*(((device unsigned long*)(args_16))+0));\n  *(((device float*)(val2))+gidx0) = (*(buf0+0));\n}"
60 Ops.PROGRAM dtypes.void [57, 58, 59] ProgramInfo(global_size=(8, 1, 1), params=(%1, %23), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
61 Ops.SINK dtypes.void [37, 60]

