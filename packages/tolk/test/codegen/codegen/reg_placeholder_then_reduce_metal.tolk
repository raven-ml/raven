# tolk D89 golden=9226b7e11cb959bdbbbe94833a3d61ee
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
7 Ops.AFTER dtypes.f32 [6, 3]
8 Ops.CONST dtypes.weakint [] 0
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.INDEX dtypes.f32 [7, 9]
11 Ops.CONST dtypes.weakfloat [] 0.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.STORE dtypes.void [10, 12]
14 Ops.CONST dtypes.weakint [] 8
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.RANGE dtypes.i32 [15] (AxisType.WEAK, 1)
17 Ops.AFTER dtypes.f32 [6, 13, 16]
18 Ops.INDEX dtypes.f32 [17, 9]
19 Ops.LOAD dtypes.f32 [18]
20 Ops.CONST dtypes.weakint [] 32
21 Ops.PARAM dtypes.f32 [20] ParamArg(slot=1, dtype=dtypes.f32)
22 Ops.CONST dtypes.weakint [] 3
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.SHL dtypes.i32 [3, 23]
25 Ops.ADD dtypes.i32 [24, 16]
26 Ops.INDEX dtypes.f32 [21, 25]
27 Ops.LOAD dtypes.f32 [26]
28 Ops.ADD dtypes.f32 [19, 27]
29 Ops.STORE dtypes.void [18, 28]
30 Ops.END dtypes.void [29, 16]
31 Ops.AFTER dtypes.f32 [6, 30]
32 Ops.INDEX dtypes.f32 [31, 9]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
35 Ops.AFTER dtypes.f32 [34, 3]
36 Ops.INDEX dtypes.f32 [34, 9]
37 Ops.INDEX dtypes.f32 [21, 24]
38 Ops.LOAD dtypes.f32 [37]
39 Ops.STORE dtypes.void [36, 38]
40 Ops.AFTER dtypes.f32 [35, 39]
41 Ops.INDEX dtypes.f32 [40, 9]
42 Ops.LOAD dtypes.f32 [41]
43 Ops.ADD dtypes.f32 [33, 42]
44 Ops.STORE dtypes.void [4, 43]
45 Ops.SINK dtypes.void [44] KernelInfo(name="r_4_8", optimized=True)
46 Ops.CONST dtypes.weakint [] 16
47 Ops.PARAM dtypes.u8 [46] ParamArg(slot=0, dtype=dtypes.u8, name="args")
48 Ops.BITCAST dtypes.u64 [47] dtypes.u64
49 Ops.INDEX dtypes.u64 [48, 9]
50 Ops.LOAD dtypes.u64 [49]
51 Ops.REFPARAM dtypes.f32 [0, 50] ParamArg(slot=0, dtype=dtypes.f32)
52 Ops.INDEX dtypes.f32 [51, 3]
53 Ops.CAST dtypes.i32 [5] dtypes.i32
54 Ops.INDEX dtypes.u64 [48, 53]
55 Ops.LOAD dtypes.u64 [54]
56 Ops.REFPARAM dtypes.f32 [20, 55] ParamArg(slot=1, dtype=dtypes.f32)
57 Ops.INDEX dtypes.f32 [56, 25]
58 Ops.LOAD dtypes.f32 [57]
59 Ops.ADD dtypes.f32 [19, 58]
60 Ops.STORE dtypes.void [18, 59]
61 Ops.END dtypes.void [60, 16]
62 Ops.AFTER dtypes.f32 [6, 61]
63 Ops.INDEX dtypes.f32 [62, 9]
64 Ops.LOAD dtypes.f32 [63]
65 Ops.INDEX dtypes.f32 [56, 24]
66 Ops.LOAD dtypes.f32 [65]
67 Ops.STORE dtypes.void [36, 66]
68 Ops.AFTER dtypes.f32 [35, 67]
69 Ops.INDEX dtypes.f32 [68, 9]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.ADD dtypes.f32 [64, 70]
72 Ops.STORE dtypes.void [52, 71]
73 Ops.SINK dtypes.void [72] KernelInfo(name="r_4_8", estimates=Estimates(ops=36, lds=160, mem=144), optimized=True)
74 Ops.LINEAR dtypes.void [46, 47, 5, 6, 34, 48, 53, 54, 55, 0, 8, 9, 2, 3, 7, 10, 11, 12, 14, 15, 20, 56, 22, 23, 24, 13, 16, 17, 18, 19, 25, 57, 58, 59, 60, 61, 49, 50, 62, 63, 64, 65, 66, 35, 36, 67, 68, 69, 70, 51, 52, 71, 72, 73]
75 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_4_8(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  int gidx0 = gid.x; /* 4 */\n  int alu0 = (gidx0<<3);\n  *(buf0+0) = 0.0f;\n  for (int Lidx1 = 0; Lidx1 < 8; Lidx1++) {\n    float val1 = (*(((device float*)(val0))+(alu0+Lidx1)));\n    *(buf0+0) = ((*(buf0+0))+val1);\n  }\n  unsigned long val2 = (*(((device unsigned long*)(args_16))+0));\n  float val3 = (*(((device float*)(val0))+alu0));\n  *(buf1+0) = val3;\n  *(((device float*)(val2))+gidx0) = ((*(buf0+0))+(*(buf1+0)));\n}"
76 Ops.PROGRAM dtypes.void [73, 74, 75] ProgramInfo(global_size=(4, 1, 1), params=(%1, %21), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
77 Ops.SINK dtypes.void [45, 76]

