# tolk D89 golden=ee333d4528a5da30fffad05bc198a16d
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] 0.0
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.STORE dtypes.void [6, 8]
10 Ops.CONST dtypes.weakint [] 16
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
13 Ops.SPECIAL dtypes.i32 [11] "lidx0"
14 Ops.AFTER dtypes.f32 [12, 13]
15 Ops.INDEX dtypes.f32 [14, 3]
16 Ops.STORE dtypes.void [15, 8]
17 Ops.RANGE dtypes.i32 [11] (AxisType.WEAK, 0)
18 Ops.AFTER dtypes.f32 [12, 16, 17]
19 Ops.INDEX dtypes.f32 [18, 3]
20 Ops.LOAD dtypes.f32 [19]
21 Ops.CONST dtypes.weakint [] 256
22 Ops.PARAM dtypes.f32 [21] ParamArg(slot=0, dtype=dtypes.f32)
23 Ops.CONST dtypes.weakint [] 4
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.SHL dtypes.i32 [17, 24]
26 Ops.ADD dtypes.i32 [25, 13]
27 Ops.INDEX dtypes.f32 [22, 26]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.ADD dtypes.f32 [20, 28]
30 Ops.STORE dtypes.void [19, 29]
31 Ops.END dtypes.void [30, 17]
32 Ops.AFTER dtypes.i32 [11, 31]
33 Ops.RANGE dtypes.i32 [32] (AxisType.WEAK, 101)
34 Ops.AFTER dtypes.f32 [5, 9, 33]
35 Ops.INDEX dtypes.f32 [34, 3]
36 Ops.LOAD dtypes.f32 [35]
37 Ops.BUFFER dtypes.f32 [10] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
38 Ops.INDEX dtypes.f32 [37, 13]
39 Ops.AFTER dtypes.f32 [12, 31]
40 Ops.INDEX dtypes.f32 [39, 3]
41 Ops.LOAD dtypes.f32 [40]
42 Ops.STORE dtypes.void [38, 41]
43 Ops.BARRIER dtypes.void [42]
44 Ops.AFTER dtypes.f32 [37, 43]
45 Ops.INDEX dtypes.f32 [44, 33]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.ADD dtypes.f32 [36, 46]
48 Ops.STORE dtypes.void [35, 47]
49 Ops.END dtypes.void [48, 33]
50 Ops.AFTER dtypes.f32 [5, 49]
51 Ops.INDEX dtypes.f32 [50, 3]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.CMPEQ dtypes.bool [13, 3]
54 Ops.STORE dtypes.void [4, 52, 53]
55 Ops.SINK dtypes.void [54] KernelInfo(name="sum_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)),), optimized=True)
56 Ops.PARAM dtypes.u8 [10] ParamArg(slot=0, dtype=dtypes.u8, name="args")
57 Ops.BITCAST dtypes.u64 [56] dtypes.u64
58 Ops.CAST dtypes.i32 [0] dtypes.i32
59 Ops.INDEX dtypes.u64 [57, 58]
60 Ops.LOAD dtypes.u64 [59]
61 Ops.REFPARAM dtypes.f32 [0, 60] ParamArg(slot=1, dtype=dtypes.f32)
62 Ops.INDEX dtypes.f32 [61, 3]
63 Ops.INDEX dtypes.u64 [57, 3]
64 Ops.LOAD dtypes.u64 [63]
65 Ops.REFPARAM dtypes.f32 [21, 64] ParamArg(slot=0, dtype=dtypes.f32)
66 Ops.INDEX dtypes.f32 [65, 26]
67 Ops.LOAD dtypes.f32 [66]
68 Ops.ADD dtypes.f32 [20, 67]
69 Ops.STORE dtypes.void [19, 68]
70 Ops.END dtypes.void [69, 17]
71 Ops.AFTER dtypes.i32 [11, 70]
72 Ops.RANGE dtypes.i32 [71] (AxisType.WEAK, 101)
73 Ops.AFTER dtypes.f32 [5, 9, 72]
74 Ops.INDEX dtypes.f32 [73, 3]
75 Ops.LOAD dtypes.f32 [74]
76 Ops.AFTER dtypes.f32 [12, 70]
77 Ops.INDEX dtypes.f32 [76, 3]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.STORE dtypes.void [38, 78]
80 Ops.BARRIER dtypes.void [79]
81 Ops.AFTER dtypes.f32 [37, 80]
82 Ops.INDEX dtypes.f32 [81, 72]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.ADD dtypes.f32 [75, 83]
85 Ops.STORE dtypes.void [74, 84]
86 Ops.END dtypes.void [85, 72]
87 Ops.AFTER dtypes.f32 [5, 86]
88 Ops.INDEX dtypes.f32 [87, 3]
89 Ops.LOAD dtypes.f32 [88]
90 Ops.STORE dtypes.void [62, 89]
91 Ops.SINK dtypes.void [90] KernelInfo(name="sum_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)),), estimates=Estimates(ops=528, lds=2176, mem=1028), optimized=True)
92 Ops.IF dtypes.void [53, 62]
93 Ops.ENDIF dtypes.void [92]
94 Ops.LINEAR dtypes.void [10, 56, 0, 5, 12, 37, 57, 2, 3, 63, 64, 7, 8, 11, 13, 14, 15, 21, 65, 23, 24, 16, 17, 18, 19, 20, 25, 26, 66, 67, 68, 69, 70, 76, 77, 78, 6, 71, 38, 79, 80, 81, 9, 72, 73, 74, 75, 82, 83, 84, 85, 86, 58, 59, 60, 87, 88, 89, 61, 62, 53, 92, 90, 93, 91]
95 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void sum_reduce(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  threadgroup __attribute__((aligned(16))) float buf2[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  int lidx0 = lid.x; /* 16 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    float val1 = (*(((device float*)(val0))+((Lidx0<<4)+lidx0)));\n    *(buf1+0) = ((*(buf1+0))+val1);\n  }\n  *(buf2+lidx0) = (*(buf1+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n    float val2 = (*(buf2+Lidx101));\n    *(buf0+0) = ((*(buf0+0))+val2);\n  }\n  unsigned long val3 = (*(((device unsigned long*)(args_16))+1));\n  if ((lidx0==0)) {\n    *(((device float*)(val3))+0) = (*(buf0+0));\n  }\n}"
96 Ops.PROGRAM dtypes.void [91, 94, 95] ProgramInfo(local_size=(16, 1, 1), params=(%22, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
97 Ops.SINK dtypes.void [55, 96]

