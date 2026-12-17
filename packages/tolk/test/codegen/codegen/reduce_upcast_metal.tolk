# tolk D88 D89 golden=ec28ac90697c4ea6a6e3ea88243a54b0
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "lidx1"
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakfloat [] 0.0
6 Ops.CAST dtypes.f32 [5] dtypes.f32
7 Ops.CONST dtypes.weakint [] 1
8 Ops.ALLOC dtypes.f32 [7] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
9 Ops.AFTER dtypes.f32 [8, 3]
10 Ops.CONST dtypes.weakint [] 0
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.INDEX dtypes.f32 [9, 11]
13 Ops.STORE dtypes.void [12, 6]
14 Ops.CONST dtypes.weakint [] 2
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.RANGE dtypes.i32 [15] (AxisType.WEAK, 102)
17 Ops.AFTER dtypes.f32 [8, 13, 16]
18 Ops.INDEX dtypes.f32 [17, 11]
19 Ops.LOAD dtypes.f32 [18]
20 Ops.CONST dtypes.weakint [] 8
21 Ops.ALLOC dtypes.f32 [20] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
22 Ops.CAST dtypes.i32 [7] dtypes.i32
23 Ops.SHL dtypes.i32 [3, 22]
24 Ops.SPECIAL dtypes.i32 [15] "lidx0"
25 Ops.ADD dtypes.i32 [23, 24]
26 Ops.INDEX dtypes.f32 [21, 25]
27 Ops.CONST dtypes.weakint [] 3
28 Ops.PARAM dtypes.f32 [27] ParamArg(slot=1, dtype=dtypes.f32)
29 Ops.ADD dtypes.i32 [24, 3]
30 Ops.CONST dtypes.weakint [] -1
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.ADD dtypes.i32 [29, 31]
33 Ops.INDEX dtypes.f32 [28, 32]
34 Ops.CMPLT dtypes.bool [11, 29]
35 Ops.CMPLT dtypes.bool [29, 2]
36 Ops.AND dtypes.bool [34, 35]
37 Ops.LOAD dtypes.f32 [33, 6, 36]
38 Ops.PARAM dtypes.f32 [14] ParamArg(slot=2, dtype=dtypes.f32)
39 Ops.INDEX dtypes.f32 [38, 24]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.MUL dtypes.f32 [37, 40]
42 Ops.STORE dtypes.void [26, 41]
43 Ops.BARRIER dtypes.void [42]
44 Ops.AFTER dtypes.f32 [21, 43]
45 Ops.ADD dtypes.i32 [23, 16]
46 Ops.INDEX dtypes.f32 [44, 45]
47 Ops.LOAD dtypes.f32 [46]
48 Ops.ADD dtypes.f32 [19, 47]
49 Ops.STORE dtypes.void [18, 48]
50 Ops.END dtypes.void [49, 16]
51 Ops.AFTER dtypes.f32 [8, 50]
52 Ops.INDEX dtypes.f32 [51, 11]
53 Ops.LOAD dtypes.f32 [52]
54 Ops.CMPLT dtypes.bool [6, 53]
55 Ops.WHERE dtypes.f32 [54, 53, 6]
56 Ops.CMPEQ dtypes.bool [24, 11]
57 Ops.STORE dtypes.void [4, 55, 56]
58 Ops.SINK dtypes.void [57] KernelInfo(name="r_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
59 Ops.CONST dtypes.weakint [] 24
60 Ops.PARAM dtypes.u8 [59] ParamArg(slot=0, dtype=dtypes.u8, name="args")
61 Ops.BITCAST dtypes.u64 [60] dtypes.u64
62 Ops.INDEX dtypes.u64 [61, 11]
63 Ops.LOAD dtypes.u64 [62]
64 Ops.REFPARAM dtypes.f32 [0, 63] ParamArg(slot=0, dtype=dtypes.f32)
65 Ops.INDEX dtypes.f32 [64, 3]
66 Ops.BUFFER dtypes.f32 [7] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
67 Ops.AFTER dtypes.f32 [66, 3]
68 Ops.INDEX dtypes.f32 [67, 11]
69 Ops.STORE dtypes.void [68, 6]
70 Ops.AFTER dtypes.f32 [66, 69, 16]
71 Ops.INDEX dtypes.f32 [70, 11]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.BUFFER dtypes.f32 [20] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
74 Ops.INDEX dtypes.f32 [73, 25]
75 Ops.INDEX dtypes.u64 [61, 22]
76 Ops.LOAD dtypes.u64 [75]
77 Ops.REFPARAM dtypes.f32 [27, 76] ParamArg(slot=1, dtype=dtypes.f32)
78 Ops.INDEX dtypes.f32 [77, 32]
79 Ops.LOAD dtypes.f32 [78, 6, 36]
80 Ops.INDEX dtypes.u64 [61, 15]
81 Ops.LOAD dtypes.u64 [80]
82 Ops.REFPARAM dtypes.f32 [14, 81] ParamArg(slot=2, dtype=dtypes.f32)
83 Ops.INDEX dtypes.f32 [82, 24]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.MUL dtypes.f32 [79, 84]
86 Ops.STORE dtypes.void [74, 85]
87 Ops.BARRIER dtypes.void [86]
88 Ops.AFTER dtypes.f32 [73, 87]
89 Ops.INDEX dtypes.f32 [88, 45]
90 Ops.LOAD dtypes.f32 [89]
91 Ops.ADD dtypes.f32 [72, 90]
92 Ops.STORE dtypes.void [71, 91]
93 Ops.END dtypes.void [92, 16]
94 Ops.AFTER dtypes.f32 [66, 93]
95 Ops.INDEX dtypes.f32 [94, 11]
96 Ops.LOAD dtypes.f32 [95]
97 Ops.CMPLT dtypes.bool [6, 96]
98 Ops.WHERE dtypes.f32 [97, 96, 6]
99 Ops.STORE dtypes.void [65, 98]
100 Ops.SINK dtypes.void [99] KernelInfo(name="r_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=72, lds=192, mem=36), optimized=True)
101 Ops.IF dtypes.void [56, 65]
102 Ops.ENDIF dtypes.void [101]
103 Ops.LINEAR dtypes.void [59, 60, 7, 66, 20, 73, 22, 61, 75, 76, 14, 15, 80, 81, 24, 0, 2, 3, 27, 77, 30, 31, 29, 32, 78, 5, 6, 10, 11, 34, 35, 36, 79, 82, 83, 84, 67, 23, 25, 74, 85, 86, 87, 88, 68, 69, 16, 70, 71, 72, 45, 89, 90, 91, 92, 93, 62, 63, 94, 95, 96, 64, 65, 97, 56, 98, 101, 99, 102, 100]
104 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_2_4(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[8];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int lidx0 = lid.x; /* 2 */\n  int lidx1 = lid.y; /* 4 */\n  int alu0 = (lidx0+lidx1);\n  float val2 = (((0<alu0)&(alu0<4))?*(((device float*)(val0))+(alu0+-1)):0.0f);\n  float val3 = (*(((device float*)(val1))+lidx0));\n  int alu1 = (lidx1<<1);\n  *(buf1+(alu1+lidx0)) = (val2*val3);\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 2; Lidx102++) {\n    float val4 = (*(buf1+(alu1+Lidx102)));\n    *(buf0+0) = ((*(buf0+0))+val4);\n  }\n  unsigned long val5 = (*(((device unsigned long*)(args_24))+0));\n  float val6 = (*(buf0+0));\n  float alu7 = ((({volatile float z = 0.0f; z;})<val6)?val6:0.0f);\n  if ((lidx0==0)) {\n    *(((device float*)(val5))+lidx1) = alu7;\n  }\n}"
105 Ops.PROGRAM dtypes.void [100, 103, 104] ProgramInfo(local_size=(2, 4, 1), params=(%1, %28, %38), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
106 Ops.SINK dtypes.void [58, 105]

