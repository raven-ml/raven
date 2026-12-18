# tolk D88 D89 golden=747fd14e1cd4ba83962f120f58ea6717
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "lidx1"
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakfloat [] 0.0
6 Ops.CAST dtypes.f32 [5] dtypes.f32
7 Ops.CONST dtypes.weakint [] 1
8 Ops.BUFFER dtypes.f32 [7] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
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
21 Ops.BUFFER dtypes.f32 [20] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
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
66 Ops.INDEX dtypes.u64 [61, 22]
67 Ops.LOAD dtypes.u64 [66]
68 Ops.REFPARAM dtypes.f32 [27, 67] ParamArg(slot=1, dtype=dtypes.f32)
69 Ops.INDEX dtypes.f32 [68, 32]
70 Ops.LOAD dtypes.f32 [69, 6, 36]
71 Ops.INDEX dtypes.u64 [61, 15]
72 Ops.LOAD dtypes.u64 [71]
73 Ops.REFPARAM dtypes.f32 [14, 72] ParamArg(slot=2, dtype=dtypes.f32)
74 Ops.INDEX dtypes.f32 [73, 24]
75 Ops.LOAD dtypes.f32 [74]
76 Ops.MUL dtypes.f32 [70, 75]
77 Ops.STORE dtypes.void [26, 76]
78 Ops.BARRIER dtypes.void [77]
79 Ops.AFTER dtypes.f32 [21, 78]
80 Ops.INDEX dtypes.f32 [79, 45]
81 Ops.LOAD dtypes.f32 [80]
82 Ops.ADD dtypes.f32 [19, 81]
83 Ops.STORE dtypes.void [18, 82]
84 Ops.END dtypes.void [83, 16]
85 Ops.AFTER dtypes.f32 [8, 84]
86 Ops.INDEX dtypes.f32 [85, 11]
87 Ops.LOAD dtypes.f32 [86]
88 Ops.CMPLT dtypes.bool [6, 87]
89 Ops.WHERE dtypes.f32 [88, 87, 6]
90 Ops.STORE dtypes.void [65, 89]
91 Ops.SINK dtypes.void [90] KernelInfo(name="r_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=72, lds=192, mem=36), optimized=True)
92 Ops.IF dtypes.void [56, 65]
93 Ops.ENDIF dtypes.void [92]
94 Ops.LINEAR dtypes.void [59, 60, 7, 8, 20, 21, 61, 22, 66, 67, 0, 10, 11, 2, 3, 5, 6, 14, 15, 24, 27, 68, 29, 30, 31, 32, 69, 34, 35, 36, 70, 71, 72, 73, 74, 75, 9, 12, 23, 25, 26, 76, 77, 78, 79, 13, 16, 17, 18, 19, 45, 80, 81, 82, 83, 84, 62, 63, 85, 86, 87, 64, 65, 88, 89, 56, 92, 90, 93, 91]
95 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_2_4(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[8];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  int lidx1 = lid.y; /* 4 */\n  int lidx0 = lid.x; /* 2 */\n  int alu0 = (lidx0+lidx1);\n  float val1 = (((0<alu0)&(alu0<4))?*(((device float*)(val0))+(alu0+-1)):0.0f);\n  unsigned long val2 = (*(((device unsigned long*)(args_24))+2));\n  float val3 = (*(((device float*)(val2))+lidx0));\n  int alu1 = (lidx1<<1);\n  *(buf1+(alu1+lidx0)) = (val1*val3);\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 2; Lidx102++) {\n    float val4 = (*(buf1+(alu1+Lidx102)));\n    *(buf0+0) = ((*(buf0+0))+val4);\n  }\n  unsigned long val5 = (*(((device unsigned long*)(args_24))+0));\n  float val6 = (*(buf0+0));\n  float alu7 = ((({volatile float z = 0.0f; z;})<val6)?val6:0.0f);\n  if ((lidx0==0)) {\n    *(((device float*)(val5))+lidx1) = alu7;\n  }\n}"
96 Ops.PROGRAM dtypes.void [91, 94, 95] ProgramInfo(local_size=(2, 4, 1), params=(%1, %28, %38), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
97 Ops.SINK dtypes.void [58, 96]

