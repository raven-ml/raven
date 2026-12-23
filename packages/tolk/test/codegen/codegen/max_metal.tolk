# tolk D89 D735 golden=c83a8b5c8444271f9b6d27cd829f761c
0 Ops.CONST dtypes.weakint [] 32
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 2
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx0"
5 Ops.CONST dtypes.weakint [] 4
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.SHL dtypes.i32 [4, 6]
8 Ops.CONST dtypes.weakint [] 16
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SPECIAL dtypes.i32 [9] "lidx0"
11 Ops.ADD dtypes.i32 [7, 10]
12 Ops.INDEX dtypes.f32 [1, 11]
13 Ops.CONST dtypes.weakint [] 1
14 Ops.BUFFER dtypes.f32 [13] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
15 Ops.AFTER dtypes.f32 [14, 4, 10]
16 Ops.CONST dtypes.weakint [] 0
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.INDEX dtypes.f32 [15, 17]
19 Ops.CONST dtypes.weakfloat [] -inf
20 Ops.CAST dtypes.f32 [19] dtypes.f32
21 Ops.STORE dtypes.void [18, 20]
22 Ops.RANGE dtypes.i32 [9] (AxisType.WEAK, 103)
23 Ops.AFTER dtypes.f32 [14, 21, 22]
24 Ops.INDEX dtypes.f32 [23, 17]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.CONST dtypes.weakint [] 256
27 Ops.BUFFER dtypes.f32 [26] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
28 Ops.SHL dtypes.i32 [10, 6]
29 Ops.SPECIAL dtypes.i32 [9] "lidx1"
30 Ops.ADD dtypes.i32 [28, 29]
31 Ops.INDEX dtypes.f32 [27, 30]
32 Ops.CONST dtypes.weakint [] 1024
33 Ops.PARAM dtypes.f32 [32] ParamArg(slot=1, dtype=dtypes.f32)
34 Ops.CONST dtypes.weakint [] 5
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.SHL dtypes.i32 [29, 35]
37 Ops.ADD dtypes.i32 [11, 36]
38 Ops.INDEX dtypes.f32 [33, 37]
39 Ops.LOAD dtypes.f32 [38]
40 Ops.CONST dtypes.weakint [] 512
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.ADD dtypes.i32 [37, 41]
43 Ops.INDEX dtypes.f32 [33, 42]
44 Ops.LOAD dtypes.f32 [43]
45 Ops.CMPLT dtypes.bool [39, 44]
46 Ops.WHERE dtypes.f32 [45, 44, 39]
47 Ops.STORE dtypes.void [31, 46]
48 Ops.BARRIER dtypes.void [47]
49 Ops.AFTER dtypes.f32 [27, 48]
50 Ops.ADD dtypes.i32 [28, 22]
51 Ops.INDEX dtypes.f32 [49, 50]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.CMPLT dtypes.bool [25, 52]
54 Ops.WHERE dtypes.f32 [53, 52, 25]
55 Ops.STORE dtypes.void [24, 54]
56 Ops.END dtypes.void [55, 22]
57 Ops.AFTER dtypes.f32 [14, 56]
58 Ops.INDEX dtypes.f32 [57, 17]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.CMPEQ dtypes.bool [29, 17]
61 Ops.STORE dtypes.void [12, 59, 60]
62 Ops.SINK dtypes.void [61] KernelInfo(name="r_2_16_16_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(0, AxisType.UPCAST))), optimized=True)
63 Ops.PARAM dtypes.u8 [8] ParamArg(slot=0, dtype=dtypes.u8, name="args")
64 Ops.BITCAST dtypes.u64 [63] dtypes.u64
65 Ops.INDEX dtypes.u64 [64, 17]
66 Ops.LOAD dtypes.u64 [65]
67 Ops.REFPARAM dtypes.f32 [0, 66] ParamArg(slot=0, dtype=dtypes.f32)
68 Ops.INDEX dtypes.f32 [67, 11]
69 Ops.CAST dtypes.i32 [13] dtypes.i32
70 Ops.INDEX dtypes.u64 [64, 69]
71 Ops.LOAD dtypes.u64 [70]
72 Ops.REFPARAM dtypes.f32 [32, 71] ParamArg(slot=1, dtype=dtypes.f32)
73 Ops.INDEX dtypes.f32 [72, 37]
74 Ops.LOAD dtypes.f32 [73]
75 Ops.INDEX dtypes.f32 [72, 42]
76 Ops.LOAD dtypes.f32 [75]
77 Ops.CMPLT dtypes.bool [74, 76]
78 Ops.WHERE dtypes.f32 [77, 76, 74]
79 Ops.STORE dtypes.void [31, 78]
80 Ops.BARRIER dtypes.void [79]
81 Ops.AFTER dtypes.f32 [27, 80]
82 Ops.INDEX dtypes.f32 [81, 50]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.CMPLT dtypes.bool [25, 83]
85 Ops.WHERE dtypes.f32 [84, 83, 25]
86 Ops.STORE dtypes.void [24, 85]
87 Ops.END dtypes.void [86, 22]
88 Ops.AFTER dtypes.f32 [14, 87]
89 Ops.INDEX dtypes.f32 [88, 17]
90 Ops.LOAD dtypes.f32 [89]
91 Ops.STORE dtypes.void [68, 90]
92 Ops.SINK dtypes.void [91] KernelInfo(name="r_2_16_16_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=17920, lds=40960, mem=4224), optimized=True)
93 Ops.IF dtypes.void [60, 68]
94 Ops.ENDIF dtypes.void [93]
95 Ops.LINEAR dtypes.void [8, 63, 13, 14, 26, 27, 64, 69, 70, 71, 2, 3, 4, 5, 6, 7, 9, 10, 11, 29, 32, 72, 34, 35, 36, 37, 73, 74, 40, 41, 42, 75, 76, 16, 17, 15, 18, 19, 20, 28, 30, 31, 77, 78, 79, 80, 81, 21, 22, 23, 24, 25, 50, 82, 83, 84, 85, 86, 87, 65, 66, 88, 89, 90, 0, 67, 68, 60, 93, 91, 94, 92]
96 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_2_16_16_2(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[256];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  int gidx0 = gid.x; /* 2 */\n  int lidx0 = lid.x; /* 16 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int lidx1 = lid.y; /* 16 */\n  int alu1 = (alu0+(lidx1<<5));\n  float val1 = (*(((device float*)(val0))+alu1));\n  float val2 = (*(((device float*)(val0))+(alu1+512)));\n  int alu2 = (lidx0<<4);\n  float alu3 = ((val1<val2)?val2:val1);\n  *(buf1+(alu2+lidx1)) = alu3;\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = ((float)(-INFINITY));\n  for (int Lidx103 = 0; Lidx103 < 16; Lidx103++) {\n    float val3 = (*(buf0+0));\n    float val4 = (*(buf1+(alu2+Lidx103)));\n    float alu7 = ((val3<val4)?val4:val3);\n    *(buf0+0) = alu7;\n  }\n  unsigned long val5 = (*(((device unsigned long*)(args_16))+0));\n  if ((lidx1==0)) {\n    *(((device float*)(val5))+alu0) = (*(buf0+0));\n  }\n}"
97 Ops.PROGRAM dtypes.void [92, 95, 96] ProgramInfo(global_size=(2, 1, 1), local_size=(16, 16, 1), params=(%1, %33), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
98 Ops.SINK dtypes.void [62, 97]

