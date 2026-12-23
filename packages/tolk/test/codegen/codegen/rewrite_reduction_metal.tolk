# tolk D25 D89 D563 D735 golden=347a160454e764f2a015153ed4619c4c
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CAST dtypes.i32 [0] dtypes.i32
7 Ops.SPECIAL dtypes.i32 [6] "gidx0"
8 Ops.INDEX dtypes.f32 [5, 7]
9 Ops.CONST dtypes.weakint [] 1
10 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
11 Ops.CONST dtypes.weakint [] 0
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.CMPEQ dtypes.bool [4, 12]
14 Ops.CAST dtypes.i32 [9] dtypes.i32
15 Ops.WHERE dtypes.i32 [13, 14, 12]
16 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
17 Ops.INDEX dtypes.f32 [16, 4]
18 Ops.CONST dtypes.weakint [] 4096
19 Ops.PARAM dtypes.f32 [18] ParamArg(slot=1, dtype=dtypes.f32)
20 Ops.CONST dtypes.weakint [] 6
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.SHL dtypes.i32 [7, 21]
23 Ops.ADD dtypes.i32 [22, 4]
24 Ops.CONST dtypes.weakint [] 48
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.ADD dtypes.i32 [23, 25]
27 Ops.INDEX dtypes.f32 [19, 26]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.CONST dtypes.weakfloat [] 2.0
30 Ops.CAST dtypes.f32 [29] dtypes.f32
31 Ops.CONST dtypes.weakint [] 32
32 Ops.CAST dtypes.i32 [31] dtypes.i32
33 Ops.ADD dtypes.i32 [23, 32]
34 Ops.INDEX dtypes.f32 [19, 33]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.ADD dtypes.i32 [23, 3]
37 Ops.INDEX dtypes.f32 [19, 36]
38 Ops.LOAD dtypes.f32 [37]
39 Ops.INDEX dtypes.f32 [19, 23]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.MUL dtypes.f32 [40, 30]
42 Ops.MULACC dtypes.f32 [38, 30, 41]
43 Ops.MULACC dtypes.f32 [35, 30, 42]
44 Ops.MULACC dtypes.f32 [28, 30, 43]
45 Ops.STORE dtypes.void [17, 44]
46 Ops.BARRIER dtypes.void [45]
47 Ops.AFTER dtypes.i32 [15, 7, 4, 46]
48 Ops.RANGE dtypes.i32 [47] (AxisType.LOOP, 103)
49 Ops.AFTER dtypes.f32 [10, 7, 48]
50 Ops.INDEX dtypes.f32 [49, 12]
51 Ops.CONST dtypes.weakfloat [] 0.0
52 Ops.CAST dtypes.f32 [51] dtypes.f32
53 Ops.STORE dtypes.void [50, 52]
54 Ops.AFTER dtypes.i32 [3, 48]
55 Ops.AFTER dtypes.i32 [54, 48]
56 Ops.RANGE dtypes.i32 [55] (AxisType.WEAK, 102)
57 Ops.AFTER dtypes.f32 [10, 53, 56]
58 Ops.INDEX dtypes.f32 [57, 12]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.AFTER dtypes.f32 [16, 46]
61 Ops.INDEX dtypes.f32 [60, 56]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.ADD dtypes.f32 [59, 62]
64 Ops.STORE dtypes.void [58, 63]
65 Ops.END dtypes.void [64, 56]
66 Ops.AFTER dtypes.f32 [10, 65]
67 Ops.INDEX dtypes.f32 [66, 12]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.STORE dtypes.void [8, 68]
70 Ops.END dtypes.void [69, 48]
71 Ops.SINK dtypes.void [70] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), optimized=True)
72 Ops.IF dtypes.void [13]
73 Ops.ENDIF dtypes.void [72]
74 Ops.SINK dtypes.void [73] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=24576, lds=90112, mem=16640), optimized=True)
75 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
76 Ops.BITCAST dtypes.u64 [75] dtypes.u64
77 Ops.INDEX dtypes.u64 [76, 12]
78 Ops.LOAD dtypes.u64 [77]
79 Ops.INDEX dtypes.u64 [76, 14]
80 Ops.LOAD dtypes.u64 [79]
81 Ops.REFPARAM dtypes.f32 [18, 80] ParamArg(slot=1, dtype=dtypes.f32)
82 Ops.INDEX dtypes.f32 [81, 26]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.INDEX dtypes.f32 [81, 33]
85 Ops.LOAD dtypes.f32 [84]
86 Ops.INDEX dtypes.f32 [81, 36]
87 Ops.LOAD dtypes.f32 [86]
88 Ops.INDEX dtypes.f32 [81, 23]
89 Ops.LOAD dtypes.f32 [88]
90 Ops.REFPARAM dtypes.f32 [0, 78] ParamArg(slot=0, dtype=dtypes.f32)
91 Ops.AFTER dtypes.f32 [90, 4]
92 Ops.INDEX dtypes.f32 [91, 7]
93 Ops.MUL dtypes.f32 [89, 30]
94 Ops.MULACC dtypes.f32 [87, 30, 93]
95 Ops.MULACC dtypes.f32 [85, 30, 94]
96 Ops.MULACC dtypes.f32 [83, 30, 95]
97 Ops.STORE dtypes.void [17, 96]
98 Ops.BARRIER dtypes.void [97]
99 Ops.AFTER dtypes.f32 [16, 98]
100 Ops.AFTER dtypes.i32 [12, 72]
101 Ops.AFTER dtypes.f32 [10, 7, 100]
102 Ops.INDEX dtypes.f32 [101, 12]
103 Ops.AFTER dtypes.i32 [3, 100]
104 Ops.AFTER dtypes.i32 [103, 100]
105 Ops.STORE dtypes.void [102, 52]
106 Ops.RANGE dtypes.i32 [104] (AxisType.WEAK, 102)
107 Ops.AFTER dtypes.f32 [10, 105, 106]
108 Ops.INDEX dtypes.f32 [107, 12]
109 Ops.LOAD dtypes.f32 [108]
110 Ops.INDEX dtypes.f32 [99, 106]
111 Ops.LOAD dtypes.f32 [110]
112 Ops.ADD dtypes.f32 [109, 111]
113 Ops.STORE dtypes.void [108, 112]
114 Ops.END dtypes.void [113, 106]
115 Ops.AFTER dtypes.f32 [10, 114]
116 Ops.INDEX dtypes.f32 [115, 12]
117 Ops.LOAD dtypes.f32 [116]
118 Ops.STORE dtypes.void [92, 117]
119 Ops.LINEAR dtypes.void [2, 75, 9, 10, 16, 76, 11, 12, 77, 78, 14, 79, 80, 0, 3, 4, 6, 7, 18, 81, 20, 21, 22, 23, 24, 25, 26, 82, 83, 31, 32, 33, 84, 85, 36, 86, 87, 88, 89, 90, 91, 92, 13, 17, 29, 30, 93, 94, 95, 96, 97, 98, 51, 52, 99, 11, 12, 72, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 73, 74]
120 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_64_16_4(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+1));\n  int lidx0 = lid.x; /* 16 */\n  int gidx0 = gid.x; /* 64 */\n  int alu0 = ((gidx0<<6)+lidx0);\n  float val2 = (*(((device float*)(val1))+(alu0+48)));\n  float val3 = (*(((device float*)(val1))+(alu0+32)));\n  float val4 = (*(((device float*)(val1))+(alu0+16)));\n  float val5 = (*(((device float*)(val1))+alu0));\n  *(buf1+lidx0) = fma(val2,2.0f,fma(val3,2.0f,fma(val4,2.0f,(val5*2.0f))));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if ((lidx0==0)) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n      float val6 = (*(buf1+Lidx102));\n      *(buf0+0) = ((*(buf0+0))+val6);\n    }\n    *(((device float*)(val0))+gidx0) = (*(buf0+0));\n  }\n}"
121 Ops.PROGRAM dtypes.void [74, 119, 120] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %19), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
122 Ops.SINK dtypes.void [71, 121]

