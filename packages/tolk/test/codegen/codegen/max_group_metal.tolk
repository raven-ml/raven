# tolk D563 golden=f2030271dfcb6227d056f9c4050a64d1
0 Ops.CONST dtypes.weakint [] 32
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 8
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CAST dtypes.i32 [0] dtypes.i32
7 Ops.SPECIAL dtypes.i32 [6] "gidx0"
8 Ops.INDEX dtypes.f32 [5, 7]
9 Ops.CONST dtypes.weakint [] 1
10 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
11 Ops.CONST dtypes.weakint [] 0
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.CMPEQ dtypes.bool [4, 12]
14 Ops.CAST dtypes.i32 [9] dtypes.i32
15 Ops.WHERE dtypes.i32 [13, 14, 12]
16 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
17 Ops.INDEX dtypes.f32 [16, 4]
18 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
19 Ops.AFTER dtypes.f32 [18, 4, 7]
20 Ops.INDEX dtypes.f32 [19, 12]
21 Ops.CONST dtypes.weakfloat [] -inf
22 Ops.CAST dtypes.f32 [21] dtypes.f32
23 Ops.STORE dtypes.void [20, 22]
24 Ops.CONST dtypes.weakint [] 4
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.RANGE dtypes.i32 [25] (AxisType.WEAK, 0)
27 Ops.AFTER dtypes.f32 [18, 23, 26]
28 Ops.INDEX dtypes.f32 [27, 12]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.CONST dtypes.weakint [] 1024
31 Ops.PARAM dtypes.f32 [30] ParamArg(slot=1, dtype=dtypes.f32)
32 Ops.CONST dtypes.weakint [] 5
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.SHL dtypes.i32 [4, 33]
35 Ops.SHL dtypes.i32 [26, 3]
36 Ops.ADD dtypes.i32 [34, 35]
37 Ops.ADD dtypes.i32 [36, 7]
38 Ops.INDEX dtypes.f32 [31, 37]
39 Ops.LOAD dtypes.f32 [38]
40 Ops.CMPLT dtypes.bool [29, 39]
41 Ops.WHERE dtypes.f32 [40, 39, 29]
42 Ops.STORE dtypes.void [28, 41]
43 Ops.END dtypes.void [42, 26]
44 Ops.AFTER dtypes.f32 [18, 43]
45 Ops.INDEX dtypes.f32 [44, 12]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.STORE dtypes.void [17, 46]
48 Ops.BARRIER dtypes.void [47]
49 Ops.AFTER dtypes.i32 [15, 7, 4, 48]
50 Ops.AFTER dtypes.i32 [49, 43]
51 Ops.RANGE dtypes.i32 [50] (AxisType.LOOP, 103)
52 Ops.AFTER dtypes.f32 [10, 7, 51]
53 Ops.INDEX dtypes.f32 [52, 12]
54 Ops.STORE dtypes.void [53, 22]
55 Ops.AFTER dtypes.i32 [3, 51]
56 Ops.AFTER dtypes.i32 [55, 51]
57 Ops.RANGE dtypes.i32 [56] (AxisType.WEAK, 102)
58 Ops.AFTER dtypes.f32 [10, 54, 57]
59 Ops.INDEX dtypes.f32 [58, 12]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.AFTER dtypes.f32 [16, 48]
62 Ops.INDEX dtypes.f32 [61, 57]
63 Ops.LOAD dtypes.f32 [62]
64 Ops.CMPLT dtypes.bool [60, 63]
65 Ops.WHERE dtypes.f32 [64, 63, 60]
66 Ops.STORE dtypes.void [59, 65]
67 Ops.END dtypes.void [66, 57]
68 Ops.AFTER dtypes.f32 [10, 67]
69 Ops.INDEX dtypes.f32 [68, 12]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.STORE dtypes.void [8, 70]
72 Ops.END dtypes.void [71, 51]
73 Ops.SINK dtypes.void [72] KernelInfo(name="r_32_8_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(8, AxisType.LOCAL)),), optimized=True)
74 Ops.IF dtypes.void [13]
75 Ops.ENDIF dtypes.void [74]
76 Ops.SINK dtypes.void [75] KernelInfo(name="r_32_8_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(8, AxisType.LOCAL)),), estimates=Estimates(ops=6400, lds=14336, mem=4224), optimized=True)
77 Ops.CONST dtypes.weakint [] 16
78 Ops.PARAM dtypes.u8 [77] ParamArg(slot=0, dtype=dtypes.u8, name="args")
79 Ops.BITCAST dtypes.u64 [78] dtypes.u64
80 Ops.INDEX dtypes.u64 [79, 14]
81 Ops.LOAD dtypes.u64 [80]
82 Ops.REFPARAM dtypes.f32 [30, 81] ParamArg(slot=1, dtype=dtypes.f32)
83 Ops.INDEX dtypes.f32 [82, 37]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.CMPLT dtypes.bool [29, 84]
86 Ops.WHERE dtypes.f32 [85, 84, 29]
87 Ops.STORE dtypes.void [28, 86]
88 Ops.END dtypes.void [87, 26]
89 Ops.INDEX dtypes.u64 [79, 12]
90 Ops.LOAD dtypes.u64 [89]
91 Ops.AFTER dtypes.f32 [18, 88]
92 Ops.INDEX dtypes.f32 [91, 12]
93 Ops.LOAD dtypes.f32 [92]
94 Ops.REFPARAM dtypes.f32 [0, 90] ParamArg(slot=0, dtype=dtypes.f32)
95 Ops.AFTER dtypes.f32 [94, 4]
96 Ops.INDEX dtypes.f32 [95, 7]
97 Ops.STORE dtypes.void [17, 93]
98 Ops.BARRIER dtypes.void [97]
99 Ops.AFTER dtypes.f32 [16, 98]
100 Ops.AFTER dtypes.i32 [12, 74]
101 Ops.AFTER dtypes.f32 [10, 7, 100]
102 Ops.INDEX dtypes.f32 [101, 12]
103 Ops.AFTER dtypes.i32 [3, 100]
104 Ops.AFTER dtypes.i32 [103, 100]
105 Ops.STORE dtypes.void [102, 22]
106 Ops.RANGE dtypes.i32 [104] (AxisType.WEAK, 102)
107 Ops.AFTER dtypes.f32 [10, 105, 106]
108 Ops.INDEX dtypes.f32 [107, 12]
109 Ops.LOAD dtypes.f32 [108]
110 Ops.INDEX dtypes.f32 [99, 106]
111 Ops.LOAD dtypes.f32 [110]
112 Ops.CMPLT dtypes.bool [109, 111]
113 Ops.WHERE dtypes.f32 [112, 111, 109]
114 Ops.STORE dtypes.void [108, 113]
115 Ops.END dtypes.void [114, 106]
116 Ops.AFTER dtypes.f32 [10, 115]
117 Ops.INDEX dtypes.f32 [116, 12]
118 Ops.LOAD dtypes.f32 [117]
119 Ops.STORE dtypes.void [96, 118]
120 Ops.LINEAR dtypes.void [77, 78, 9, 10, 18, 2, 16, 79, 14, 80, 81, 0, 11, 12, 3, 4, 6, 7, 19, 20, 21, 22, 24, 25, 30, 82, 32, 33, 34, 23, 26, 27, 28, 29, 35, 36, 37, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 13, 17, 97, 98, 99, 11, 12, 74, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 75, 76]
121 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_32_8_4(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  threadgroup __attribute__((aligned(16))) float buf2[8];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  int lidx0 = lid.x; /* 8 */\n  int gidx0 = gid.x; /* 32 */\n  *(buf1+0) = ((float)(-INFINITY));\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    float val1 = (*(buf1+0));\n    float val2 = (*(((device float*)(val0))+((lidx0<<5)+(Lidx0<<8)+gidx0)));\n    float alu1 = ((val1<val2)?val2:val1);\n    *(buf1+0) = alu1;\n  }\n  unsigned long val3 = (*(((device unsigned long*)(args_16))+0));\n  *(buf2+lidx0) = (*(buf1+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if ((lidx0==0)) {\n    *(buf0+0) = ((float)(-INFINITY));\n    for (int Lidx102 = 0; Lidx102 < 8; Lidx102++) {\n      float val4 = (*(buf0+0));\n      float val5 = (*(buf2+Lidx102));\n      float alu8 = ((val4<val5)?val5:val4);\n      *(buf0+0) = alu8;\n    }\n    *(((device float*)(val3))+gidx0) = (*(buf0+0));\n  }\n}"
122 Ops.PROGRAM dtypes.void [76, 120, 121] ProgramInfo(global_size=(32, 1, 1), local_size=(8, 1, 1), params=(%1, %31), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
123 Ops.SINK dtypes.void [73, 122]

