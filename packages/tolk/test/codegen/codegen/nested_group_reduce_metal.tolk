# tolk D563 golden=fe16cb714d467ae19e8fa59bfeb16789
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "lidx0"
4 Ops.CONST dtypes.weakint [] 8
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.SPECIAL dtypes.i32 [5] "lidx1"
7 Ops.AFTER dtypes.f32 [1, 3, 6]
8 Ops.SPECIAL dtypes.i32 [2] "gidx0"
9 Ops.INDEX dtypes.f32 [7, 8]
10 Ops.CONST dtypes.weakint [] 1
11 Ops.BUFFER dtypes.f32 [10] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
12 Ops.CONST dtypes.weakint [] 0
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.CMPEQ dtypes.bool [3, 13]
15 Ops.CMPEQ dtypes.bool [6, 13]
16 Ops.AND dtypes.bool [14, 15]
17 Ops.CAST dtypes.i32 [10] dtypes.i32
18 Ops.WHERE dtypes.i32 [16, 17, 13]
19 Ops.CONST dtypes.weakint [] 32
20 Ops.BUFFER dtypes.f32 [19] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
21 Ops.CONST dtypes.weakint [] 3
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.SHL dtypes.i32 [3, 22]
24 Ops.ADD dtypes.i32 [23, 6]
25 Ops.INDEX dtypes.f32 [20, 24]
26 Ops.CONST dtypes.weakint [] 128
27 Ops.PARAM dtypes.f32 [26] ParamArg(slot=1, dtype=dtypes.f32)
28 Ops.CONST dtypes.weakint [] 5
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.SHL dtypes.i32 [8, 29]
31 Ops.ADD dtypes.i32 [24, 30]
32 Ops.INDEX dtypes.f32 [27, 31]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.STORE dtypes.void [25, 33]
35 Ops.BARRIER dtypes.void [34]
36 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=7, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
37 Ops.INDEX dtypes.f32 [36, 3]
38 Ops.BUFFER dtypes.f32 [10] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
39 Ops.AFTER dtypes.f32 [38, 3, 8]
40 Ops.INDEX dtypes.f32 [39, 13]
41 Ops.CONST dtypes.weakfloat [] 0.0
42 Ops.CAST dtypes.f32 [41] dtypes.f32
43 Ops.STORE dtypes.void [40, 42]
44 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 102)
45 Ops.AFTER dtypes.f32 [38, 43, 44]
46 Ops.INDEX dtypes.f32 [45, 13]
47 Ops.LOAD dtypes.f32 [46]
48 Ops.AFTER dtypes.f32 [20, 35]
49 Ops.ADD dtypes.i32 [23, 44]
50 Ops.INDEX dtypes.f32 [48, 49]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.ADD dtypes.f32 [47, 51]
53 Ops.STORE dtypes.void [46, 52]
54 Ops.END dtypes.void [53, 44]
55 Ops.AFTER dtypes.f32 [38, 54]
56 Ops.INDEX dtypes.f32 [55, 13]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.STORE dtypes.void [37, 57]
59 Ops.BARRIER dtypes.void [58]
60 Ops.AFTER dtypes.i32 [18, 8, 3, 6, 35, 59]
61 Ops.AFTER dtypes.i32 [60, 54]
62 Ops.RANGE dtypes.i32 [61] (AxisType.LOOP, 103)
63 Ops.AFTER dtypes.f32 [11, 8, 62]
64 Ops.INDEX dtypes.f32 [63, 13]
65 Ops.STORE dtypes.void [64, 42]
66 Ops.AFTER dtypes.i32 [2, 62]
67 Ops.AFTER dtypes.i32 [66, 62]
68 Ops.RANGE dtypes.i32 [67] (AxisType.WEAK, 101)
69 Ops.AFTER dtypes.f32 [11, 65, 68]
70 Ops.INDEX dtypes.f32 [69, 13]
71 Ops.LOAD dtypes.f32 [70]
72 Ops.AFTER dtypes.f32 [36, 59]
73 Ops.INDEX dtypes.f32 [72, 68]
74 Ops.LOAD dtypes.f32 [73]
75 Ops.ADD dtypes.f32 [71, 74]
76 Ops.STORE dtypes.void [70, 75]
77 Ops.END dtypes.void [76, 68]
78 Ops.AFTER dtypes.f32 [11, 77]
79 Ops.INDEX dtypes.f32 [78, 13]
80 Ops.LOAD dtypes.f32 [79]
81 Ops.STORE dtypes.void [9, 80]
82 Ops.END dtypes.void [81, 62]
83 Ops.SINK dtypes.void [82] KernelInfo(name="r_4_4_8", optimized=True)
84 Ops.CONST dtypes.weakint [] 16
85 Ops.PARAM dtypes.u8 [84] ParamArg(slot=0, dtype=dtypes.u8, name="args")
86 Ops.BITCAST dtypes.u64 [85] dtypes.u64
87 Ops.INDEX dtypes.u64 [86, 13]
88 Ops.LOAD dtypes.u64 [87]
89 Ops.REFPARAM dtypes.f32 [0, 88] ParamArg(slot=0, dtype=dtypes.f32)
90 Ops.AFTER dtypes.f32 [89, 3, 6]
91 Ops.INDEX dtypes.f32 [90, 8]
92 Ops.INDEX dtypes.u64 [86, 17]
93 Ops.LOAD dtypes.u64 [92]
94 Ops.REFPARAM dtypes.f32 [26, 93] ParamArg(slot=1, dtype=dtypes.f32)
95 Ops.INDEX dtypes.f32 [94, 31]
96 Ops.LOAD dtypes.f32 [95]
97 Ops.STORE dtypes.void [25, 96]
98 Ops.BARRIER dtypes.void [97]
99 Ops.AFTER dtypes.f32 [20, 98]
100 Ops.INDEX dtypes.f32 [99, 49]
101 Ops.LOAD dtypes.f32 [100]
102 Ops.ADD dtypes.f32 [47, 101]
103 Ops.STORE dtypes.void [46, 102]
104 Ops.END dtypes.void [103, 44]
105 Ops.AFTER dtypes.f32 [38, 104]
106 Ops.INDEX dtypes.f32 [105, 13]
107 Ops.LOAD dtypes.f32 [106]
108 Ops.STORE dtypes.void [37, 107]
109 Ops.BARRIER dtypes.void [108]
110 Ops.AFTER dtypes.i32 [18, 8, 3, 6, 98, 109]
111 Ops.AFTER dtypes.i32 [110, 104]
112 Ops.RANGE dtypes.i32 [111] (AxisType.LOOP, 103)
113 Ops.AFTER dtypes.f32 [11, 8, 112]
114 Ops.INDEX dtypes.f32 [113, 13]
115 Ops.STORE dtypes.void [114, 42]
116 Ops.AFTER dtypes.i32 [2, 112]
117 Ops.AFTER dtypes.i32 [116, 112]
118 Ops.RANGE dtypes.i32 [117] (AxisType.WEAK, 101)
119 Ops.AFTER dtypes.f32 [11, 115, 118]
120 Ops.INDEX dtypes.f32 [119, 13]
121 Ops.LOAD dtypes.f32 [120]
122 Ops.AFTER dtypes.f32 [36, 109]
123 Ops.INDEX dtypes.f32 [122, 118]
124 Ops.LOAD dtypes.f32 [123]
125 Ops.ADD dtypes.f32 [121, 124]
126 Ops.STORE dtypes.void [120, 125]
127 Ops.END dtypes.void [126, 118]
128 Ops.AFTER dtypes.f32 [11, 127]
129 Ops.INDEX dtypes.f32 [128, 13]
130 Ops.LOAD dtypes.f32 [129]
131 Ops.STORE dtypes.void [91, 130]
132 Ops.END dtypes.void [131, 112]
133 Ops.SINK dtypes.void [132] KernelInfo(name="r_4_4_8", estimates=Estimates(ops=2048, lds=8192, mem=528), optimized=True)
134 Ops.LINEAR dtypes.void [84, 85, 10, 11, 38, 19, 20, 0, 36, 86, 17, 92, 93, 2, 3, 4, 5, 6, 8, 21, 22, 23, 24, 26, 94, 28, 29, 30, 31, 95, 96, 12, 13, 25, 97, 98, 39, 40, 41, 42, 99, 43, 44, 45, 46, 47, 49, 100, 101, 102, 103, 104, 87, 88, 105, 106, 107, 89, 90, 91, 14, 15, 16, 18, 37, 108, 109, 110, 111, 122, 112, 113, 114, 116, 117, 115, 118, 119, 120, 121, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133]
135 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_4_4_8(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  threadgroup __attribute__((aligned(16))) float buf2[32];\n  threadgroup __attribute__((aligned(16))) float buf3[4];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  int lidx0 = lid.x; /* 4 */\n  int lidx1 = lid.y; /* 8 */\n  int gidx0 = gid.x; /* 4 */\n  int alu0 = (lidx0<<3);\n  int alu1 = (alu0+lidx1);\n  float val1 = (*(((device float*)(val0))+(alu1+(gidx0<<5))));\n  *(buf2+alu1) = val1;\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf1+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 8; Lidx102++) {\n    float val2 = (*(buf2+(alu0+Lidx102)));\n    *(buf1+0) = ((*(buf1+0))+val2);\n  }\n  unsigned long val3 = (*(((device unsigned long*)(args_16))+0));\n  int alu7 = (((lidx0==0)&(lidx1==0))?1:0);\n  *(buf3+lidx0) = (*(buf1+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  for (int Lidx103 = 0; Lidx103 < alu7; Lidx103++) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx101 = 0; Lidx101 < 4; Lidx101++) {\n      float val4 = (*(buf3+Lidx101));\n      *(buf0+0) = ((*(buf0+0))+val4);\n    }\n    *(((device float*)(val3))+gidx0) = (*(buf0+0));\n  }\n}"
136 Ops.PROGRAM dtypes.void [133, 134, 135] ProgramInfo(global_size=(4, 1, 1), local_size=(4, 8, 1), params=(%1, %27), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
137 Ops.SINK dtypes.void [83, 136]

