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
84 Ops.IF dtypes.void [16]
85 Ops.ENDIF dtypes.void [84]
86 Ops.SINK dtypes.void [85] KernelInfo(name="r_4_4_8", estimates=Estimates(ops=1920, lds=8192, mem=528), optimized=True)
87 Ops.CONST dtypes.weakint [] 16
88 Ops.PARAM dtypes.u8 [87] ParamArg(slot=0, dtype=dtypes.u8, name="args")
89 Ops.BITCAST dtypes.u64 [88] dtypes.u64
90 Ops.INDEX dtypes.u64 [89, 17]
91 Ops.LOAD dtypes.u64 [90]
92 Ops.REFPARAM dtypes.f32 [26, 91] ParamArg(slot=1, dtype=dtypes.f32)
93 Ops.INDEX dtypes.f32 [92, 31]
94 Ops.LOAD dtypes.f32 [93]
95 Ops.STORE dtypes.void [25, 94]
96 Ops.BARRIER dtypes.void [95]
97 Ops.AFTER dtypes.f32 [20, 96]
98 Ops.INDEX dtypes.f32 [97, 49]
99 Ops.LOAD dtypes.f32 [98]
100 Ops.ADD dtypes.f32 [47, 99]
101 Ops.STORE dtypes.void [46, 100]
102 Ops.END dtypes.void [101, 44]
103 Ops.INDEX dtypes.u64 [89, 13]
104 Ops.LOAD dtypes.u64 [103]
105 Ops.AFTER dtypes.f32 [38, 102]
106 Ops.INDEX dtypes.f32 [105, 13]
107 Ops.LOAD dtypes.f32 [106]
108 Ops.REFPARAM dtypes.f32 [0, 104] ParamArg(slot=0, dtype=dtypes.f32)
109 Ops.AFTER dtypes.f32 [108, 3, 6]
110 Ops.INDEX dtypes.f32 [109, 8]
111 Ops.STORE dtypes.void [37, 107]
112 Ops.BARRIER dtypes.void [111]
113 Ops.AFTER dtypes.f32 [36, 112]
114 Ops.AFTER dtypes.i32 [13, 84]
115 Ops.AFTER dtypes.f32 [11, 8, 114]
116 Ops.INDEX dtypes.f32 [115, 13]
117 Ops.AFTER dtypes.i32 [2, 114]
118 Ops.AFTER dtypes.i32 [117, 114]
119 Ops.STORE dtypes.void [116, 42]
120 Ops.RANGE dtypes.i32 [118] (AxisType.WEAK, 101)
121 Ops.AFTER dtypes.f32 [11, 119, 120]
122 Ops.INDEX dtypes.f32 [121, 13]
123 Ops.LOAD dtypes.f32 [122]
124 Ops.INDEX dtypes.f32 [113, 120]
125 Ops.LOAD dtypes.f32 [124]
126 Ops.ADD dtypes.f32 [123, 125]
127 Ops.STORE dtypes.void [122, 126]
128 Ops.END dtypes.void [127, 120]
129 Ops.AFTER dtypes.f32 [11, 128]
130 Ops.INDEX dtypes.f32 [129, 13]
131 Ops.LOAD dtypes.f32 [130]
132 Ops.STORE dtypes.void [110, 131]
133 Ops.LINEAR dtypes.void [87, 88, 10, 11, 38, 19, 20, 0, 36, 89, 17, 90, 91, 2, 3, 4, 5, 6, 8, 21, 22, 23, 24, 26, 92, 28, 29, 30, 31, 93, 94, 12, 13, 25, 95, 96, 39, 40, 41, 42, 97, 43, 44, 45, 46, 47, 49, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 14, 15, 16, 37, 111, 112, 113, 12, 13, 84, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 85, 86]
134 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_4_4_8(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  threadgroup __attribute__((aligned(16))) float buf2[32];\n  threadgroup __attribute__((aligned(16))) float buf3[4];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  int lidx0 = lid.x; /* 4 */\n  int lidx1 = lid.y; /* 8 */\n  int gidx0 = gid.x; /* 4 */\n  int alu0 = (lidx0<<3);\n  int alu1 = (alu0+lidx1);\n  float val1 = (*(((device float*)(val0))+(alu1+(gidx0<<5))));\n  *(buf2+alu1) = val1;\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf1+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 8; Lidx102++) {\n    float val2 = (*(buf2+(alu0+Lidx102)));\n    *(buf1+0) = ((*(buf1+0))+val2);\n  }\n  unsigned long val3 = (*(((device unsigned long*)(args_16))+0));\n  *(buf3+lidx0) = (*(buf1+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if (((lidx0==0)&(lidx1==0))) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx101 = 0; Lidx101 < 4; Lidx101++) {\n      float val4 = (*(buf3+Lidx101));\n      *(buf0+0) = ((*(buf0+0))+val4);\n    }\n    *(((device float*)(val3))+gidx0) = (*(buf0+0));\n  }\n}"
135 Ops.PROGRAM dtypes.void [86, 133, 134] ProgramInfo(global_size=(4, 1, 1), local_size=(4, 8, 1), params=(%1, %27), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
136 Ops.SINK dtypes.void [83, 135]

