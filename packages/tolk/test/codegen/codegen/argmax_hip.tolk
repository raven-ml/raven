# tolk D89 D342 D735 golden=c439ff8c9c2cde98717d7aebb44b2ba9
0 Ops.CONST dtypes.weakint [] 32
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
4 Ops.INDEX dtypes.i32 [1, 3]
5 Ops.CONST dtypes.weakint [] 16
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.CONST dtypes.weakint [] 512
8 Ops.PARAM dtypes.f32 [7] ParamArg(slot=1, dtype=dtypes.f32)
9 Ops.CONST dtypes.weakint [] 4
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHL dtypes.i32 [3, 10]
12 Ops.SHRINK dtypes.f32 [8, 11, 10]
13 Ops.LOAD dtypes.f32 [12]
14 Ops.CONST dtypes.weakint [] 0
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.INDEX dtypes.f32 [13, 15]
17 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
18 Ops.INDEX dtypes.f32 [17, 3]
19 Ops.LOAD dtypes.f32 [18]
20 Ops.CMPEQ dtypes.bool [16, 19]
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.SHL dtypes.i32 [21, 10]
23 Ops.CONST dtypes.weakint [] 1
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.INDEX dtypes.f32 [13, 24]
26 Ops.CMPEQ dtypes.bool [25, 19]
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.CONST dtypes.weakint [] 15
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.MUL dtypes.i32 [27, 29]
31 Ops.CMPLT dtypes.bool [22, 30]
32 Ops.WHERE dtypes.i32 [31, 30, 22]
33 Ops.CONST dtypes.weakint [] 2
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.INDEX dtypes.f32 [13, 34]
36 Ops.CMPEQ dtypes.bool [35, 19]
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.CONST dtypes.weakint [] 14
39 Ops.CAST dtypes.i32 [38] dtypes.i32
40 Ops.MUL dtypes.i32 [37, 39]
41 Ops.CMPLT dtypes.bool [32, 40]
42 Ops.WHERE dtypes.i32 [41, 40, 32]
43 Ops.CONST dtypes.weakint [] 3
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.INDEX dtypes.f32 [13, 44]
46 Ops.CMPEQ dtypes.bool [45, 19]
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.CONST dtypes.weakint [] 13
49 Ops.CAST dtypes.i32 [48] dtypes.i32
50 Ops.MUL dtypes.i32 [47, 49]
51 Ops.CMPLT dtypes.bool [42, 50]
52 Ops.WHERE dtypes.i32 [51, 50, 42]
53 Ops.ADD dtypes.i32 [11, 10]
54 Ops.SHRINK dtypes.f32 [8, 53, 10]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.INDEX dtypes.f32 [55, 15]
57 Ops.CMPEQ dtypes.bool [56, 19]
58 Ops.CAST dtypes.i32 [57] dtypes.i32
59 Ops.CONST dtypes.weakint [] 12
60 Ops.CAST dtypes.i32 [59] dtypes.i32
61 Ops.MUL dtypes.i32 [58, 60]
62 Ops.CMPLT dtypes.bool [52, 61]
63 Ops.WHERE dtypes.i32 [62, 61, 52]
64 Ops.INDEX dtypes.f32 [55, 24]
65 Ops.CMPEQ dtypes.bool [64, 19]
66 Ops.CAST dtypes.i32 [65] dtypes.i32
67 Ops.CONST dtypes.weakint [] 11
68 Ops.CAST dtypes.i32 [67] dtypes.i32
69 Ops.MUL dtypes.i32 [66, 68]
70 Ops.CMPLT dtypes.bool [63, 69]
71 Ops.WHERE dtypes.i32 [70, 69, 63]
72 Ops.INDEX dtypes.f32 [55, 34]
73 Ops.CMPEQ dtypes.bool [72, 19]
74 Ops.CAST dtypes.i32 [73] dtypes.i32
75 Ops.CONST dtypes.weakint [] 10
76 Ops.CAST dtypes.i32 [75] dtypes.i32
77 Ops.MUL dtypes.i32 [74, 76]
78 Ops.CMPLT dtypes.bool [71, 77]
79 Ops.WHERE dtypes.i32 [78, 77, 71]
80 Ops.INDEX dtypes.f32 [55, 44]
81 Ops.CMPEQ dtypes.bool [80, 19]
82 Ops.CAST dtypes.i32 [81] dtypes.i32
83 Ops.CONST dtypes.weakint [] 9
84 Ops.CAST dtypes.i32 [83] dtypes.i32
85 Ops.MUL dtypes.i32 [82, 84]
86 Ops.CMPLT dtypes.bool [79, 85]
87 Ops.WHERE dtypes.i32 [86, 85, 79]
88 Ops.CONST dtypes.weakint [] 8
89 Ops.CAST dtypes.i32 [88] dtypes.i32
90 Ops.ADD dtypes.i32 [11, 89]
91 Ops.SHRINK dtypes.f32 [8, 90, 10]
92 Ops.LOAD dtypes.f32 [91]
93 Ops.INDEX dtypes.f32 [92, 15]
94 Ops.CMPEQ dtypes.bool [93, 19]
95 Ops.CAST dtypes.i32 [94] dtypes.i32
96 Ops.SHL dtypes.i32 [95, 44]
97 Ops.CMPLT dtypes.bool [87, 96]
98 Ops.WHERE dtypes.i32 [97, 96, 87]
99 Ops.INDEX dtypes.f32 [92, 24]
100 Ops.CMPEQ dtypes.bool [99, 19]
101 Ops.CAST dtypes.i32 [100] dtypes.i32
102 Ops.CONST dtypes.weakint [] 7
103 Ops.CAST dtypes.i32 [102] dtypes.i32
104 Ops.MUL dtypes.i32 [101, 103]
105 Ops.CMPLT dtypes.bool [98, 104]
106 Ops.WHERE dtypes.i32 [105, 104, 98]
107 Ops.INDEX dtypes.f32 [92, 34]
108 Ops.CMPEQ dtypes.bool [107, 19]
109 Ops.CAST dtypes.i32 [108] dtypes.i32
110 Ops.CONST dtypes.weakint [] 6
111 Ops.CAST dtypes.i32 [110] dtypes.i32
112 Ops.MUL dtypes.i32 [109, 111]
113 Ops.CMPLT dtypes.bool [106, 112]
114 Ops.WHERE dtypes.i32 [113, 112, 106]
115 Ops.INDEX dtypes.f32 [92, 44]
116 Ops.CMPEQ dtypes.bool [115, 19]
117 Ops.CAST dtypes.i32 [116] dtypes.i32
118 Ops.CONST dtypes.weakint [] 5
119 Ops.CAST dtypes.i32 [118] dtypes.i32
120 Ops.MUL dtypes.i32 [117, 119]
121 Ops.CMPLT dtypes.bool [114, 120]
122 Ops.WHERE dtypes.i32 [121, 120, 114]
123 Ops.ADD dtypes.i32 [11, 60]
124 Ops.SHRINK dtypes.f32 [8, 123, 10]
125 Ops.LOAD dtypes.f32 [124]
126 Ops.INDEX dtypes.f32 [125, 15]
127 Ops.CMPEQ dtypes.bool [126, 19]
128 Ops.CAST dtypes.i32 [127] dtypes.i32
129 Ops.SHL dtypes.i32 [128, 34]
130 Ops.CMPLT dtypes.bool [122, 129]
131 Ops.WHERE dtypes.i32 [130, 129, 122]
132 Ops.INDEX dtypes.f32 [125, 24]
133 Ops.CMPEQ dtypes.bool [132, 19]
134 Ops.CAST dtypes.i32 [133] dtypes.i32
135 Ops.MUL dtypes.i32 [134, 44]
136 Ops.CMPLT dtypes.bool [131, 135]
137 Ops.WHERE dtypes.i32 [136, 135, 131]
138 Ops.INDEX dtypes.f32 [125, 34]
139 Ops.CMPEQ dtypes.bool [138, 19]
140 Ops.CAST dtypes.i32 [139] dtypes.i32
141 Ops.SHL dtypes.i32 [140, 24]
142 Ops.CMPLT dtypes.bool [137, 141]
143 Ops.WHERE dtypes.i32 [142, 141, 137]
144 Ops.INDEX dtypes.f32 [125, 44]
145 Ops.CMPEQ dtypes.bool [144, 19]
146 Ops.CAST dtypes.i32 [145] dtypes.i32
147 Ops.CMPLT dtypes.bool [143, 146]
148 Ops.WHERE dtypes.i32 [147, 146, 143]
149 Ops.SUB dtypes.i32 [6, 148]
150 Ops.STORE dtypes.void [4, 149]
151 Ops.SINK dtypes.void [150] KernelInfo(name="r_32_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
152 Ops.SINK dtypes.void [150] KernelInfo(name="r_32_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=1984, lds=2304, mem=2304), optimized=True)
153 Ops.LINEAR dtypes.void [0, 1, 7, 8, 17, 2, 3, 9, 10, 11, 12, 13, 18, 19, 53, 54, 55, 88, 89, 90, 91, 92, 59, 60, 123, 124, 125, 4, 5, 6, 14, 15, 16, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 56, 57, 58, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 152]
154 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 1))) r_32_16(int* data0_32, float* data1_512, float* data2_32) {\n  int gidx0 = __ockl_get_group_id(0); /* 32 */\n  int alu0 = (gidx0<<4);\n  float4 val0 = (*((float4*)((data1_512+alu0))));\n  float val1 = (*(data2_32+gidx0));\n  float4 val2 = (*((float4*)((data1_512+(alu0+4)))));\n  float4 val3 = (*((float4*)((data1_512+(alu0+8)))));\n  float4 val4 = (*((float4*)((data1_512+(alu0+12)))));\n  int alu1 = (((int)((val0.x==val1)))<<4);\n  int alu2 = (((int)((val0.y==val1)))*15);\n  int alu3 = ((alu1<alu2)?alu2:alu1);\n  int alu4 = (((int)((val0.z==val1)))*14);\n  int alu5 = ((alu3<alu4)?alu4:alu3);\n  int alu6 = (((int)((val0.w==val1)))*13);\n  int alu7 = ((alu5<alu6)?alu6:alu5);\n  int alu8 = (((int)((val2.x==val1)))*12);\n  int alu9 = ((alu7<alu8)?alu8:alu7);\n  int alu10 = (((int)((val2.y==val1)))*11);\n  int alu11 = ((alu9<alu10)?alu10:alu9);\n  int alu12 = (((int)((val2.z==val1)))*10);\n  int alu13 = ((alu11<alu12)?alu12:alu11);\n  int alu14 = (((int)((val2.w==val1)))*9);\n  int alu15 = ((alu13<alu14)?alu14:alu13);\n  int alu16 = (((int)((val3.x==val1)))<<3);\n  int alu17 = ((alu15<alu16)?alu16:alu15);\n  int alu18 = (((int)((val3.y==val1)))*7);\n  int alu19 = ((alu17<alu18)?alu18:alu17);\n  int alu20 = (((int)((val3.z==val1)))*6);\n  int alu21 = ((alu19<alu20)?alu20:alu19);\n  int alu22 = (((int)((val3.w==val1)))*5);\n  int alu23 = ((alu21<alu22)?alu22:alu21);\n  int alu24 = (((int)((val4.x==val1)))<<2);\n  int alu25 = ((alu23<alu24)?alu24:alu23);\n  int alu26 = (((int)((val4.y==val1)))*3);\n  int alu27 = ((alu25<alu26)?alu26:alu25);\n  int alu28 = (((int)((val4.z==val1)))<<1);\n  int alu29 = ((alu27<alu28)?alu28:alu27);\n  int cast0 = ((int)((val4.w==val1)));\n  int alu30 = ((alu29<cast0)?cast0:alu29);\n  *(data0_32+gidx0) = (16-alu30);\n}"
155 Ops.PROGRAM dtypes.void [152, 153, 154] ProgramInfo(global_size=(32, 1, 1), params=(%1, %8, %17), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
156 Ops.SINK dtypes.void [151, 155]

