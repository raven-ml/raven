# tolk D25 D89 D563 D735 golden=f6ea19437a9a9f8c1901df1750d1ccb4
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CONST dtypes.weakint [] 0
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.INDEX dtypes.f32 [5, 7]
9 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
10 Ops.CMPEQ dtypes.bool [4, 7]
11 Ops.CAST dtypes.i32 [0] dtypes.i32
12 Ops.WHERE dtypes.i32 [10, 11, 7]
13 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
14 Ops.INDEX dtypes.f32 [13, 4]
15 Ops.CONST dtypes.weakint [] 128
16 Ops.PARAM dtypes.f32 [15] ParamArg(slot=0, dtype=dtypes.f32)
17 Ops.CONST dtypes.weakint [] 112
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.ADD dtypes.i32 [4, 18]
20 Ops.INDEX dtypes.f32 [16, 19]
21 Ops.LOAD dtypes.f32 [20]
22 Ops.PARAM dtypes.f32 [15] ParamArg(slot=1, dtype=dtypes.f32)
23 Ops.INDEX dtypes.f32 [22, 19]
24 Ops.LOAD dtypes.f32 [23]
25 Ops.CONST dtypes.weakint [] 96
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.ADD dtypes.i32 [4, 26]
28 Ops.INDEX dtypes.f32 [16, 27]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.INDEX dtypes.f32 [22, 27]
31 Ops.LOAD dtypes.f32 [30]
32 Ops.CONST dtypes.weakint [] 80
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.ADD dtypes.i32 [4, 33]
35 Ops.INDEX dtypes.f32 [16, 34]
36 Ops.LOAD dtypes.f32 [35]
37 Ops.INDEX dtypes.f32 [22, 34]
38 Ops.LOAD dtypes.f32 [37]
39 Ops.CONST dtypes.weakint [] 64
40 Ops.CAST dtypes.i32 [39] dtypes.i32
41 Ops.ADD dtypes.i32 [4, 40]
42 Ops.INDEX dtypes.f32 [16, 41]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.INDEX dtypes.f32 [22, 41]
45 Ops.LOAD dtypes.f32 [44]
46 Ops.CONST dtypes.weakint [] 48
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.ADD dtypes.i32 [4, 47]
49 Ops.INDEX dtypes.f32 [16, 48]
50 Ops.LOAD dtypes.f32 [49]
51 Ops.INDEX dtypes.f32 [22, 48]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.CONST dtypes.weakint [] 32
54 Ops.CAST dtypes.i32 [53] dtypes.i32
55 Ops.ADD dtypes.i32 [4, 54]
56 Ops.INDEX dtypes.f32 [16, 55]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.INDEX dtypes.f32 [22, 55]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.ADD dtypes.i32 [4, 3]
61 Ops.INDEX dtypes.f32 [16, 60]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.INDEX dtypes.f32 [22, 60]
64 Ops.LOAD dtypes.f32 [63]
65 Ops.INDEX dtypes.f32 [16, 4]
66 Ops.LOAD dtypes.f32 [65]
67 Ops.INDEX dtypes.f32 [22, 4]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.MUL dtypes.f32 [66, 68]
70 Ops.MULACC dtypes.f32 [62, 64, 69]
71 Ops.MULACC dtypes.f32 [57, 59, 70]
72 Ops.MULACC dtypes.f32 [50, 52, 71]
73 Ops.MULACC dtypes.f32 [43, 45, 72]
74 Ops.MULACC dtypes.f32 [36, 38, 73]
75 Ops.MULACC dtypes.f32 [29, 31, 74]
76 Ops.MULACC dtypes.f32 [21, 24, 75]
77 Ops.STORE dtypes.void [14, 76]
78 Ops.BARRIER dtypes.void [77]
79 Ops.AFTER dtypes.i32 [12, 4, 78]
80 Ops.RANGE dtypes.i32 [79] (AxisType.LOOP, 102)
81 Ops.AFTER dtypes.f32 [9, 80]
82 Ops.INDEX dtypes.f32 [81, 7]
83 Ops.CONST dtypes.weakfloat [] 0.0
84 Ops.CAST dtypes.f32 [83] dtypes.f32
85 Ops.STORE dtypes.void [82, 84]
86 Ops.AFTER dtypes.i32 [3, 80]
87 Ops.AFTER dtypes.i32 [86, 80]
88 Ops.RANGE dtypes.i32 [87] (AxisType.WEAK, 101)
89 Ops.AFTER dtypes.f32 [9, 85, 88]
90 Ops.INDEX dtypes.f32 [89, 7]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.AFTER dtypes.f32 [13, 78]
93 Ops.INDEX dtypes.f32 [92, 88]
94 Ops.LOAD dtypes.f32 [93]
95 Ops.ADD dtypes.f32 [91, 94]
96 Ops.STORE dtypes.void [90, 95]
97 Ops.END dtypes.void [96, 88]
98 Ops.AFTER dtypes.f32 [9, 97]
99 Ops.INDEX dtypes.f32 [98, 7]
100 Ops.LOAD dtypes.f32 [99]
101 Ops.STORE dtypes.void [8, 100]
102 Ops.END dtypes.void [101, 80]
103 Ops.SINK dtypes.void [102] KernelInfo(name="dot_product", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
104 Ops.CONST dtypes.weakint [] 24
105 Ops.PARAM dtypes.u8 [104] ParamArg(slot=0, dtype=dtypes.u8, name="args")
106 Ops.BITCAST dtypes.u64 [105] dtypes.u64
107 Ops.CONST dtypes.weakint [] 2
108 Ops.CAST dtypes.i32 [107] dtypes.i32
109 Ops.INDEX dtypes.u64 [106, 108]
110 Ops.LOAD dtypes.u64 [109]
111 Ops.REFPARAM dtypes.f32 [0, 110] ParamArg(slot=2, dtype=dtypes.f32)
112 Ops.AFTER dtypes.f32 [111, 4]
113 Ops.INDEX dtypes.f32 [112, 7]
114 Ops.INDEX dtypes.u64 [106, 7]
115 Ops.LOAD dtypes.u64 [114]
116 Ops.REFPARAM dtypes.f32 [15, 115] ParamArg(slot=0, dtype=dtypes.f32)
117 Ops.INDEX dtypes.f32 [116, 19]
118 Ops.LOAD dtypes.f32 [117]
119 Ops.INDEX dtypes.u64 [106, 11]
120 Ops.LOAD dtypes.u64 [119]
121 Ops.REFPARAM dtypes.f32 [15, 120] ParamArg(slot=1, dtype=dtypes.f32)
122 Ops.INDEX dtypes.f32 [121, 19]
123 Ops.LOAD dtypes.f32 [122]
124 Ops.INDEX dtypes.f32 [116, 27]
125 Ops.LOAD dtypes.f32 [124]
126 Ops.INDEX dtypes.f32 [121, 27]
127 Ops.LOAD dtypes.f32 [126]
128 Ops.INDEX dtypes.f32 [116, 34]
129 Ops.LOAD dtypes.f32 [128]
130 Ops.INDEX dtypes.f32 [121, 34]
131 Ops.LOAD dtypes.f32 [130]
132 Ops.INDEX dtypes.f32 [116, 41]
133 Ops.LOAD dtypes.f32 [132]
134 Ops.INDEX dtypes.f32 [121, 41]
135 Ops.LOAD dtypes.f32 [134]
136 Ops.INDEX dtypes.f32 [116, 48]
137 Ops.LOAD dtypes.f32 [136]
138 Ops.INDEX dtypes.f32 [121, 48]
139 Ops.LOAD dtypes.f32 [138]
140 Ops.INDEX dtypes.f32 [116, 55]
141 Ops.LOAD dtypes.f32 [140]
142 Ops.INDEX dtypes.f32 [121, 55]
143 Ops.LOAD dtypes.f32 [142]
144 Ops.INDEX dtypes.f32 [116, 60]
145 Ops.LOAD dtypes.f32 [144]
146 Ops.INDEX dtypes.f32 [121, 60]
147 Ops.LOAD dtypes.f32 [146]
148 Ops.INDEX dtypes.f32 [116, 4]
149 Ops.LOAD dtypes.f32 [148]
150 Ops.INDEX dtypes.f32 [121, 4]
151 Ops.LOAD dtypes.f32 [150]
152 Ops.MUL dtypes.f32 [149, 151]
153 Ops.MULACC dtypes.f32 [145, 147, 152]
154 Ops.MULACC dtypes.f32 [141, 143, 153]
155 Ops.MULACC dtypes.f32 [137, 139, 154]
156 Ops.MULACC dtypes.f32 [133, 135, 155]
157 Ops.MULACC dtypes.f32 [129, 131, 156]
158 Ops.MULACC dtypes.f32 [125, 127, 157]
159 Ops.MULACC dtypes.f32 [118, 123, 158]
160 Ops.STORE dtypes.void [14, 159]
161 Ops.BARRIER dtypes.void [160]
162 Ops.AFTER dtypes.i32 [12, 4, 161]
163 Ops.RANGE dtypes.i32 [162] (AxisType.LOOP, 102)
164 Ops.AFTER dtypes.f32 [9, 163]
165 Ops.INDEX dtypes.f32 [164, 7]
166 Ops.STORE dtypes.void [165, 84]
167 Ops.AFTER dtypes.i32 [3, 163]
168 Ops.AFTER dtypes.i32 [167, 163]
169 Ops.RANGE dtypes.i32 [168] (AxisType.WEAK, 101)
170 Ops.AFTER dtypes.f32 [9, 166, 169]
171 Ops.INDEX dtypes.f32 [170, 7]
172 Ops.LOAD dtypes.f32 [171]
173 Ops.AFTER dtypes.f32 [13, 161]
174 Ops.INDEX dtypes.f32 [173, 169]
175 Ops.LOAD dtypes.f32 [174]
176 Ops.ADD dtypes.f32 [172, 175]
177 Ops.STORE dtypes.void [171, 176]
178 Ops.END dtypes.void [177, 169]
179 Ops.AFTER dtypes.f32 [9, 178]
180 Ops.INDEX dtypes.f32 [179, 7]
181 Ops.LOAD dtypes.f32 [180]
182 Ops.STORE dtypes.void [113, 181]
183 Ops.END dtypes.void [182, 163]
184 Ops.SINK dtypes.void [183] KernelInfo(name="dot_product", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=528, lds=2176, mem=1028), optimized=True)
185 Ops.LINEAR dtypes.void [104, 105, 0, 9, 2, 13, 106, 107, 108, 109, 110, 6, 7, 114, 115, 3, 4, 15, 116, 17, 18, 19, 117, 118, 11, 119, 120, 121, 122, 123, 25, 26, 27, 124, 125, 126, 127, 32, 33, 34, 128, 129, 130, 131, 39, 40, 41, 132, 133, 134, 135, 46, 47, 48, 136, 137, 138, 139, 53, 54, 55, 140, 141, 142, 143, 60, 144, 145, 146, 147, 148, 149, 150, 151, 111, 112, 113, 10, 12, 14, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 83, 84, 173, 163, 164, 165, 167, 168, 166, 169, 170, 171, 172, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184]
186 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void dot_product(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+2));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+0));\n  int lidx0 = lid.x; /* 16 */\n  int alu0 = (lidx0+112);\n  float val2 = (*(((device float*)(val1))+alu0));\n  unsigned long val3 = (*(((device unsigned long*)(args_24))+1));\n  float val4 = (*(((device float*)(val3))+alu0));\n  int alu1 = (lidx0+96);\n  float val5 = (*(((device float*)(val1))+alu1));\n  float val6 = (*(((device float*)(val3))+alu1));\n  int alu2 = (lidx0+80);\n  float val7 = (*(((device float*)(val1))+alu2));\n  float val8 = (*(((device float*)(val3))+alu2));\n  int alu3 = (lidx0+64);\n  float val9 = (*(((device float*)(val1))+alu3));\n  float val10 = (*(((device float*)(val3))+alu3));\n  int alu4 = (lidx0+48);\n  float val11 = (*(((device float*)(val1))+alu4));\n  float val12 = (*(((device float*)(val3))+alu4));\n  int alu5 = (lidx0+32);\n  float val13 = (*(((device float*)(val1))+alu5));\n  float val14 = (*(((device float*)(val3))+alu5));\n  int alu6 = (lidx0+16);\n  float val15 = (*(((device float*)(val1))+alu6));\n  float val16 = (*(((device float*)(val3))+alu6));\n  float val17 = (*(((device float*)(val1))+lidx0));\n  float val18 = (*(((device float*)(val3))+lidx0));\n  int alu7 = ((lidx0==0)?1:0);\n  *(buf1+lidx0) = fma(val2,val4,fma(val5,val6,fma(val7,val8,fma(val9,val10,fma(val11,val12,fma(val13,val14,fma(val15,val16,(val17*val18))))))));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  for (int Lidx102 = 0; Lidx102 < alu7; Lidx102++) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n      float val19 = (*(buf1+Lidx101));\n      *(buf0+0) = ((*(buf0+0))+val19);\n    }\n    *(((device float*)(val0))+0) = (*(buf0+0));\n  }\n}"
187 Ops.PROGRAM dtypes.void [184, 185, 186] ProgramInfo(local_size=(16, 1, 1), params=(%16, %22, %1), globals=(0, 1, 2), outs=(2,), ins=(0, 1), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
188 Ops.SINK dtypes.void [103, 187]

