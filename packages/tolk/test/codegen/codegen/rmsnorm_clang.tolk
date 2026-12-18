# tolk D80 D141 D151 golden=f0799462ce56515858e9da941d35c385
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 256
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 0)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.CONST dtypes.weakint [] 6
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SHL dtypes.i32 [7, 9]
11 Ops.CONST dtypes.weakint [] 4
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.AFTER dtypes.i32 [12, 6]
14 Ops.RANGE dtypes.i32 [13] (AxisType.WEAK, 1)
15 Ops.SHL dtypes.i32 [14, 12]
16 Ops.ADD dtypes.i32 [10, 15]
17 Ops.SHRINK dtypes.f32 [2, 16, 12]
18 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
19 Ops.SHRINK dtypes.f32 [18, 16, 12]
20 Ops.LOAD dtypes.f32 [19]
21 Ops.CONST dtypes.weakint [] 0
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.INDEX dtypes.f32 [20, 22]
24 Ops.CONST dtypes.weakint [] 1
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.INDEX dtypes.f32 [20, 25]
27 Ops.CONST dtypes.weakint [] 2
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.INDEX dtypes.f32 [20, 28]
30 Ops.CONST dtypes.weakint [] 3
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.INDEX dtypes.f32 [20, 31]
33 Ops.ADD dtypes.i32 [16, 12]
34 Ops.SHRINK dtypes.f32 [18, 33, 12]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.INDEX dtypes.f32 [35, 22]
37 Ops.INDEX dtypes.f32 [35, 25]
38 Ops.INDEX dtypes.f32 [35, 28]
39 Ops.INDEX dtypes.f32 [35, 31]
40 Ops.CONST dtypes.weakint [] 8
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.ADD dtypes.i32 [16, 41]
43 Ops.SHRINK dtypes.f32 [18, 42, 12]
44 Ops.LOAD dtypes.f32 [43]
45 Ops.INDEX dtypes.f32 [44, 22]
46 Ops.INDEX dtypes.f32 [44, 25]
47 Ops.INDEX dtypes.f32 [44, 28]
48 Ops.INDEX dtypes.f32 [44, 31]
49 Ops.CONST dtypes.weakint [] 12
50 Ops.CAST dtypes.i32 [49] dtypes.i32
51 Ops.ADD dtypes.i32 [16, 50]
52 Ops.SHRINK dtypes.f32 [18, 51, 12]
53 Ops.LOAD dtypes.f32 [52]
54 Ops.INDEX dtypes.f32 [53, 22]
55 Ops.INDEX dtypes.f32 [53, 25]
56 Ops.INDEX dtypes.f32 [53, 28]
57 Ops.INDEX dtypes.f32 [53, 31]
58 Ops.STACK dtypes.f32 [23, 26, 29, 32, 36, 37, 38, 39, 45, 46, 47, 48, 54, 55, 56, 57]
59 Ops.PARAM dtypes.f32 [11] ParamArg(slot=2, dtype=dtypes.f32)
60 Ops.INDEX dtypes.f32 [59, 7]
61 Ops.LOAD dtypes.f32 [60]
62 Ops.STACK dtypes.f32 [61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61]
63 Ops.MUL dtypes.f32 [58, 62]
64 Ops.INDEX dtypes.f32 [63, 22]
65 Ops.INDEX dtypes.f32 [63, 25]
66 Ops.INDEX dtypes.f32 [63, 28]
67 Ops.INDEX dtypes.f32 [63, 31]
68 Ops.STACK dtypes.f32 [64, 65, 66, 67]
69 Ops.STORE dtypes.void [17, 68]
70 Ops.SHRINK dtypes.f32 [2, 33, 12]
71 Ops.INDEX dtypes.f32 [63, 12]
72 Ops.CONST dtypes.weakint [] 5
73 Ops.CAST dtypes.i32 [72] dtypes.i32
74 Ops.INDEX dtypes.f32 [63, 73]
75 Ops.INDEX dtypes.f32 [63, 9]
76 Ops.CONST dtypes.weakint [] 7
77 Ops.CAST dtypes.i32 [76] dtypes.i32
78 Ops.INDEX dtypes.f32 [63, 77]
79 Ops.STACK dtypes.f32 [71, 74, 75, 78]
80 Ops.STORE dtypes.void [70, 79]
81 Ops.SHRINK dtypes.f32 [2, 42, 12]
82 Ops.INDEX dtypes.f32 [63, 41]
83 Ops.CONST dtypes.weakint [] 9
84 Ops.CAST dtypes.i32 [83] dtypes.i32
85 Ops.INDEX dtypes.f32 [63, 84]
86 Ops.CONST dtypes.weakint [] 10
87 Ops.CAST dtypes.i32 [86] dtypes.i32
88 Ops.INDEX dtypes.f32 [63, 87]
89 Ops.CONST dtypes.weakint [] 11
90 Ops.CAST dtypes.i32 [89] dtypes.i32
91 Ops.INDEX dtypes.f32 [63, 90]
92 Ops.STACK dtypes.f32 [82, 85, 88, 91]
93 Ops.STORE dtypes.void [81, 92]
94 Ops.SHRINK dtypes.f32 [2, 51, 12]
95 Ops.INDEX dtypes.f32 [63, 50]
96 Ops.CONST dtypes.weakint [] 13
97 Ops.CAST dtypes.i32 [96] dtypes.i32
98 Ops.INDEX dtypes.f32 [63, 97]
99 Ops.CONST dtypes.weakint [] 14
100 Ops.CAST dtypes.i32 [99] dtypes.i32
101 Ops.INDEX dtypes.f32 [63, 100]
102 Ops.CONST dtypes.weakint [] 15
103 Ops.CAST dtypes.i32 [102] dtypes.i32
104 Ops.INDEX dtypes.f32 [63, 103]
105 Ops.STACK dtypes.f32 [95, 98, 101, 104]
106 Ops.STORE dtypes.void [94, 105]
107 Ops.AFTER dtypes.void [0, 69, 80, 93, 106]
108 Ops.END dtypes.void [107, 14]
109 Ops.END dtypes.void [108, 6]
110 Ops.SINK dtypes.void [109] KernelInfo(name="E_4_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.UPCAST)),), optimized=True, split=(4, 3, 4))
111 Ops.CONST dtypes.weakint [] 40
112 Ops.PARAM dtypes.u8 [111] ParamArg(slot=0, dtype=dtypes.u8, name="args")
113 Ops.BITCAST dtypes.u64 [112] dtypes.u64
114 Ops.INDEX dtypes.u64 [113, 22]
115 Ops.LOAD dtypes.u64 [114]
116 Ops.REFPARAM dtypes.f32 [1, 115] ParamArg(slot=0, dtype=dtypes.f32)
117 Ops.BITCAST dtypes.i32 [112] dtypes.i32
118 Ops.INDEX dtypes.i32 [117, 9]
119 Ops.LOAD dtypes.i32 [118]
120 Ops.INDEX dtypes.i32 [117, 77]
121 Ops.LOAD dtypes.i32 [120]
122 Ops.SUB dtypes.i32 [121, 119]
123 Ops.RANGE dtypes.i32 [122] (AxisType.WEAK, 0)
124 Ops.ADD dtypes.i32 [119, 123]
125 Ops.SHL dtypes.i32 [124, 9]
126 Ops.AFTER dtypes.i32 [12, 123]
127 Ops.RANGE dtypes.i32 [126] (AxisType.WEAK, 1)
128 Ops.SHL dtypes.i32 [127, 12]
129 Ops.ADD dtypes.i32 [125, 128]
130 Ops.SHRINK dtypes.f32 [116, 129, 12]
131 Ops.INDEX dtypes.u64 [113, 25]
132 Ops.LOAD dtypes.u64 [131]
133 Ops.REFPARAM dtypes.f32 [1, 132] ParamArg(slot=1, dtype=dtypes.f32)
134 Ops.SHRINK dtypes.f32 [133, 129, 12]
135 Ops.LOAD dtypes.f32 [134]
136 Ops.INDEX dtypes.f32 [135, 22]
137 Ops.INDEX dtypes.f32 [135, 25]
138 Ops.INDEX dtypes.f32 [135, 28]
139 Ops.INDEX dtypes.f32 [135, 31]
140 Ops.ADD dtypes.i32 [129, 12]
141 Ops.SHRINK dtypes.f32 [133, 140, 12]
142 Ops.LOAD dtypes.f32 [141]
143 Ops.INDEX dtypes.f32 [142, 22]
144 Ops.INDEX dtypes.f32 [142, 25]
145 Ops.INDEX dtypes.f32 [142, 28]
146 Ops.INDEX dtypes.f32 [142, 31]
147 Ops.ADD dtypes.i32 [129, 41]
148 Ops.SHRINK dtypes.f32 [133, 147, 12]
149 Ops.LOAD dtypes.f32 [148]
150 Ops.INDEX dtypes.f32 [149, 22]
151 Ops.INDEX dtypes.f32 [149, 25]
152 Ops.INDEX dtypes.f32 [149, 28]
153 Ops.INDEX dtypes.f32 [149, 31]
154 Ops.ADD dtypes.i32 [129, 50]
155 Ops.SHRINK dtypes.f32 [133, 154, 12]
156 Ops.LOAD dtypes.f32 [155]
157 Ops.INDEX dtypes.f32 [156, 22]
158 Ops.INDEX dtypes.f32 [156, 25]
159 Ops.INDEX dtypes.f32 [156, 28]
160 Ops.INDEX dtypes.f32 [156, 31]
161 Ops.STACK dtypes.f32 [136, 137, 138, 139, 143, 144, 145, 146, 150, 151, 152, 153, 157, 158, 159, 160]
162 Ops.INDEX dtypes.u64 [113, 28]
163 Ops.LOAD dtypes.u64 [162]
164 Ops.REFPARAM dtypes.f32 [11, 163] ParamArg(slot=2, dtype=dtypes.f32)
165 Ops.INDEX dtypes.f32 [164, 124]
166 Ops.LOAD dtypes.f32 [165]
167 Ops.STACK dtypes.f32 [166, 166, 166, 166, 166, 166, 166, 166, 166, 166, 166, 166, 166, 166, 166, 166]
168 Ops.MUL dtypes.f32 [161, 167]
169 Ops.INDEX dtypes.f32 [168, 22]
170 Ops.INDEX dtypes.f32 [168, 25]
171 Ops.INDEX dtypes.f32 [168, 28]
172 Ops.INDEX dtypes.f32 [168, 31]
173 Ops.STACK dtypes.f32 [169, 170, 171, 172]
174 Ops.STORE dtypes.void [130, 173]
175 Ops.SHRINK dtypes.f32 [116, 140, 12]
176 Ops.INDEX dtypes.f32 [168, 12]
177 Ops.INDEX dtypes.f32 [168, 73]
178 Ops.INDEX dtypes.f32 [168, 9]
179 Ops.INDEX dtypes.f32 [168, 77]
180 Ops.STACK dtypes.f32 [176, 177, 178, 179]
181 Ops.STORE dtypes.void [175, 180]
182 Ops.SHRINK dtypes.f32 [116, 147, 12]
183 Ops.INDEX dtypes.f32 [168, 41]
184 Ops.INDEX dtypes.f32 [168, 84]
185 Ops.INDEX dtypes.f32 [168, 87]
186 Ops.INDEX dtypes.f32 [168, 90]
187 Ops.STACK dtypes.f32 [183, 184, 185, 186]
188 Ops.STORE dtypes.void [182, 187]
189 Ops.SHRINK dtypes.f32 [116, 154, 12]
190 Ops.INDEX dtypes.f32 [168, 50]
191 Ops.INDEX dtypes.f32 [168, 97]
192 Ops.INDEX dtypes.f32 [168, 100]
193 Ops.INDEX dtypes.f32 [168, 103]
194 Ops.STACK dtypes.f32 [190, 191, 192, 193]
195 Ops.STORE dtypes.void [189, 194]
196 Ops.AFTER dtypes.void [0, 174, 181, 188, 195]
197 Ops.END dtypes.void [196, 127]
198 Ops.END dtypes.void [197, 123]
199 Ops.SINK dtypes.void [198] KernelInfo(name="E_4_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=256, lds=2064, mem=2064), optimized=True, split=(4, 3, 4))
200 Ops.LINEAR dtypes.void [111, 112, 113, 21, 22, 114, 115, 117, 8, 9, 118, 119, 76, 77, 120, 121, 24, 25, 131, 132, 27, 28, 162, 163, 0, 1, 116, 122, 11, 12, 133, 30, 31, 40, 41, 49, 50, 164, 72, 73, 83, 84, 86, 87, 89, 90, 96, 97, 99, 100, 102, 103, 123, 124, 165, 166, 125, 126, 167, 127, 128, 129, 134, 135, 140, 141, 142, 147, 148, 149, 154, 155, 156, 130, 136, 137, 138, 139, 143, 144, 145, 146, 150, 151, 152, 153, 157, 158, 159, 160, 161, 168, 169, 170, 171, 172, 173, 175, 176, 177, 178, 179, 180, 182, 183, 184, 185, 186, 187, 189, 190, 191, 192, 193, 194, 174, 181, 188, 195, 196, 197, 198, 199]
201 Ops.SOURCE dtypes.void [] "typedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void E_4_4_16(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val5 = (*(((float*)(val4))+alu0));\n    for (int Lidx1 = 0; Lidx1 < 4; Lidx1++) {\n      int alu1 = ((alu0<<6)+(Lidx1<<4));\n      float4 val6 = (*((float4*)((((float*)(val3))+alu1))));\n      int alu2 = (alu1+4);\n      float4 val7 = (*((float4*)((((float*)(val3))+alu2))));\n      int alu3 = (alu1+8);\n      float4 val8 = (*((float4*)((((float*)(val3))+alu3))));\n      int alu4 = (alu1+12);\n      float4 val9 = (*((float4*)((((float*)(val3))+alu4))));\n      float16 alu5 = ((float16){val6[0],val6[1],val6[2],val6[3],val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3],val9[0],val9[1],val9[2],val9[3]}*(float16){val5,val5,val5,val5,val5,val5,val5,val5,val5,val5,val5,val5,val5,val5,val5,val5});\n      *((float4*)((((float*)(val0))+alu1))) = ((float4)__builtin_shufflevector(alu5, alu5, 0, 1, 2, 3));\n      *((float4*)((((float*)(val0))+alu2))) = ((float4)__builtin_shufflevector(alu5, alu5, 4, 5, 6, 7));\n      *((float4*)((((float*)(val0))+alu3))) = ((float4)__builtin_shufflevector(alu5, alu5, 8, 9, 10, 11));\n      *((float4*)((((float*)(val0))+alu4))) = ((float4)__builtin_shufflevector(alu5, alu5, 12, 13, 14, 15));\n    }\n  }\n}\n"
202 Ops.PROGRAM dtypes.void [199, 200, 201] ProgramInfo(global_size=(4, 1, 1), params=(%2, %18, %59, %3, %4), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
203 Ops.SINK dtypes.void [110, 202]

