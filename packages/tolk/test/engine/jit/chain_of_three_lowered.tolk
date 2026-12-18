# tolk D80 D141 D151 golden=95caa2cb432571295f6be0971706cb37
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 64
2 Ops.CONST dtypes.weakint [] 40
3 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
4 Ops.BITCAST dtypes.u64 [3] dtypes.u64
5 Ops.CONST dtypes.weakint [] 0
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.INDEX dtypes.u64 [4, 6]
8 Ops.LOAD dtypes.u64 [7]
9 Ops.REFPARAM dtypes.f32 [1, 8] ParamArg(slot=0, dtype=dtypes.f32)
10 Ops.BITCAST dtypes.i32 [3] dtypes.i32
11 Ops.CONST dtypes.weakint [] 6
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.INDEX dtypes.i32 [10, 12]
14 Ops.LOAD dtypes.i32 [13]
15 Ops.CONST dtypes.weakint [] 7
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.INDEX dtypes.i32 [10, 16]
18 Ops.LOAD dtypes.i32 [17]
19 Ops.SUB dtypes.i32 [18, 14]
20 Ops.RANGE dtypes.i32 [19] (AxisType.WEAK, 0)
21 Ops.ADD dtypes.i32 [14, 20]
22 Ops.CONST dtypes.weakint [] 4
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.SHL dtypes.i32 [21, 23]
25 Ops.SHRINK dtypes.f32 [9, 24, 23]
26 Ops.CONST dtypes.weakint [] 1
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.INDEX dtypes.u64 [4, 27]
29 Ops.LOAD dtypes.u64 [28]
30 Ops.REFPARAM dtypes.f32 [1, 29] ParamArg(slot=1, dtype=dtypes.f32)
31 Ops.SHRINK dtypes.f32 [30, 24, 23]
32 Ops.LOAD dtypes.f32 [31]
33 Ops.INDEX dtypes.f32 [32, 6]
34 Ops.INDEX dtypes.f32 [32, 27]
35 Ops.CONST dtypes.weakint [] 2
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.INDEX dtypes.f32 [32, 36]
38 Ops.CONST dtypes.weakint [] 3
39 Ops.CAST dtypes.i32 [38] dtypes.i32
40 Ops.INDEX dtypes.f32 [32, 39]
41 Ops.ADD dtypes.i32 [24, 23]
42 Ops.SHRINK dtypes.f32 [30, 41, 23]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.INDEX dtypes.f32 [43, 6]
45 Ops.INDEX dtypes.f32 [43, 27]
46 Ops.INDEX dtypes.f32 [43, 36]
47 Ops.INDEX dtypes.f32 [43, 39]
48 Ops.CONST dtypes.weakint [] 8
49 Ops.CAST dtypes.i32 [48] dtypes.i32
50 Ops.ADD dtypes.i32 [24, 49]
51 Ops.SHRINK dtypes.f32 [30, 50, 23]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.INDEX dtypes.f32 [52, 6]
54 Ops.INDEX dtypes.f32 [52, 27]
55 Ops.INDEX dtypes.f32 [52, 36]
56 Ops.INDEX dtypes.f32 [52, 39]
57 Ops.CONST dtypes.weakint [] 12
58 Ops.CAST dtypes.i32 [57] dtypes.i32
59 Ops.ADD dtypes.i32 [24, 58]
60 Ops.SHRINK dtypes.f32 [30, 59, 23]
61 Ops.LOAD dtypes.f32 [60]
62 Ops.INDEX dtypes.f32 [61, 6]
63 Ops.INDEX dtypes.f32 [61, 27]
64 Ops.INDEX dtypes.f32 [61, 36]
65 Ops.INDEX dtypes.f32 [61, 39]
66 Ops.STACK dtypes.f32 [33, 34, 37, 40, 44, 45, 46, 47, 53, 54, 55, 56, 62, 63, 64, 65]
67 Ops.INDEX dtypes.u64 [4, 36]
68 Ops.LOAD dtypes.u64 [67]
69 Ops.REFPARAM dtypes.f32 [1, 68] ParamArg(slot=2, dtype=dtypes.f32)
70 Ops.SHRINK dtypes.f32 [69, 24, 23]
71 Ops.LOAD dtypes.f32 [70]
72 Ops.INDEX dtypes.f32 [71, 6]
73 Ops.INDEX dtypes.f32 [71, 27]
74 Ops.INDEX dtypes.f32 [71, 36]
75 Ops.INDEX dtypes.f32 [71, 39]
76 Ops.SHRINK dtypes.f32 [69, 41, 23]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.INDEX dtypes.f32 [77, 6]
79 Ops.INDEX dtypes.f32 [77, 27]
80 Ops.INDEX dtypes.f32 [77, 36]
81 Ops.INDEX dtypes.f32 [77, 39]
82 Ops.SHRINK dtypes.f32 [69, 50, 23]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.INDEX dtypes.f32 [83, 6]
85 Ops.INDEX dtypes.f32 [83, 27]
86 Ops.INDEX dtypes.f32 [83, 36]
87 Ops.INDEX dtypes.f32 [83, 39]
88 Ops.SHRINK dtypes.f32 [69, 59, 23]
89 Ops.LOAD dtypes.f32 [88]
90 Ops.INDEX dtypes.f32 [89, 6]
91 Ops.INDEX dtypes.f32 [89, 27]
92 Ops.INDEX dtypes.f32 [89, 36]
93 Ops.INDEX dtypes.f32 [89, 39]
94 Ops.STACK dtypes.f32 [72, 73, 74, 75, 78, 79, 80, 81, 84, 85, 86, 87, 90, 91, 92, 93]
95 Ops.ADD dtypes.f32 [66, 94]
96 Ops.INDEX dtypes.f32 [95, 6]
97 Ops.INDEX dtypes.f32 [95, 27]
98 Ops.INDEX dtypes.f32 [95, 36]
99 Ops.INDEX dtypes.f32 [95, 39]
100 Ops.STACK dtypes.f32 [96, 97, 98, 99]
101 Ops.STORE dtypes.void [25, 100]
102 Ops.SHRINK dtypes.f32 [9, 41, 23]
103 Ops.INDEX dtypes.f32 [95, 23]
104 Ops.CONST dtypes.weakint [] 5
105 Ops.CAST dtypes.i32 [104] dtypes.i32
106 Ops.INDEX dtypes.f32 [95, 105]
107 Ops.INDEX dtypes.f32 [95, 12]
108 Ops.INDEX dtypes.f32 [95, 16]
109 Ops.STACK dtypes.f32 [103, 106, 107, 108]
110 Ops.STORE dtypes.void [102, 109]
111 Ops.SHRINK dtypes.f32 [9, 50, 23]
112 Ops.INDEX dtypes.f32 [95, 49]
113 Ops.CONST dtypes.weakint [] 9
114 Ops.CAST dtypes.i32 [113] dtypes.i32
115 Ops.INDEX dtypes.f32 [95, 114]
116 Ops.CONST dtypes.weakint [] 10
117 Ops.CAST dtypes.i32 [116] dtypes.i32
118 Ops.INDEX dtypes.f32 [95, 117]
119 Ops.CONST dtypes.weakint [] 11
120 Ops.CAST dtypes.i32 [119] dtypes.i32
121 Ops.INDEX dtypes.f32 [95, 120]
122 Ops.STACK dtypes.f32 [112, 115, 118, 121]
123 Ops.STORE dtypes.void [111, 122]
124 Ops.SHRINK dtypes.f32 [9, 59, 23]
125 Ops.INDEX dtypes.f32 [95, 58]
126 Ops.CONST dtypes.weakint [] 13
127 Ops.CAST dtypes.i32 [126] dtypes.i32
128 Ops.INDEX dtypes.f32 [95, 127]
129 Ops.CONST dtypes.weakint [] 14
130 Ops.CAST dtypes.i32 [129] dtypes.i32
131 Ops.INDEX dtypes.f32 [95, 130]
132 Ops.CONST dtypes.weakint [] 15
133 Ops.CAST dtypes.i32 [132] dtypes.i32
134 Ops.INDEX dtypes.f32 [95, 133]
135 Ops.STACK dtypes.f32 [125, 128, 131, 134]
136 Ops.STORE dtypes.void [124, 135]
137 Ops.AFTER dtypes.void [0, 101, 110, 123, 136]
138 Ops.END dtypes.void [137, 20]
139 Ops.SINK dtypes.void [138] KernelInfo(name="E_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=64, lds=768, mem=768), optimized=True, split=(4, 3, 4))
140 Ops.LINEAR dtypes.void [2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 26, 27, 28, 29, 35, 36, 67, 68, 0, 1, 9, 19, 22, 23, 30, 38, 39, 48, 49, 57, 58, 69, 104, 105, 113, 114, 116, 117, 119, 120, 126, 127, 129, 130, 132, 133, 20, 21, 24, 31, 32, 41, 42, 43, 50, 51, 52, 59, 60, 61, 70, 71, 76, 77, 82, 83, 88, 89, 25, 33, 34, 37, 40, 44, 45, 46, 47, 53, 54, 55, 56, 62, 63, 64, 65, 66, 72, 73, 74, 75, 78, 79, 80, 81, 84, 85, 86, 87, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 102, 103, 106, 107, 108, 109, 111, 112, 115, 118, 121, 122, 124, 125, 128, 131, 134, 135, 101, 110, 123, 136, 137, 138, 139]
141 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_4_16(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<4);\n    float4 val5 = (*((float4*)((((float*)(val3))+alu0))));\n    int alu1 = (alu0+4);\n    float4 val6 = (*((float4*)((((float*)(val3))+alu1))));\n    int alu2 = (alu0+8);\n    float4 val7 = (*((float4*)((((float*)(val3))+alu2))));\n    int alu3 = (alu0+12);\n    float4 val8 = (*((float4*)((((float*)(val3))+alu3))));\n    float4 val9 = (*((float4*)((((float*)(val4))+alu0))));\n    float4 val10 = (*((float4*)((((float*)(val4))+alu1))));\n    float4 val11 = (*((float4*)((((float*)(val4))+alu2))));\n    float4 val12 = (*((float4*)((((float*)(val4))+alu3))));\n    float16 alu4 = ((float16){val5[0],val5[1],val5[2],val5[3],val6[0],val6[1],val6[2],val6[3],val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3]}+(float16){val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3],val11[0],val11[1],val11[2],val11[3],val12[0],val12[1],val12[2],val12[3]});\n    *((float4*)((((float*)(val0))+alu0))) = ((float4)__builtin_shufflevector(alu4, alu4, 0, 1, 2, 3));\n    *((float4*)((((float*)(val0))+alu1))) = ((float4)__builtin_shufflevector(alu4, alu4, 4, 5, 6, 7));\n    *((float4*)((((float*)(val0))+alu2))) = ((float4)__builtin_shufflevector(alu4, alu4, 8, 9, 10, 11));\n    *((float4*)((((float*)(val0))+alu3))) = ((float4)__builtin_shufflevector(alu4, alu4, 12, 13, 14, 15));\n  }\n}\n"
142 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_4_16(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<4);\n    float4 val5 = (*((float4*)((((float*)(val3))+alu0))));\n    int alu1 = (alu0+4);\n    float4 val6 = (*((float4*)((((float*)(val3))+alu1))));\n    int alu2 = (alu0+8);\n    float4 val7 = (*((float4*)((((float*)(val3))+alu2))));\n    int alu3 = (alu0+12);\n    float4 val8 = (*((float4*)((((float*)(val3))+alu3))));\n    float4 val9 = (*((float4*)((((float*)(val4))+alu0))));\n    float4 val10 = (*((float4*)((((float*)(val4))+alu1))));\n    float4 val11 = (*((float4*)((((float*)(val4))+alu2))));\n    float4 val12 = (*((float4*)((((float*)(val4))+alu3))));\n    float16 alu4 = ((float16){val5[0],val5[1],val5[2],val5[3],val6[0],val6[1],val6[2],val6[3],val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3]}+(float16){val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3],val11[0],val11[1],val11[2],val11[3],val12[0],val12[1],val12[2],val12[3]});\n    *((float4*)((((float*)(val0))+alu0))) = ((float4)__builtin_shufflevector(alu4, alu4, 0, 1, 2, 3));\n    *((float4*)((((float*)(val0))+alu1))) = ((float4)__builtin_shufflevector(alu4, alu4, 4, 5, 6, 7));\n    *((float4*)((((float*)(val0))+alu2))) = ((float4)__builtin_shufflevector(alu4, alu4, 8, 9, 10, 11));\n    *((float4*)((((float*)(val0))+alu3))) = ((float4)__builtin_shufflevector(alu4, alu4, 12, 13, 14, 15));\n  }\n}\n"
143 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
144 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
145 Ops.PARAM dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32)
146 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_lo", addrspace=AddrSpace.ALU)
147 Ops.PARAM dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_hi", addrspace=AddrSpace.ALU)
148 Ops.PROGRAM dtypes.void [139, 140, 141, 142] ProgramInfo(global_size=(4, 1, 1), params=(%143, %144, %145, %146, %147), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", arch="x86_64,x86-64"))
149 Ops.CONST dtypes.weakint [] 512
150 Ops.ALLOC dtypes.i8 [149] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
151 Ops.CONST dtypes.weakint [] 256
152 Ops.SHRINK dtypes.i8 [150, 5, 151]
153 Ops.BITCAST dtypes.f32 [152] dtypes.f32
154 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
155 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
156 Ops.CALL dtypes.void [148, 153, 154, 155] CallInfo()
157 Ops.CONST dtypes.weakint [] 32
158 Ops.PARAM dtypes.u8 [157] ParamArg(slot=0, dtype=dtypes.u8, name="args")
159 Ops.BITCAST dtypes.u64 [158] dtypes.u64
160 Ops.INDEX dtypes.u64 [159, 6]
161 Ops.LOAD dtypes.u64 [160]
162 Ops.REFPARAM dtypes.f32 [1, 161] ParamArg(slot=0, dtype=dtypes.f32)
163 Ops.BITCAST dtypes.i32 [158] dtypes.i32
164 Ops.INDEX dtypes.i32 [163, 23]
165 Ops.LOAD dtypes.i32 [164]
166 Ops.INDEX dtypes.i32 [163, 105]
167 Ops.LOAD dtypes.i32 [166]
168 Ops.SUB dtypes.i32 [167, 165]
169 Ops.RANGE dtypes.i32 [168] (AxisType.WEAK, 0)
170 Ops.ADD dtypes.i32 [165, 169]
171 Ops.SHL dtypes.i32 [170, 23]
172 Ops.SHRINK dtypes.f32 [162, 171, 23]
173 Ops.INDEX dtypes.u64 [159, 27]
174 Ops.LOAD dtypes.u64 [173]
175 Ops.REFPARAM dtypes.f32 [1, 174] ParamArg(slot=1, dtype=dtypes.f32)
176 Ops.SHRINK dtypes.f32 [175, 171, 23]
177 Ops.LOAD dtypes.f32 [176]
178 Ops.INDEX dtypes.f32 [177, 6]
179 Ops.INDEX dtypes.f32 [177, 27]
180 Ops.INDEX dtypes.f32 [177, 36]
181 Ops.INDEX dtypes.f32 [177, 39]
182 Ops.ADD dtypes.i32 [171, 23]
183 Ops.SHRINK dtypes.f32 [175, 182, 23]
184 Ops.LOAD dtypes.f32 [183]
185 Ops.INDEX dtypes.f32 [184, 6]
186 Ops.INDEX dtypes.f32 [184, 27]
187 Ops.INDEX dtypes.f32 [184, 36]
188 Ops.INDEX dtypes.f32 [184, 39]
189 Ops.ADD dtypes.i32 [171, 49]
190 Ops.SHRINK dtypes.f32 [175, 189, 23]
191 Ops.LOAD dtypes.f32 [190]
192 Ops.INDEX dtypes.f32 [191, 6]
193 Ops.INDEX dtypes.f32 [191, 27]
194 Ops.INDEX dtypes.f32 [191, 36]
195 Ops.INDEX dtypes.f32 [191, 39]
196 Ops.ADD dtypes.i32 [171, 58]
197 Ops.SHRINK dtypes.f32 [175, 196, 23]
198 Ops.LOAD dtypes.f32 [197]
199 Ops.INDEX dtypes.f32 [198, 6]
200 Ops.INDEX dtypes.f32 [198, 27]
201 Ops.INDEX dtypes.f32 [198, 36]
202 Ops.INDEX dtypes.f32 [198, 39]
203 Ops.STACK dtypes.f32 [178, 179, 180, 181, 185, 186, 187, 188, 192, 193, 194, 195, 199, 200, 201, 202]
204 Ops.CONST dtypes.weakfloat [] 2.0
205 Ops.CAST dtypes.f32 [204] dtypes.f32
206 Ops.MUL dtypes.f32 [203, 205]
207 Ops.INDEX dtypes.f32 [206, 6]
208 Ops.INDEX dtypes.f32 [206, 27]
209 Ops.INDEX dtypes.f32 [206, 36]
210 Ops.INDEX dtypes.f32 [206, 39]
211 Ops.STACK dtypes.f32 [207, 208, 209, 210]
212 Ops.STORE dtypes.void [172, 211]
213 Ops.SHRINK dtypes.f32 [162, 182, 23]
214 Ops.INDEX dtypes.f32 [206, 23]
215 Ops.INDEX dtypes.f32 [206, 105]
216 Ops.INDEX dtypes.f32 [206, 12]
217 Ops.INDEX dtypes.f32 [206, 16]
218 Ops.STACK dtypes.f32 [214, 215, 216, 217]
219 Ops.STORE dtypes.void [213, 218]
220 Ops.SHRINK dtypes.f32 [162, 189, 23]
221 Ops.INDEX dtypes.f32 [206, 49]
222 Ops.INDEX dtypes.f32 [206, 114]
223 Ops.INDEX dtypes.f32 [206, 117]
224 Ops.INDEX dtypes.f32 [206, 120]
225 Ops.STACK dtypes.f32 [221, 222, 223, 224]
226 Ops.STORE dtypes.void [220, 225]
227 Ops.SHRINK dtypes.f32 [162, 196, 23]
228 Ops.INDEX dtypes.f32 [206, 58]
229 Ops.INDEX dtypes.f32 [206, 127]
230 Ops.INDEX dtypes.f32 [206, 130]
231 Ops.INDEX dtypes.f32 [206, 133]
232 Ops.STACK dtypes.f32 [228, 229, 230, 231]
233 Ops.STORE dtypes.void [227, 232]
234 Ops.AFTER dtypes.void [0, 212, 219, 226, 233]
235 Ops.END dtypes.void [234, 169]
236 Ops.SINK dtypes.void [235] KernelInfo(name="E_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=64, lds=512, mem=512), optimized=True, split=(4, 2, 3))
237 Ops.LINEAR dtypes.void [157, 158, 159, 5, 6, 160, 161, 163, 22, 23, 164, 165, 104, 105, 166, 167, 26, 27, 173, 174, 0, 1, 162, 168, 175, 35, 36, 38, 39, 48, 49, 57, 58, 204, 205, 11, 12, 15, 16, 113, 114, 116, 117, 119, 120, 126, 127, 129, 130, 132, 133, 169, 170, 171, 176, 177, 182, 183, 184, 189, 190, 191, 196, 197, 198, 172, 178, 179, 180, 181, 185, 186, 187, 188, 192, 193, 194, 195, 199, 200, 201, 202, 203, 206, 207, 208, 209, 210, 211, 213, 214, 215, 216, 217, 218, 220, 221, 222, 223, 224, 225, 227, 228, 229, 230, 231, 232, 212, 219, 226, 233, 234, 235, 236]
238 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_4_16(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<4);\n    float4 val4 = (*((float4*)((((float*)(val3))+alu0))));\n    int alu1 = (alu0+4);\n    float4 val5 = (*((float4*)((((float*)(val3))+alu1))));\n    int alu2 = (alu0+8);\n    float4 val6 = (*((float4*)((((float*)(val3))+alu2))));\n    int alu3 = (alu0+12);\n    float4 val7 = (*((float4*)((((float*)(val3))+alu3))));\n    float16 alu4 = ((float16){val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3],val6[0],val6[1],val6[2],val6[3],val7[0],val7[1],val7[2],val7[3]}*2.0f);\n    *((float4*)((((float*)(val0))+alu0))) = ((float4)__builtin_shufflevector(alu4, alu4, 0, 1, 2, 3));\n    *((float4*)((((float*)(val0))+alu1))) = ((float4)__builtin_shufflevector(alu4, alu4, 4, 5, 6, 7));\n    *((float4*)((((float*)(val0))+alu2))) = ((float4)__builtin_shufflevector(alu4, alu4, 8, 9, 10, 11));\n    *((float4*)((((float*)(val0))+alu3))) = ((float4)__builtin_shufflevector(alu4, alu4, 12, 13, 14, 15));\n  }\n}\n"
239 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_4_16(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<4);\n    float4 val4 = (*((float4*)((((float*)(val3))+alu0))));\n    int alu1 = (alu0+4);\n    float4 val5 = (*((float4*)((((float*)(val3))+alu1))));\n    int alu2 = (alu0+8);\n    float4 val6 = (*((float4*)((((float*)(val3))+alu2))));\n    int alu3 = (alu0+12);\n    float4 val7 = (*((float4*)((((float*)(val3))+alu3))));\n    float16 alu4 = ((float16){val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3],val6[0],val6[1],val6[2],val6[3],val7[0],val7[1],val7[2],val7[3]}*2.0f);\n    *((float4*)((((float*)(val0))+alu0))) = ((float4)__builtin_shufflevector(alu4, alu4, 0, 1, 2, 3));\n    *((float4*)((((float*)(val0))+alu1))) = ((float4)__builtin_shufflevector(alu4, alu4, 4, 5, 6, 7));\n    *((float4*)((((float*)(val0))+alu2))) = ((float4)__builtin_shufflevector(alu4, alu4, 8, 9, 10, 11));\n    *((float4*)((((float*)(val0))+alu3))) = ((float4)__builtin_shufflevector(alu4, alu4, 12, 13, 14, 15));\n  }\n}\n"
240 Ops.PARAM dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_lo", addrspace=AddrSpace.ALU)
241 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_hi", addrspace=AddrSpace.ALU)
242 Ops.PROGRAM dtypes.void [236, 237, 238, 239] ProgramInfo(global_size=(4, 1, 1), params=(%143, %144, %240, %241), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
243 Ops.SHRINK dtypes.i8 [150, 151, 151]
244 Ops.BITCAST dtypes.f32 [243] dtypes.f32
245 Ops.CALL dtypes.void [242, 244, 153] CallInfo()
246 Ops.SUB dtypes.f32 [66, 94]
247 Ops.INDEX dtypes.f32 [246, 6]
248 Ops.INDEX dtypes.f32 [246, 27]
249 Ops.INDEX dtypes.f32 [246, 36]
250 Ops.INDEX dtypes.f32 [246, 39]
251 Ops.STACK dtypes.f32 [247, 248, 249, 250]
252 Ops.STORE dtypes.void [25, 251]
253 Ops.INDEX dtypes.f32 [246, 23]
254 Ops.INDEX dtypes.f32 [246, 105]
255 Ops.INDEX dtypes.f32 [246, 12]
256 Ops.INDEX dtypes.f32 [246, 16]
257 Ops.STACK dtypes.f32 [253, 254, 255, 256]
258 Ops.STORE dtypes.void [102, 257]
259 Ops.INDEX dtypes.f32 [246, 49]
260 Ops.INDEX dtypes.f32 [246, 114]
261 Ops.INDEX dtypes.f32 [246, 117]
262 Ops.INDEX dtypes.f32 [246, 120]
263 Ops.STACK dtypes.f32 [259, 260, 261, 262]
264 Ops.STORE dtypes.void [111, 263]
265 Ops.INDEX dtypes.f32 [246, 58]
266 Ops.INDEX dtypes.f32 [246, 127]
267 Ops.INDEX dtypes.f32 [246, 130]
268 Ops.INDEX dtypes.f32 [246, 133]
269 Ops.STACK dtypes.f32 [265, 266, 267, 268]
270 Ops.STORE dtypes.void [124, 269]
271 Ops.AFTER dtypes.void [0, 252, 258, 264, 270]
272 Ops.END dtypes.void [271, 20]
273 Ops.SINK dtypes.void [272] KernelInfo(name="E_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=64, lds=768, mem=768), optimized=True, split=(4, 3, 4))
274 Ops.LINEAR dtypes.void [2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 26, 27, 28, 29, 35, 36, 67, 68, 0, 1, 9, 19, 22, 23, 30, 38, 39, 48, 49, 57, 58, 69, 104, 105, 113, 114, 116, 117, 119, 120, 126, 127, 129, 130, 132, 133, 20, 21, 24, 31, 32, 41, 42, 43, 50, 51, 52, 59, 60, 61, 70, 71, 76, 77, 82, 83, 88, 89, 25, 33, 34, 37, 40, 44, 45, 46, 47, 53, 54, 55, 56, 62, 63, 64, 65, 66, 72, 73, 74, 75, 78, 79, 80, 81, 84, 85, 86, 87, 90, 91, 92, 93, 94, 246, 247, 248, 249, 250, 251, 102, 253, 254, 255, 256, 257, 111, 259, 260, 261, 262, 263, 124, 265, 266, 267, 268, 269, 252, 258, 264, 270, 271, 272, 273]
275 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_4_16(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<4);\n    float4 val5 = (*((float4*)((((float*)(val3))+alu0))));\n    int alu1 = (alu0+4);\n    float4 val6 = (*((float4*)((((float*)(val3))+alu1))));\n    int alu2 = (alu0+8);\n    float4 val7 = (*((float4*)((((float*)(val3))+alu2))));\n    int alu3 = (alu0+12);\n    float4 val8 = (*((float4*)((((float*)(val3))+alu3))));\n    float4 val9 = (*((float4*)((((float*)(val4))+alu0))));\n    float4 val10 = (*((float4*)((((float*)(val4))+alu1))));\n    float4 val11 = (*((float4*)((((float*)(val4))+alu2))));\n    float4 val12 = (*((float4*)((((float*)(val4))+alu3))));\n    float16 alu4 = ((float16){val5[0],val5[1],val5[2],val5[3],val6[0],val6[1],val6[2],val6[3],val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3]}-(float16){val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3],val11[0],val11[1],val11[2],val11[3],val12[0],val12[1],val12[2],val12[3]});\n    *((float4*)((((float*)(val0))+alu0))) = ((float4)__builtin_shufflevector(alu4, alu4, 0, 1, 2, 3));\n    *((float4*)((((float*)(val0))+alu1))) = ((float4)__builtin_shufflevector(alu4, alu4, 4, 5, 6, 7));\n    *((float4*)((((float*)(val0))+alu2))) = ((float4)__builtin_shufflevector(alu4, alu4, 8, 9, 10, 11));\n    *((float4*)((((float*)(val0))+alu3))) = ((float4)__builtin_shufflevector(alu4, alu4, 12, 13, 14, 15));\n  }\n}\n"
276 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_4_16(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<4);\n    float4 val5 = (*((float4*)((((float*)(val3))+alu0))));\n    int alu1 = (alu0+4);\n    float4 val6 = (*((float4*)((((float*)(val3))+alu1))));\n    int alu2 = (alu0+8);\n    float4 val7 = (*((float4*)((((float*)(val3))+alu2))));\n    int alu3 = (alu0+12);\n    float4 val8 = (*((float4*)((((float*)(val3))+alu3))));\n    float4 val9 = (*((float4*)((((float*)(val4))+alu0))));\n    float4 val10 = (*((float4*)((((float*)(val4))+alu1))));\n    float4 val11 = (*((float4*)((((float*)(val4))+alu2))));\n    float4 val12 = (*((float4*)((((float*)(val4))+alu3))));\n    float16 alu4 = ((float16){val5[0],val5[1],val5[2],val5[3],val6[0],val6[1],val6[2],val6[3],val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3]}-(float16){val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3],val11[0],val11[1],val11[2],val11[3],val12[0],val12[1],val12[2],val12[3]});\n    *((float4*)((((float*)(val0))+alu0))) = ((float4)__builtin_shufflevector(alu4, alu4, 0, 1, 2, 3));\n    *((float4*)((((float*)(val0))+alu1))) = ((float4)__builtin_shufflevector(alu4, alu4, 4, 5, 6, 7));\n    *((float4*)((((float*)(val0))+alu2))) = ((float4)__builtin_shufflevector(alu4, alu4, 8, 9, 10, 11));\n    *((float4*)((((float*)(val0))+alu3))) = ((float4)__builtin_shufflevector(alu4, alu4, 12, 13, 14, 15));\n  }\n}\n"
277 Ops.PROGRAM dtypes.void [273, 274, 275, 276] ProgramInfo(global_size=(4, 1, 1), params=(%143, %144, %145, %146, %147), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", arch="x86_64,x86-64"))
278 Ops.EXTERN dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
279 Ops.CALL dtypes.void [277, 278, 244, 154] CallInfo()
280 Ops.LINEAR dtypes.void [156, 245, 279]

