# tolk D88 D89 D342 golden=aa0b290c5eb485180b78f7fdb7be783f
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 16
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.SHRINK dtypes.f32 [2, 8, 4]
10 Ops.PARAM dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32)
11 Ops.SHRINK dtypes.f32 [10, 8, 4]
12 Ops.LOAD dtypes.f32 [11]
13 Ops.CONST dtypes.weakint [] 0
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.INDEX dtypes.f32 [12, 14]
16 Ops.CONST dtypes.weakfloat [] 0.0
17 Ops.CAST dtypes.f32 [16] dtypes.f32
18 Ops.CMPEQ dtypes.bool [15, 17]
19 Ops.CONST dtypes.weakfloat [] 1.0
20 Ops.CAST dtypes.f32 [19] dtypes.f32
21 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
22 Ops.SHRINK dtypes.f32 [21, 8, 4]
23 Ops.LOAD dtypes.f32 [22]
24 Ops.INDEX dtypes.f32 [23, 14]
25 Ops.CMPLT dtypes.bool [24, 17]
26 Ops.CAST dtypes.i32 [15] dtypes.i32
27 Ops.CAST dtypes.f32 [26] dtypes.f32
28 Ops.CMPEQ dtypes.bool [15, 27]
29 Ops.CMPLT dtypes.bool [15, 17]
30 Ops.NEG dtypes.f32 [15]
31 Ops.WHERE dtypes.f32 [29, 30, 15]
32 Ops.CAST dtypes.i32 [31] dtypes.i32
33 Ops.CONST dtypes.weakint [] 1
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.AND dtypes.i32 [32, 34]
36 Ops.CMPEQ dtypes.bool [35, 14]
37 Ops.NEG dtypes.f32 [24]
38 Ops.WHERE dtypes.f32 [25, 37, 24]
39 Ops.LOG2 dtypes.f32 [38]
40 Ops.MUL dtypes.f32 [39, 15]
41 Ops.EXP2 dtypes.f32 [40]
42 Ops.NEG dtypes.f32 [41]
43 Ops.WHERE dtypes.f32 [36, 41, 42]
44 Ops.CONST dtypes.weakfloat [] -inf
45 Ops.CAST dtypes.f32 [44] dtypes.f32
46 Ops.CMPEQ dtypes.bool [24, 45]
47 Ops.CONST dtypes.weakfloat [] nan
48 Ops.CAST dtypes.f32 [47] dtypes.f32
49 Ops.WHERE dtypes.f32 [46, 41, 48]
50 Ops.WHERE dtypes.f32 [28, 43, 49]
51 Ops.WHERE dtypes.f32 [25, 50, 41]
52 Ops.WHERE dtypes.f32 [18, 20, 51]
53 Ops.INDEX dtypes.f32 [12, 34]
54 Ops.CMPEQ dtypes.bool [53, 17]
55 Ops.INDEX dtypes.f32 [23, 34]
56 Ops.CMPLT dtypes.bool [55, 17]
57 Ops.CAST dtypes.i32 [53] dtypes.i32
58 Ops.CAST dtypes.f32 [57] dtypes.f32
59 Ops.CMPEQ dtypes.bool [53, 58]
60 Ops.CMPLT dtypes.bool [53, 17]
61 Ops.NEG dtypes.f32 [53]
62 Ops.WHERE dtypes.f32 [60, 61, 53]
63 Ops.CAST dtypes.i32 [62] dtypes.i32
64 Ops.AND dtypes.i32 [63, 34]
65 Ops.CMPEQ dtypes.bool [64, 14]
66 Ops.NEG dtypes.f32 [55]
67 Ops.WHERE dtypes.f32 [56, 66, 55]
68 Ops.LOG2 dtypes.f32 [67]
69 Ops.MUL dtypes.f32 [68, 53]
70 Ops.EXP2 dtypes.f32 [69]
71 Ops.NEG dtypes.f32 [70]
72 Ops.WHERE dtypes.f32 [65, 70, 71]
73 Ops.CMPEQ dtypes.bool [55, 45]
74 Ops.WHERE dtypes.f32 [73, 70, 48]
75 Ops.WHERE dtypes.f32 [59, 72, 74]
76 Ops.WHERE dtypes.f32 [56, 75, 70]
77 Ops.WHERE dtypes.f32 [54, 20, 76]
78 Ops.INDEX dtypes.f32 [12, 7]
79 Ops.CMPEQ dtypes.bool [78, 17]
80 Ops.INDEX dtypes.f32 [23, 7]
81 Ops.CMPLT dtypes.bool [80, 17]
82 Ops.CAST dtypes.i32 [78] dtypes.i32
83 Ops.CAST dtypes.f32 [82] dtypes.f32
84 Ops.CMPEQ dtypes.bool [78, 83]
85 Ops.CMPLT dtypes.bool [78, 17]
86 Ops.NEG dtypes.f32 [78]
87 Ops.WHERE dtypes.f32 [85, 86, 78]
88 Ops.CAST dtypes.i32 [87] dtypes.i32
89 Ops.AND dtypes.i32 [88, 34]
90 Ops.CMPEQ dtypes.bool [89, 14]
91 Ops.NEG dtypes.f32 [80]
92 Ops.WHERE dtypes.f32 [81, 91, 80]
93 Ops.LOG2 dtypes.f32 [92]
94 Ops.MUL dtypes.f32 [93, 78]
95 Ops.EXP2 dtypes.f32 [94]
96 Ops.NEG dtypes.f32 [95]
97 Ops.WHERE dtypes.f32 [90, 95, 96]
98 Ops.CMPEQ dtypes.bool [80, 45]
99 Ops.WHERE dtypes.f32 [98, 95, 48]
100 Ops.WHERE dtypes.f32 [84, 97, 99]
101 Ops.WHERE dtypes.f32 [81, 100, 95]
102 Ops.WHERE dtypes.f32 [79, 20, 101]
103 Ops.CONST dtypes.weakint [] 3
104 Ops.CAST dtypes.i32 [103] dtypes.i32
105 Ops.INDEX dtypes.f32 [12, 104]
106 Ops.CMPEQ dtypes.bool [105, 17]
107 Ops.INDEX dtypes.f32 [23, 104]
108 Ops.CMPLT dtypes.bool [107, 17]
109 Ops.CAST dtypes.i32 [105] dtypes.i32
110 Ops.CAST dtypes.f32 [109] dtypes.f32
111 Ops.CMPEQ dtypes.bool [105, 110]
112 Ops.CMPLT dtypes.bool [105, 17]
113 Ops.NEG dtypes.f32 [105]
114 Ops.WHERE dtypes.f32 [112, 113, 105]
115 Ops.CAST dtypes.i32 [114] dtypes.i32
116 Ops.AND dtypes.i32 [115, 34]
117 Ops.CMPEQ dtypes.bool [116, 14]
118 Ops.NEG dtypes.f32 [107]
119 Ops.WHERE dtypes.f32 [108, 118, 107]
120 Ops.LOG2 dtypes.f32 [119]
121 Ops.MUL dtypes.f32 [120, 105]
122 Ops.EXP2 dtypes.f32 [121]
123 Ops.NEG dtypes.f32 [122]
124 Ops.WHERE dtypes.f32 [117, 122, 123]
125 Ops.CMPEQ dtypes.bool [107, 45]
126 Ops.WHERE dtypes.f32 [125, 122, 48]
127 Ops.WHERE dtypes.f32 [111, 124, 126]
128 Ops.WHERE dtypes.f32 [108, 127, 122]
129 Ops.WHERE dtypes.f32 [106, 20, 128]
130 Ops.STACK dtypes.f32 [52, 77, 102, 129]
131 Ops.STORE dtypes.void [9, 130]
132 Ops.AFTER dtypes.void [0, 131]
133 Ops.SINK dtypes.void [132] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
134 Ops.CONST dtypes.weakint [] 24
135 Ops.PARAM dtypes.u8 [134] ParamArg(slot=0, dtype=dtypes.u8, name="args")
136 Ops.BITCAST dtypes.u64 [135] dtypes.u64
137 Ops.INDEX dtypes.u64 [136, 14]
138 Ops.LOAD dtypes.u64 [137]
139 Ops.REFPARAM dtypes.f32 [1, 138] ParamArg(slot=0, dtype=dtypes.f32)
140 Ops.SHRINK dtypes.f32 [139, 8, 4]
141 Ops.INDEX dtypes.u64 [136, 7]
142 Ops.LOAD dtypes.u64 [141]
143 Ops.REFPARAM dtypes.f32 [1, 142] ParamArg(slot=2, dtype=dtypes.f32)
144 Ops.SHRINK dtypes.f32 [143, 8, 4]
145 Ops.LOAD dtypes.f32 [144]
146 Ops.INDEX dtypes.f32 [145, 14]
147 Ops.CMPEQ dtypes.bool [146, 17]
148 Ops.INDEX dtypes.u64 [136, 34]
149 Ops.LOAD dtypes.u64 [148]
150 Ops.REFPARAM dtypes.f32 [1, 149] ParamArg(slot=1, dtype=dtypes.f32)
151 Ops.SHRINK dtypes.f32 [150, 8, 4]
152 Ops.LOAD dtypes.f32 [151]
153 Ops.INDEX dtypes.f32 [152, 14]
154 Ops.CMPLT dtypes.bool [153, 17]
155 Ops.CAST dtypes.i32 [146] dtypes.i32
156 Ops.CAST dtypes.f32 [155] dtypes.f32
157 Ops.CMPEQ dtypes.bool [146, 156]
158 Ops.CMPLT dtypes.bool [146, 17]
159 Ops.NEG dtypes.f32 [146]
160 Ops.WHERE dtypes.f32 [158, 159, 146]
161 Ops.CAST dtypes.i32 [160] dtypes.i32
162 Ops.AND dtypes.i32 [161, 34]
163 Ops.CMPEQ dtypes.bool [162, 14]
164 Ops.NEG dtypes.f32 [153]
165 Ops.WHERE dtypes.f32 [154, 164, 153]
166 Ops.LOG2 dtypes.f32 [165]
167 Ops.MUL dtypes.f32 [166, 146]
168 Ops.EXP2 dtypes.f32 [167]
169 Ops.NEG dtypes.f32 [168]
170 Ops.WHERE dtypes.f32 [163, 168, 169]
171 Ops.CMPEQ dtypes.bool [153, 45]
172 Ops.WHERE dtypes.f32 [171, 168, 48]
173 Ops.WHERE dtypes.f32 [157, 170, 172]
174 Ops.WHERE dtypes.f32 [154, 173, 168]
175 Ops.WHERE dtypes.f32 [147, 20, 174]
176 Ops.INDEX dtypes.f32 [145, 34]
177 Ops.CMPEQ dtypes.bool [176, 17]
178 Ops.INDEX dtypes.f32 [152, 34]
179 Ops.CMPLT dtypes.bool [178, 17]
180 Ops.CAST dtypes.i32 [176] dtypes.i32
181 Ops.CAST dtypes.f32 [180] dtypes.f32
182 Ops.CMPEQ dtypes.bool [176, 181]
183 Ops.CMPLT dtypes.bool [176, 17]
184 Ops.NEG dtypes.f32 [176]
185 Ops.WHERE dtypes.f32 [183, 184, 176]
186 Ops.CAST dtypes.i32 [185] dtypes.i32
187 Ops.AND dtypes.i32 [186, 34]
188 Ops.CMPEQ dtypes.bool [187, 14]
189 Ops.NEG dtypes.f32 [178]
190 Ops.WHERE dtypes.f32 [179, 189, 178]
191 Ops.LOG2 dtypes.f32 [190]
192 Ops.MUL dtypes.f32 [191, 176]
193 Ops.EXP2 dtypes.f32 [192]
194 Ops.NEG dtypes.f32 [193]
195 Ops.WHERE dtypes.f32 [188, 193, 194]
196 Ops.CMPEQ dtypes.bool [178, 45]
197 Ops.WHERE dtypes.f32 [196, 193, 48]
198 Ops.WHERE dtypes.f32 [182, 195, 197]
199 Ops.WHERE dtypes.f32 [179, 198, 193]
200 Ops.WHERE dtypes.f32 [177, 20, 199]
201 Ops.INDEX dtypes.f32 [145, 7]
202 Ops.CMPEQ dtypes.bool [201, 17]
203 Ops.INDEX dtypes.f32 [152, 7]
204 Ops.CMPLT dtypes.bool [203, 17]
205 Ops.CAST dtypes.i32 [201] dtypes.i32
206 Ops.CAST dtypes.f32 [205] dtypes.f32
207 Ops.CMPEQ dtypes.bool [201, 206]
208 Ops.CMPLT dtypes.bool [201, 17]
209 Ops.NEG dtypes.f32 [201]
210 Ops.WHERE dtypes.f32 [208, 209, 201]
211 Ops.CAST dtypes.i32 [210] dtypes.i32
212 Ops.AND dtypes.i32 [211, 34]
213 Ops.CMPEQ dtypes.bool [212, 14]
214 Ops.NEG dtypes.f32 [203]
215 Ops.WHERE dtypes.f32 [204, 214, 203]
216 Ops.LOG2 dtypes.f32 [215]
217 Ops.MUL dtypes.f32 [216, 201]
218 Ops.EXP2 dtypes.f32 [217]
219 Ops.NEG dtypes.f32 [218]
220 Ops.WHERE dtypes.f32 [213, 218, 219]
221 Ops.CMPEQ dtypes.bool [203, 45]
222 Ops.WHERE dtypes.f32 [221, 218, 48]
223 Ops.WHERE dtypes.f32 [207, 220, 222]
224 Ops.WHERE dtypes.f32 [204, 223, 218]
225 Ops.WHERE dtypes.f32 [202, 20, 224]
226 Ops.INDEX dtypes.f32 [145, 104]
227 Ops.CMPEQ dtypes.bool [226, 17]
228 Ops.INDEX dtypes.f32 [152, 104]
229 Ops.CMPLT dtypes.bool [228, 17]
230 Ops.CAST dtypes.i32 [226] dtypes.i32
231 Ops.CAST dtypes.f32 [230] dtypes.f32
232 Ops.CMPEQ dtypes.bool [226, 231]
233 Ops.CMPLT dtypes.bool [226, 17]
234 Ops.NEG dtypes.f32 [226]
235 Ops.WHERE dtypes.f32 [233, 234, 226]
236 Ops.CAST dtypes.i32 [235] dtypes.i32
237 Ops.AND dtypes.i32 [236, 34]
238 Ops.CMPEQ dtypes.bool [237, 14]
239 Ops.NEG dtypes.f32 [228]
240 Ops.WHERE dtypes.f32 [229, 239, 228]
241 Ops.LOG2 dtypes.f32 [240]
242 Ops.MUL dtypes.f32 [241, 226]
243 Ops.EXP2 dtypes.f32 [242]
244 Ops.NEG dtypes.f32 [243]
245 Ops.WHERE dtypes.f32 [238, 243, 244]
246 Ops.CMPEQ dtypes.bool [228, 45]
247 Ops.WHERE dtypes.f32 [246, 243, 48]
248 Ops.WHERE dtypes.f32 [232, 245, 247]
249 Ops.WHERE dtypes.f32 [229, 248, 243]
250 Ops.WHERE dtypes.f32 [227, 20, 249]
251 Ops.STACK dtypes.f32 [175, 200, 225, 250]
252 Ops.STORE dtypes.void [140, 251]
253 Ops.AFTER dtypes.void [0, 252]
254 Ops.SINK dtypes.void [253] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=320, lds=192, mem=192), optimized=True)
255 Ops.LINEAR dtypes.void [134, 135, 136, 13, 14, 137, 138, 6, 7, 141, 142, 1, 3, 4, 5, 8, 143, 144, 145, 33, 34, 148, 149, 150, 151, 152, 0, 139, 140, 146, 16, 17, 147, 19, 20, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 44, 45, 171, 47, 48, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 103, 104, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254]
256 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_4_4(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int lidx0 = lid.x; /* 4 */\n  int alu0 = (lidx0<<2);\n  float4 val2 = (*((device float4*)((((device float*)(val1))+alu0))));\n  unsigned long val3 = (*(((device unsigned long*)(args_24))+1));\n  float4 val4 = (*((device float4*)((((device float*)(val3))+alu0))));\n  bool alu1 = (val4.x<({volatile float z = 0.0f; z;}));\n  float alu2 = ((val2.x<({volatile float z = 0.0f; z;}))?(-val2.x):val2.x);\n  float alu3 = (alu1?(-val4.x):val4.x);\n  float alu4 = exp2((log2(alu3)*val2.x));\n  float alu5 = (((((int)(alu2))&1)==0)?alu4:(-alu4));\n  float alu6 = ((val4.x==({volatile float z = ((float)(-INFINITY)); z;}))?alu4:as_type<float>((uint)(0x7fc00000u)));\n  float alu7 = ((val2.x==((float)(((int)(val2.x)))))?alu5:alu6);\n  float alu8 = (alu1?alu7:alu4);\n  float alu9 = ((val2.x==({volatile float z = 0.0f; z;}))?1.0f:alu8);\n  bool alu10 = (val4.y<({volatile float z = 0.0f; z;}));\n  float alu11 = ((val2.y<({volatile float z = 0.0f; z;}))?(-val2.y):val2.y);\n  float alu12 = (alu10?(-val4.y):val4.y);\n  float alu13 = exp2((log2(alu12)*val2.y));\n  float alu14 = (((((int)(alu11))&1)==0)?alu13:(-alu13));\n  float alu15 = ((val4.y==({volatile float z = ((float)(-INFINITY)); z;}))?alu13:as_type<float>((uint)(0x7fc00000u)));\n  float alu16 = ((val2.y==((float)(((int)(val2.y)))))?alu14:alu15);\n  float alu17 = (alu10?alu16:alu13);\n  float alu18 = ((val2.y==({volatile float z = 0.0f; z;}))?1.0f:alu17);\n  bool alu19 = (val4.z<({volatile float z = 0.0f; z;}));\n  float alu20 = ((val2.z<({volatile float z = 0.0f; z;}))?(-val2.z):val2.z);\n  float alu21 = (alu19?(-val4.z):val4.z);\n  float alu22 = exp2((log2(alu21)*val2.z));\n  float alu23 = (((((int)(alu20))&1)==0)?alu22:(-alu22));\n  float alu24 = ((val4.z==({volatile float z = ((float)(-INFINITY)); z;}))?alu22:as_type<float>((uint)(0x7fc00000u)));\n  float alu25 = ((val2.z==((float)(((int)(val2.z)))))?alu23:alu24);\n  float alu26 = (alu19?alu25:alu22);\n  float alu27 = ((val2.z==({volatile float z = 0.0f; z;}))?1.0f:alu26);\n  bool alu28 = (val4.w<({volatile float z = 0.0f; z;}));\n  float alu29 = ((val2.w<({volatile float z = 0.0f; z;}))?(-val2.w):val2.w);\n  float alu30 = (alu28?(-val4.w):val4.w);\n  float alu31 = exp2((log2(alu30)*val2.w));\n  float alu32 = (((((int)(alu29))&1)==0)?alu31:(-alu31));\n  float alu33 = ((val4.w==({volatile float z = ((float)(-INFINITY)); z;}))?alu31:as_type<float>((uint)(0x7fc00000u)));\n  float alu34 = ((val2.w==((float)(((int)(val2.w)))))?alu32:alu33);\n  float alu35 = (alu28?alu34:alu31);\n  float alu36 = ((val2.w==({volatile float z = 0.0f; z;}))?1.0f:alu35);\n  *((device float4*)((((device float*)(val0))+alu0))) = float4(alu9,alu18,alu27,alu36);\n}"
257 Ops.PROGRAM dtypes.void [254, 255, 256] ProgramInfo(local_size=(4, 1, 1), params=(%2, %21, %10), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
258 Ops.SINK dtypes.void [133, 257]

