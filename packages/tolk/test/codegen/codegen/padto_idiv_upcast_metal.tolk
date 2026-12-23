# tolk D89 D342 D563 golden=3886fb1913618a3c5f73ecdc0759c9b1
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 10
2 Ops.PARAM dtypes.i32 [1] ParamArg(slot=0, dtype=dtypes.i32)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.SHRINK dtypes.i32 [2, 8, 7]
10 Ops.CONST dtypes.weakint [] 30
11 Ops.PARAM dtypes.i32 [10] ParamArg(slot=2, dtype=dtypes.i32)
12 Ops.CONST dtypes.weakint [] 3
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.CMPLT dtypes.bool [5, 13]
15 Ops.CONST dtypes.weakint [] 1
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.CONST dtypes.weakint [] 0
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.WHERE dtypes.i32 [14, 16, 18]
20 Ops.AFTER dtypes.i32 [19, 5]
21 Ops.RANGE dtypes.i32 [20] (AxisType.LOOP, 1)
22 Ops.AFTER dtypes.i32 [11, 21]
23 Ops.CONST dtypes.weakint [] 12
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.MUL dtypes.i32 [5, 24]
26 Ops.ADD dtypes.i32 [25, 16]
27 Ops.INDEX dtypes.i32 [22, 26]
28 Ops.LOAD dtypes.i32 [27]
29 Ops.CMPEQ dtypes.bool [28, 18]
30 Ops.PARAM dtypes.i32 [1] ParamArg(slot=1, dtype=dtypes.i32)
31 Ops.AFTER dtypes.i32 [30, 21]
32 Ops.SHRINK dtypes.i32 [31, 8, 7]
33 Ops.LOAD dtypes.i32 [32]
34 Ops.INDEX dtypes.i32 [33, 18]
35 Ops.CMPLT dtypes.bool [34, 18]
36 Ops.WHERE dtypes.i32 [29, 16, 28]
37 Ops.CMPLT dtypes.bool [36, 18]
38 Ops.CMPNE dtypes.bool [35, 37]
39 Ops.CAST dtypes.u32 [34] dtypes.u32
40 Ops.NEG dtypes.u32 [39]
41 Ops.WHERE dtypes.u32 [35, 40, 39]
42 Ops.CAST dtypes.u32 [36] dtypes.u32
43 Ops.NEG dtypes.u32 [42]
44 Ops.WHERE dtypes.u32 [37, 43, 42]
45 Ops.TRUNCDIV dtypes.u32 [41, 44]
46 Ops.NEG dtypes.u32 [45]
47 Ops.WHERE dtypes.u32 [38, 46, 45]
48 Ops.CAST dtypes.i32 [47] dtypes.i32
49 Ops.WHERE dtypes.i32 [29, 18, 48]
50 Ops.ADD dtypes.i32 [25, 4]
51 Ops.INDEX dtypes.i32 [22, 50]
52 Ops.LOAD dtypes.i32 [51]
53 Ops.CMPEQ dtypes.bool [52, 18]
54 Ops.INDEX dtypes.i32 [33, 16]
55 Ops.CMPLT dtypes.bool [54, 18]
56 Ops.WHERE dtypes.i32 [53, 16, 52]
57 Ops.CMPLT dtypes.bool [56, 18]
58 Ops.CMPNE dtypes.bool [55, 57]
59 Ops.CAST dtypes.u32 [54] dtypes.u32
60 Ops.NEG dtypes.u32 [59]
61 Ops.WHERE dtypes.u32 [55, 60, 59]
62 Ops.CAST dtypes.u32 [56] dtypes.u32
63 Ops.NEG dtypes.u32 [62]
64 Ops.WHERE dtypes.u32 [57, 63, 62]
65 Ops.TRUNCDIV dtypes.u32 [61, 64]
66 Ops.NEG dtypes.u32 [65]
67 Ops.WHERE dtypes.u32 [58, 66, 65]
68 Ops.CAST dtypes.i32 [67] dtypes.i32
69 Ops.WHERE dtypes.i32 [53, 18, 68]
70 Ops.STACK dtypes.i32 [49, 69]
71 Ops.STORE dtypes.void [9, 70]
72 Ops.END dtypes.void [71, 21]
73 Ops.ADD dtypes.i32 [8, 7]
74 Ops.SHRINK dtypes.i32 [2, 73, 7]
75 Ops.CMPLT dtypes.bool [5, 7]
76 Ops.WHERE dtypes.i32 [75, 16, 18]
77 Ops.AFTER dtypes.i32 [76, 5]
78 Ops.AFTER dtypes.i32 [77, 72]
79 Ops.RANGE dtypes.i32 [78] (AxisType.LOOP, 2)
80 Ops.AFTER dtypes.i32 [11, 79]
81 Ops.CONST dtypes.weakint [] 7
82 Ops.CAST dtypes.i32 [81] dtypes.i32
83 Ops.ADD dtypes.i32 [25, 82]
84 Ops.INDEX dtypes.i32 [80, 83]
85 Ops.LOAD dtypes.i32 [84]
86 Ops.CMPEQ dtypes.bool [85, 18]
87 Ops.AFTER dtypes.i32 [30, 79]
88 Ops.SHRINK dtypes.i32 [87, 73, 7]
89 Ops.LOAD dtypes.i32 [88]
90 Ops.INDEX dtypes.i32 [89, 18]
91 Ops.CMPLT dtypes.bool [90, 18]
92 Ops.WHERE dtypes.i32 [86, 16, 85]
93 Ops.CMPLT dtypes.bool [92, 18]
94 Ops.CMPNE dtypes.bool [91, 93]
95 Ops.CAST dtypes.u32 [90] dtypes.u32
96 Ops.NEG dtypes.u32 [95]
97 Ops.WHERE dtypes.u32 [91, 96, 95]
98 Ops.CAST dtypes.u32 [92] dtypes.u32
99 Ops.NEG dtypes.u32 [98]
100 Ops.WHERE dtypes.u32 [93, 99, 98]
101 Ops.TRUNCDIV dtypes.u32 [97, 100]
102 Ops.NEG dtypes.u32 [101]
103 Ops.WHERE dtypes.u32 [94, 102, 101]
104 Ops.CAST dtypes.i32 [103] dtypes.i32
105 Ops.WHERE dtypes.i32 [86, 18, 104]
106 Ops.CAST dtypes.i32 [1] dtypes.i32
107 Ops.ADD dtypes.i32 [25, 106]
108 Ops.INDEX dtypes.i32 [80, 107]
109 Ops.LOAD dtypes.i32 [108]
110 Ops.CMPEQ dtypes.bool [109, 18]
111 Ops.INDEX dtypes.i32 [89, 16]
112 Ops.CMPLT dtypes.bool [111, 18]
113 Ops.WHERE dtypes.i32 [110, 16, 109]
114 Ops.CMPLT dtypes.bool [113, 18]
115 Ops.CMPNE dtypes.bool [112, 114]
116 Ops.CAST dtypes.u32 [111] dtypes.u32
117 Ops.NEG dtypes.u32 [116]
118 Ops.WHERE dtypes.u32 [112, 117, 116]
119 Ops.CAST dtypes.u32 [113] dtypes.u32
120 Ops.NEG dtypes.u32 [119]
121 Ops.WHERE dtypes.u32 [114, 120, 119]
122 Ops.TRUNCDIV dtypes.u32 [118, 121]
123 Ops.NEG dtypes.u32 [122]
124 Ops.WHERE dtypes.u32 [115, 123, 122]
125 Ops.CAST dtypes.i32 [124] dtypes.i32
126 Ops.WHERE dtypes.i32 [110, 18, 125]
127 Ops.STACK dtypes.i32 [105, 126]
128 Ops.STORE dtypes.void [74, 127]
129 Ops.END dtypes.void [128, 79]
130 Ops.AFTER dtypes.void [0, 72, 129]
131 Ops.SINK dtypes.void [130] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), optimized=True)
132 Ops.CONST dtypes.weakint [] 24
133 Ops.PARAM dtypes.u8 [132] ParamArg(slot=0, dtype=dtypes.u8, name="args")
134 Ops.BITCAST dtypes.u64 [133] dtypes.u64
135 Ops.INDEX dtypes.u64 [134, 18]
136 Ops.LOAD dtypes.u64 [135]
137 Ops.REFPARAM dtypes.i32 [1, 136] ParamArg(slot=0, dtype=dtypes.i32)
138 Ops.SHRINK dtypes.i32 [137, 8, 7]
139 Ops.INDEX dtypes.u64 [134, 7]
140 Ops.LOAD dtypes.u64 [139]
141 Ops.REFPARAM dtypes.i32 [10, 140] ParamArg(slot=2, dtype=dtypes.i32)
142 Ops.AFTER dtypes.i32 [141, 21]
143 Ops.INDEX dtypes.i32 [142, 26]
144 Ops.LOAD dtypes.i32 [143]
145 Ops.CMPEQ dtypes.bool [144, 18]
146 Ops.INDEX dtypes.u64 [134, 16]
147 Ops.LOAD dtypes.u64 [146]
148 Ops.REFPARAM dtypes.i32 [1, 147] ParamArg(slot=1, dtype=dtypes.i32)
149 Ops.AFTER dtypes.i32 [148, 21]
150 Ops.SHRINK dtypes.i32 [149, 8, 7]
151 Ops.LOAD dtypes.i32 [150]
152 Ops.INDEX dtypes.i32 [151, 18]
153 Ops.CMPLT dtypes.bool [152, 18]
154 Ops.WHERE dtypes.i32 [145, 16, 144]
155 Ops.CMPLT dtypes.bool [154, 18]
156 Ops.CMPNE dtypes.bool [153, 155]
157 Ops.CAST dtypes.u32 [152] dtypes.u32
158 Ops.NEG dtypes.u32 [157]
159 Ops.WHERE dtypes.u32 [153, 158, 157]
160 Ops.CAST dtypes.u32 [154] dtypes.u32
161 Ops.NEG dtypes.u32 [160]
162 Ops.WHERE dtypes.u32 [155, 161, 160]
163 Ops.TRUNCDIV dtypes.u32 [159, 162]
164 Ops.NEG dtypes.u32 [163]
165 Ops.WHERE dtypes.u32 [156, 164, 163]
166 Ops.CAST dtypes.i32 [165] dtypes.i32
167 Ops.WHERE dtypes.i32 [145, 18, 166]
168 Ops.INDEX dtypes.i32 [142, 50]
169 Ops.LOAD dtypes.i32 [168]
170 Ops.CMPEQ dtypes.bool [169, 18]
171 Ops.INDEX dtypes.i32 [151, 16]
172 Ops.CMPLT dtypes.bool [171, 18]
173 Ops.WHERE dtypes.i32 [170, 16, 169]
174 Ops.CMPLT dtypes.bool [173, 18]
175 Ops.CMPNE dtypes.bool [172, 174]
176 Ops.CAST dtypes.u32 [171] dtypes.u32
177 Ops.NEG dtypes.u32 [176]
178 Ops.WHERE dtypes.u32 [172, 177, 176]
179 Ops.CAST dtypes.u32 [173] dtypes.u32
180 Ops.NEG dtypes.u32 [179]
181 Ops.WHERE dtypes.u32 [174, 180, 179]
182 Ops.TRUNCDIV dtypes.u32 [178, 181]
183 Ops.NEG dtypes.u32 [182]
184 Ops.WHERE dtypes.u32 [175, 183, 182]
185 Ops.CAST dtypes.i32 [184] dtypes.i32
186 Ops.WHERE dtypes.i32 [170, 18, 185]
187 Ops.STACK dtypes.i32 [167, 186]
188 Ops.STORE dtypes.void [138, 187]
189 Ops.END dtypes.void [188, 21]
190 Ops.SHRINK dtypes.i32 [137, 73, 7]
191 Ops.AFTER dtypes.i32 [77, 189]
192 Ops.RANGE dtypes.i32 [191] (AxisType.LOOP, 2)
193 Ops.AFTER dtypes.i32 [141, 192]
194 Ops.INDEX dtypes.i32 [193, 83]
195 Ops.LOAD dtypes.i32 [194]
196 Ops.CMPEQ dtypes.bool [195, 18]
197 Ops.AFTER dtypes.i32 [148, 192]
198 Ops.SHRINK dtypes.i32 [197, 73, 7]
199 Ops.LOAD dtypes.i32 [198]
200 Ops.INDEX dtypes.i32 [199, 18]
201 Ops.CMPLT dtypes.bool [200, 18]
202 Ops.WHERE dtypes.i32 [196, 16, 195]
203 Ops.CMPLT dtypes.bool [202, 18]
204 Ops.CMPNE dtypes.bool [201, 203]
205 Ops.CAST dtypes.u32 [200] dtypes.u32
206 Ops.NEG dtypes.u32 [205]
207 Ops.WHERE dtypes.u32 [201, 206, 205]
208 Ops.CAST dtypes.u32 [202] dtypes.u32
209 Ops.NEG dtypes.u32 [208]
210 Ops.WHERE dtypes.u32 [203, 209, 208]
211 Ops.TRUNCDIV dtypes.u32 [207, 210]
212 Ops.NEG dtypes.u32 [211]
213 Ops.WHERE dtypes.u32 [204, 212, 211]
214 Ops.CAST dtypes.i32 [213] dtypes.i32
215 Ops.WHERE dtypes.i32 [196, 18, 214]
216 Ops.INDEX dtypes.i32 [193, 107]
217 Ops.LOAD dtypes.i32 [216]
218 Ops.CMPEQ dtypes.bool [217, 18]
219 Ops.INDEX dtypes.i32 [199, 16]
220 Ops.CMPLT dtypes.bool [219, 18]
221 Ops.WHERE dtypes.i32 [218, 16, 217]
222 Ops.CMPLT dtypes.bool [221, 18]
223 Ops.CMPNE dtypes.bool [220, 222]
224 Ops.CAST dtypes.u32 [219] dtypes.u32
225 Ops.NEG dtypes.u32 [224]
226 Ops.WHERE dtypes.u32 [220, 225, 224]
227 Ops.CAST dtypes.u32 [221] dtypes.u32
228 Ops.NEG dtypes.u32 [227]
229 Ops.WHERE dtypes.u32 [222, 228, 227]
230 Ops.TRUNCDIV dtypes.u32 [226, 229]
231 Ops.NEG dtypes.u32 [230]
232 Ops.WHERE dtypes.u32 [223, 231, 230]
233 Ops.CAST dtypes.i32 [232] dtypes.i32
234 Ops.WHERE dtypes.i32 [218, 18, 233]
235 Ops.STACK dtypes.i32 [215, 234]
236 Ops.STORE dtypes.void [190, 235]
237 Ops.END dtypes.void [236, 192]
238 Ops.AFTER dtypes.void [0, 189, 237]
239 Ops.SINK dtypes.void [238] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=224, lds=192, mem=144), optimized=True)
240 Ops.LINEAR dtypes.void [132, 133, 134, 17, 18, 135, 136, 6, 7, 139, 140, 15, 16, 146, 147, 1, 137, 3, 4, 5, 8, 138, 10, 141, 12, 13, 14, 19, 20, 23, 24, 25, 26, 148, 50, 21, 142, 143, 144, 149, 150, 151, 168, 169, 145, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 73, 190, 75, 76, 77, 191, 81, 82, 83, 106, 107, 192, 193, 194, 195, 197, 198, 199, 216, 217, 196, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 0, 238, 239]
241 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_4_4(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  unsigned long val2 = (*(((device unsigned long*)(args_24))+1));\n  int gidx0 = gid.x; /* 4 */\n  int alu0 = (gidx0<<2);\n  int alu1 = ((gidx0<3)?1:0);\n  int alu2 = (gidx0*12);\n  for (int Lidx1 = 0; Lidx1 < alu1; Lidx1++) {\n    int val3 = (*(((device int*)(val1))+(alu2+1)));\n    int2 val4 = (*((device int2*)((((device int*)(val2))+alu0))));\n    int val5 = (*(((device int*)(val1))+(alu2+4)));\n    bool alu3 = (val3==0);\n    bool alu4 = (val4.x<0);\n    int alu5 = (alu3?1:val3);\n    bool alu6 = (alu5<0);\n    uint cast0 = ((uint)(val4.x));\n    uint alu7 = (alu4?(-cast0):cast0);\n    uint cast1 = ((uint)(alu5));\n    uint alu8 = (alu6?(-cast1):cast1);\n    uint alu9 = (alu7/alu8);\n    uint alu10 = ((alu4!=alu6)?(-alu9):alu9);\n    int alu11 = (alu3?0:((int)(alu10)));\n    bool alu12 = (val5==0);\n    bool alu13 = (val4.y<0);\n    int alu14 = (alu12?1:val5);\n    bool alu15 = (alu14<0);\n    uint cast2 = ((uint)(val4.y));\n    uint alu16 = (alu13?(-cast2):cast2);\n    uint cast3 = ((uint)(alu14));\n    uint alu17 = (alu15?(-cast3):cast3);\n    uint alu18 = (alu16/alu17);\n    uint alu19 = ((alu13!=alu15)?(-alu18):alu18);\n    int alu20 = (alu12?0:((int)(alu19)));\n    *((device int2*)((((device int*)(val0))+alu0))) = int2(alu11,alu20);\n  }\n  int alu23 = (alu0+2);\n  int alu24 = ((gidx0<2)?1:0);\n  for (int Lidx2 = 0; Lidx2 < alu24; Lidx2++) {\n    int val6 = (*(((device int*)(val1))+(alu2+7)));\n    int2 val7 = (*((device int2*)((((device int*)(val2))+alu23))));\n    int val8 = (*(((device int*)(val1))+(alu2+10)));\n    bool alu25 = (val6==0);\n    bool alu26 = (val7.x<0);\n    int alu27 = (alu25?1:val6);\n    bool alu28 = (alu27<0);\n    uint cast4 = ((uint)(val7.x));\n    uint alu29 = (alu26?(-cast4):cast4);\n    uint cast5 = ((uint)(alu27));\n    uint alu30 = (alu28?(-cast5):cast5);\n    uint alu31 = (alu29/alu30);\n    uint alu32 = ((alu26!=alu28)?(-alu31):alu31);\n    int alu33 = (alu25?0:((int)(alu32)));\n    bool alu34 = (val8==0);\n    bool alu35 = (val7.y<0);\n    int alu36 = (alu34?1:val8);\n    bool alu37 = (alu36<0);\n    uint cast6 = ((uint)(val7.y));\n    uint alu38 = (alu35?(-cast6):cast6);\n    uint cast7 = ((uint)(alu36));\n    uint alu39 = (alu37?(-cast7):cast7);\n    uint alu40 = (alu38/alu39);\n    uint alu41 = ((alu35!=alu37)?(-alu40):alu40);\n    int alu42 = (alu34?0:((int)(alu41)));\n    *((device int2*)((((device int*)(val0))+alu23))) = int2(alu33,alu42);\n  }\n}"
242 Ops.PROGRAM dtypes.void [239, 240, 241] ProgramInfo(global_size=(4, 1, 1), params=(%2, %30, %11), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
243 Ops.SINK dtypes.void [131, 242]

