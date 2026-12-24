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
132 Ops.IF dtypes.void [14]
133 Ops.ENDIF dtypes.void [132]
134 Ops.IF dtypes.void [75]
135 Ops.ENDIF dtypes.void [134]
136 Ops.AFTER dtypes.void [0, 133, 135]
137 Ops.SINK dtypes.void [136] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=216, lds=192, mem=144), optimized=True)
138 Ops.CONST dtypes.weakint [] 24
139 Ops.PARAM dtypes.u8 [138] ParamArg(slot=0, dtype=dtypes.u8, name="args")
140 Ops.BITCAST dtypes.u64 [139] dtypes.u64
141 Ops.INDEX dtypes.u64 [140, 18]
142 Ops.LOAD dtypes.u64 [141]
143 Ops.INDEX dtypes.u64 [140, 7]
144 Ops.LOAD dtypes.u64 [143]
145 Ops.INDEX dtypes.u64 [140, 16]
146 Ops.LOAD dtypes.u64 [145]
147 Ops.REFPARAM dtypes.i32 [1, 142] ParamArg(slot=0, dtype=dtypes.i32)
148 Ops.SHRINK dtypes.i32 [147, 8, 7]
149 Ops.REFPARAM dtypes.i32 [10, 144] ParamArg(slot=2, dtype=dtypes.i32)
150 Ops.REFPARAM dtypes.i32 [1, 146] ParamArg(slot=1, dtype=dtypes.i32)
151 Ops.AFTER dtypes.i32 [18, 132]
152 Ops.AFTER dtypes.i32 [149, 151]
153 Ops.INDEX dtypes.i32 [152, 26]
154 Ops.LOAD dtypes.i32 [153]
155 Ops.AFTER dtypes.i32 [150, 151]
156 Ops.SHRINK dtypes.i32 [155, 8, 7]
157 Ops.LOAD dtypes.i32 [156]
158 Ops.INDEX dtypes.i32 [152, 50]
159 Ops.LOAD dtypes.i32 [158]
160 Ops.CMPEQ dtypes.bool [154, 18]
161 Ops.INDEX dtypes.i32 [157, 18]
162 Ops.CMPLT dtypes.bool [161, 18]
163 Ops.WHERE dtypes.i32 [160, 16, 154]
164 Ops.CMPLT dtypes.bool [163, 18]
165 Ops.CMPNE dtypes.bool [162, 164]
166 Ops.CAST dtypes.u32 [161] dtypes.u32
167 Ops.NEG dtypes.u32 [166]
168 Ops.WHERE dtypes.u32 [162, 167, 166]
169 Ops.CAST dtypes.u32 [163] dtypes.u32
170 Ops.NEG dtypes.u32 [169]
171 Ops.WHERE dtypes.u32 [164, 170, 169]
172 Ops.TRUNCDIV dtypes.u32 [168, 171]
173 Ops.NEG dtypes.u32 [172]
174 Ops.WHERE dtypes.u32 [165, 173, 172]
175 Ops.CAST dtypes.i32 [174] dtypes.i32
176 Ops.WHERE dtypes.i32 [160, 18, 175]
177 Ops.CMPEQ dtypes.bool [159, 18]
178 Ops.INDEX dtypes.i32 [157, 16]
179 Ops.CMPLT dtypes.bool [178, 18]
180 Ops.WHERE dtypes.i32 [177, 16, 159]
181 Ops.CMPLT dtypes.bool [180, 18]
182 Ops.CMPNE dtypes.bool [179, 181]
183 Ops.CAST dtypes.u32 [178] dtypes.u32
184 Ops.NEG dtypes.u32 [183]
185 Ops.WHERE dtypes.u32 [179, 184, 183]
186 Ops.CAST dtypes.u32 [180] dtypes.u32
187 Ops.NEG dtypes.u32 [186]
188 Ops.WHERE dtypes.u32 [181, 187, 186]
189 Ops.TRUNCDIV dtypes.u32 [185, 188]
190 Ops.NEG dtypes.u32 [189]
191 Ops.WHERE dtypes.u32 [182, 190, 189]
192 Ops.CAST dtypes.i32 [191] dtypes.i32
193 Ops.WHERE dtypes.i32 [177, 18, 192]
194 Ops.STACK dtypes.i32 [176, 193]
195 Ops.STORE dtypes.void [148, 194]
196 Ops.SHRINK dtypes.i32 [147, 73, 7]
197 Ops.AFTER dtypes.i32 [18, 134]
198 Ops.AFTER dtypes.i32 [149, 197]
199 Ops.INDEX dtypes.i32 [198, 83]
200 Ops.LOAD dtypes.i32 [199]
201 Ops.AFTER dtypes.i32 [150, 197]
202 Ops.SHRINK dtypes.i32 [201, 73, 7]
203 Ops.LOAD dtypes.i32 [202]
204 Ops.INDEX dtypes.i32 [198, 107]
205 Ops.LOAD dtypes.i32 [204]
206 Ops.CMPEQ dtypes.bool [200, 18]
207 Ops.INDEX dtypes.i32 [203, 18]
208 Ops.CMPLT dtypes.bool [207, 18]
209 Ops.WHERE dtypes.i32 [206, 16, 200]
210 Ops.CMPLT dtypes.bool [209, 18]
211 Ops.CMPNE dtypes.bool [208, 210]
212 Ops.CAST dtypes.u32 [207] dtypes.u32
213 Ops.NEG dtypes.u32 [212]
214 Ops.WHERE dtypes.u32 [208, 213, 212]
215 Ops.CAST dtypes.u32 [209] dtypes.u32
216 Ops.NEG dtypes.u32 [215]
217 Ops.WHERE dtypes.u32 [210, 216, 215]
218 Ops.TRUNCDIV dtypes.u32 [214, 217]
219 Ops.NEG dtypes.u32 [218]
220 Ops.WHERE dtypes.u32 [211, 219, 218]
221 Ops.CAST dtypes.i32 [220] dtypes.i32
222 Ops.WHERE dtypes.i32 [206, 18, 221]
223 Ops.CMPEQ dtypes.bool [205, 18]
224 Ops.INDEX dtypes.i32 [203, 16]
225 Ops.CMPLT dtypes.bool [224, 18]
226 Ops.WHERE dtypes.i32 [223, 16, 205]
227 Ops.CMPLT dtypes.bool [226, 18]
228 Ops.CMPNE dtypes.bool [225, 227]
229 Ops.CAST dtypes.u32 [224] dtypes.u32
230 Ops.NEG dtypes.u32 [229]
231 Ops.WHERE dtypes.u32 [225, 230, 229]
232 Ops.CAST dtypes.u32 [226] dtypes.u32
233 Ops.NEG dtypes.u32 [232]
234 Ops.WHERE dtypes.u32 [227, 233, 232]
235 Ops.TRUNCDIV dtypes.u32 [231, 234]
236 Ops.NEG dtypes.u32 [235]
237 Ops.WHERE dtypes.u32 [228, 236, 235]
238 Ops.CAST dtypes.i32 [237] dtypes.i32
239 Ops.WHERE dtypes.i32 [223, 18, 238]
240 Ops.STACK dtypes.i32 [222, 239]
241 Ops.STORE dtypes.void [196, 240]
242 Ops.LINEAR dtypes.void [138, 139, 140, 17, 18, 141, 142, 6, 7, 143, 144, 15, 16, 145, 146, 1, 147, 3, 4, 5, 8, 148, 10, 149, 12, 13, 14, 23, 24, 25, 26, 150, 50, 17, 18, 132, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 133, 73, 196, 75, 81, 82, 83, 106, 107, 17, 18, 134, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 135, 0, 136, 137]
243 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_4_4(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  unsigned long val2 = (*(((device unsigned long*)(args_24))+1));\n  int gidx0 = gid.x; /* 4 */\n  int alu0 = (gidx0<<2);\n  int alu1 = (gidx0*12);\n  if ((gidx0<3)) {\n    int val3 = (*(((device int*)(val1))+(alu1+1)));\n    int2 val4 = (*((device int2*)((((device int*)(val2))+alu0))));\n    int val5 = (*(((device int*)(val1))+(alu1+4)));\n    bool alu3 = (val3==0);\n    bool alu4 = (val4.x<0);\n    int alu5 = (alu3?1:val3);\n    bool alu6 = (alu5<0);\n    uint cast0 = ((uint)(val4.x));\n    uint alu7 = (alu4?(-cast0):cast0);\n    uint cast1 = ((uint)(alu5));\n    uint alu8 = (alu6?(-cast1):cast1);\n    uint alu9 = (alu7/alu8);\n    uint alu10 = ((alu4!=alu6)?(-alu9):alu9);\n    int alu11 = (alu3?0:((int)(alu10)));\n    bool alu12 = (val5==0);\n    bool alu13 = (val4.y<0);\n    int alu14 = (alu12?1:val5);\n    bool alu15 = (alu14<0);\n    uint cast2 = ((uint)(val4.y));\n    uint alu16 = (alu13?(-cast2):cast2);\n    uint cast3 = ((uint)(alu14));\n    uint alu17 = (alu15?(-cast3):cast3);\n    uint alu18 = (alu16/alu17);\n    uint alu19 = ((alu13!=alu15)?(-alu18):alu18);\n    int alu20 = (alu12?0:((int)(alu19)));\n    *((device int2*)((((device int*)(val0))+alu0))) = int2(alu11,alu20);\n  }\n  int alu23 = (alu0+2);\n  if ((gidx0<2)) {\n    int val6 = (*(((device int*)(val1))+(alu1+7)));\n    int2 val7 = (*((device int2*)((((device int*)(val2))+alu23))));\n    int val8 = (*(((device int*)(val1))+(alu1+10)));\n    bool alu25 = (val6==0);\n    bool alu26 = (val7.x<0);\n    int alu27 = (alu25?1:val6);\n    bool alu28 = (alu27<0);\n    uint cast4 = ((uint)(val7.x));\n    uint alu29 = (alu26?(-cast4):cast4);\n    uint cast5 = ((uint)(alu27));\n    uint alu30 = (alu28?(-cast5):cast5);\n    uint alu31 = (alu29/alu30);\n    uint alu32 = ((alu26!=alu28)?(-alu31):alu31);\n    int alu33 = (alu25?0:((int)(alu32)));\n    bool alu34 = (val8==0);\n    bool alu35 = (val7.y<0);\n    int alu36 = (alu34?1:val8);\n    bool alu37 = (alu36<0);\n    uint cast6 = ((uint)(val7.y));\n    uint alu38 = (alu35?(-cast6):cast6);\n    uint cast7 = ((uint)(alu36));\n    uint alu39 = (alu37?(-cast7):cast7);\n    uint alu40 = (alu38/alu39);\n    uint alu41 = ((alu35!=alu37)?(-alu40):alu40);\n    int alu42 = (alu34?0:((int)(alu41)));\n    *((device int2*)((((device int*)(val0))+alu23))) = int2(alu33,alu42);\n  }\n}"
244 Ops.PROGRAM dtypes.void [137, 242, 243] ProgramInfo(global_size=(4, 1, 1), params=(%2, %30, %11), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
245 Ops.SINK dtypes.void [131, 244]

