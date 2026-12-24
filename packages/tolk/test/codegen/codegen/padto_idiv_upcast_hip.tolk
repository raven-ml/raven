# tolk D89 D342 D563 golden=c32a8388816352b5258e2875f4e27c4f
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
138 Ops.AFTER dtypes.i32 [18, 132]
139 Ops.AFTER dtypes.i32 [11, 138]
140 Ops.INDEX dtypes.i32 [139, 26]
141 Ops.LOAD dtypes.i32 [140]
142 Ops.AFTER dtypes.i32 [30, 138]
143 Ops.SHRINK dtypes.i32 [142, 8, 7]
144 Ops.LOAD dtypes.i32 [143]
145 Ops.INDEX dtypes.i32 [139, 50]
146 Ops.LOAD dtypes.i32 [145]
147 Ops.CMPEQ dtypes.bool [141, 18]
148 Ops.INDEX dtypes.i32 [144, 18]
149 Ops.CMPLT dtypes.bool [148, 18]
150 Ops.WHERE dtypes.i32 [147, 16, 141]
151 Ops.CMPLT dtypes.bool [150, 18]
152 Ops.CMPNE dtypes.bool [149, 151]
153 Ops.CAST dtypes.u32 [148] dtypes.u32
154 Ops.NEG dtypes.u32 [153]
155 Ops.WHERE dtypes.u32 [149, 154, 153]
156 Ops.CAST dtypes.u32 [150] dtypes.u32
157 Ops.NEG dtypes.u32 [156]
158 Ops.WHERE dtypes.u32 [151, 157, 156]
159 Ops.TRUNCDIV dtypes.u32 [155, 158]
160 Ops.NEG dtypes.u32 [159]
161 Ops.WHERE dtypes.u32 [152, 160, 159]
162 Ops.CAST dtypes.i32 [161] dtypes.i32
163 Ops.WHERE dtypes.i32 [147, 18, 162]
164 Ops.CMPEQ dtypes.bool [146, 18]
165 Ops.INDEX dtypes.i32 [144, 16]
166 Ops.CMPLT dtypes.bool [165, 18]
167 Ops.WHERE dtypes.i32 [164, 16, 146]
168 Ops.CMPLT dtypes.bool [167, 18]
169 Ops.CMPNE dtypes.bool [166, 168]
170 Ops.CAST dtypes.u32 [165] dtypes.u32
171 Ops.NEG dtypes.u32 [170]
172 Ops.WHERE dtypes.u32 [166, 171, 170]
173 Ops.CAST dtypes.u32 [167] dtypes.u32
174 Ops.NEG dtypes.u32 [173]
175 Ops.WHERE dtypes.u32 [168, 174, 173]
176 Ops.TRUNCDIV dtypes.u32 [172, 175]
177 Ops.NEG dtypes.u32 [176]
178 Ops.WHERE dtypes.u32 [169, 177, 176]
179 Ops.CAST dtypes.i32 [178] dtypes.i32
180 Ops.WHERE dtypes.i32 [164, 18, 179]
181 Ops.STACK dtypes.i32 [163, 180]
182 Ops.STORE dtypes.void [9, 181]
183 Ops.AFTER dtypes.i32 [18, 134]
184 Ops.AFTER dtypes.i32 [11, 183]
185 Ops.INDEX dtypes.i32 [184, 83]
186 Ops.LOAD dtypes.i32 [185]
187 Ops.AFTER dtypes.i32 [30, 183]
188 Ops.SHRINK dtypes.i32 [187, 73, 7]
189 Ops.LOAD dtypes.i32 [188]
190 Ops.INDEX dtypes.i32 [184, 107]
191 Ops.LOAD dtypes.i32 [190]
192 Ops.CMPEQ dtypes.bool [186, 18]
193 Ops.INDEX dtypes.i32 [189, 18]
194 Ops.CMPLT dtypes.bool [193, 18]
195 Ops.WHERE dtypes.i32 [192, 16, 186]
196 Ops.CMPLT dtypes.bool [195, 18]
197 Ops.CMPNE dtypes.bool [194, 196]
198 Ops.CAST dtypes.u32 [193] dtypes.u32
199 Ops.NEG dtypes.u32 [198]
200 Ops.WHERE dtypes.u32 [194, 199, 198]
201 Ops.CAST dtypes.u32 [195] dtypes.u32
202 Ops.NEG dtypes.u32 [201]
203 Ops.WHERE dtypes.u32 [196, 202, 201]
204 Ops.TRUNCDIV dtypes.u32 [200, 203]
205 Ops.NEG dtypes.u32 [204]
206 Ops.WHERE dtypes.u32 [197, 205, 204]
207 Ops.CAST dtypes.i32 [206] dtypes.i32
208 Ops.WHERE dtypes.i32 [192, 18, 207]
209 Ops.CMPEQ dtypes.bool [191, 18]
210 Ops.INDEX dtypes.i32 [189, 16]
211 Ops.CMPLT dtypes.bool [210, 18]
212 Ops.WHERE dtypes.i32 [209, 16, 191]
213 Ops.CMPLT dtypes.bool [212, 18]
214 Ops.CMPNE dtypes.bool [211, 213]
215 Ops.CAST dtypes.u32 [210] dtypes.u32
216 Ops.NEG dtypes.u32 [215]
217 Ops.WHERE dtypes.u32 [211, 216, 215]
218 Ops.CAST dtypes.u32 [212] dtypes.u32
219 Ops.NEG dtypes.u32 [218]
220 Ops.WHERE dtypes.u32 [213, 219, 218]
221 Ops.TRUNCDIV dtypes.u32 [217, 220]
222 Ops.NEG dtypes.u32 [221]
223 Ops.WHERE dtypes.u32 [214, 222, 221]
224 Ops.CAST dtypes.i32 [223] dtypes.i32
225 Ops.WHERE dtypes.i32 [209, 18, 224]
226 Ops.STACK dtypes.i32 [208, 225]
227 Ops.STORE dtypes.void [74, 226]
228 Ops.LINEAR dtypes.void [1, 2, 30, 10, 11, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 23, 24, 25, 26, 50, 17, 18, 132, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 133, 73, 74, 75, 81, 82, 83, 106, 107, 17, 18, 134, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 135, 0, 136, 137]
229 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef int int2 __attribute__((ext_vector_type(2)));\nstatic inline __attribute__((device)) int2 make_int2(int x, int y) { return { x, y }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 1))) E_4_4(int* data0_10, int* data1_10, int* data2_30) {\n  int gidx0 = __ockl_get_group_id(0); /* 4 */\n  int alu0 = (gidx0<<2);\n  int alu1 = (gidx0*12);\n  if ((gidx0<3)) {\n    int val0 = (*(data2_30+(alu1+1)));\n    int2 val1 = (*((int2*)((data1_10+alu0))));\n    int val2 = (*(data2_30+(alu1+4)));\n    bool alu3 = (val0==0);\n    bool alu4 = (val1.x<0);\n    int alu5 = (alu3?1:val0);\n    bool alu6 = (alu5<0);\n    unsigned int cast0 = ((unsigned int)(val1.x));\n    unsigned int alu7 = (alu4?(-cast0):cast0);\n    unsigned int cast1 = ((unsigned int)(alu5));\n    unsigned int alu8 = (alu6?(-cast1):cast1);\n    unsigned int alu9 = (alu7/alu8);\n    unsigned int alu10 = ((alu4!=alu6)?(-alu9):alu9);\n    int alu11 = (alu3?0:((int)(alu10)));\n    bool alu12 = (val2==0);\n    bool alu13 = (val1.y<0);\n    int alu14 = (alu12?1:val2);\n    bool alu15 = (alu14<0);\n    unsigned int cast2 = ((unsigned int)(val1.y));\n    unsigned int alu16 = (alu13?(-cast2):cast2);\n    unsigned int cast3 = ((unsigned int)(alu14));\n    unsigned int alu17 = (alu15?(-cast3):cast3);\n    unsigned int alu18 = (alu16/alu17);\n    unsigned int alu19 = ((alu13!=alu15)?(-alu18):alu18);\n    int alu20 = (alu12?0:((int)(alu19)));\n    *((int2*)((data0_10+alu0))) = make_int2(alu11,alu20);\n  }\n  int alu23 = (alu0+2);\n  if ((gidx0<2)) {\n    int val3 = (*(data2_30+(alu1+7)));\n    int2 val4 = (*((int2*)((data1_10+alu23))));\n    int val5 = (*(data2_30+(alu1+10)));\n    bool alu25 = (val3==0);\n    bool alu26 = (val4.x<0);\n    int alu27 = (alu25?1:val3);\n    bool alu28 = (alu27<0);\n    unsigned int cast4 = ((unsigned int)(val4.x));\n    unsigned int alu29 = (alu26?(-cast4):cast4);\n    unsigned int cast5 = ((unsigned int)(alu27));\n    unsigned int alu30 = (alu28?(-cast5):cast5);\n    unsigned int alu31 = (alu29/alu30);\n    unsigned int alu32 = ((alu26!=alu28)?(-alu31):alu31);\n    int alu33 = (alu25?0:((int)(alu32)));\n    bool alu34 = (val5==0);\n    bool alu35 = (val4.y<0);\n    int alu36 = (alu34?1:val5);\n    bool alu37 = (alu36<0);\n    unsigned int cast6 = ((unsigned int)(val4.y));\n    unsigned int alu38 = (alu35?(-cast6):cast6);\n    unsigned int cast7 = ((unsigned int)(alu36));\n    unsigned int alu39 = (alu37?(-cast7):cast7);\n    unsigned int alu40 = (alu38/alu39);\n    unsigned int alu41 = ((alu35!=alu37)?(-alu40):alu40);\n    int alu42 = (alu34?0:((int)(alu41)));\n    *((int2*)((data0_10+alu23))) = make_int2(alu33,alu42);\n  }\n}"
230 Ops.PROGRAM dtypes.void [137, 228, 229] ProgramInfo(global_size=(4, 1, 1), params=(%2, %30, %11), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
231 Ops.SINK dtypes.void [131, 230]

