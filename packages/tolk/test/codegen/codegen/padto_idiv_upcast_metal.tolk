# tolk D89 D342 golden=3886fb1913618a3c5f73ecdc0759c9b1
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
12 Ops.CONST dtypes.weakint [] 12
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.MUL dtypes.i32 [5, 13]
15 Ops.CONST dtypes.weakint [] 1
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.ADD dtypes.i32 [14, 16]
18 Ops.INDEX dtypes.i32 [11, 17]
19 Ops.CONST dtypes.weakint [] 0
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.CONST dtypes.weakint [] 3
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.CMPLT dtypes.bool [5, 22]
24 Ops.LOAD dtypes.i32 [18, 20, 23]
25 Ops.CMPEQ dtypes.bool [24, 20]
26 Ops.PARAM dtypes.i32 [1] ParamArg(slot=1, dtype=dtypes.i32)
27 Ops.SHRINK dtypes.i32 [26, 8, 7]
28 Ops.STACK dtypes.i32 [20, 20]
29 Ops.LOAD dtypes.i32 [27, 28, 23]
30 Ops.INDEX dtypes.i32 [29, 20]
31 Ops.CMPLT dtypes.bool [30, 20]
32 Ops.WHERE dtypes.i32 [25, 16, 24]
33 Ops.CMPLT dtypes.bool [32, 20]
34 Ops.CMPNE dtypes.bool [31, 33]
35 Ops.CAST dtypes.u32 [30] dtypes.u32
36 Ops.NEG dtypes.u32 [35]
37 Ops.WHERE dtypes.u32 [31, 36, 35]
38 Ops.CAST dtypes.u32 [32] dtypes.u32
39 Ops.NEG dtypes.u32 [38]
40 Ops.WHERE dtypes.u32 [33, 39, 38]
41 Ops.TRUNCDIV dtypes.u32 [37, 40]
42 Ops.NEG dtypes.u32 [41]
43 Ops.WHERE dtypes.u32 [34, 42, 41]
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.WHERE dtypes.i32 [25, 20, 44]
46 Ops.ADD dtypes.i32 [14, 4]
47 Ops.INDEX dtypes.i32 [11, 46]
48 Ops.LOAD dtypes.i32 [47, 20, 23]
49 Ops.CMPEQ dtypes.bool [48, 20]
50 Ops.INDEX dtypes.i32 [29, 16]
51 Ops.CMPLT dtypes.bool [50, 20]
52 Ops.WHERE dtypes.i32 [49, 16, 48]
53 Ops.CMPLT dtypes.bool [52, 20]
54 Ops.CMPNE dtypes.bool [51, 53]
55 Ops.CAST dtypes.u32 [50] dtypes.u32
56 Ops.NEG dtypes.u32 [55]
57 Ops.WHERE dtypes.u32 [51, 56, 55]
58 Ops.CAST dtypes.u32 [52] dtypes.u32
59 Ops.NEG dtypes.u32 [58]
60 Ops.WHERE dtypes.u32 [53, 59, 58]
61 Ops.TRUNCDIV dtypes.u32 [57, 60]
62 Ops.NEG dtypes.u32 [61]
63 Ops.WHERE dtypes.u32 [54, 62, 61]
64 Ops.CAST dtypes.i32 [63] dtypes.i32
65 Ops.WHERE dtypes.i32 [49, 20, 64]
66 Ops.STACK dtypes.i32 [45, 65]
67 Ops.STORE dtypes.void [9, 66, 23]
68 Ops.ADD dtypes.i32 [8, 7]
69 Ops.SHRINK dtypes.i32 [2, 68, 7]
70 Ops.CONST dtypes.weakint [] 7
71 Ops.CAST dtypes.i32 [70] dtypes.i32
72 Ops.ADD dtypes.i32 [14, 71]
73 Ops.INDEX dtypes.i32 [11, 72]
74 Ops.CMPLT dtypes.bool [5, 7]
75 Ops.LOAD dtypes.i32 [73, 20, 74]
76 Ops.CMPEQ dtypes.bool [75, 20]
77 Ops.SHRINK dtypes.i32 [26, 68, 7]
78 Ops.LOAD dtypes.i32 [77, 28, 74]
79 Ops.INDEX dtypes.i32 [78, 20]
80 Ops.CMPLT dtypes.bool [79, 20]
81 Ops.WHERE dtypes.i32 [76, 16, 75]
82 Ops.CMPLT dtypes.bool [81, 20]
83 Ops.CMPNE dtypes.bool [80, 82]
84 Ops.CAST dtypes.u32 [79] dtypes.u32
85 Ops.NEG dtypes.u32 [84]
86 Ops.WHERE dtypes.u32 [80, 85, 84]
87 Ops.CAST dtypes.u32 [81] dtypes.u32
88 Ops.NEG dtypes.u32 [87]
89 Ops.WHERE dtypes.u32 [82, 88, 87]
90 Ops.TRUNCDIV dtypes.u32 [86, 89]
91 Ops.NEG dtypes.u32 [90]
92 Ops.WHERE dtypes.u32 [83, 91, 90]
93 Ops.CAST dtypes.i32 [92] dtypes.i32
94 Ops.WHERE dtypes.i32 [76, 20, 93]
95 Ops.CAST dtypes.i32 [1] dtypes.i32
96 Ops.ADD dtypes.i32 [14, 95]
97 Ops.INDEX dtypes.i32 [11, 96]
98 Ops.LOAD dtypes.i32 [97, 20, 74]
99 Ops.CMPEQ dtypes.bool [98, 20]
100 Ops.INDEX dtypes.i32 [78, 16]
101 Ops.CMPLT dtypes.bool [100, 20]
102 Ops.WHERE dtypes.i32 [99, 16, 98]
103 Ops.CMPLT dtypes.bool [102, 20]
104 Ops.CMPNE dtypes.bool [101, 103]
105 Ops.CAST dtypes.u32 [100] dtypes.u32
106 Ops.NEG dtypes.u32 [105]
107 Ops.WHERE dtypes.u32 [101, 106, 105]
108 Ops.CAST dtypes.u32 [102] dtypes.u32
109 Ops.NEG dtypes.u32 [108]
110 Ops.WHERE dtypes.u32 [103, 109, 108]
111 Ops.TRUNCDIV dtypes.u32 [107, 110]
112 Ops.NEG dtypes.u32 [111]
113 Ops.WHERE dtypes.u32 [104, 112, 111]
114 Ops.CAST dtypes.i32 [113] dtypes.i32
115 Ops.WHERE dtypes.i32 [99, 20, 114]
116 Ops.STACK dtypes.i32 [94, 115]
117 Ops.STORE dtypes.void [69, 116, 74]
118 Ops.AFTER dtypes.void [0, 67, 117]
119 Ops.SINK dtypes.void [118] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), optimized=True)
120 Ops.CONST dtypes.weakint [] 24
121 Ops.PARAM dtypes.u8 [120] ParamArg(slot=0, dtype=dtypes.u8, name="args")
122 Ops.BITCAST dtypes.u64 [121] dtypes.u64
123 Ops.INDEX dtypes.u64 [122, 20]
124 Ops.LOAD dtypes.u64 [123]
125 Ops.REFPARAM dtypes.i32 [1, 124] ParamArg(slot=0, dtype=dtypes.i32)
126 Ops.SHRINK dtypes.i32 [125, 8, 7]
127 Ops.INDEX dtypes.u64 [122, 7]
128 Ops.LOAD dtypes.u64 [127]
129 Ops.REFPARAM dtypes.i32 [10, 128] ParamArg(slot=2, dtype=dtypes.i32)
130 Ops.INDEX dtypes.i32 [129, 17]
131 Ops.LOAD dtypes.i32 [130, 20, 23]
132 Ops.CMPEQ dtypes.bool [131, 20]
133 Ops.INDEX dtypes.u64 [122, 16]
134 Ops.LOAD dtypes.u64 [133]
135 Ops.REFPARAM dtypes.i32 [1, 134] ParamArg(slot=1, dtype=dtypes.i32)
136 Ops.SHRINK dtypes.i32 [135, 8, 7]
137 Ops.LOAD dtypes.i32 [136, 28, 23]
138 Ops.INDEX dtypes.i32 [137, 20]
139 Ops.CMPLT dtypes.bool [138, 20]
140 Ops.WHERE dtypes.i32 [132, 16, 131]
141 Ops.CMPLT dtypes.bool [140, 20]
142 Ops.CMPNE dtypes.bool [139, 141]
143 Ops.CAST dtypes.u32 [138] dtypes.u32
144 Ops.NEG dtypes.u32 [143]
145 Ops.WHERE dtypes.u32 [139, 144, 143]
146 Ops.CAST dtypes.u32 [140] dtypes.u32
147 Ops.NEG dtypes.u32 [146]
148 Ops.WHERE dtypes.u32 [141, 147, 146]
149 Ops.TRUNCDIV dtypes.u32 [145, 148]
150 Ops.NEG dtypes.u32 [149]
151 Ops.WHERE dtypes.u32 [142, 150, 149]
152 Ops.CAST dtypes.i32 [151] dtypes.i32
153 Ops.WHERE dtypes.i32 [132, 20, 152]
154 Ops.INDEX dtypes.i32 [129, 46]
155 Ops.LOAD dtypes.i32 [154, 20, 23]
156 Ops.CMPEQ dtypes.bool [155, 20]
157 Ops.INDEX dtypes.i32 [137, 16]
158 Ops.CMPLT dtypes.bool [157, 20]
159 Ops.WHERE dtypes.i32 [156, 16, 155]
160 Ops.CMPLT dtypes.bool [159, 20]
161 Ops.CMPNE dtypes.bool [158, 160]
162 Ops.CAST dtypes.u32 [157] dtypes.u32
163 Ops.NEG dtypes.u32 [162]
164 Ops.WHERE dtypes.u32 [158, 163, 162]
165 Ops.CAST dtypes.u32 [159] dtypes.u32
166 Ops.NEG dtypes.u32 [165]
167 Ops.WHERE dtypes.u32 [160, 166, 165]
168 Ops.TRUNCDIV dtypes.u32 [164, 167]
169 Ops.NEG dtypes.u32 [168]
170 Ops.WHERE dtypes.u32 [161, 169, 168]
171 Ops.CAST dtypes.i32 [170] dtypes.i32
172 Ops.WHERE dtypes.i32 [156, 20, 171]
173 Ops.STACK dtypes.i32 [153, 172]
174 Ops.STORE dtypes.void [126, 173]
175 Ops.SHRINK dtypes.i32 [125, 68, 7]
176 Ops.INDEX dtypes.i32 [129, 72]
177 Ops.LOAD dtypes.i32 [176, 20, 74]
178 Ops.CMPEQ dtypes.bool [177, 20]
179 Ops.SHRINK dtypes.i32 [135, 68, 7]
180 Ops.LOAD dtypes.i32 [179, 28, 74]
181 Ops.INDEX dtypes.i32 [180, 20]
182 Ops.CMPLT dtypes.bool [181, 20]
183 Ops.WHERE dtypes.i32 [178, 16, 177]
184 Ops.CMPLT dtypes.bool [183, 20]
185 Ops.CMPNE dtypes.bool [182, 184]
186 Ops.CAST dtypes.u32 [181] dtypes.u32
187 Ops.NEG dtypes.u32 [186]
188 Ops.WHERE dtypes.u32 [182, 187, 186]
189 Ops.CAST dtypes.u32 [183] dtypes.u32
190 Ops.NEG dtypes.u32 [189]
191 Ops.WHERE dtypes.u32 [184, 190, 189]
192 Ops.TRUNCDIV dtypes.u32 [188, 191]
193 Ops.NEG dtypes.u32 [192]
194 Ops.WHERE dtypes.u32 [185, 193, 192]
195 Ops.CAST dtypes.i32 [194] dtypes.i32
196 Ops.WHERE dtypes.i32 [178, 20, 195]
197 Ops.INDEX dtypes.i32 [129, 96]
198 Ops.LOAD dtypes.i32 [197, 20, 74]
199 Ops.CMPEQ dtypes.bool [198, 20]
200 Ops.INDEX dtypes.i32 [180, 16]
201 Ops.CMPLT dtypes.bool [200, 20]
202 Ops.WHERE dtypes.i32 [199, 16, 198]
203 Ops.CMPLT dtypes.bool [202, 20]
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
215 Ops.WHERE dtypes.i32 [199, 20, 214]
216 Ops.STACK dtypes.i32 [196, 215]
217 Ops.STORE dtypes.void [175, 216]
218 Ops.AFTER dtypes.void [0, 174, 217]
219 Ops.SINK dtypes.void [218] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=216, lds=192, mem=144), optimized=True)
220 Ops.IF dtypes.void [23, 126]
221 Ops.ENDIF dtypes.void [220]
222 Ops.IF dtypes.void [74, 175]
223 Ops.ENDIF dtypes.void [222]
224 Ops.LINEAR dtypes.void [120, 121, 122, 19, 20, 123, 124, 6, 7, 127, 128, 3, 4, 5, 10, 129, 12, 13, 14, 15, 16, 17, 130, 21, 22, 23, 131, 133, 134, 1, 8, 135, 136, 28, 137, 46, 154, 155, 70, 71, 72, 176, 74, 177, 68, 179, 180, 95, 96, 197, 198, 0, 125, 126, 132, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 175, 178, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 220, 174, 221, 222, 217, 223, 218, 219]
225 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_4_4(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int gidx0 = gid.x; /* 4 */\n  int alu0 = (gidx0*12);\n  bool alu1 = (gidx0<3);\n  int val2 = (alu1?*(((device int*)(val1))+(alu0+1)):0);\n  unsigned long val3 = (*(((device unsigned long*)(args_24))+1));\n  int alu2 = (gidx0<<2);\n  int2 cast0 = int2(0,0);\n  int2 val4 = (alu1?*((device int2*)((((device int*)(val3))+alu2))):cast0);\n  int val5 = (alu1?*(((device int*)(val1))+(alu0+4)):0);\n  bool alu3 = (gidx0<2);\n  int val6 = (alu3?*(((device int*)(val1))+(alu0+7)):0);\n  int alu4 = (alu2+2);\n  int2 val7 = (alu3?*((device int2*)((((device int*)(val3))+alu4))):cast0);\n  int val8 = (alu3?*(((device int*)(val1))+(alu0+10)):0);\n  bool alu5 = (val2==0);\n  bool alu6 = (val4.x<0);\n  int alu7 = (alu5?1:val2);\n  bool alu8 = (alu7<0);\n  uint cast1 = ((uint)(val4.x));\n  uint alu9 = (alu6?(-cast1):cast1);\n  uint cast2 = ((uint)(alu7));\n  uint alu10 = (alu8?(-cast2):cast2);\n  uint alu11 = (alu9/alu10);\n  uint alu12 = ((alu6!=alu8)?(-alu11):alu11);\n  int alu13 = (alu5?0:((int)(alu12)));\n  bool alu14 = (val5==0);\n  bool alu15 = (val4.y<0);\n  int alu16 = (alu14?1:val5);\n  bool alu17 = (alu16<0);\n  uint cast3 = ((uint)(val4.y));\n  uint alu18 = (alu15?(-cast3):cast3);\n  uint cast4 = ((uint)(alu16));\n  uint alu19 = (alu17?(-cast4):cast4);\n  uint alu20 = (alu18/alu19);\n  uint alu21 = ((alu15!=alu17)?(-alu20):alu20);\n  int alu22 = (alu14?0:((int)(alu21)));\n  bool alu23 = (val6==0);\n  bool alu24 = (val7.x<0);\n  int alu25 = (alu23?1:val6);\n  bool alu26 = (alu25<0);\n  uint cast5 = ((uint)(val7.x));\n  uint alu27 = (alu24?(-cast5):cast5);\n  uint cast6 = ((uint)(alu25));\n  uint alu28 = (alu26?(-cast6):cast6);\n  uint alu29 = (alu27/alu28);\n  uint alu30 = ((alu24!=alu26)?(-alu29):alu29);\n  int alu31 = (alu23?0:((int)(alu30)));\n  bool alu32 = (val8==0);\n  bool alu33 = (val7.y<0);\n  int alu34 = (alu32?1:val8);\n  bool alu35 = (alu34<0);\n  uint cast7 = ((uint)(val7.y));\n  uint alu36 = (alu33?(-cast7):cast7);\n  uint cast8 = ((uint)(alu34));\n  uint alu37 = (alu35?(-cast8):cast8);\n  uint alu38 = (alu36/alu37);\n  uint alu39 = ((alu33!=alu35)?(-alu38):alu38);\n  int alu40 = (alu32?0:((int)(alu39)));\n  if (alu1) {\n    *((device int2*)((((device int*)(val0))+alu2))) = int2(alu13,alu22);\n  }\n  if (alu3) {\n    *((device int2*)((((device int*)(val0))+alu4))) = int2(alu31,alu40);\n  }\n}"
226 Ops.PROGRAM dtypes.void [219, 224, 225] ProgramInfo(global_size=(4, 1, 1), params=(%2, %26, %11), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
227 Ops.SINK dtypes.void [119, 226]

