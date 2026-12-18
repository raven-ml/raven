# tolk D25 D89 D486 golden=d8dde8605548ccfb6fec9ee3936471cb
0 Ops.CONST dtypes.weakint [] 288
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 2
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx0"
5 Ops.CONST dtypes.weakint [] 3
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.MUL dtypes.i32 [4, 6]
8 Ops.SPECIAL dtypes.i32 [6] "lidx0"
9 Ops.ADD dtypes.i32 [7, 8]
10 Ops.SPECIAL dtypes.i32 [3] "gidx1"
11 Ops.CONST dtypes.weakint [] 18
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.MUL dtypes.i32 [10, 12]
14 Ops.SPECIAL dtypes.i32 [6] "lidx1"
15 Ops.CONST dtypes.weakint [] 6
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.MUL dtypes.i32 [14, 16]
18 Ops.ADD dtypes.i32 [13, 17]
19 Ops.ADD dtypes.i32 [9, 18]
20 Ops.CONST dtypes.weakint [] 8
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.SPECIAL dtypes.i32 [21] "lidx2"
23 Ops.CONST dtypes.weakint [] 36
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.MUL dtypes.i32 [22, 24]
26 Ops.ADD dtypes.i32 [19, 25]
27 Ops.INDEX dtypes.f32 [1, 26]
28 Ops.CONST dtypes.weakint [] 1
29 Ops.BUFFER dtypes.f32 [28] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
30 Ops.AFTER dtypes.f32 [29, 10, 14, 4, 8, 22]
31 Ops.CONST dtypes.weakint [] 0
32 Ops.CAST dtypes.i32 [31] dtypes.i32
33 Ops.INDEX dtypes.f32 [30, 32]
34 Ops.CONST dtypes.weakfloat [] 0.0
35 Ops.CAST dtypes.f32 [34] dtypes.f32
36 Ops.STORE dtypes.void [33, 35]
37 Ops.CONST dtypes.weakint [] 4
38 Ops.CAST dtypes.i32 [37] dtypes.i32
39 Ops.RANGE dtypes.i32 [38] (AxisType.WEAK, 0)
40 Ops.AFTER dtypes.f32 [29, 36, 39]
41 Ops.INDEX dtypes.f32 [40, 32]
42 Ops.LOAD dtypes.f32 [41]
43 Ops.CONST dtypes.weakint [] 256
44 Ops.PARAM dtypes.f32 [43] ParamArg(slot=1, dtype=dtypes.f32)
45 Ops.CONST dtypes.weakint [] 24
46 Ops.CAST dtypes.i32 [45] dtypes.i32
47 Ops.MUL dtypes.i32 [10, 46]
48 Ops.SHL dtypes.i32 [14, 6]
49 Ops.ADD dtypes.i32 [47, 48]
50 Ops.ADD dtypes.i32 [9, 49]
51 Ops.SHL dtypes.i32 [39, 16]
52 Ops.ADD dtypes.i32 [50, 51]
53 Ops.ADD dtypes.i32 [52, 12]
54 Ops.INDEX dtypes.f32 [44, 53]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
57 Ops.CONST dtypes.weakint [] 9
58 Ops.CAST dtypes.i32 [57] dtypes.i32
59 Ops.MUL dtypes.i32 [39, 58]
60 Ops.ADD dtypes.i32 [25, 59]
61 Ops.ADD dtypes.i32 [60, 21]
62 Ops.INDEX dtypes.f32 [56, 61]
63 Ops.LOAD dtypes.f32 [62]
64 Ops.CONST dtypes.weakint [] 17
65 Ops.CAST dtypes.i32 [64] dtypes.i32
66 Ops.ADD dtypes.i32 [52, 65]
67 Ops.INDEX dtypes.f32 [44, 66]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.CONST dtypes.weakint [] 7
70 Ops.CAST dtypes.i32 [69] dtypes.i32
71 Ops.ADD dtypes.i32 [60, 70]
72 Ops.INDEX dtypes.f32 [56, 71]
73 Ops.LOAD dtypes.f32 [72]
74 Ops.CONST dtypes.weakint [] 16
75 Ops.CAST dtypes.i32 [74] dtypes.i32
76 Ops.ADD dtypes.i32 [52, 75]
77 Ops.INDEX dtypes.f32 [44, 76]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.ADD dtypes.i32 [60, 16]
80 Ops.INDEX dtypes.f32 [56, 79]
81 Ops.LOAD dtypes.f32 [80]
82 Ops.CONST dtypes.weakint [] 10
83 Ops.CAST dtypes.i32 [82] dtypes.i32
84 Ops.ADD dtypes.i32 [52, 83]
85 Ops.INDEX dtypes.f32 [44, 84]
86 Ops.LOAD dtypes.f32 [85]
87 Ops.CONST dtypes.weakint [] 5
88 Ops.CAST dtypes.i32 [87] dtypes.i32
89 Ops.ADD dtypes.i32 [60, 88]
90 Ops.INDEX dtypes.f32 [56, 89]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.ADD dtypes.i32 [52, 58]
93 Ops.INDEX dtypes.f32 [44, 92]
94 Ops.LOAD dtypes.f32 [93]
95 Ops.ADD dtypes.i32 [60, 38]
96 Ops.INDEX dtypes.f32 [56, 95]
97 Ops.LOAD dtypes.f32 [96]
98 Ops.ADD dtypes.i32 [52, 21]
99 Ops.INDEX dtypes.f32 [44, 98]
100 Ops.LOAD dtypes.f32 [99]
101 Ops.ADD dtypes.i32 [60, 6]
102 Ops.INDEX dtypes.f32 [56, 101]
103 Ops.LOAD dtypes.f32 [102]
104 Ops.ADD dtypes.i32 [52, 3]
105 Ops.INDEX dtypes.f32 [44, 104]
106 Ops.LOAD dtypes.f32 [105]
107 Ops.ADD dtypes.i32 [60, 3]
108 Ops.INDEX dtypes.f32 [56, 107]
109 Ops.LOAD dtypes.f32 [108]
110 Ops.CAST dtypes.i32 [28] dtypes.i32
111 Ops.ADD dtypes.i32 [52, 110]
112 Ops.INDEX dtypes.f32 [44, 111]
113 Ops.LOAD dtypes.f32 [112]
114 Ops.ADD dtypes.i32 [60, 110]
115 Ops.INDEX dtypes.f32 [56, 114]
116 Ops.LOAD dtypes.f32 [115]
117 Ops.INDEX dtypes.f32 [44, 52]
118 Ops.LOAD dtypes.f32 [117]
119 Ops.INDEX dtypes.f32 [56, 60]
120 Ops.LOAD dtypes.f32 [119]
121 Ops.MUL dtypes.f32 [118, 120]
122 Ops.MULACC dtypes.f32 [113, 116, 121]
123 Ops.MULACC dtypes.f32 [106, 109, 122]
124 Ops.MULACC dtypes.f32 [100, 103, 123]
125 Ops.MULACC dtypes.f32 [94, 97, 124]
126 Ops.MULACC dtypes.f32 [86, 91, 125]
127 Ops.MULACC dtypes.f32 [78, 81, 126]
128 Ops.MULACC dtypes.f32 [68, 73, 127]
129 Ops.MULACC dtypes.f32 [55, 63, 128]
130 Ops.ADD dtypes.f32 [42, 129]
131 Ops.STORE dtypes.void [41, 130]
132 Ops.END dtypes.void [131, 39]
133 Ops.AFTER dtypes.f32 [29, 132]
134 Ops.INDEX dtypes.f32 [133, 32]
135 Ops.LOAD dtypes.f32 [134]
136 Ops.STORE dtypes.void [27, 135]
137 Ops.SINK dtypes.void [136] KernelInfo(name="r_2_2_3_3_8_4_3_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=5, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=4, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(3, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(3, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), optimized=True)
138 Ops.PARAM dtypes.u8 [45] ParamArg(slot=0, dtype=dtypes.u8, name="args")
139 Ops.BITCAST dtypes.u64 [138] dtypes.u64
140 Ops.INDEX dtypes.u64 [139, 32]
141 Ops.LOAD dtypes.u64 [140]
142 Ops.REFPARAM dtypes.f32 [0, 141] ParamArg(slot=0, dtype=dtypes.f32)
143 Ops.INDEX dtypes.f32 [142, 26]
144 Ops.INDEX dtypes.u64 [139, 110]
145 Ops.LOAD dtypes.u64 [144]
146 Ops.REFPARAM dtypes.f32 [43, 145] ParamArg(slot=1, dtype=dtypes.f32)
147 Ops.INDEX dtypes.f32 [146, 53]
148 Ops.LOAD dtypes.f32 [147]
149 Ops.INDEX dtypes.u64 [139, 3]
150 Ops.LOAD dtypes.u64 [149]
151 Ops.REFPARAM dtypes.f32 [0, 150] ParamArg(slot=2, dtype=dtypes.f32)
152 Ops.INDEX dtypes.f32 [151, 61]
153 Ops.LOAD dtypes.f32 [152]
154 Ops.INDEX dtypes.f32 [146, 66]
155 Ops.LOAD dtypes.f32 [154]
156 Ops.INDEX dtypes.f32 [151, 71]
157 Ops.LOAD dtypes.f32 [156]
158 Ops.INDEX dtypes.f32 [146, 76]
159 Ops.LOAD dtypes.f32 [158]
160 Ops.INDEX dtypes.f32 [151, 79]
161 Ops.LOAD dtypes.f32 [160]
162 Ops.INDEX dtypes.f32 [146, 84]
163 Ops.LOAD dtypes.f32 [162]
164 Ops.INDEX dtypes.f32 [151, 89]
165 Ops.LOAD dtypes.f32 [164]
166 Ops.INDEX dtypes.f32 [146, 92]
167 Ops.LOAD dtypes.f32 [166]
168 Ops.INDEX dtypes.f32 [151, 95]
169 Ops.LOAD dtypes.f32 [168]
170 Ops.INDEX dtypes.f32 [146, 98]
171 Ops.LOAD dtypes.f32 [170]
172 Ops.INDEX dtypes.f32 [151, 101]
173 Ops.LOAD dtypes.f32 [172]
174 Ops.INDEX dtypes.f32 [146, 104]
175 Ops.LOAD dtypes.f32 [174]
176 Ops.INDEX dtypes.f32 [151, 107]
177 Ops.LOAD dtypes.f32 [176]
178 Ops.INDEX dtypes.f32 [146, 111]
179 Ops.LOAD dtypes.f32 [178]
180 Ops.INDEX dtypes.f32 [151, 114]
181 Ops.LOAD dtypes.f32 [180]
182 Ops.INDEX dtypes.f32 [146, 52]
183 Ops.LOAD dtypes.f32 [182]
184 Ops.INDEX dtypes.f32 [151, 60]
185 Ops.LOAD dtypes.f32 [184]
186 Ops.MUL dtypes.f32 [183, 185]
187 Ops.MULACC dtypes.f32 [179, 181, 186]
188 Ops.MULACC dtypes.f32 [175, 177, 187]
189 Ops.MULACC dtypes.f32 [171, 173, 188]
190 Ops.MULACC dtypes.f32 [167, 169, 189]
191 Ops.MULACC dtypes.f32 [163, 165, 190]
192 Ops.MULACC dtypes.f32 [159, 161, 191]
193 Ops.MULACC dtypes.f32 [155, 157, 192]
194 Ops.MULACC dtypes.f32 [148, 153, 193]
195 Ops.ADD dtypes.f32 [42, 194]
196 Ops.STORE dtypes.void [41, 195]
197 Ops.END dtypes.void [196, 39]
198 Ops.AFTER dtypes.f32 [29, 197]
199 Ops.INDEX dtypes.f32 [198, 32]
200 Ops.LOAD dtypes.f32 [199]
201 Ops.STORE dtypes.void [143, 200]
202 Ops.SINK dtypes.void [201] KernelInfo(name="r_2_2_3_3_8_4_3_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=5, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=4, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(3, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(3, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), estimates=Estimates(ops=20736, lds=84096, mem=3328), optimized=True)
203 Ops.LINEAR dtypes.void [45, 138, 28, 29, 139, 110, 144, 145, 2, 3, 149, 150, 0, 31, 32, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 20, 21, 22, 23, 24, 25, 30, 33, 34, 35, 37, 38, 43, 146, 46, 47, 48, 49, 50, 151, 57, 58, 64, 65, 69, 70, 74, 75, 82, 83, 87, 88, 36, 39, 40, 41, 42, 51, 52, 53, 147, 148, 59, 60, 61, 152, 153, 66, 154, 155, 71, 156, 157, 76, 158, 159, 79, 160, 161, 84, 162, 163, 89, 164, 165, 92, 166, 167, 95, 168, 169, 98, 170, 171, 101, 172, 173, 104, 174, 175, 107, 176, 177, 111, 178, 179, 114, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 140, 141, 198, 199, 200, 142, 13, 17, 18, 19, 26, 143, 201, 202]
204 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_2_2_3_3_8_4_3_3(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int gidx0 = gid.x; /* 2 */\n  int lidx0 = lid.x; /* 3 */\n  int alu0 = ((gidx0*3)+lidx0);\n  int gidx1 = gid.y; /* 2 */\n  int lidx1 = lid.y; /* 3 */\n  int lidx2 = lid.z; /* 8 */\n  int alu1 = (lidx2*36);\n  *(buf0+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int alu3 = (alu0+((gidx1*24)+(lidx1<<3))+(Lidx0<<6));\n    float val2 = (*(((device float*)(val0))+(alu3+18)));\n    int alu4 = (alu1+(Lidx0*9));\n    float val3 = (*(((device float*)(val1))+(alu4+8)));\n    float val4 = (*(((device float*)(val0))+(alu3+17)));\n    float val5 = (*(((device float*)(val1))+(alu4+7)));\n    float val6 = (*(((device float*)(val0))+(alu3+16)));\n    float val7 = (*(((device float*)(val1))+(alu4+6)));\n    float val8 = (*(((device float*)(val0))+(alu3+10)));\n    float val9 = (*(((device float*)(val1))+(alu4+5)));\n    float val10 = (*(((device float*)(val0))+(alu3+9)));\n    float val11 = (*(((device float*)(val1))+(alu4+4)));\n    float val12 = (*(((device float*)(val0))+(alu3+8)));\n    float val13 = (*(((device float*)(val1))+(alu4+3)));\n    float val14 = (*(((device float*)(val0))+(alu3+2)));\n    float val15 = (*(((device float*)(val1))+(alu4+2)));\n    float val16 = (*(((device float*)(val0))+(alu3+1)));\n    float val17 = (*(((device float*)(val1))+(alu4+1)));\n    float val18 = (*(((device float*)(val0))+alu3));\n    float val19 = (*(((device float*)(val1))+alu4));\n    *(buf0+0) = ((*(buf0+0))+fma(val2,val3,fma(val4,val5,fma(val6,val7,fma(val8,val9,fma(val10,val11,fma(val12,val13,fma(val14,val15,fma(val16,val17,(val18*val19))))))))));\n  }\n  unsigned long val20 = (*(((device unsigned long*)(args_24))+0));\n  *(((device float*)(val20))+(alu0+((gidx1*18)+(lidx1*6))+alu1)) = (*(buf0+0));\n}"
205 Ops.PROGRAM dtypes.void [202, 203, 204] ProgramInfo(global_size=(2, 2, 1), local_size=(3, 3, 8), params=(%1, %44, %56), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
206 Ops.SINK dtypes.void [137, 205]

