# tolk D141 D151 D728 golden=f912bb9e6940151c9d68bc48546a49a2
0 Ops.CONST dtypes.weakint [] 4
1 Ops.CONST dtypes.weakint [] 16
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.i32 [0, 7] ParamArg(slot=0, dtype=dtypes.i32)
9 Ops.CAST dtypes.i32 [0] dtypes.i32
10 Ops.SHRINK dtypes.i32 [8, 5, 9]
11 Ops.CONST dtypes.weakint [] 1
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.INDEX dtypes.u64 [3, 12]
14 Ops.LOAD dtypes.u64 [13]
15 Ops.REFPARAM dtypes.u8 [0, 14] ParamArg(slot=1, dtype=dtypes.u8)
16 Ops.INDEX dtypes.u8 [15, 5]
17 Ops.LOAD dtypes.u8 [16]
18 Ops.CAST dtypes.u8 [4] dtypes.u8
19 Ops.CMPNE dtypes.bool [17, 18]
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.INDEX dtypes.u8 [15, 12]
22 Ops.LOAD dtypes.u8 [21]
23 Ops.CMPNE dtypes.bool [22, 18]
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.ADD dtypes.i32 [20, 24]
26 Ops.CONST dtypes.weakint [] 2
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.INDEX dtypes.u8 [15, 27]
29 Ops.LOAD dtypes.u8 [28]
30 Ops.CMPNE dtypes.bool [29, 18]
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.ADD dtypes.i32 [25, 31]
33 Ops.CONST dtypes.weakint [] 3
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.INDEX dtypes.u8 [15, 34]
36 Ops.LOAD dtypes.u8 [35]
37 Ops.CMPNE dtypes.bool [36, 18]
38 Ops.CAST dtypes.i32 [37] dtypes.i32
39 Ops.ADD dtypes.i32 [32, 38]
40 Ops.STACK dtypes.i32 [20, 25, 32, 39]
41 Ops.STORE dtypes.void [10, 40]
42 Ops.SINK dtypes.void [41, 41, 41, 41] KernelInfo(name="r_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=7, lds=20, mem=20), optimized=True)
43 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 0, 15, 16, 17, 21, 22, 26, 27, 28, 29, 33, 34, 35, 36, 8, 9, 10, 18, 19, 20, 23, 24, 25, 30, 31, 32, 37, 38, 39, 40, 41, 42]
44 Ops.SOURCE dtypes.void [] "typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void r_4_4(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  unsigned char val2 = (*(((unsigned char*)(val1))+0));\n  unsigned char val3 = (*(((unsigned char*)(val1))+1));\n  unsigned char val4 = (*(((unsigned char*)(val1))+2));\n  unsigned char val5 = (*(((unsigned char*)(val1))+3));\n  int cast0 = ((int)((val2!=((unsigned char)(0u)))));\n  int alu0 = (cast0+((int)((val3!=((unsigned char)(0u))))));\n  int alu1 = (alu0+((int)((val4!=((unsigned char)(0u))))));\n  *((int4*)((((int*)(val0))+0))) = (int4){cast0,alu0,alu1,(alu1+((int)((val5!=((unsigned char)(0u))))))};\n}\n"
45 Ops.BINARY dtypes.u8 [] b"typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void r_4_4(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  unsigned char val2 = (*(((unsigned char*)(val1))+0));\n  unsigned char val3 = (*(((unsigned char*)(val1))+1));\n  unsigned char val4 = (*(((unsigned char*)(val1))+2));\n  unsigned char val5 = (*(((unsigned char*)(val1))+3));\n  int cast0 = ((int)((val2!=((unsigned char)(0u)))));\n  int alu0 = (cast0+((int)((val3!=((unsigned char)(0u))))));\n  int alu1 = (alu0+((int)((val4!=((unsigned char)(0u))))));\n  *((int4*)((((int*)(val0))+0))) = (int4){cast0,alu0,alu1,(alu1+((int)((val5!=((unsigned char)(0u))))))};\n}\n"
46 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
47 Ops.PARAM dtypes.u8 [0] ParamArg(slot=1, dtype=dtypes.u8)
48 Ops.PROGRAM dtypes.void [42, 43, 44, 45] ProgramInfo(params=(%46, %47), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
49 Ops.CONST dtypes.weakint [] 512
50 Ops.ALLOC dtypes.i8 [49] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
51 Ops.SHRINK dtypes.i8 [50, 4, 1]
52 Ops.BITCAST dtypes.i32 [51] dtypes.i32
53 Ops.PARAM dtypes.bool [0] ParamArg(slot=1, dtype=dtypes.bool, device="CPU")
54 Ops.CALL dtypes.void [48, 52, 53] CallInfo()
55 Ops.REFPARAM dtypes.i32 [0, 14] ParamArg(slot=1, dtype=dtypes.i32)
56 Ops.SHRINK dtypes.i32 [55, 5, 9]
57 Ops.LOAD dtypes.i32 [56]
58 Ops.INDEX dtypes.i32 [57, 5]
59 Ops.INDEX dtypes.i32 [57, 12]
60 Ops.INDEX dtypes.i32 [57, 27]
61 Ops.INDEX dtypes.i32 [57, 34]
62 Ops.STACK dtypes.i32 [58, 59, 60, 61, 58, 59, 60, 61, 58, 59, 60, 61, 58, 59, 60, 61]
63 Ops.STACK dtypes.i32 [5, 5, 5, 5, 12, 12, 12, 12, 27, 27, 27, 27, 34, 34, 34, 34]
64 Ops.CMPEQ dtypes.bool [62, 63]
65 Ops.WHERE dtypes.i32 [64, 12, 5]
66 Ops.INDEX dtypes.i32 [65, 5]
67 Ops.INDEX dtypes.i32 [65, 12]
68 Ops.ADD dtypes.i32 [66, 67]
69 Ops.INDEX dtypes.i32 [65, 27]
70 Ops.ADD dtypes.i32 [68, 69]
71 Ops.INDEX dtypes.i32 [65, 34]
72 Ops.ADD dtypes.i32 [70, 71]
73 Ops.INDEX dtypes.i32 [65, 9]
74 Ops.CONST dtypes.weakint [] 5
75 Ops.CAST dtypes.i32 [74] dtypes.i32
76 Ops.INDEX dtypes.i32 [65, 75]
77 Ops.ADD dtypes.i32 [73, 76]
78 Ops.CONST dtypes.weakint [] 6
79 Ops.CAST dtypes.i32 [78] dtypes.i32
80 Ops.INDEX dtypes.i32 [65, 79]
81 Ops.ADD dtypes.i32 [77, 80]
82 Ops.CONST dtypes.weakint [] 7
83 Ops.CAST dtypes.i32 [82] dtypes.i32
84 Ops.INDEX dtypes.i32 [65, 83]
85 Ops.ADD dtypes.i32 [81, 84]
86 Ops.CONST dtypes.weakint [] 8
87 Ops.CAST dtypes.i32 [86] dtypes.i32
88 Ops.INDEX dtypes.i32 [65, 87]
89 Ops.CONST dtypes.weakint [] 9
90 Ops.CAST dtypes.i32 [89] dtypes.i32
91 Ops.INDEX dtypes.i32 [65, 90]
92 Ops.ADD dtypes.i32 [88, 91]
93 Ops.CONST dtypes.weakint [] 10
94 Ops.CAST dtypes.i32 [93] dtypes.i32
95 Ops.INDEX dtypes.i32 [65, 94]
96 Ops.ADD dtypes.i32 [92, 95]
97 Ops.CONST dtypes.weakint [] 11
98 Ops.CAST dtypes.i32 [97] dtypes.i32
99 Ops.INDEX dtypes.i32 [65, 98]
100 Ops.ADD dtypes.i32 [96, 99]
101 Ops.CONST dtypes.weakint [] 12
102 Ops.CAST dtypes.i32 [101] dtypes.i32
103 Ops.INDEX dtypes.i32 [65, 102]
104 Ops.CONST dtypes.weakint [] 13
105 Ops.CAST dtypes.i32 [104] dtypes.i32
106 Ops.INDEX dtypes.i32 [65, 105]
107 Ops.ADD dtypes.i32 [103, 106]
108 Ops.CONST dtypes.weakint [] 14
109 Ops.CAST dtypes.i32 [108] dtypes.i32
110 Ops.INDEX dtypes.i32 [65, 109]
111 Ops.ADD dtypes.i32 [107, 110]
112 Ops.CONST dtypes.weakint [] 15
113 Ops.CAST dtypes.i32 [112] dtypes.i32
114 Ops.INDEX dtypes.i32 [65, 113]
115 Ops.ADD dtypes.i32 [111, 114]
116 Ops.STACK dtypes.i32 [72, 85, 100, 115]
117 Ops.STORE dtypes.void [10, 116]
118 Ops.SINK dtypes.void [117, 117, 117, 117] KernelInfo(name="r_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=44, lds=32, mem=32), optimized=True)
119 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 0, 9, 55, 56, 57, 8, 10, 58, 59, 26, 27, 60, 33, 34, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118]
120 Ops.SOURCE dtypes.void [] "typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef int int16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void r_4_4(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  int4 val2 = (*((int4*)((((int*)(val1))+0))));\n  int16 alu0 = ((((int16)__builtin_shufflevector(val2, val2, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3))==(int16){0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3})?((int16)(1)):0);\n  *((int4*)((((int*)(val0))+0))) = (int4){(alu0[0]+alu0[1]+alu0[2]+alu0[3]),(alu0[4]+alu0[5]+alu0[6]+alu0[7]),(alu0[8]+alu0[9]+alu0[10]+alu0[11]),(alu0[12]+alu0[13]+alu0[14]+alu0[15])};\n}\n"
121 Ops.BINARY dtypes.u8 [] b"typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef int int16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void r_4_4(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  int4 val2 = (*((int4*)((((int*)(val1))+0))));\n  int16 alu0 = ((((int16)__builtin_shufflevector(val2, val2, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3))==(int16){0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3})?((int16)(1)):0);\n  *((int4*)((((int*)(val0))+0))) = (int4){(alu0[0]+alu0[1]+alu0[2]+alu0[3]),(alu0[4]+alu0[5]+alu0[6]+alu0[7]),(alu0[8]+alu0[9]+alu0[10]+alu0[11]),(alu0[12]+alu0[13]+alu0[14]+alu0[15])};\n}\n"
122 Ops.PARAM dtypes.i32 [0] ParamArg(slot=1, dtype=dtypes.i32)
123 Ops.PROGRAM dtypes.void [118, 119, 120, 121] ProgramInfo(params=(%46, %122), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
124 Ops.CONST dtypes.weakint [] 256
125 Ops.SHRINK dtypes.i8 [50, 124, 1]
126 Ops.BITCAST dtypes.i32 [125] dtypes.i32
127 Ops.CALL dtypes.void [123, 126, 52] CallInfo()
128 Ops.CMPLT dtypes.bool [58, 5]
129 Ops.CAST dtypes.u32 [58] dtypes.u32
130 Ops.CAST dtypes.u32 [0] dtypes.u32
131 Ops.ADD dtypes.u32 [129, 130]
132 Ops.CAST dtypes.i32 [131] dtypes.i32
133 Ops.WHERE dtypes.i32 [128, 132, 58]
134 Ops.CAST dtypes.u32 [59] dtypes.u32
135 Ops.ADD dtypes.u32 [129, 134]
136 Ops.CAST dtypes.i32 [135] dtypes.i32
137 Ops.CMPLT dtypes.bool [136, 5]
138 Ops.CAST dtypes.u32 [136] dtypes.u32
139 Ops.ADD dtypes.u32 [138, 130]
140 Ops.CAST dtypes.i32 [139] dtypes.i32
141 Ops.WHERE dtypes.i32 [137, 140, 136]
142 Ops.CAST dtypes.u32 [60] dtypes.u32
143 Ops.ADD dtypes.u32 [138, 142]
144 Ops.CAST dtypes.i32 [143] dtypes.i32
145 Ops.CMPLT dtypes.bool [144, 5]
146 Ops.CAST dtypes.u32 [144] dtypes.u32
147 Ops.ADD dtypes.u32 [146, 130]
148 Ops.CAST dtypes.i32 [147] dtypes.i32
149 Ops.WHERE dtypes.i32 [145, 148, 144]
150 Ops.CAST dtypes.u32 [61] dtypes.u32
151 Ops.ADD dtypes.u32 [146, 150]
152 Ops.CAST dtypes.i32 [151] dtypes.i32
153 Ops.CMPLT dtypes.bool [152, 5]
154 Ops.CAST dtypes.u32 [152] dtypes.u32
155 Ops.ADD dtypes.u32 [154, 130]
156 Ops.CAST dtypes.i32 [155] dtypes.i32
157 Ops.WHERE dtypes.i32 [153, 156, 152]
158 Ops.STACK dtypes.i32 [133, 141, 149, 157]
159 Ops.STORE dtypes.void [10, 158]
160 Ops.SINK dtypes.void [159, 159, 159, 159] KernelInfo(name="r_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=15, lds=32, mem=32), optimized=True)
161 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 0, 9, 55, 56, 57, 8, 10, 58, 128, 129, 130, 131, 132, 133, 59, 134, 135, 136, 137, 138, 139, 140, 141, 26, 27, 60, 142, 143, 144, 145, 146, 147, 148, 149, 33, 34, 61, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160]
162 Ops.SOURCE dtypes.void [] "typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void r_4_4(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  int4 val2 = (*((int4*)((((int*)(val1))+0))));\n  unsigned int cast0 = ((unsigned int)(val2[0]));\n  int alu0 = ((val2[0]<0)?((int)((cast0+4u))):val2[0]);\n  int cast1 = ((int)((cast0+((unsigned int)(val2[1])))));\n  unsigned int cast2 = ((unsigned int)(cast1));\n  int alu1 = ((cast1<0)?((int)((cast2+4u))):cast1);\n  int cast3 = ((int)((cast2+((unsigned int)(val2[2])))));\n  unsigned int cast4 = ((unsigned int)(cast3));\n  int alu2 = ((cast3<0)?((int)((cast4+4u))):cast3);\n  int cast5 = ((int)((cast4+((unsigned int)(val2[3])))));\n  int alu3 = ((cast5<0)?((int)((((unsigned int)(cast5))+4u))):cast5);\n  *((int4*)((((int*)(val0))+0))) = (int4){alu0,alu1,alu2,alu3};\n}\n"
163 Ops.BINARY dtypes.u8 [] b"typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void r_4_4(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  int4 val2 = (*((int4*)((((int*)(val1))+0))));\n  unsigned int cast0 = ((unsigned int)(val2[0]));\n  int alu0 = ((val2[0]<0)?((int)((cast0+4u))):val2[0]);\n  int cast1 = ((int)((cast0+((unsigned int)(val2[1])))));\n  unsigned int cast2 = ((unsigned int)(cast1));\n  int alu1 = ((cast1<0)?((int)((cast2+4u))):cast1);\n  int cast3 = ((int)((cast2+((unsigned int)(val2[2])))));\n  unsigned int cast4 = ((unsigned int)(cast3));\n  int alu2 = ((cast3<0)?((int)((cast4+4u))):cast3);\n  int cast5 = ((int)((cast4+((unsigned int)(val2[3])))));\n  int alu3 = ((cast5<0)?((int)((((unsigned int)(cast5))+4u))):cast5);\n  *((int4*)((((int*)(val0))+0))) = (int4){alu0,alu1,alu2,alu3};\n}\n"
164 Ops.PROGRAM dtypes.void [160, 161, 162, 163] ProgramInfo(params=(%46, %122), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
165 Ops.CALL dtypes.void [164, 52, 126] CallInfo()
166 Ops.CONST dtypes.weakint [] 32
167 Ops.PARAM dtypes.u8 [166] ParamArg(slot=0, dtype=dtypes.u8, name="args")
168 Ops.BITCAST dtypes.u64 [167] dtypes.u64
169 Ops.INDEX dtypes.u64 [168, 5]
170 Ops.LOAD dtypes.u64 [169]
171 Ops.REFPARAM dtypes.i32 [0, 170] ParamArg(slot=0, dtype=dtypes.i32)
172 Ops.SHRINK dtypes.i32 [171, 5, 9]
173 Ops.STACK dtypes.i32 [5, 12, 27, 34]
174 Ops.INDEX dtypes.u64 [168, 12]
175 Ops.LOAD dtypes.u64 [174]
176 Ops.REFPARAM dtypes.u8 [0, 175] ParamArg(slot=1, dtype=dtypes.u8)
177 Ops.SHRINK dtypes.u8 [176, 5, 9]
178 Ops.LOAD dtypes.u8 [177]
179 Ops.CMPNE dtypes.bool [178, 18]
180 Ops.CAST dtypes.i32 [179] dtypes.i32
181 Ops.INDEX dtypes.i32 [180, 5]
182 Ops.INDEX dtypes.i32 [180, 12]
183 Ops.ADD dtypes.i32 [181, 182]
184 Ops.INDEX dtypes.i32 [180, 27]
185 Ops.ADD dtypes.i32 [183, 184]
186 Ops.INDEX dtypes.i32 [180, 34]
187 Ops.ADD dtypes.i32 [185, 186]
188 Ops.CMPLT dtypes.bool [173, 187]
189 Ops.INDEX dtypes.u64 [168, 34]
190 Ops.LOAD dtypes.u64 [189]
191 Ops.REFPARAM dtypes.i32 [0, 190] ParamArg(slot=3, dtype=dtypes.i32)
192 Ops.INDEX dtypes.u64 [168, 27]
193 Ops.LOAD dtypes.u64 [192]
194 Ops.REFPARAM dtypes.i32 [0, 193] ParamArg(slot=2, dtype=dtypes.i32)
195 Ops.SHRINK dtypes.i32 [194, 5, 9]
196 Ops.LOAD dtypes.i32 [195]
197 Ops.INDEX dtypes.i32 [196, 5]
198 Ops.INDEX dtypes.i32 [191, 197]
199 Ops.CONST dtypes.weakint [] -1
200 Ops.CAST dtypes.i32 [199] dtypes.i32
201 Ops.CMPLT dtypes.bool [200, 197]
202 Ops.CMPLT dtypes.bool [197, 9]
203 Ops.AND dtypes.bool [201, 202]
204 Ops.LOAD dtypes.i32 [198, 5, 203]
205 Ops.INDEX dtypes.i32 [196, 12]
206 Ops.INDEX dtypes.i32 [191, 205]
207 Ops.CMPLT dtypes.bool [200, 205]
208 Ops.CMPLT dtypes.bool [205, 9]
209 Ops.AND dtypes.bool [207, 208]
210 Ops.LOAD dtypes.i32 [206, 5, 209]
211 Ops.INDEX dtypes.i32 [196, 27]
212 Ops.INDEX dtypes.i32 [191, 211]
213 Ops.CMPLT dtypes.bool [200, 211]
214 Ops.CMPLT dtypes.bool [211, 9]
215 Ops.AND dtypes.bool [213, 214]
216 Ops.LOAD dtypes.i32 [212, 5, 215]
217 Ops.INDEX dtypes.i32 [196, 34]
218 Ops.INDEX dtypes.i32 [191, 217]
219 Ops.CMPLT dtypes.bool [200, 217]
220 Ops.CMPLT dtypes.bool [217, 9]
221 Ops.AND dtypes.bool [219, 220]
222 Ops.LOAD dtypes.i32 [218, 5, 221]
223 Ops.STACK dtypes.i32 [204, 210, 216, 222]
224 Ops.WHERE dtypes.i32 [188, 223, 200]
225 Ops.STORE dtypes.void [172, 224]
226 Ops.SINK dtypes.void [225, 225, 225, 225] KernelInfo(name="r_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=27, lds=52, mem=52), optimized=True)
227 Ops.LINEAR dtypes.void [166, 167, 168, 4, 5, 169, 170, 11, 12, 174, 175, 0, 9, 176, 177, 178, 33, 34, 189, 190, 26, 27, 192, 193, 194, 195, 196, 191, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 171, 172, 173, 18, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 223, 224, 225, 226]
228 Ops.SOURCE dtypes.void [] "typedef unsigned char unsigned_char4 __attribute__((aligned(1),ext_vector_type(4)));\ntypedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef signed char signed_char4 __attribute__((aligned(1),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void r_4_4(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_32))+1));\n  unsigned_char4 val2 = (*((unsigned_char4*)((((unsigned char*)(val1))+0))));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+3));\n  unsigned long val4 = (*(((unsigned long*)(args_32))+2));\n  int4 val5 = (*((int4*)((((int*)(val4))+0))));\n  int val6 = (((-1<val5[0])&(val5[0]<4))?*(((int*)(val3))+val5[0]):0);\n  int val7 = (((-1<val5[1])&(val5[1]<4))?*(((int*)(val3))+val5[1]):0);\n  int val8 = (((-1<val5[2])&(val5[2]<4))?*(((int*)(val3))+val5[2]):0);\n  int val9 = (((-1<val5[3])&(val5[3]<4))?*(((int*)(val3))+val5[3]):0);\n  int4 cast0 = __builtin_convertvector((((signed_char4)((val2!=((unsigned char)(0u)))))&1), int4);\n  int4 alu0 = (((int4){0,1,2,3}<(cast0[0]+cast0[1]+cast0[2]+cast0[3]))?(int4){val6,val7,val8,val9}:-1);\n  *((int4*)((((int*)(val0))+0))) = alu0;\n}\n"
229 Ops.BINARY dtypes.u8 [] b"typedef unsigned char unsigned_char4 __attribute__((aligned(1),ext_vector_type(4)));\ntypedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef signed char signed_char4 __attribute__((aligned(1),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void r_4_4(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_32))+1));\n  unsigned_char4 val2 = (*((unsigned_char4*)((((unsigned char*)(val1))+0))));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+3));\n  unsigned long val4 = (*(((unsigned long*)(args_32))+2));\n  int4 val5 = (*((int4*)((((int*)(val4))+0))));\n  int val6 = (((-1<val5[0])&(val5[0]<4))?*(((int*)(val3))+val5[0]):0);\n  int val7 = (((-1<val5[1])&(val5[1]<4))?*(((int*)(val3))+val5[1]):0);\n  int val8 = (((-1<val5[2])&(val5[2]<4))?*(((int*)(val3))+val5[2]):0);\n  int val9 = (((-1<val5[3])&(val5[3]<4))?*(((int*)(val3))+val5[3]):0);\n  int4 cast0 = __builtin_convertvector((((signed_char4)((val2!=((unsigned char)(0u)))))&1), int4);\n  int4 alu0 = (((int4){0,1,2,3}<(cast0[0]+cast0[1]+cast0[2]+cast0[3]))?(int4){val6,val7,val8,val9}:-1);\n  *((int4*)((((int*)(val0))+0))) = alu0;\n}\n"
230 Ops.PARAM dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32)
231 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32)
232 Ops.PROGRAM dtypes.void [226, 227, 228, 229] ProgramInfo(params=(%46, %47, %230, %231), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="CPU", arch="x86_64,x86-64"))
233 Ops.EXTERN dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
234 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32, device="CPU")
235 Ops.CALL dtypes.void [232, 233, 53, 52, 234] CallInfo()
236 Ops.LINEAR dtypes.void [54, 127, 165, 235]

