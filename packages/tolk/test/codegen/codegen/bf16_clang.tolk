# tolk D141 D151 D430 D743 golden=80a04be80bdd4a11aed5084a09236fa3
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.CONST dtypes.weakint [] 4
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.SHRINK dtypes.f32 [1, 3, 5]
7 Ops.PARAM dtypes.bf16 [0] ParamArg(slot=1, dtype=dtypes.bf16)
8 Ops.INDEX dtypes.bf16 [7, 3]
9 Ops.LOAD dtypes.bf16 [8]
10 Ops.CONST dtypes.weakint [] 1
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.INDEX dtypes.bf16 [7, 11]
13 Ops.LOAD dtypes.bf16 [12]
14 Ops.CONST dtypes.weakint [] 2
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.INDEX dtypes.bf16 [7, 15]
17 Ops.LOAD dtypes.bf16 [16]
18 Ops.CONST dtypes.weakint [] 3
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.INDEX dtypes.bf16 [7, 19]
21 Ops.LOAD dtypes.bf16 [20]
22 Ops.INDEX dtypes.bf16 [7, 5]
23 Ops.LOAD dtypes.bf16 [22]
24 Ops.CONST dtypes.weakint [] 5
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.INDEX dtypes.bf16 [7, 25]
27 Ops.LOAD dtypes.bf16 [26]
28 Ops.CONST dtypes.weakint [] 6
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.INDEX dtypes.bf16 [7, 29]
31 Ops.LOAD dtypes.bf16 [30]
32 Ops.CONST dtypes.weakint [] 7
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.INDEX dtypes.bf16 [7, 33]
35 Ops.LOAD dtypes.bf16 [34]
36 Ops.CONST dtypes.weakint [] 8
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.INDEX dtypes.bf16 [7, 37]
39 Ops.LOAD dtypes.bf16 [38]
40 Ops.CONST dtypes.weakint [] 9
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.INDEX dtypes.bf16 [7, 41]
43 Ops.LOAD dtypes.bf16 [42]
44 Ops.CONST dtypes.weakint [] 10
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.INDEX dtypes.bf16 [7, 45]
47 Ops.LOAD dtypes.bf16 [46]
48 Ops.CONST dtypes.weakint [] 11
49 Ops.CAST dtypes.i32 [48] dtypes.i32
50 Ops.INDEX dtypes.bf16 [7, 49]
51 Ops.LOAD dtypes.bf16 [50]
52 Ops.CONST dtypes.weakint [] 12
53 Ops.CAST dtypes.i32 [52] dtypes.i32
54 Ops.INDEX dtypes.bf16 [7, 53]
55 Ops.LOAD dtypes.bf16 [54]
56 Ops.CONST dtypes.weakint [] 13
57 Ops.CAST dtypes.i32 [56] dtypes.i32
58 Ops.INDEX dtypes.bf16 [7, 57]
59 Ops.LOAD dtypes.bf16 [58]
60 Ops.CONST dtypes.weakint [] 14
61 Ops.CAST dtypes.i32 [60] dtypes.i32
62 Ops.INDEX dtypes.bf16 [7, 61]
63 Ops.LOAD dtypes.bf16 [62]
64 Ops.CONST dtypes.weakint [] 15
65 Ops.CAST dtypes.i32 [64] dtypes.i32
66 Ops.INDEX dtypes.bf16 [7, 65]
67 Ops.LOAD dtypes.bf16 [66]
68 Ops.STACK dtypes.bf16 [9, 13, 17, 21, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67]
69 Ops.BITCAST dtypes.u16 [68] dtypes.u16
70 Ops.CAST dtypes.u32 [69] dtypes.u32
71 Ops.CAST dtypes.u32 [0] dtypes.u32
72 Ops.SHL dtypes.u32 [70, 71]
73 Ops.BITCAST dtypes.f32 [72] dtypes.f32
74 Ops.CONST dtypes.weakfloat [] 1.0
75 Ops.CAST dtypes.f32 [74] dtypes.f32
76 Ops.ADD dtypes.f32 [73, 75]
77 Ops.CMPNE dtypes.bool [76, 76]
78 Ops.BITCAST dtypes.u32 [76] dtypes.u32
79 Ops.CONST dtypes.weakint [] 4194304
80 Ops.CAST dtypes.u32 [79] dtypes.u32
81 Ops.OR dtypes.u32 [78, 80]
82 Ops.SHR dtypes.u32 [78, 71]
83 Ops.CAST dtypes.u32 [10] dtypes.u32
84 Ops.AND dtypes.u32 [82, 83]
85 Ops.ADD dtypes.u32 [78, 84]
86 Ops.CONST dtypes.weakint [] 32767
87 Ops.CAST dtypes.u32 [86] dtypes.u32
88 Ops.ADD dtypes.u32 [85, 87]
89 Ops.WHERE dtypes.u32 [77, 81, 88]
90 Ops.SHR dtypes.u32 [89, 71]
91 Ops.SHL dtypes.u32 [90, 71]
92 Ops.BITCAST dtypes.f32 [91] dtypes.f32
93 Ops.INDEX dtypes.f32 [92, 3]
94 Ops.INDEX dtypes.f32 [92, 11]
95 Ops.INDEX dtypes.f32 [92, 15]
96 Ops.INDEX dtypes.f32 [92, 19]
97 Ops.STACK dtypes.f32 [93, 94, 95, 96]
98 Ops.STORE dtypes.void [6, 97]
99 Ops.SHRINK dtypes.f32 [1, 5, 5]
100 Ops.INDEX dtypes.f32 [92, 5]
101 Ops.INDEX dtypes.f32 [92, 25]
102 Ops.INDEX dtypes.f32 [92, 29]
103 Ops.INDEX dtypes.f32 [92, 33]
104 Ops.STACK dtypes.f32 [100, 101, 102, 103]
105 Ops.STORE dtypes.void [99, 104]
106 Ops.SHRINK dtypes.f32 [1, 37, 5]
107 Ops.INDEX dtypes.f32 [92, 37]
108 Ops.INDEX dtypes.f32 [92, 41]
109 Ops.INDEX dtypes.f32 [92, 45]
110 Ops.INDEX dtypes.f32 [92, 49]
111 Ops.STACK dtypes.f32 [107, 108, 109, 110]
112 Ops.STORE dtypes.void [106, 111]
113 Ops.SHRINK dtypes.f32 [1, 53, 5]
114 Ops.INDEX dtypes.f32 [92, 53]
115 Ops.INDEX dtypes.f32 [92, 57]
116 Ops.INDEX dtypes.f32 [92, 61]
117 Ops.INDEX dtypes.f32 [92, 65]
118 Ops.STACK dtypes.f32 [114, 115, 116, 117]
119 Ops.STORE dtypes.void [113, 118]
120 Ops.SINK dtypes.void [98, 98, 98, 98, 105, 105, 105, 105, 112, 112, 112, 112, 119, 119, 119, 119] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), optimized=True)
121 Ops.PARAM dtypes.u8 [0] ParamArg(slot=0, dtype=dtypes.u8, name="args")
122 Ops.BITCAST dtypes.u64 [121] dtypes.u64
123 Ops.INDEX dtypes.u64 [122, 3]
124 Ops.LOAD dtypes.u64 [123]
125 Ops.REFPARAM dtypes.f32 [0, 124] ParamArg(slot=0, dtype=dtypes.f32)
126 Ops.SHRINK dtypes.f32 [125, 3, 5]
127 Ops.INDEX dtypes.u64 [122, 11]
128 Ops.LOAD dtypes.u64 [127]
129 Ops.REFPARAM dtypes.bf16 [0, 128] ParamArg(slot=1, dtype=dtypes.bf16)
130 Ops.INDEX dtypes.bf16 [129, 3]
131 Ops.LOAD dtypes.bf16 [130]
132 Ops.INDEX dtypes.bf16 [129, 11]
133 Ops.LOAD dtypes.bf16 [132]
134 Ops.INDEX dtypes.bf16 [129, 15]
135 Ops.LOAD dtypes.bf16 [134]
136 Ops.INDEX dtypes.bf16 [129, 19]
137 Ops.LOAD dtypes.bf16 [136]
138 Ops.INDEX dtypes.bf16 [129, 5]
139 Ops.LOAD dtypes.bf16 [138]
140 Ops.INDEX dtypes.bf16 [129, 25]
141 Ops.LOAD dtypes.bf16 [140]
142 Ops.INDEX dtypes.bf16 [129, 29]
143 Ops.LOAD dtypes.bf16 [142]
144 Ops.INDEX dtypes.bf16 [129, 33]
145 Ops.LOAD dtypes.bf16 [144]
146 Ops.INDEX dtypes.bf16 [129, 37]
147 Ops.LOAD dtypes.bf16 [146]
148 Ops.INDEX dtypes.bf16 [129, 41]
149 Ops.LOAD dtypes.bf16 [148]
150 Ops.INDEX dtypes.bf16 [129, 45]
151 Ops.LOAD dtypes.bf16 [150]
152 Ops.INDEX dtypes.bf16 [129, 49]
153 Ops.LOAD dtypes.bf16 [152]
154 Ops.INDEX dtypes.bf16 [129, 53]
155 Ops.LOAD dtypes.bf16 [154]
156 Ops.INDEX dtypes.bf16 [129, 57]
157 Ops.LOAD dtypes.bf16 [156]
158 Ops.INDEX dtypes.bf16 [129, 61]
159 Ops.LOAD dtypes.bf16 [158]
160 Ops.INDEX dtypes.bf16 [129, 65]
161 Ops.LOAD dtypes.bf16 [160]
162 Ops.STACK dtypes.bf16 [131, 133, 135, 137, 139, 141, 143, 145, 147, 149, 151, 153, 155, 157, 159, 161]
163 Ops.BITCAST dtypes.u16 [162] dtypes.u16
164 Ops.CAST dtypes.u32 [163] dtypes.u32
165 Ops.SHL dtypes.u32 [164, 71]
166 Ops.BITCAST dtypes.f32 [165] dtypes.f32
167 Ops.ADD dtypes.f32 [166, 75]
168 Ops.CMPNE dtypes.bool [167, 167]
169 Ops.BITCAST dtypes.u32 [167] dtypes.u32
170 Ops.OR dtypes.u32 [169, 80]
171 Ops.SHR dtypes.u32 [169, 71]
172 Ops.AND dtypes.u32 [171, 83]
173 Ops.ADD dtypes.u32 [169, 172]
174 Ops.ADD dtypes.u32 [173, 87]
175 Ops.WHERE dtypes.u32 [168, 170, 174]
176 Ops.SHR dtypes.u32 [175, 71]
177 Ops.SHL dtypes.u32 [176, 71]
178 Ops.BITCAST dtypes.f32 [177] dtypes.f32
179 Ops.INDEX dtypes.f32 [178, 3]
180 Ops.INDEX dtypes.f32 [178, 11]
181 Ops.INDEX dtypes.f32 [178, 15]
182 Ops.INDEX dtypes.f32 [178, 19]
183 Ops.STACK dtypes.f32 [179, 180, 181, 182]
184 Ops.STORE dtypes.void [126, 183]
185 Ops.SHRINK dtypes.f32 [125, 5, 5]
186 Ops.INDEX dtypes.f32 [178, 5]
187 Ops.INDEX dtypes.f32 [178, 25]
188 Ops.INDEX dtypes.f32 [178, 29]
189 Ops.INDEX dtypes.f32 [178, 33]
190 Ops.STACK dtypes.f32 [186, 187, 188, 189]
191 Ops.STORE dtypes.void [185, 190]
192 Ops.SHRINK dtypes.f32 [125, 37, 5]
193 Ops.INDEX dtypes.f32 [178, 37]
194 Ops.INDEX dtypes.f32 [178, 41]
195 Ops.INDEX dtypes.f32 [178, 45]
196 Ops.INDEX dtypes.f32 [178, 49]
197 Ops.STACK dtypes.f32 [193, 194, 195, 196]
198 Ops.STORE dtypes.void [192, 197]
199 Ops.SHRINK dtypes.f32 [125, 53, 5]
200 Ops.INDEX dtypes.f32 [178, 53]
201 Ops.INDEX dtypes.f32 [178, 57]
202 Ops.INDEX dtypes.f32 [178, 61]
203 Ops.INDEX dtypes.f32 [178, 65]
204 Ops.STACK dtypes.f32 [200, 201, 202, 203]
205 Ops.STORE dtypes.void [199, 204]
206 Ops.SINK dtypes.void [184, 184, 184, 184, 191, 191, 191, 191, 198, 198, 198, 198, 205, 205, 205, 205] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=176, lds=96, mem=96), optimized=True)
207 Ops.LINEAR dtypes.void [0, 121, 122, 2, 3, 123, 124, 10, 11, 127, 128, 129, 130, 131, 132, 133, 14, 15, 134, 135, 18, 19, 136, 137, 4, 5, 138, 139, 24, 25, 140, 141, 28, 29, 142, 143, 32, 33, 144, 145, 36, 37, 146, 147, 40, 41, 148, 149, 44, 45, 150, 151, 48, 49, 152, 153, 52, 53, 154, 155, 56, 57, 156, 157, 60, 61, 158, 159, 64, 65, 160, 161, 125, 126, 162, 163, 164, 71, 165, 166, 74, 75, 167, 168, 169, 79, 80, 170, 171, 83, 172, 173, 86, 87, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 185, 186, 187, 188, 189, 190, 192, 193, 194, 195, 196, 197, 199, 200, 201, 202, 203, 204, 184, 191, 198, 205, 206]
208 Ops.SOURCE dtypes.void [] "typedef unsigned short unsigned_short16 __attribute__((aligned(2),ext_vector_type(16)));\ntypedef unsigned short unsigned_short16 __attribute__((aligned(2),ext_vector_type(16)));\ntypedef unsigned int unsigned_int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef int int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  unsigned short val2 = (*(((unsigned short*)(val1))+0));\n  unsigned short val3 = (*(((unsigned short*)(val1))+1));\n  unsigned short val4 = (*(((unsigned short*)(val1))+2));\n  unsigned short val5 = (*(((unsigned short*)(val1))+3));\n  unsigned short val6 = (*(((unsigned short*)(val1))+4));\n  unsigned short val7 = (*(((unsigned short*)(val1))+5));\n  unsigned short val8 = (*(((unsigned short*)(val1))+6));\n  unsigned short val9 = (*(((unsigned short*)(val1))+7));\n  unsigned short val10 = (*(((unsigned short*)(val1))+8));\n  unsigned short val11 = (*(((unsigned short*)(val1))+9));\n  unsigned short val12 = (*(((unsigned short*)(val1))+10));\n  unsigned short val13 = (*(((unsigned short*)(val1))+11));\n  unsigned short val14 = (*(((unsigned short*)(val1))+12));\n  unsigned short val15 = (*(((unsigned short*)(val1))+13));\n  unsigned short val16 = (*(((unsigned short*)(val1))+14));\n  unsigned short val17 = (*(((unsigned short*)(val1))+15));\n  unsigned_int16 cast0 = __builtin_convertvector(((unsigned_short16)((unsigned_short16)((unsigned_short16){val2,val3,val4,val5,val6,val7,val8,val9,val10,val11,val12,val13,val14,val15,val16,val17}))), unsigned_int16);\n  float16 alu0 = (((float16)((unsigned_int16)((cast0<<16u))))+1.0f);\n  unsigned_int16 cast1 = ((unsigned_int16)((float16)(alu0)));\n  unsigned_int16 alu1 = ((alu0!=alu0)?(cast1|4194304u):(cast1+((cast1>>16u)&1u)+32767u));\n  float16 cast2 = ((float16)((unsigned_int16)(((alu1>>16u)<<16u))));\n  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(cast2, cast2, 0, 1, 2, 3));\n  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(cast2, cast2, 4, 5, 6, 7));\n  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(cast2, cast2, 8, 9, 10, 11));\n  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(cast2, cast2, 12, 13, 14, 15));\n}\n"
209 Ops.PROGRAM dtypes.void [206, 207, 208] ProgramInfo(params=(%1, %7), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
210 Ops.SINK dtypes.void [120, 209]

