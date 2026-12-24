# tolk D25 D80 D126 D141 D151 D183 golden=55faa908efbabec5d3cb4677e0a2c239
0 Ops.CONST dtypes.weakint [] 80
1 Ops.CONST dtypes.weakint [] 40
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.f32 [0, 7] ParamArg(slot=0, dtype=dtypes.f32)
9 Ops.CONST dtypes.weakint [] 4
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.CONST dtypes.weakint [] 2
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.RANGE dtypes.i32 [12] (AxisType.WEAK, 1)
14 Ops.AFTER dtypes.i32 [10, 13]
15 Ops.RANGE dtypes.i32 [14] (AxisType.WEAK, 2)
16 Ops.CONST dtypes.weakint [] 10
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.MUL dtypes.i32 [15, 17]
19 Ops.BITCAST dtypes.i32 [2] dtypes.i32
20 Ops.CONST dtypes.weakint [] 6
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.INDEX dtypes.i32 [19, 21]
23 Ops.LOAD dtypes.i32 [22]
24 Ops.CONST dtypes.weakint [] 7
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.INDEX dtypes.i32 [19, 25]
27 Ops.LOAD dtypes.i32 [26]
28 Ops.SUB dtypes.i32 [27, 23]
29 Ops.AFTER dtypes.i32 [28, 15]
30 Ops.RANGE dtypes.i32 [29] (AxisType.WEAK, 3)
31 Ops.ADD dtypes.i32 [23, 30]
32 Ops.ADD dtypes.i32 [18, 31]
33 Ops.CAST dtypes.i32 [1] dtypes.i32
34 Ops.MUL dtypes.i32 [13, 33]
35 Ops.ADD dtypes.i32 [32, 34]
36 Ops.INDEX dtypes.f32 [8, 35]
37 Ops.CONST dtypes.weakint [] 64
38 Ops.CONST dtypes.weakint [] 1
39 Ops.CAST dtypes.i32 [38] dtypes.i32
40 Ops.INDEX dtypes.u64 [3, 39]
41 Ops.LOAD dtypes.u64 [40]
42 Ops.REFPARAM dtypes.f32 [37, 41] ParamArg(slot=2, dtype=dtypes.f32)
43 Ops.CONST dtypes.weakint [] 5
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.SHL dtypes.i32 [13, 44]
46 Ops.CONST dtypes.weakint [] 3
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.SHL dtypes.i32 [15, 47]
49 Ops.ADD dtypes.i32 [45, 48]
50 Ops.ADD dtypes.i32 [49, 10]
51 Ops.SHRINK dtypes.f32 [42, 50, 10]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.INDEX dtypes.f32 [52, 47]
54 Ops.CONST dtypes.weakint [] 640
55 Ops.INDEX dtypes.u64 [3, 12]
56 Ops.LOAD dtypes.u64 [55]
57 Ops.REFPARAM dtypes.f32 [54, 56] ParamArg(slot=3, dtype=dtypes.f32)
58 Ops.SHL dtypes.i32 [31, 44]
59 Ops.ADD dtypes.i32 [48, 58]
60 Ops.CONST dtypes.weakint [] 320
61 Ops.CAST dtypes.i32 [60] dtypes.i32
62 Ops.MUL dtypes.i32 [13, 61]
63 Ops.ADD dtypes.i32 [59, 62]
64 Ops.ADD dtypes.i32 [63, 10]
65 Ops.SHRINK dtypes.f32 [57, 64, 10]
66 Ops.LOAD dtypes.f32 [65]
67 Ops.INDEX dtypes.f32 [66, 47]
68 Ops.INDEX dtypes.f32 [52, 12]
69 Ops.INDEX dtypes.f32 [66, 12]
70 Ops.INDEX dtypes.f32 [52, 39]
71 Ops.INDEX dtypes.f32 [66, 39]
72 Ops.INDEX dtypes.f32 [52, 5]
73 Ops.INDEX dtypes.f32 [66, 5]
74 Ops.SHRINK dtypes.f32 [42, 49, 10]
75 Ops.LOAD dtypes.f32 [74]
76 Ops.INDEX dtypes.f32 [75, 47]
77 Ops.SHRINK dtypes.f32 [57, 63, 10]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.INDEX dtypes.f32 [78, 47]
80 Ops.INDEX dtypes.f32 [75, 12]
81 Ops.INDEX dtypes.f32 [78, 12]
82 Ops.INDEX dtypes.f32 [75, 39]
83 Ops.INDEX dtypes.f32 [78, 39]
84 Ops.INDEX dtypes.f32 [75, 5]
85 Ops.INDEX dtypes.f32 [78, 5]
86 Ops.MUL dtypes.f32 [84, 85]
87 Ops.MULACC dtypes.f32 [82, 83, 86]
88 Ops.MULACC dtypes.f32 [80, 81, 87]
89 Ops.MULACC dtypes.f32 [76, 79, 88]
90 Ops.MULACC dtypes.f32 [72, 73, 89]
91 Ops.MULACC dtypes.f32 [70, 71, 90]
92 Ops.MULACC dtypes.f32 [68, 69, 91]
93 Ops.MULACC dtypes.f32 [53, 67, 92]
94 Ops.CONST dtypes.weakfloat [] 0.3535533845424652
95 Ops.CAST dtypes.f32 [94] dtypes.f32
96 Ops.MUL dtypes.f32 [93, 95]
97 Ops.STORE dtypes.void [36, 96]
98 Ops.END dtypes.void [97, 30]
99 Ops.END dtypes.void [98, 15]
100 Ops.END dtypes.void [99, 13]
101 Ops.STACK dtypes.void []
102 Ops.PARAM dtypes.i32 [101] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
103 Ops.SUB dtypes.i32 [102, 4]
104 Ops.CONST dtypes.weakint [] 128
105 Ops.MUL dtypes.i32 [103, 104]
106 Ops.CONST dtypes.weakint [] 256
107 Ops.CONST dtypes.weakint [] 288
108 Ops.MUL dtypes.i32 [103, 107]
109 Ops.ADD dtypes.i32 [106, 108]
110 Ops.SINK dtypes.void [100] KernelInfo(name="r_2_4_p1_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=3, arg=(0, AxisType.UPCAST)),), estimates=Estimates(ops=%105, lds=%109, mem=%109), optimized=True, split=(%102, 4, 5))
111 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 19, 20, 21, 22, 23, 24, 25, 26, 27, 38, 39, 40, 41, 11, 12, 55, 56, 0, 8, 9, 10, 16, 17, 28, 33, 37, 42, 43, 44, 46, 47, 54, 57, 60, 61, 94, 95, 13, 14, 34, 45, 62, 15, 48, 49, 50, 51, 52, 74, 75, 18, 29, 53, 68, 70, 72, 76, 80, 82, 84, 30, 31, 58, 59, 63, 64, 65, 66, 77, 78, 32, 35, 36, 67, 69, 71, 73, 79, 81, 83, 85, 86, 87, 88, 89, 90, 91, 92, 93, 96, 97, 98, 99, 100, 110]
112 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void r_2_4_p1_8(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx1 = 0; Lidx1 < 2; Lidx1++) {\n    for (int Lidx2 = 0; Lidx2 < 4; Lidx2++) {\n      int alu0 = (Lidx2<<3);\n      int alu1 = ((Lidx1<<5)+alu0);\n      float4 val5 = (*((float4*)((((float*)(val3))+(alu1+4)))));\n      float4 val6 = (*((float4*)((((float*)(val3))+alu1))));\n      for (int Lidx3 = 0; Lidx3 < (val2-val1); Lidx3++) {\n        int alu2 = (val1+Lidx3);\n        int alu3 = (alu0+(alu2<<5)+(Lidx1*320));\n        float4 val7 = (*((float4*)((((float*)(val4))+(alu3+4)))));\n        float4 val8 = (*((float4*)((((float*)(val4))+alu3))));\n        *(((float*)(val0))+((Lidx2*10)+alu2+(Lidx1*40))) = (__builtin_fmaf(val5[3],val7[3],__builtin_fmaf(val5[2],val7[2],__builtin_fmaf(val5[1],val7[1],__builtin_fmaf(val5[0],val7[0],__builtin_fmaf(val6[3],val8[3],__builtin_fmaf(val6[2],val8[2],__builtin_fmaf(val6[1],val8[1],(val6[0]*val8[0]))))))))*0.3535533845424652f);\n      }\n    }\n  }\n}\n"
113 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void r_2_4_p1_8(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx1 = 0; Lidx1 < 2; Lidx1++) {\n    for (int Lidx2 = 0; Lidx2 < 4; Lidx2++) {\n      int alu0 = (Lidx2<<3);\n      int alu1 = ((Lidx1<<5)+alu0);\n      float4 val5 = (*((float4*)((((float*)(val3))+(alu1+4)))));\n      float4 val6 = (*((float4*)((((float*)(val3))+alu1))));\n      for (int Lidx3 = 0; Lidx3 < (val2-val1); Lidx3++) {\n        int alu2 = (val1+Lidx3);\n        int alu3 = (alu0+(alu2<<5)+(Lidx1*320));\n        float4 val7 = (*((float4*)((((float*)(val4))+(alu3+4)))));\n        float4 val8 = (*((float4*)((((float*)(val4))+alu3))));\n        *(((float*)(val0))+((Lidx2*10)+alu2+(Lidx1*40))) = (__builtin_fmaf(val5[3],val7[3],__builtin_fmaf(val5[2],val7[2],__builtin_fmaf(val5[1],val7[1],__builtin_fmaf(val5[0],val7[0],__builtin_fmaf(val6[3],val8[3],__builtin_fmaf(val6[2],val8[2],__builtin_fmaf(val6[1],val8[1],(val6[0]*val8[0]))))))))*0.3535533845424652f);\n      }\n    }\n  }\n}\n"
114 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
115 Ops.PARAM dtypes.f32 [37] ParamArg(slot=2, dtype=dtypes.f32)
116 Ops.PARAM dtypes.f32 [54] ParamArg(slot=3, dtype=dtypes.f32)
117 Ops.PARAM dtypes.i32 [101] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_lo", addrspace=AddrSpace.ALU)
118 Ops.PARAM dtypes.i32 [101] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_hi", addrspace=AddrSpace.ALU)
119 Ops.PROGRAM dtypes.void [110, 111, 112, 113] ProgramInfo(global_size=(%102, 1, 1), params=(%114, %115, %116, %117, %118), globals=(0, 2, 3), outs=(0,), ins=(2, 3), target=Target(device="CPU", arch="x86_64,x86-64"))
120 Ops.CONST dtypes.weakint [] 1536
121 Ops.ALLOC dtypes.i8 [120] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
122 Ops.SHRINK dtypes.i8 [121, 4, 60]
123 Ops.BITCAST dtypes.f32 [122] dtypes.f32
124 Ops.PARAM dtypes.weakint [101] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
125 Ops.PARAM dtypes.f32 [37] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
126 Ops.PARAM dtypes.f32 [54] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
127 Ops.CALL dtypes.void [119, 123, 124, 125, 126] CallInfo()
128 Ops.CONST dtypes.weakint [] 8
129 Ops.REFPARAM dtypes.f32 [128, 7] ParamArg(slot=0, dtype=dtypes.f32)
130 Ops.INDEX dtypes.i32 [19, 44]
131 Ops.LOAD dtypes.i32 [130]
132 Ops.SUB dtypes.i32 [23, 131]
133 Ops.RANGE dtypes.i32 [132] (AxisType.WEAK, 1)
134 Ops.ADD dtypes.i32 [131, 133]
135 Ops.SHL dtypes.i32 [134, 12]
136 Ops.SHRINK dtypes.f32 [129, 135, 10]
137 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
138 Ops.AFTER dtypes.f32 [137, 134]
139 Ops.SHRINK dtypes.f32 [138, 5, 10]
140 Ops.CONST dtypes.weakfloat [] -inf
141 Ops.CAST dtypes.f32 [140] dtypes.f32
142 Ops.STACK dtypes.f32 [141, 141, 141, 141]
143 Ops.STORE dtypes.void [139, 142]
144 Ops.INDEX dtypes.i32 [19, 10]
145 Ops.LOAD dtypes.i32 [144]
146 Ops.AFTER dtypes.i32 [145, 133]
147 Ops.RANGE dtypes.i32 [146] (AxisType.WEAK, 0)
148 Ops.AFTER dtypes.f32 [137, 143, 147]
149 Ops.SHRINK dtypes.f32 [148, 5, 10]
150 Ops.LOAD dtypes.f32 [149]
151 Ops.REFPARAM dtypes.f32 [0, 41] ParamArg(slot=1, dtype=dtypes.f32)
152 Ops.MUL dtypes.i32 [134, 33]
153 Ops.ADD dtypes.i32 [152, 147]
154 Ops.INDEX dtypes.f32 [151, 153]
155 Ops.LOAD dtypes.f32 [154]
156 Ops.ADD dtypes.i32 [153, 17]
157 Ops.INDEX dtypes.f32 [151, 156]
158 Ops.LOAD dtypes.f32 [157]
159 Ops.CONST dtypes.weakint [] 20
160 Ops.CAST dtypes.i32 [159] dtypes.i32
161 Ops.ADD dtypes.i32 [153, 160]
162 Ops.INDEX dtypes.f32 [151, 161]
163 Ops.LOAD dtypes.f32 [162]
164 Ops.CONST dtypes.weakint [] 30
165 Ops.CAST dtypes.i32 [164] dtypes.i32
166 Ops.ADD dtypes.i32 [153, 165]
167 Ops.INDEX dtypes.f32 [151, 166]
168 Ops.LOAD dtypes.f32 [167]
169 Ops.STACK dtypes.f32 [155, 158, 163, 168]
170 Ops.CMPLT dtypes.bool [150, 169]
171 Ops.WHERE dtypes.f32 [170, 169, 150]
172 Ops.STORE dtypes.void [149, 171]
173 Ops.AFTER dtypes.void [101, 172]
174 Ops.END dtypes.void [173, 147]
175 Ops.AFTER dtypes.f32 [137, 174]
176 Ops.SHRINK dtypes.f32 [175, 5, 10]
177 Ops.LOAD dtypes.f32 [176]
178 Ops.NEG dtypes.f32 [177]
179 Ops.STORE dtypes.void [136, 178]
180 Ops.AFTER dtypes.void [101, 179]
181 Ops.END dtypes.void [180, 133]
182 Ops.PARAM dtypes.i32 [101] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
183 Ops.CONST dtypes.weakint [] 16
184 Ops.MUL dtypes.i32 [182, 183]
185 Ops.ADD dtypes.i32 [184, 128]
186 Ops.CONST dtypes.weakint [] 32
187 Ops.MUL dtypes.i32 [182, 186]
188 Ops.ADD dtypes.i32 [187, 186]
189 Ops.SINK dtypes.void [181] KernelInfo(name="r_2_4_p2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),), estimates=Estimates(ops=%185, lds=%188, mem=%188), optimized=True, split=(2, 3, 4))
190 Ops.LINEAR dtypes.void [1, 2, 9, 137, 3, 4, 5, 6, 7, 19, 43, 44, 130, 131, 20, 21, 22, 23, 10, 144, 145, 38, 39, 40, 41, 101, 128, 129, 132, 11, 12, 140, 141, 142, 0, 151, 33, 16, 17, 159, 160, 164, 165, 133, 134, 138, 139, 146, 152, 143, 147, 148, 149, 150, 153, 154, 155, 156, 157, 158, 161, 162, 163, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 135, 136, 178, 179, 180, 181, 189]
191 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void r_2_4_p2(unsigned char* restrict args_40) {\n  float buf0[4];\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+5));\n  int val2 = (*(((int*)(args_40))+6));\n  int val3 = (*(((int*)(args_40))+4));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+1));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    *((float4*)((buf0+0))) = (float4){((float)(-__builtin_inff())),((float)(-__builtin_inff())),((float)(-__builtin_inff())),((float)(-__builtin_inff()))};\n    for (int Lidx0 = 0; Lidx0 < val3; Lidx0++) {\n      float4 val5 = (*((float4*)((buf0+0))));\n      int alu2 = ((alu0*40)+Lidx0);\n      float val6 = (*(((float*)(val4))+alu2));\n      float val7 = (*(((float*)(val4))+(alu2+10)));\n      float val8 = (*(((float*)(val4))+(alu2+20)));\n      float val9 = (*(((float*)(val4))+(alu2+30)));\n      float4 cast0 = (float4){val6,val7,val8,val9};\n      float4 alu3 = ((val5<cast0)?cast0:val5);\n      *((float4*)((buf0+0))) = alu3;\n    }\n    *((float4*)((((float*)(val0))+(alu0<<2)))) = (-(*((float4*)((buf0+0)))));\n  }\n}\n"
192 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void r_2_4_p2(unsigned char* restrict args_40) {\n  float buf0[4];\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+5));\n  int val2 = (*(((int*)(args_40))+6));\n  int val3 = (*(((int*)(args_40))+4));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+1));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    *((float4*)((buf0+0))) = (float4){((float)(-__builtin_inff())),((float)(-__builtin_inff())),((float)(-__builtin_inff())),((float)(-__builtin_inff()))};\n    for (int Lidx0 = 0; Lidx0 < val3; Lidx0++) {\n      float4 val5 = (*((float4*)((buf0+0))));\n      int alu2 = ((alu0*40)+Lidx0);\n      float val6 = (*(((float*)(val4))+alu2));\n      float val7 = (*(((float*)(val4))+(alu2+10)));\n      float val8 = (*(((float*)(val4))+(alu2+20)));\n      float val9 = (*(((float*)(val4))+(alu2+30)));\n      float4 cast0 = (float4){val6,val7,val8,val9};\n      float4 alu3 = ((val5<cast0)?cast0:val5);\n      *((float4*)((buf0+0))) = alu3;\n    }\n    *((float4*)((((float*)(val0))+(alu0<<2)))) = (-(*((float4*)((buf0+0)))));\n  }\n}\n"
193 Ops.PARAM dtypes.f32 [128] ParamArg(slot=0, dtype=dtypes.f32)
194 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
195 Ops.PARAM dtypes.i32 [101] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 2), name="block_lo", addrspace=AddrSpace.ALU)
196 Ops.PARAM dtypes.i32 [101] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 2), name="block_hi", addrspace=AddrSpace.ALU)
197 Ops.PROGRAM dtypes.void [189, 190, 191, 192] ProgramInfo(global_size=(2, 1, 1), params=(%193, %194, %182, %195, %196), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
198 Ops.CONST dtypes.weakint [] 1024
199 Ops.SHRINK dtypes.i8 [121, 198, 186]
200 Ops.BITCAST dtypes.f32 [199] dtypes.f32
201 Ops.CALL dtypes.void [197, 200, 123, 124] CallInfo()
202 Ops.CONST dtypes.weakint [] 48
203 Ops.PARAM dtypes.u8 [202] ParamArg(slot=0, dtype=dtypes.u8, name="args")
204 Ops.BITCAST dtypes.u64 [203] dtypes.u64
205 Ops.INDEX dtypes.u64 [204, 5]
206 Ops.LOAD dtypes.u64 [205]
207 Ops.REFPARAM dtypes.f32 [128, 206] ParamArg(slot=0, dtype=dtypes.f32)
208 Ops.BITCAST dtypes.i32 [203] dtypes.i32
209 Ops.CAST dtypes.i32 [128] dtypes.i32
210 Ops.INDEX dtypes.i32 [208, 209]
211 Ops.LOAD dtypes.i32 [210]
212 Ops.CONST dtypes.weakint [] 9
213 Ops.CAST dtypes.i32 [212] dtypes.i32
214 Ops.INDEX dtypes.i32 [208, 213]
215 Ops.LOAD dtypes.i32 [214]
216 Ops.SUB dtypes.i32 [215, 211]
217 Ops.RANGE dtypes.i32 [216] (AxisType.WEAK, 1)
218 Ops.ADD dtypes.i32 [211, 217]
219 Ops.SHL dtypes.i32 [218, 12]
220 Ops.SHRINK dtypes.f32 [207, 219, 10]
221 Ops.CONST dtypes.weakfloat [] 1.0
222 Ops.CAST dtypes.f32 [221] dtypes.f32
223 Ops.AFTER dtypes.f32 [137, 218]
224 Ops.SHRINK dtypes.f32 [223, 5, 10]
225 Ops.CONST dtypes.weakfloat [] 0.0
226 Ops.CAST dtypes.f32 [225] dtypes.f32
227 Ops.STACK dtypes.f32 [226, 226, 226, 226]
228 Ops.STORE dtypes.void [224, 227]
229 Ops.INDEX dtypes.i32 [208, 10]
230 Ops.LOAD dtypes.i32 [229]
231 Ops.AFTER dtypes.i32 [230, 217]
232 Ops.RANGE dtypes.i32 [231] (AxisType.WEAK, 0)
233 Ops.AFTER dtypes.f32 [137, 228, 232]
234 Ops.SHRINK dtypes.f32 [233, 5, 10]
235 Ops.LOAD dtypes.f32 [234]
236 Ops.INDEX dtypes.u64 [204, 39]
237 Ops.LOAD dtypes.u64 [236]
238 Ops.REFPARAM dtypes.f32 [0, 237] ParamArg(slot=1, dtype=dtypes.f32)
239 Ops.MUL dtypes.i32 [218, 33]
240 Ops.ADD dtypes.i32 [239, 232]
241 Ops.INDEX dtypes.f32 [238, 240]
242 Ops.LOAD dtypes.f32 [241]
243 Ops.ADD dtypes.i32 [240, 17]
244 Ops.INDEX dtypes.f32 [238, 243]
245 Ops.LOAD dtypes.f32 [244]
246 Ops.ADD dtypes.i32 [240, 160]
247 Ops.INDEX dtypes.f32 [238, 246]
248 Ops.LOAD dtypes.f32 [247]
249 Ops.ADD dtypes.i32 [240, 165]
250 Ops.INDEX dtypes.f32 [238, 249]
251 Ops.LOAD dtypes.f32 [250]
252 Ops.STACK dtypes.f32 [242, 245, 248, 251]
253 Ops.INDEX dtypes.u64 [204, 47]
254 Ops.LOAD dtypes.u64 [253]
255 Ops.REFPARAM dtypes.f32 [128, 254] ParamArg(slot=3, dtype=dtypes.f32)
256 Ops.SHRINK dtypes.f32 [255, 219, 10]
257 Ops.LOAD dtypes.f32 [256]
258 Ops.ADD dtypes.f32 [252, 257]
259 Ops.CONST dtypes.weakfloat [] 1.4426950216293335
260 Ops.CAST dtypes.f32 [259] dtypes.f32
261 Ops.MUL dtypes.f32 [258, 260]
262 Ops.CMPNE dtypes.bool [261, 261]
263 Ops.CONST dtypes.weakfloat [] nan
264 Ops.CAST dtypes.f32 [263] dtypes.f32
265 Ops.CONST dtypes.weakfloat [] -150.0
266 Ops.CAST dtypes.f32 [265] dtypes.f32
267 Ops.CMPLT dtypes.bool [261, 266]
268 Ops.CONST dtypes.weakfloat [] 128.0
269 Ops.CAST dtypes.f32 [268] dtypes.f32
270 Ops.CMPLT dtypes.bool [261, 269]
271 Ops.CONST dtypes.bool [] False
272 Ops.CAST dtypes.bool [271] dtypes.bool
273 Ops.CMPEQ dtypes.bool [270, 272]
274 Ops.CONST dtypes.weakfloat [] inf
275 Ops.CAST dtypes.f32 [274] dtypes.f32
276 Ops.CONST dtypes.weakfloat [] 0.00015359208919107914
277 Ops.CAST dtypes.f32 [276] dtypes.f32
278 Ops.CMPNE dtypes.bool [261, 275]
279 Ops.CMPNE dtypes.bool [261, 141]
280 Ops.WHERE dtypes.f32 [279, 261, 226]
281 Ops.WHERE dtypes.f32 [262, 226, 280]
282 Ops.WHERE dtypes.f32 [278, 281, 226]
283 Ops.CMPLT dtypes.bool [282, 226]
284 Ops.CONST dtypes.weakfloat [] -0.5
285 Ops.CAST dtypes.f32 [284] dtypes.f32
286 Ops.CONST dtypes.weakfloat [] 0.5
287 Ops.CAST dtypes.f32 [286] dtypes.f32
288 Ops.WHERE dtypes.f32 [283, 285, 287]
289 Ops.ADD dtypes.f32 [282, 288]
290 Ops.CAST dtypes.i32 [289] dtypes.i32
291 Ops.CAST dtypes.f32 [290] dtypes.f32
292 Ops.SUB dtypes.f32 [282, 291]
293 Ops.CONST dtypes.weakfloat [] 0.0013392627006396651
294 Ops.CAST dtypes.f32 [293] dtypes.f32
295 Ops.MULACC dtypes.f32 [277, 292, 294]
296 Ops.CONST dtypes.weakfloat [] 0.009618384763598442
297 Ops.CAST dtypes.f32 [296] dtypes.f32
298 Ops.MULACC dtypes.f32 [295, 292, 297]
299 Ops.CONST dtypes.weakfloat [] 0.055503472685813904
300 Ops.CAST dtypes.f32 [299] dtypes.f32
301 Ops.MULACC dtypes.f32 [298, 292, 300]
302 Ops.CONST dtypes.weakfloat [] 0.24022644758224487
303 Ops.CAST dtypes.f32 [302] dtypes.f32
304 Ops.MULACC dtypes.f32 [301, 292, 303]
305 Ops.CONST dtypes.weakfloat [] 0.6931471824645996
306 Ops.CAST dtypes.f32 [305] dtypes.f32
307 Ops.MULACC dtypes.f32 [304, 292, 306]
308 Ops.MULACC dtypes.f32 [307, 292, 222]
309 Ops.SHR dtypes.i32 [290, 39]
310 Ops.CONST dtypes.weakint [] 127
311 Ops.CAST dtypes.i32 [310] dtypes.i32
312 Ops.ADD dtypes.i32 [309, 311]
313 Ops.CAST dtypes.u32 [312] dtypes.u32
314 Ops.CONST dtypes.weakint [] 23
315 Ops.CAST dtypes.u32 [314] dtypes.u32
316 Ops.SHL dtypes.u32 [313, 315]
317 Ops.CAST dtypes.i32 [316] dtypes.i32
318 Ops.BITCAST dtypes.f32 [317] dtypes.f32
319 Ops.MUL dtypes.f32 [308, 318]
320 Ops.CAST dtypes.u32 [290] dtypes.u32
321 Ops.CAST dtypes.u32 [309] dtypes.u32
322 Ops.SUB dtypes.u32 [320, 321]
323 Ops.CAST dtypes.i32 [322] dtypes.i32
324 Ops.CAST dtypes.u32 [323] dtypes.u32
325 Ops.CAST dtypes.u32 [310] dtypes.u32
326 Ops.ADD dtypes.u32 [324, 325]
327 Ops.CAST dtypes.i32 [326] dtypes.i32
328 Ops.CAST dtypes.u32 [327] dtypes.u32
329 Ops.SHL dtypes.u32 [328, 315]
330 Ops.CAST dtypes.i32 [329] dtypes.i32
331 Ops.BITCAST dtypes.f32 [330] dtypes.f32
332 Ops.MUL dtypes.f32 [319, 331]
333 Ops.WHERE dtypes.f32 [273, 275, 332]
334 Ops.WHERE dtypes.f32 [267, 226, 333]
335 Ops.WHERE dtypes.f32 [262, 264, 334]
336 Ops.ADD dtypes.f32 [235, 335]
337 Ops.STORE dtypes.void [234, 336]
338 Ops.AFTER dtypes.void [101, 337]
339 Ops.END dtypes.void [338, 232]
340 Ops.AFTER dtypes.f32 [137, 339]
341 Ops.SHRINK dtypes.f32 [340, 5, 10]
342 Ops.LOAD dtypes.f32 [341]
343 Ops.FDIV dtypes.f32 [222, 342]
344 Ops.STORE dtypes.void [220, 343]
345 Ops.AFTER dtypes.void [101, 344]
346 Ops.END dtypes.void [345, 217]
347 Ops.CONST dtypes.weakint [] 312
348 Ops.MUL dtypes.i32 [182, 347]
349 Ops.ADD dtypes.i32 [348, 128]
350 Ops.ADD dtypes.i32 [187, 37]
351 Ops.SINK dtypes.void [346] KernelInfo(name="r_2_4_p2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),), estimates=Estimates(ops=%349, lds=%350, mem=%350), optimized=True, split=(2, 4, 5))
352 Ops.LINEAR dtypes.void [202, 203, 9, 137, 204, 4, 5, 205, 206, 128, 208, 209, 210, 211, 212, 213, 214, 215, 10, 229, 230, 38, 39, 236, 237, 46, 47, 253, 254, 101, 207, 216, 11, 12, 221, 222, 225, 226, 227, 0, 238, 1, 33, 16, 17, 159, 160, 164, 165, 255, 259, 260, 263, 264, 265, 266, 268, 269, 271, 272, 274, 275, 276, 277, 140, 141, 284, 285, 286, 287, 293, 294, 296, 297, 299, 300, 302, 303, 305, 306, 310, 311, 314, 315, 325, 217, 218, 219, 256, 257, 223, 224, 231, 239, 228, 232, 233, 234, 235, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 258, 261, 262, 267, 270, 273, 278, 279, 280, 281, 282, 283, 288, 289, 290, 291, 292, 295, 298, 301, 304, 307, 308, 309, 312, 313, 316, 317, 318, 319, 320, 321, 322, 323, 324, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 220, 343, 344, 345, 346, 351]
353 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef unsigned int unsigned_int4 __attribute__((aligned(4),ext_vector_type(4)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float4 tolk_lanes_fma(float4 a, float4 b, float4 c) { return (float4){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2]), __builtin_fmaf(a[3], b[3], c[3])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_2_4_p2(unsigned char* restrict args_48) {\n  float buf0[4];\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  int val3 = (*(((int*)(args_48))+4));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+1));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+3));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    int alu1 = (alu0<<2);\n    float4 val6 = (*((float4*)((((float*)(val5))+alu1))));\n    *((float4*)((buf0+0))) = (float4){0.0f,0.0f,0.0f,0.0f};\n    for (int Lidx0 = 0; Lidx0 < val3; Lidx0++) {\n      int alu3 = ((alu0*40)+Lidx0);\n      float val7 = (*(((float*)(val4))+alu3));\n      float val8 = (*(((float*)(val4))+(alu3+10)));\n      float val9 = (*(((float*)(val4))+(alu3+20)));\n      float val10 = (*(((float*)(val4))+(alu3+30)));\n      float4 alu4 = (((float4){val7,val8,val9,val10}+val6)*1.4426950216293335f);\n      int4 alu5 = (alu4!=alu4);\n      float4 alu6 = ((alu4!=((float)(-__builtin_inff())))?alu4:0.0f);\n      float4 alu7 = (alu5?0.0f:alu6);\n      float4 alu8 = ((alu4!=((float)(__builtin_inff())))?alu7:0.0f);\n      float4 alu9 = ((alu8<0.0f)?((float4)(-0.5f)):0.5f);\n      int4 cast0 = __builtin_convertvector((alu8+alu9), int4);\n      float4 cast1 = __builtin_convertvector(cast0, float4);\n      float4 alu10 = (alu8-cast1);\n      int4 alu11 = (cast0>>1);\n      unsigned_int4 cast2 = __builtin_convertvector((alu11+127), unsigned_int4);\n      int4 cast3 = __builtin_convertvector((cast2<<23u), int4);\n      unsigned_int4 cast4 = __builtin_convertvector(cast0, unsigned_int4);\n      unsigned_int4 cast5 = __builtin_convertvector(alu11, unsigned_int4);\n      int4 cast6 = __builtin_convertvector((cast4-cast5), int4);\n      unsigned_int4 cast7 = __builtin_convertvector(cast6, unsigned_int4);\n      int4 cast8 = __builtin_convertvector((cast7+127u), int4);\n      unsigned_int4 cast9 = __builtin_convertvector(cast8, unsigned_int4);\n      int4 cast10 = __builtin_convertvector((cast9<<23u), int4);\n      float4 alu12 = ((~((alu4<128.0f)^0))?((float)(__builtin_inff())):(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(((float4)(0.00015359208919107914f)), alu10, ((float4)(0.0013392627006396651f))), alu10, ((float4)(0.009618384763598442f))), alu10, ((float4)(0.055503472685813904f))), alu10, ((float4)(0.24022644758224487f))), alu10, ((float4)(0.6931471824645996f))), alu10, ((float4)(1.0f)))*((float4)((int4)(cast3)))*((float4)((int4)(cast10)))));\n      float4 alu13 = ((alu4<-150.0f)?0.0f:alu12);\n      float4 alu14 = (alu5?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu13);\n      *((float4*)((buf0+0))) = ((*((float4*)((buf0+0))))+alu14);\n    }\n    *((float4*)((((float*)(val0))+alu1))) = (1.0f/(*((float4*)((buf0+0)))));\n  }\n}\n"
354 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef unsigned int unsigned_int4 __attribute__((aligned(4),ext_vector_type(4)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float4 tolk_lanes_fma(float4 a, float4 b, float4 c) { return (float4){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2]), __builtin_fmaf(a[3], b[3], c[3])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_2_4_p2(unsigned char* restrict args_48) {\n  float buf0[4];\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  int val3 = (*(((int*)(args_48))+4));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+1));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+3));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    int alu1 = (alu0<<2);\n    float4 val6 = (*((float4*)((((float*)(val5))+alu1))));\n    *((float4*)((buf0+0))) = (float4){0.0f,0.0f,0.0f,0.0f};\n    for (int Lidx0 = 0; Lidx0 < val3; Lidx0++) {\n      int alu3 = ((alu0*40)+Lidx0);\n      float val7 = (*(((float*)(val4))+alu3));\n      float val8 = (*(((float*)(val4))+(alu3+10)));\n      float val9 = (*(((float*)(val4))+(alu3+20)));\n      float val10 = (*(((float*)(val4))+(alu3+30)));\n      float4 alu4 = (((float4){val7,val8,val9,val10}+val6)*1.4426950216293335f);\n      int4 alu5 = (alu4!=alu4);\n      float4 alu6 = ((alu4!=((float)(-__builtin_inff())))?alu4:0.0f);\n      float4 alu7 = (alu5?0.0f:alu6);\n      float4 alu8 = ((alu4!=((float)(__builtin_inff())))?alu7:0.0f);\n      float4 alu9 = ((alu8<0.0f)?((float4)(-0.5f)):0.5f);\n      int4 cast0 = __builtin_convertvector((alu8+alu9), int4);\n      float4 cast1 = __builtin_convertvector(cast0, float4);\n      float4 alu10 = (alu8-cast1);\n      int4 alu11 = (cast0>>1);\n      unsigned_int4 cast2 = __builtin_convertvector((alu11+127), unsigned_int4);\n      int4 cast3 = __builtin_convertvector((cast2<<23u), int4);\n      unsigned_int4 cast4 = __builtin_convertvector(cast0, unsigned_int4);\n      unsigned_int4 cast5 = __builtin_convertvector(alu11, unsigned_int4);\n      int4 cast6 = __builtin_convertvector((cast4-cast5), int4);\n      unsigned_int4 cast7 = __builtin_convertvector(cast6, unsigned_int4);\n      int4 cast8 = __builtin_convertvector((cast7+127u), int4);\n      unsigned_int4 cast9 = __builtin_convertvector(cast8, unsigned_int4);\n      int4 cast10 = __builtin_convertvector((cast9<<23u), int4);\n      float4 alu12 = ((~((alu4<128.0f)^0))?((float)(__builtin_inff())):(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(((float4)(0.00015359208919107914f)), alu10, ((float4)(0.0013392627006396651f))), alu10, ((float4)(0.009618384763598442f))), alu10, ((float4)(0.055503472685813904f))), alu10, ((float4)(0.24022644758224487f))), alu10, ((float4)(0.6931471824645996f))), alu10, ((float4)(1.0f)))*((float4)((int4)(cast3)))*((float4)((int4)(cast10)))));\n      float4 alu13 = ((alu4<-150.0f)?0.0f:alu12);\n      float4 alu14 = (alu5?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu13);\n      *((float4*)((buf0+0))) = ((*((float4*)((buf0+0))))+alu14);\n    }\n    *((float4*)((((float*)(val0))+alu1))) = (1.0f/(*((float4*)((buf0+0)))));\n  }\n}\n"
355 Ops.PARAM dtypes.f32 [128] ParamArg(slot=3, dtype=dtypes.f32)
356 Ops.PARAM dtypes.i32 [101] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 2), name="block_lo", addrspace=AddrSpace.ALU)
357 Ops.PARAM dtypes.i32 [101] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(0, 2), name="block_hi", addrspace=AddrSpace.ALU)
358 Ops.PROGRAM dtypes.void [351, 352, 353, 354] ProgramInfo(global_size=(2, 1, 1), params=(%193, %194, %182, %355, %356, %357), globals=(0, 1, 3), outs=(0,), ins=(1, 3), target=Target(device="CPU", arch="x86_64,x86-64"))
359 Ops.CONST dtypes.weakint [] 1280
360 Ops.SHRINK dtypes.i8 [121, 359, 186]
361 Ops.BITCAST dtypes.f32 [360] dtypes.f32
362 Ops.CALL dtypes.void [358, 361, 123, 124, 200] CallInfo()
363 Ops.REFPARAM dtypes.f32 [0, 206] ParamArg(slot=0, dtype=dtypes.f32)
364 Ops.RANGE dtypes.i32 [216] (AxisType.WEAK, 2)
365 Ops.ADD dtypes.i32 [211, 364]
366 Ops.INDEX dtypes.f32 [363, 365]
367 Ops.REFPARAM dtypes.f32 [0, 237] ParamArg(slot=2, dtype=dtypes.f32)
368 Ops.INDEX dtypes.f32 [367, 365]
369 Ops.LOAD dtypes.f32 [368]
370 Ops.ADD dtypes.i32 [365, 17]
371 Ops.INDEX dtypes.f32 [367, 370]
372 Ops.LOAD dtypes.f32 [371]
373 Ops.ADD dtypes.i32 [365, 160]
374 Ops.INDEX dtypes.f32 [367, 373]
375 Ops.LOAD dtypes.f32 [374]
376 Ops.ADD dtypes.i32 [365, 165]
377 Ops.INDEX dtypes.f32 [367, 376]
378 Ops.LOAD dtypes.f32 [377]
379 Ops.ADD dtypes.i32 [365, 33]
380 Ops.INDEX dtypes.f32 [367, 379]
381 Ops.LOAD dtypes.f32 [380]
382 Ops.CONST dtypes.weakint [] 50
383 Ops.CAST dtypes.i32 [382] dtypes.i32
384 Ops.ADD dtypes.i32 [365, 383]
385 Ops.INDEX dtypes.f32 [367, 384]
386 Ops.LOAD dtypes.f32 [385]
387 Ops.CONST dtypes.weakint [] 60
388 Ops.CAST dtypes.i32 [387] dtypes.i32
389 Ops.ADD dtypes.i32 [365, 388]
390 Ops.INDEX dtypes.f32 [367, 389]
391 Ops.LOAD dtypes.f32 [390]
392 Ops.CONST dtypes.weakint [] 70
393 Ops.CAST dtypes.i32 [392] dtypes.i32
394 Ops.ADD dtypes.i32 [365, 393]
395 Ops.INDEX dtypes.f32 [367, 394]
396 Ops.LOAD dtypes.f32 [395]
397 Ops.STACK dtypes.f32 [369, 372, 375, 378, 381, 386, 391, 396]
398 Ops.INDEX dtypes.u64 [204, 12]
399 Ops.LOAD dtypes.u64 [398]
400 Ops.REFPARAM dtypes.f32 [128, 399] ParamArg(slot=3, dtype=dtypes.f32)
401 Ops.SHRINK dtypes.f32 [400, 5, 10]
402 Ops.LOAD dtypes.f32 [401]
403 Ops.INDEX dtypes.f32 [402, 5]
404 Ops.INDEX dtypes.f32 [402, 39]
405 Ops.INDEX dtypes.f32 [402, 12]
406 Ops.INDEX dtypes.f32 [402, 47]
407 Ops.SHRINK dtypes.f32 [400, 10, 10]
408 Ops.LOAD dtypes.f32 [407]
409 Ops.INDEX dtypes.f32 [408, 5]
410 Ops.INDEX dtypes.f32 [408, 39]
411 Ops.INDEX dtypes.f32 [408, 12]
412 Ops.INDEX dtypes.f32 [408, 47]
413 Ops.STACK dtypes.f32 [403, 404, 405, 406, 409, 410, 411, 412]
414 Ops.ADD dtypes.f32 [397, 413]
415 Ops.MUL dtypes.f32 [414, 260]
416 Ops.CMPNE dtypes.bool [415, 415]
417 Ops.CMPLT dtypes.bool [415, 266]
418 Ops.CMPLT dtypes.bool [415, 269]
419 Ops.CMPEQ dtypes.bool [418, 272]
420 Ops.CMPNE dtypes.bool [415, 275]
421 Ops.CMPNE dtypes.bool [415, 141]
422 Ops.WHERE dtypes.f32 [421, 415, 226]
423 Ops.WHERE dtypes.f32 [416, 226, 422]
424 Ops.WHERE dtypes.f32 [420, 423, 226]
425 Ops.CMPLT dtypes.bool [424, 226]
426 Ops.WHERE dtypes.f32 [425, 285, 287]
427 Ops.ADD dtypes.f32 [424, 426]
428 Ops.CAST dtypes.i32 [427] dtypes.i32
429 Ops.CAST dtypes.f32 [428] dtypes.f32
430 Ops.SUB dtypes.f32 [424, 429]
431 Ops.MULACC dtypes.f32 [277, 430, 294]
432 Ops.MULACC dtypes.f32 [431, 430, 297]
433 Ops.MULACC dtypes.f32 [432, 430, 300]
434 Ops.MULACC dtypes.f32 [433, 430, 303]
435 Ops.MULACC dtypes.f32 [434, 430, 306]
436 Ops.MULACC dtypes.f32 [435, 430, 222]
437 Ops.SHR dtypes.i32 [428, 39]
438 Ops.ADD dtypes.i32 [437, 311]
439 Ops.CAST dtypes.u32 [438] dtypes.u32
440 Ops.SHL dtypes.u32 [439, 315]
441 Ops.CAST dtypes.i32 [440] dtypes.i32
442 Ops.BITCAST dtypes.f32 [441] dtypes.f32
443 Ops.MUL dtypes.f32 [436, 442]
444 Ops.CAST dtypes.u32 [428] dtypes.u32
445 Ops.CAST dtypes.u32 [437] dtypes.u32
446 Ops.SUB dtypes.u32 [444, 445]
447 Ops.CAST dtypes.i32 [446] dtypes.i32
448 Ops.CAST dtypes.u32 [447] dtypes.u32
449 Ops.ADD dtypes.u32 [448, 325]
450 Ops.CAST dtypes.i32 [449] dtypes.i32
451 Ops.CAST dtypes.u32 [450] dtypes.u32
452 Ops.SHL dtypes.u32 [451, 315]
453 Ops.CAST dtypes.i32 [452] dtypes.i32
454 Ops.BITCAST dtypes.f32 [453] dtypes.f32
455 Ops.MUL dtypes.f32 [443, 454]
456 Ops.WHERE dtypes.f32 [419, 275, 455]
457 Ops.WHERE dtypes.f32 [417, 226, 456]
458 Ops.WHERE dtypes.f32 [416, 264, 457]
459 Ops.REFPARAM dtypes.f32 [128, 254] ParamArg(slot=4, dtype=dtypes.f32)
460 Ops.SHRINK dtypes.f32 [459, 5, 10]
461 Ops.LOAD dtypes.f32 [460]
462 Ops.INDEX dtypes.f32 [461, 5]
463 Ops.INDEX dtypes.f32 [461, 39]
464 Ops.INDEX dtypes.f32 [461, 12]
465 Ops.INDEX dtypes.f32 [461, 47]
466 Ops.SHRINK dtypes.f32 [459, 10, 10]
467 Ops.LOAD dtypes.f32 [466]
468 Ops.INDEX dtypes.f32 [467, 5]
469 Ops.INDEX dtypes.f32 [467, 39]
470 Ops.INDEX dtypes.f32 [467, 12]
471 Ops.INDEX dtypes.f32 [467, 47]
472 Ops.STACK dtypes.f32 [462, 463, 464, 465, 468, 469, 470, 471]
473 Ops.MUL dtypes.f32 [458, 472]
474 Ops.INDEX dtypes.f32 [473, 5]
475 Ops.STORE dtypes.void [366, 474]
476 Ops.INDEX dtypes.f32 [363, 370]
477 Ops.INDEX dtypes.f32 [473, 39]
478 Ops.STORE dtypes.void [476, 477]
479 Ops.INDEX dtypes.f32 [363, 373]
480 Ops.INDEX dtypes.f32 [473, 12]
481 Ops.STORE dtypes.void [479, 480]
482 Ops.INDEX dtypes.f32 [363, 376]
483 Ops.INDEX dtypes.f32 [473, 47]
484 Ops.STORE dtypes.void [482, 483]
485 Ops.INDEX dtypes.f32 [363, 379]
486 Ops.INDEX dtypes.f32 [473, 10]
487 Ops.STORE dtypes.void [485, 486]
488 Ops.INDEX dtypes.f32 [363, 384]
489 Ops.INDEX dtypes.f32 [473, 44]
490 Ops.STORE dtypes.void [488, 489]
491 Ops.INDEX dtypes.f32 [363, 389]
492 Ops.INDEX dtypes.f32 [473, 21]
493 Ops.STORE dtypes.void [491, 492]
494 Ops.INDEX dtypes.f32 [363, 394]
495 Ops.INDEX dtypes.f32 [473, 25]
496 Ops.STORE dtypes.void [494, 495]
497 Ops.AFTER dtypes.void [101, 475, 478, 481, 484, 487, 490, 493, 496]
498 Ops.END dtypes.void [497, 364]
499 Ops.MUL dtypes.i32 [103, 347]
500 Ops.MUL dtypes.i32 [103, 37]
501 Ops.ADD dtypes.i32 [37, 500]
502 Ops.SINK dtypes.void [498] KernelInfo(name="E_p1_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST)),), estimates=Estimates(ops=%499, lds=%501, mem=%501), optimized=True, split=(%102, 5, 6))
503 Ops.LINEAR dtypes.void [202, 203, 204, 4, 5, 205, 206, 208, 128, 209, 210, 211, 212, 213, 214, 215, 38, 39, 236, 237, 11, 12, 398, 399, 400, 9, 10, 401, 402, 407, 408, 46, 47, 253, 254, 459, 460, 461, 466, 467, 101, 0, 363, 216, 367, 16, 17, 159, 160, 164, 165, 1, 33, 382, 383, 387, 388, 392, 393, 403, 404, 405, 406, 409, 410, 411, 412, 413, 259, 260, 263, 264, 265, 266, 225, 226, 268, 269, 271, 272, 274, 275, 276, 277, 140, 141, 284, 285, 286, 287, 293, 294, 296, 297, 299, 300, 302, 303, 305, 306, 221, 222, 310, 311, 314, 315, 325, 462, 463, 464, 465, 468, 469, 470, 471, 472, 43, 44, 20, 21, 24, 25, 364, 365, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 384, 385, 386, 389, 390, 391, 394, 395, 396, 366, 397, 414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 473, 474, 476, 477, 479, 480, 482, 483, 485, 486, 488, 489, 491, 492, 494, 495, 475, 478, 481, 484, 487, 490, 493, 496, 497, 498, 502]
504 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float8 __attribute__((aligned(4),ext_vector_type(8)));\ntypedef int int8 __attribute__((aligned(4),ext_vector_type(8)));\ntypedef unsigned int unsigned_int8 __attribute__((aligned(4),ext_vector_type(8)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float8 tolk_lanes_fma(float8 a, float8 b, float8 c) { return (float8){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2]), __builtin_fmaf(a[3], b[3], c[3]), __builtin_fmaf(a[4], b[4], c[4]), __builtin_fmaf(a[5], b[5], c[5]), __builtin_fmaf(a[6], b[6], c[6]), __builtin_fmaf(a[7], b[7], c[7])}; }\n#endif\n__attribute__((min_vector_width(512))) void E_p1_8(unsigned char* restrict args_48) {\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  unsigned long val3 = (*(((unsigned long*)(args_48))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+2));\n  float4 val5 = (*((float4*)((((float*)(val4))+0))));\n  float4 val6 = (*((float4*)((((float*)(val4))+4))));\n  unsigned long val7 = (*(((unsigned long*)(args_48))+3));\n  float4 val8 = (*((float4*)((((float*)(val7))+0))));\n  float4 val9 = (*((float4*)((((float*)(val7))+4))));\n  for (int Lidx2 = 0; Lidx2 < (val2-val1); Lidx2++) {\n    int alu0 = (val1+Lidx2);\n    float val10 = (*(((float*)(val3))+alu0));\n    int alu1 = (alu0+10);\n    float val11 = (*(((float*)(val3))+alu1));\n    int alu2 = (alu0+20);\n    float val12 = (*(((float*)(val3))+alu2));\n    int alu3 = (alu0+30);\n    float val13 = (*(((float*)(val3))+alu3));\n    int alu4 = (alu0+40);\n    float val14 = (*(((float*)(val3))+alu4));\n    int alu5 = (alu0+50);\n    float val15 = (*(((float*)(val3))+alu5));\n    int alu6 = (alu0+60);\n    float val16 = (*(((float*)(val3))+alu6));\n    int alu7 = (alu0+70);\n    float val17 = (*(((float*)(val3))+alu7));\n    float8 alu8 = (((float8){val10,val11,val12,val13,val14,val15,val16,val17}+((float8)__builtin_shufflevector(val5, val6, 0, 1, 2, 3, 4, 5, 6, 7)))*1.4426950216293335f);\n    int8 alu9 = (alu8!=alu8);\n    float8 alu10 = ((alu8!=((float)(-__builtin_inff())))?alu8:0.0f);\n    float8 alu11 = (alu9?0.0f:alu10);\n    float8 alu12 = ((alu8!=((float)(__builtin_inff())))?alu11:0.0f);\n    float8 alu13 = ((alu12<0.0f)?((float8)(-0.5f)):0.5f);\n    int8 cast0 = __builtin_convertvector((alu12+alu13), int8);\n    float8 cast1 = __builtin_convertvector(cast0, float8);\n    float8 alu14 = (alu12-cast1);\n    int8 alu15 = (cast0>>1);\n    unsigned_int8 cast2 = __builtin_convertvector((alu15+127), unsigned_int8);\n    int8 cast3 = __builtin_convertvector((cast2<<23u), int8);\n    unsigned_int8 cast4 = __builtin_convertvector(cast0, unsigned_int8);\n    unsigned_int8 cast5 = __builtin_convertvector(alu15, unsigned_int8);\n    int8 cast6 = __builtin_convertvector((cast4-cast5), int8);\n    unsigned_int8 cast7 = __builtin_convertvector(cast6, unsigned_int8);\n    int8 cast8 = __builtin_convertvector((cast7+127u), int8);\n    unsigned_int8 cast9 = __builtin_convertvector(cast8, unsigned_int8);\n    int8 cast10 = __builtin_convertvector((cast9<<23u), int8);\n    float8 alu16 = ((~((alu8<128.0f)^0))?((float)(__builtin_inff())):(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(((float8)(0.00015359208919107914f)), alu14, ((float8)(0.0013392627006396651f))), alu14, ((float8)(0.009618384763598442f))), alu14, ((float8)(0.055503472685813904f))), alu14, ((float8)(0.24022644758224487f))), alu14, ((float8)(0.6931471824645996f))), alu14, ((float8)(1.0f)))*((float8)((int8)(cast3)))*((float8)((int8)(cast10)))));\n    float8 alu17 = ((alu8<-150.0f)?0.0f:alu16);\n    float8 alu18 = (alu9?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu17);\n    float8 alu19 = (alu18*((float8)__builtin_shufflevector(val8, val9, 0, 1, 2, 3, 4, 5, 6, 7)));\n    *(((float*)(val0))+alu0) = alu19[0];\n    *(((float*)(val0))+alu1) = alu19[1];\n    *(((float*)(val0))+alu2) = alu19[2];\n    *(((float*)(val0))+alu3) = alu19[3];\n    *(((float*)(val0))+alu4) = alu19[4];\n    *(((float*)(val0))+alu5) = alu19[5];\n    *(((float*)(val0))+alu6) = alu19[6];\n    *(((float*)(val0))+alu7) = alu19[7];\n  }\n}\n"
505 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float8 __attribute__((aligned(4),ext_vector_type(8)));\ntypedef int int8 __attribute__((aligned(4),ext_vector_type(8)));\ntypedef unsigned int unsigned_int8 __attribute__((aligned(4),ext_vector_type(8)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float8 tolk_lanes_fma(float8 a, float8 b, float8 c) { return (float8){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2]), __builtin_fmaf(a[3], b[3], c[3]), __builtin_fmaf(a[4], b[4], c[4]), __builtin_fmaf(a[5], b[5], c[5]), __builtin_fmaf(a[6], b[6], c[6]), __builtin_fmaf(a[7], b[7], c[7])}; }\n#endif\n__attribute__((min_vector_width(512))) void E_p1_8(unsigned char* restrict args_48) {\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  unsigned long val3 = (*(((unsigned long*)(args_48))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+2));\n  float4 val5 = (*((float4*)((((float*)(val4))+0))));\n  float4 val6 = (*((float4*)((((float*)(val4))+4))));\n  unsigned long val7 = (*(((unsigned long*)(args_48))+3));\n  float4 val8 = (*((float4*)((((float*)(val7))+0))));\n  float4 val9 = (*((float4*)((((float*)(val7))+4))));\n  for (int Lidx2 = 0; Lidx2 < (val2-val1); Lidx2++) {\n    int alu0 = (val1+Lidx2);\n    float val10 = (*(((float*)(val3))+alu0));\n    int alu1 = (alu0+10);\n    float val11 = (*(((float*)(val3))+alu1));\n    int alu2 = (alu0+20);\n    float val12 = (*(((float*)(val3))+alu2));\n    int alu3 = (alu0+30);\n    float val13 = (*(((float*)(val3))+alu3));\n    int alu4 = (alu0+40);\n    float val14 = (*(((float*)(val3))+alu4));\n    int alu5 = (alu0+50);\n    float val15 = (*(((float*)(val3))+alu5));\n    int alu6 = (alu0+60);\n    float val16 = (*(((float*)(val3))+alu6));\n    int alu7 = (alu0+70);\n    float val17 = (*(((float*)(val3))+alu7));\n    float8 alu8 = (((float8){val10,val11,val12,val13,val14,val15,val16,val17}+((float8)__builtin_shufflevector(val5, val6, 0, 1, 2, 3, 4, 5, 6, 7)))*1.4426950216293335f);\n    int8 alu9 = (alu8!=alu8);\n    float8 alu10 = ((alu8!=((float)(-__builtin_inff())))?alu8:0.0f);\n    float8 alu11 = (alu9?0.0f:alu10);\n    float8 alu12 = ((alu8!=((float)(__builtin_inff())))?alu11:0.0f);\n    float8 alu13 = ((alu12<0.0f)?((float8)(-0.5f)):0.5f);\n    int8 cast0 = __builtin_convertvector((alu12+alu13), int8);\n    float8 cast1 = __builtin_convertvector(cast0, float8);\n    float8 alu14 = (alu12-cast1);\n    int8 alu15 = (cast0>>1);\n    unsigned_int8 cast2 = __builtin_convertvector((alu15+127), unsigned_int8);\n    int8 cast3 = __builtin_convertvector((cast2<<23u), int8);\n    unsigned_int8 cast4 = __builtin_convertvector(cast0, unsigned_int8);\n    unsigned_int8 cast5 = __builtin_convertvector(alu15, unsigned_int8);\n    int8 cast6 = __builtin_convertvector((cast4-cast5), int8);\n    unsigned_int8 cast7 = __builtin_convertvector(cast6, unsigned_int8);\n    int8 cast8 = __builtin_convertvector((cast7+127u), int8);\n    unsigned_int8 cast9 = __builtin_convertvector(cast8, unsigned_int8);\n    int8 cast10 = __builtin_convertvector((cast9<<23u), int8);\n    float8 alu16 = ((~((alu8<128.0f)^0))?((float)(__builtin_inff())):(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(((float8)(0.00015359208919107914f)), alu14, ((float8)(0.0013392627006396651f))), alu14, ((float8)(0.009618384763598442f))), alu14, ((float8)(0.055503472685813904f))), alu14, ((float8)(0.24022644758224487f))), alu14, ((float8)(0.6931471824645996f))), alu14, ((float8)(1.0f)))*((float8)((int8)(cast3)))*((float8)((int8)(cast10)))));\n    float8 alu17 = ((alu8<-150.0f)?0.0f:alu16);\n    float8 alu18 = (alu9?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu17);\n    float8 alu19 = (alu18*((float8)__builtin_shufflevector(val8, val9, 0, 1, 2, 3, 4, 5, 6, 7)));\n    *(((float*)(val0))+alu0) = alu19[0];\n    *(((float*)(val0))+alu1) = alu19[1];\n    *(((float*)(val0))+alu2) = alu19[2];\n    *(((float*)(val0))+alu3) = alu19[3];\n    *(((float*)(val0))+alu4) = alu19[4];\n    *(((float*)(val0))+alu5) = alu19[5];\n    *(((float*)(val0))+alu6) = alu19[6];\n    *(((float*)(val0))+alu7) = alu19[7];\n  }\n}\n"
506 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
507 Ops.PARAM dtypes.f32 [128] ParamArg(slot=4, dtype=dtypes.f32)
508 Ops.PARAM dtypes.i32 [101] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_lo", addrspace=AddrSpace.ALU)
509 Ops.PARAM dtypes.i32 [101] ParamArg(slot=6, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_hi", addrspace=AddrSpace.ALU)
510 Ops.PROGRAM dtypes.void [502, 503, 504, 505] ProgramInfo(global_size=(%102, 1, 1), params=(%114, %506, %355, %507, %508, %509), globals=(0, 2, 3, 4), outs=(0,), ins=(2, 3, 4), target=Target(device="CPU", arch="x86_64,x86-64"))
511 Ops.CONST dtypes.weakint [] 512
512 Ops.SHRINK dtypes.i8 [121, 511, 60]
513 Ops.BITCAST dtypes.f32 [512] dtypes.f32
514 Ops.CALL dtypes.void [510, 513, 124, 123, 200, 361] CallInfo()
515 Ops.REFPARAM dtypes.f32 [37, 206] ParamArg(slot=0, dtype=dtypes.f32)
516 Ops.AFTER dtypes.i32 [216, 13]
517 Ops.RANGE dtypes.i32 [516] (AxisType.WEAK, 2)
518 Ops.ADD dtypes.i32 [211, 517]
519 Ops.SHL dtypes.i32 [518, 47]
520 Ops.ADD dtypes.i32 [45, 519]
521 Ops.SHRINK dtypes.f32 [515, 520, 10]
522 Ops.BUFFER dtypes.f32 [128] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
523 Ops.AFTER dtypes.f32 [522, 518, 13]
524 Ops.SHRINK dtypes.f32 [523, 5, 10]
525 Ops.STORE dtypes.void [524, 227]
526 Ops.SHRINK dtypes.f32 [523, 10, 10]
527 Ops.STORE dtypes.void [526, 227]
528 Ops.AFTER dtypes.i32 [230, 517]
529 Ops.RANGE dtypes.i32 [528] (AxisType.WEAK, 0)
530 Ops.AFTER dtypes.f32 [522, 525, 527, 529]
531 Ops.SHRINK dtypes.f32 [530, 5, 10]
532 Ops.MUL dtypes.i32 [518, 17]
533 Ops.ADD dtypes.i32 [532, 529]
534 Ops.ADD dtypes.i32 [533, 34]
535 Ops.INDEX dtypes.f32 [238, 534]
536 Ops.LOAD dtypes.f32 [535]
537 Ops.STACK dtypes.f32 [536, 536, 536, 536, 536, 536, 536, 536]
538 Ops.REFPARAM dtypes.f32 [54, 254] ParamArg(slot=3, dtype=dtypes.f32)
539 Ops.SHL dtypes.i32 [529, 44]
540 Ops.ADD dtypes.i32 [539, 519]
541 Ops.ADD dtypes.i32 [540, 62]
542 Ops.SHRINK dtypes.f32 [538, 541, 10]
543 Ops.LOAD dtypes.f32 [542]
544 Ops.INDEX dtypes.f32 [543, 5]
545 Ops.INDEX dtypes.f32 [543, 39]
546 Ops.INDEX dtypes.f32 [543, 12]
547 Ops.INDEX dtypes.f32 [543, 47]
548 Ops.ADD dtypes.i32 [541, 10]
549 Ops.SHRINK dtypes.f32 [538, 548, 10]
550 Ops.LOAD dtypes.f32 [549]
551 Ops.INDEX dtypes.f32 [550, 5]
552 Ops.INDEX dtypes.f32 [550, 39]
553 Ops.INDEX dtypes.f32 [550, 12]
554 Ops.INDEX dtypes.f32 [550, 47]
555 Ops.STACK dtypes.f32 [544, 545, 546, 547, 551, 552, 553, 554]
556 Ops.LOAD dtypes.f32 [531]
557 Ops.INDEX dtypes.f32 [556, 5]
558 Ops.INDEX dtypes.f32 [556, 39]
559 Ops.INDEX dtypes.f32 [556, 12]
560 Ops.INDEX dtypes.f32 [556, 47]
561 Ops.SHRINK dtypes.f32 [530, 10, 10]
562 Ops.LOAD dtypes.f32 [561]
563 Ops.INDEX dtypes.f32 [562, 5]
564 Ops.INDEX dtypes.f32 [562, 39]
565 Ops.INDEX dtypes.f32 [562, 12]
566 Ops.INDEX dtypes.f32 [562, 47]
567 Ops.STACK dtypes.f32 [557, 558, 559, 560, 563, 564, 565, 566]
568 Ops.MULACC dtypes.f32 [537, 555, 567]
569 Ops.INDEX dtypes.f32 [568, 5]
570 Ops.INDEX dtypes.f32 [568, 39]
571 Ops.INDEX dtypes.f32 [568, 12]
572 Ops.INDEX dtypes.f32 [568, 47]
573 Ops.STACK dtypes.f32 [569, 570, 571, 572]
574 Ops.STORE dtypes.void [531, 573]
575 Ops.INDEX dtypes.f32 [568, 10]
576 Ops.INDEX dtypes.f32 [568, 44]
577 Ops.INDEX dtypes.f32 [568, 21]
578 Ops.INDEX dtypes.f32 [568, 25]
579 Ops.STACK dtypes.f32 [575, 576, 577, 578]
580 Ops.STORE dtypes.void [561, 579]
581 Ops.AFTER dtypes.void [101, 574, 580]
582 Ops.END dtypes.void [581, 529]
583 Ops.AFTER dtypes.f32 [522, 582]
584 Ops.SHRINK dtypes.f32 [583, 5, 10]
585 Ops.LOAD dtypes.f32 [584]
586 Ops.STORE dtypes.void [521, 585]
587 Ops.ADD dtypes.i32 [520, 10]
588 Ops.SHRINK dtypes.f32 [515, 587, 10]
589 Ops.SHRINK dtypes.f32 [583, 10, 10]
590 Ops.LOAD dtypes.f32 [589]
591 Ops.STORE dtypes.void [588, 590]
592 Ops.AFTER dtypes.void [101, 586, 591]
593 Ops.END dtypes.void [592, 517]
594 Ops.END dtypes.void [593, 13]
595 Ops.MUL dtypes.i32 [182, 104]
596 Ops.MUL dtypes.i32 [182, 107]
597 Ops.ADD dtypes.i32 [596, 106]
598 Ops.SINK dtypes.void [594] KernelInfo(name="r_2_4_8_p2", applied_opts=(Opt(op=OptOps.SPLIT, axis=2, arg=(8, AxisType.UPCAST)),), estimates=Estimates(ops=%595, lds=%597, mem=%597), optimized=True, split=(4, 4, 5))
599 Ops.LINEAR dtypes.void [202, 203, 128, 522, 204, 4, 5, 205, 206, 208, 209, 210, 211, 212, 213, 214, 215, 9, 10, 229, 230, 38, 39, 236, 237, 46, 47, 253, 254, 101, 37, 515, 11, 12, 43, 44, 216, 225, 226, 227, 0, 238, 16, 17, 1, 33, 54, 538, 60, 61, 20, 21, 24, 25, 13, 45, 516, 34, 62, 517, 518, 519, 523, 524, 526, 528, 532, 525, 527, 529, 533, 534, 535, 536, 539, 540, 541, 542, 543, 548, 549, 550, 530, 531, 556, 561, 562, 537, 544, 545, 546, 547, 551, 552, 553, 554, 555, 557, 558, 559, 560, 563, 564, 565, 566, 567, 568, 569, 570, 571, 572, 573, 575, 576, 577, 578, 579, 574, 580, 581, 582, 583, 584, 585, 589, 590, 520, 521, 587, 588, 586, 591, 592, 593, 594, 598]
600 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float8 __attribute__((aligned(4),ext_vector_type(8)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float8 tolk_lanes_fma(float8 a, float8 b, float8 c) { return (float8){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2]), __builtin_fmaf(a[3], b[3], c[3]), __builtin_fmaf(a[4], b[4], c[4]), __builtin_fmaf(a[5], b[5], c[5]), __builtin_fmaf(a[6], b[6], c[6]), __builtin_fmaf(a[7], b[7], c[7])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_2_4_8_p2(unsigned char* restrict args_48) {\n  float buf0[8];\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  int val3 = (*(((int*)(args_48))+4));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+1));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+3));\n  float4 cast0 = (float4){0.0f,0.0f,0.0f,0.0f};\n  for (int Lidx1 = 0; Lidx1 < 2; Lidx1++) {\n    for (int Lidx2 = 0; Lidx2 < (val2-val1); Lidx2++) {\n      int alu0 = (val1+Lidx2);\n      int alu1 = (alu0<<3);\n      *((float4*)((buf0+0))) = cast0;\n      *((float4*)((buf0+4))) = cast0;\n      for (int Lidx0 = 0; Lidx0 < val3; Lidx0++) {\n        float val6 = (*(((float*)(val4))+((alu0*10)+Lidx0+(Lidx1*40))));\n        int alu4 = ((Lidx0<<5)+alu1+(Lidx1*320));\n        float4 val7 = (*((float4*)((((float*)(val5))+alu4))));\n        float4 val8 = (*((float4*)((((float*)(val5))+(alu4+4)))));\n        float4 val9 = (*((float4*)((buf0+0))));\n        float4 val10 = (*((float4*)((buf0+4))));\n        float8 alu5 = __builtin_elementwise_fma((float8){val6,val6,val6,val6,val6,val6,val6,val6}, ((float8)__builtin_shufflevector(val7, val8, 0, 1, 2, 3, 4, 5, 6, 7)), ((float8)__builtin_shufflevector(val9, val10, 0, 1, 2, 3, 4, 5, 6, 7)));\n        *((float4*)((buf0+0))) = ((float4)__builtin_shufflevector(alu5, alu5, 0, 1, 2, 3));\n        *((float4*)((buf0+4))) = ((float4)__builtin_shufflevector(alu5, alu5, 4, 5, 6, 7));\n      }\n      int alu9 = ((Lidx1<<5)+alu1);\n      *((float4*)((((float*)(val0))+alu9))) = (*((float4*)((buf0+0))));\n      *((float4*)((((float*)(val0))+(alu9+4)))) = (*((float4*)((buf0+4))));\n    }\n  }\n}\n"
601 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float8 __attribute__((aligned(4),ext_vector_type(8)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float8 tolk_lanes_fma(float8 a, float8 b, float8 c) { return (float8){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2]), __builtin_fmaf(a[3], b[3], c[3]), __builtin_fmaf(a[4], b[4], c[4]), __builtin_fmaf(a[5], b[5], c[5]), __builtin_fmaf(a[6], b[6], c[6]), __builtin_fmaf(a[7], b[7], c[7])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_2_4_8_p2(unsigned char* restrict args_48) {\n  float buf0[8];\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  int val3 = (*(((int*)(args_48))+4));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+1));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+3));\n  float4 cast0 = (float4){0.0f,0.0f,0.0f,0.0f};\n  for (int Lidx1 = 0; Lidx1 < 2; Lidx1++) {\n    for (int Lidx2 = 0; Lidx2 < (val2-val1); Lidx2++) {\n      int alu0 = (val1+Lidx2);\n      int alu1 = (alu0<<3);\n      *((float4*)((buf0+0))) = cast0;\n      *((float4*)((buf0+4))) = cast0;\n      for (int Lidx0 = 0; Lidx0 < val3; Lidx0++) {\n        float val6 = (*(((float*)(val4))+((alu0*10)+Lidx0+(Lidx1*40))));\n        int alu4 = ((Lidx0<<5)+alu1+(Lidx1*320));\n        float4 val7 = (*((float4*)((((float*)(val5))+alu4))));\n        float4 val8 = (*((float4*)((((float*)(val5))+(alu4+4)))));\n        float4 val9 = (*((float4*)((buf0+0))));\n        float4 val10 = (*((float4*)((buf0+4))));\n        float8 alu5 = __builtin_elementwise_fma((float8){val6,val6,val6,val6,val6,val6,val6,val6}, ((float8)__builtin_shufflevector(val7, val8, 0, 1, 2, 3, 4, 5, 6, 7)), ((float8)__builtin_shufflevector(val9, val10, 0, 1, 2, 3, 4, 5, 6, 7)));\n        *((float4*)((buf0+0))) = ((float4)__builtin_shufflevector(alu5, alu5, 0, 1, 2, 3));\n        *((float4*)((buf0+4))) = ((float4)__builtin_shufflevector(alu5, alu5, 4, 5, 6, 7));\n      }\n      int alu9 = ((Lidx1<<5)+alu1);\n      *((float4*)((((float*)(val0))+alu9))) = (*((float4*)((buf0+0))));\n      *((float4*)((((float*)(val0))+(alu9+4)))) = (*((float4*)((buf0+4))));\n    }\n  }\n}\n"
602 Ops.PARAM dtypes.f32 [37] ParamArg(slot=0, dtype=dtypes.f32)
603 Ops.PARAM dtypes.i32 [101] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_lo", addrspace=AddrSpace.ALU)
604 Ops.PARAM dtypes.i32 [101] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_hi", addrspace=AddrSpace.ALU)
605 Ops.PROGRAM dtypes.void [598, 599, 600, 601] ProgramInfo(global_size=(4, 1, 1), params=(%602, %194, %182, %116, %603, %604), globals=(0, 1, 3), outs=(0,), ins=(1, 3), target=Target(device="CPU", arch="x86_64,x86-64"))
606 Ops.EXTERN dtypes.f32 [37] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
607 Ops.PARAM dtypes.f32 [54] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
608 Ops.CALL dtypes.void [605, 606, 513, 124, 607] CallInfo()
609 Ops.LINEAR dtypes.void [127, 201, 362, 514, 608]

