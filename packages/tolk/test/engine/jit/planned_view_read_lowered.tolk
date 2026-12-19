# tolk D80 D141 D151 golden=bb868bc376500d5d8a4b6895c4baf3ff
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 64
2 Ops.CONST dtypes.weakint [] 32
3 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
4 Ops.BITCAST dtypes.u64 [3] dtypes.u64
5 Ops.CONST dtypes.weakint [] 0
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.INDEX dtypes.u64 [4, 6]
8 Ops.LOAD dtypes.u64 [7]
9 Ops.REFPARAM dtypes.i32 [1, 8] ParamArg(slot=0, dtype=dtypes.i32)
10 Ops.BITCAST dtypes.i32 [3] dtypes.i32
11 Ops.CONST dtypes.weakint [] 4
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.INDEX dtypes.i32 [10, 12]
14 Ops.LOAD dtypes.i32 [13]
15 Ops.CONST dtypes.weakint [] 5
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.INDEX dtypes.i32 [10, 16]
18 Ops.LOAD dtypes.i32 [17]
19 Ops.SUB dtypes.i32 [18, 14]
20 Ops.RANGE dtypes.i32 [19] (AxisType.WEAK, 0)
21 Ops.ADD dtypes.i32 [14, 20]
22 Ops.SHL dtypes.i32 [21, 12]
23 Ops.SHRINK dtypes.i32 [9, 22, 12]
24 Ops.CONST dtypes.weakint [] 1
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.INDEX dtypes.u64 [4, 25]
27 Ops.LOAD dtypes.u64 [26]
28 Ops.REFPARAM dtypes.i32 [1, 27] ParamArg(slot=1, dtype=dtypes.i32)
29 Ops.SHRINK dtypes.i32 [28, 22, 12]
30 Ops.LOAD dtypes.i32 [29]
31 Ops.INDEX dtypes.i32 [30, 6]
32 Ops.INDEX dtypes.i32 [30, 25]
33 Ops.CONST dtypes.weakint [] 2
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.INDEX dtypes.i32 [30, 34]
36 Ops.CONST dtypes.weakint [] 3
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.INDEX dtypes.i32 [30, 37]
39 Ops.ADD dtypes.i32 [22, 12]
40 Ops.SHRINK dtypes.i32 [28, 39, 12]
41 Ops.LOAD dtypes.i32 [40]
42 Ops.INDEX dtypes.i32 [41, 6]
43 Ops.INDEX dtypes.i32 [41, 25]
44 Ops.INDEX dtypes.i32 [41, 34]
45 Ops.INDEX dtypes.i32 [41, 37]
46 Ops.CONST dtypes.weakint [] 8
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.ADD dtypes.i32 [22, 47]
49 Ops.SHRINK dtypes.i32 [28, 48, 12]
50 Ops.LOAD dtypes.i32 [49]
51 Ops.INDEX dtypes.i32 [50, 6]
52 Ops.INDEX dtypes.i32 [50, 25]
53 Ops.INDEX dtypes.i32 [50, 34]
54 Ops.INDEX dtypes.i32 [50, 37]
55 Ops.CONST dtypes.weakint [] 12
56 Ops.CAST dtypes.i32 [55] dtypes.i32
57 Ops.ADD dtypes.i32 [22, 56]
58 Ops.SHRINK dtypes.i32 [28, 57, 12]
59 Ops.LOAD dtypes.i32 [58]
60 Ops.INDEX dtypes.i32 [59, 6]
61 Ops.INDEX dtypes.i32 [59, 25]
62 Ops.INDEX dtypes.i32 [59, 34]
63 Ops.INDEX dtypes.i32 [59, 37]
64 Ops.STACK dtypes.i32 [31, 32, 35, 38, 42, 43, 44, 45, 51, 52, 53, 54, 60, 61, 62, 63]
65 Ops.CAST dtypes.u32 [64] dtypes.u32
66 Ops.CAST dtypes.u32 [24] dtypes.u32
67 Ops.ADD dtypes.u32 [65, 66]
68 Ops.CAST dtypes.i32 [67] dtypes.i32
69 Ops.INDEX dtypes.i32 [68, 6]
70 Ops.INDEX dtypes.i32 [68, 25]
71 Ops.INDEX dtypes.i32 [68, 34]
72 Ops.INDEX dtypes.i32 [68, 37]
73 Ops.STACK dtypes.i32 [69, 70, 71, 72]
74 Ops.STORE dtypes.void [23, 73]
75 Ops.SHRINK dtypes.i32 [9, 39, 12]
76 Ops.INDEX dtypes.i32 [68, 12]
77 Ops.INDEX dtypes.i32 [68, 16]
78 Ops.CONST dtypes.weakint [] 6
79 Ops.CAST dtypes.i32 [78] dtypes.i32
80 Ops.INDEX dtypes.i32 [68, 79]
81 Ops.CONST dtypes.weakint [] 7
82 Ops.CAST dtypes.i32 [81] dtypes.i32
83 Ops.INDEX dtypes.i32 [68, 82]
84 Ops.STACK dtypes.i32 [76, 77, 80, 83]
85 Ops.STORE dtypes.void [75, 84]
86 Ops.SHRINK dtypes.i32 [9, 48, 12]
87 Ops.INDEX dtypes.i32 [68, 47]
88 Ops.CONST dtypes.weakint [] 9
89 Ops.CAST dtypes.i32 [88] dtypes.i32
90 Ops.INDEX dtypes.i32 [68, 89]
91 Ops.CONST dtypes.weakint [] 10
92 Ops.CAST dtypes.i32 [91] dtypes.i32
93 Ops.INDEX dtypes.i32 [68, 92]
94 Ops.CONST dtypes.weakint [] 11
95 Ops.CAST dtypes.i32 [94] dtypes.i32
96 Ops.INDEX dtypes.i32 [68, 95]
97 Ops.STACK dtypes.i32 [87, 90, 93, 96]
98 Ops.STORE dtypes.void [86, 97]
99 Ops.SHRINK dtypes.i32 [9, 57, 12]
100 Ops.INDEX dtypes.i32 [68, 56]
101 Ops.CONST dtypes.weakint [] 13
102 Ops.CAST dtypes.i32 [101] dtypes.i32
103 Ops.INDEX dtypes.i32 [68, 102]
104 Ops.CONST dtypes.weakint [] 14
105 Ops.CAST dtypes.i32 [104] dtypes.i32
106 Ops.INDEX dtypes.i32 [68, 105]
107 Ops.CONST dtypes.weakint [] 15
108 Ops.CAST dtypes.i32 [107] dtypes.i32
109 Ops.INDEX dtypes.i32 [68, 108]
110 Ops.STACK dtypes.i32 [100, 103, 106, 109]
111 Ops.STORE dtypes.void [99, 110]
112 Ops.AFTER dtypes.void [0, 74, 85, 98, 111]
113 Ops.END dtypes.void [112, 20]
114 Ops.SINK dtypes.void [113] KernelInfo(name="E_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=64, lds=512, mem=512), optimized=True, split=(4, 2, 3))
115 Ops.LINEAR dtypes.void [2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 25, 26, 27, 0, 1, 9, 19, 28, 33, 34, 36, 37, 46, 47, 55, 56, 66, 78, 79, 81, 82, 88, 89, 91, 92, 94, 95, 101, 102, 104, 105, 107, 108, 20, 21, 22, 29, 30, 39, 40, 41, 48, 49, 50, 57, 58, 59, 23, 31, 32, 35, 38, 42, 43, 44, 45, 51, 52, 53, 54, 60, 61, 62, 63, 64, 65, 67, 68, 69, 70, 71, 72, 73, 75, 76, 77, 80, 83, 84, 86, 87, 90, 93, 96, 97, 99, 100, 103, 106, 109, 110, 74, 85, 98, 111, 112, 113, 114]
116 Ops.SOURCE dtypes.void [] "typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef int int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef unsigned int unsigned_int16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_4_16(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<4);\n    int4 val4 = (*((int4*)((((int*)(val3))+alu0))));\n    int alu1 = (alu0+4);\n    int4 val5 = (*((int4*)((((int*)(val3))+alu1))));\n    int alu2 = (alu0+8);\n    int4 val6 = (*((int4*)((((int*)(val3))+alu2))));\n    int alu3 = (alu0+12);\n    int4 val7 = (*((int4*)((((int*)(val3))+alu3))));\n    unsigned_int16 cast0 = __builtin_convertvector((int16){val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3],val6[0],val6[1],val6[2],val6[3],val7[0],val7[1],val7[2],val7[3]}, unsigned_int16);\n    int16 cast1 = __builtin_convertvector((cast0+1u), int16);\n    *((int4*)((((int*)(val0))+alu0))) = ((int4)__builtin_shufflevector(cast1, cast1, 0, 1, 2, 3));\n    *((int4*)((((int*)(val0))+alu1))) = ((int4)__builtin_shufflevector(cast1, cast1, 4, 5, 6, 7));\n    *((int4*)((((int*)(val0))+alu2))) = ((int4)__builtin_shufflevector(cast1, cast1, 8, 9, 10, 11));\n    *((int4*)((((int*)(val0))+alu3))) = ((int4)__builtin_shufflevector(cast1, cast1, 12, 13, 14, 15));\n  }\n}\n"
117 Ops.BINARY dtypes.u8 [] b"typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef int int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef unsigned int unsigned_int16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_4_16(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<4);\n    int4 val4 = (*((int4*)((((int*)(val3))+alu0))));\n    int alu1 = (alu0+4);\n    int4 val5 = (*((int4*)((((int*)(val3))+alu1))));\n    int alu2 = (alu0+8);\n    int4 val6 = (*((int4*)((((int*)(val3))+alu2))));\n    int alu3 = (alu0+12);\n    int4 val7 = (*((int4*)((((int*)(val3))+alu3))));\n    unsigned_int16 cast0 = __builtin_convertvector((int16){val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3],val6[0],val6[1],val6[2],val6[3],val7[0],val7[1],val7[2],val7[3]}, unsigned_int16);\n    int16 cast1 = __builtin_convertvector((cast0+1u), int16);\n    *((int4*)((((int*)(val0))+alu0))) = ((int4)__builtin_shufflevector(cast1, cast1, 0, 1, 2, 3));\n    *((int4*)((((int*)(val0))+alu1))) = ((int4)__builtin_shufflevector(cast1, cast1, 4, 5, 6, 7));\n    *((int4*)((((int*)(val0))+alu2))) = ((int4)__builtin_shufflevector(cast1, cast1, 8, 9, 10, 11));\n    *((int4*)((((int*)(val0))+alu3))) = ((int4)__builtin_shufflevector(cast1, cast1, 12, 13, 14, 15));\n  }\n}\n"
118 Ops.PARAM dtypes.i32 [1] ParamArg(slot=0, dtype=dtypes.i32)
119 Ops.PARAM dtypes.i32 [1] ParamArg(slot=1, dtype=dtypes.i32)
120 Ops.PARAM dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_lo", addrspace=AddrSpace.ALU)
121 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_hi", addrspace=AddrSpace.ALU)
122 Ops.PROGRAM dtypes.void [114, 115, 116, 117] ProgramInfo(global_size=(4, 1, 1), params=(%118, %119, %120, %121), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
123 Ops.CONST dtypes.weakint [] 512
124 Ops.ALLOC dtypes.i8 [123] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
125 Ops.CONST dtypes.weakint [] 256
126 Ops.SHRINK dtypes.i8 [124, 5, 125]
127 Ops.BITCAST dtypes.i32 [126] dtypes.i32
128 Ops.PARAM dtypes.i32 [1] ParamArg(slot=0, dtype=dtypes.i32, device="CPU")
129 Ops.CALL dtypes.void [122, 127, 128] CallInfo()
130 Ops.CONST dtypes.weakint [] 100
131 Ops.CAST dtypes.u32 [130] dtypes.u32
132 Ops.MUL dtypes.u32 [65, 131]
133 Ops.CAST dtypes.i32 [132] dtypes.i32
134 Ops.INDEX dtypes.i32 [133, 6]
135 Ops.INDEX dtypes.i32 [133, 25]
136 Ops.INDEX dtypes.i32 [133, 34]
137 Ops.INDEX dtypes.i32 [133, 37]
138 Ops.STACK dtypes.i32 [134, 135, 136, 137]
139 Ops.STORE dtypes.void [23, 138]
140 Ops.INDEX dtypes.i32 [133, 12]
141 Ops.INDEX dtypes.i32 [133, 16]
142 Ops.INDEX dtypes.i32 [133, 79]
143 Ops.INDEX dtypes.i32 [133, 82]
144 Ops.STACK dtypes.i32 [140, 141, 142, 143]
145 Ops.STORE dtypes.void [75, 144]
146 Ops.INDEX dtypes.i32 [133, 47]
147 Ops.INDEX dtypes.i32 [133, 89]
148 Ops.INDEX dtypes.i32 [133, 92]
149 Ops.INDEX dtypes.i32 [133, 95]
150 Ops.STACK dtypes.i32 [146, 147, 148, 149]
151 Ops.STORE dtypes.void [86, 150]
152 Ops.INDEX dtypes.i32 [133, 56]
153 Ops.INDEX dtypes.i32 [133, 102]
154 Ops.INDEX dtypes.i32 [133, 105]
155 Ops.INDEX dtypes.i32 [133, 108]
156 Ops.STACK dtypes.i32 [152, 153, 154, 155]
157 Ops.STORE dtypes.void [99, 156]
158 Ops.AFTER dtypes.void [0, 139, 145, 151, 157]
159 Ops.END dtypes.void [158, 20]
160 Ops.SINK dtypes.void [159] KernelInfo(name="E_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=64, lds=512, mem=512), optimized=True, split=(4, 2, 3))
161 Ops.LINEAR dtypes.void [2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 25, 26, 27, 0, 1, 9, 19, 28, 33, 34, 36, 37, 46, 47, 55, 56, 130, 131, 78, 79, 81, 82, 88, 89, 91, 92, 94, 95, 101, 102, 104, 105, 107, 108, 20, 21, 22, 29, 30, 39, 40, 41, 48, 49, 50, 57, 58, 59, 23, 31, 32, 35, 38, 42, 43, 44, 45, 51, 52, 53, 54, 60, 61, 62, 63, 64, 65, 132, 133, 134, 135, 136, 137, 138, 75, 140, 141, 142, 143, 144, 86, 146, 147, 148, 149, 150, 99, 152, 153, 154, 155, 156, 139, 145, 151, 157, 158, 159, 160]
162 Ops.SOURCE dtypes.void [] "typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef int int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef unsigned int unsigned_int16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_4_16(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<4);\n    int4 val4 = (*((int4*)((((int*)(val3))+alu0))));\n    int alu1 = (alu0+4);\n    int4 val5 = (*((int4*)((((int*)(val3))+alu1))));\n    int alu2 = (alu0+8);\n    int4 val6 = (*((int4*)((((int*)(val3))+alu2))));\n    int alu3 = (alu0+12);\n    int4 val7 = (*((int4*)((((int*)(val3))+alu3))));\n    unsigned_int16 cast0 = __builtin_convertvector((int16){val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3],val6[0],val6[1],val6[2],val6[3],val7[0],val7[1],val7[2],val7[3]}, unsigned_int16);\n    int16 cast1 = __builtin_convertvector((cast0*100u), int16);\n    *((int4*)((((int*)(val0))+alu0))) = ((int4)__builtin_shufflevector(cast1, cast1, 0, 1, 2, 3));\n    *((int4*)((((int*)(val0))+alu1))) = ((int4)__builtin_shufflevector(cast1, cast1, 4, 5, 6, 7));\n    *((int4*)((((int*)(val0))+alu2))) = ((int4)__builtin_shufflevector(cast1, cast1, 8, 9, 10, 11));\n    *((int4*)((((int*)(val0))+alu3))) = ((int4)__builtin_shufflevector(cast1, cast1, 12, 13, 14, 15));\n  }\n}\n"
163 Ops.BINARY dtypes.u8 [] b"typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef int int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef unsigned int unsigned_int16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_4_16(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<4);\n    int4 val4 = (*((int4*)((((int*)(val3))+alu0))));\n    int alu1 = (alu0+4);\n    int4 val5 = (*((int4*)((((int*)(val3))+alu1))));\n    int alu2 = (alu0+8);\n    int4 val6 = (*((int4*)((((int*)(val3))+alu2))));\n    int alu3 = (alu0+12);\n    int4 val7 = (*((int4*)((((int*)(val3))+alu3))));\n    unsigned_int16 cast0 = __builtin_convertvector((int16){val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3],val6[0],val6[1],val6[2],val6[3],val7[0],val7[1],val7[2],val7[3]}, unsigned_int16);\n    int16 cast1 = __builtin_convertvector((cast0*100u), int16);\n    *((int4*)((((int*)(val0))+alu0))) = ((int4)__builtin_shufflevector(cast1, cast1, 0, 1, 2, 3));\n    *((int4*)((((int*)(val0))+alu1))) = ((int4)__builtin_shufflevector(cast1, cast1, 4, 5, 6, 7));\n    *((int4*)((((int*)(val0))+alu2))) = ((int4)__builtin_shufflevector(cast1, cast1, 8, 9, 10, 11));\n    *((int4*)((((int*)(val0))+alu3))) = ((int4)__builtin_shufflevector(cast1, cast1, 12, 13, 14, 15));\n  }\n}\n"
164 Ops.PROGRAM dtypes.void [160, 161, 162, 163] ProgramInfo(global_size=(4, 1, 1), params=(%118, %119, %120, %121), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
165 Ops.SHRINK dtypes.i8 [124, 125, 125]
166 Ops.BITCAST dtypes.i32 [165] dtypes.i32
167 Ops.CALL dtypes.void [164, 166, 128] CallInfo()
168 Ops.CONST dtypes.weakint [] 63
169 Ops.CONST dtypes.weakint [] 40
170 Ops.PARAM dtypes.u8 [169] ParamArg(slot=0, dtype=dtypes.u8, name="args")
171 Ops.BITCAST dtypes.u64 [170] dtypes.u64
172 Ops.INDEX dtypes.u64 [171, 6]
173 Ops.LOAD dtypes.u64 [172]
174 Ops.REFPARAM dtypes.u32 [168, 173] ParamArg(slot=0, dtype=dtypes.u32)
175 Ops.BITCAST dtypes.i32 [170] dtypes.i32
176 Ops.INDEX dtypes.i32 [175, 79]
177 Ops.LOAD dtypes.i32 [176]
178 Ops.INDEX dtypes.i32 [175, 82]
179 Ops.LOAD dtypes.i32 [178]
180 Ops.SUB dtypes.i32 [179, 177]
181 Ops.RANGE dtypes.i32 [180] (AxisType.WEAK, 0)
182 Ops.ADD dtypes.i32 [177, 181]
183 Ops.INDEX dtypes.u32 [174, 182]
184 Ops.INDEX dtypes.u64 [171, 25]
185 Ops.LOAD dtypes.u64 [184]
186 Ops.REFPARAM dtypes.u32 [168, 185] ParamArg(slot=1, dtype=dtypes.u32)
187 Ops.INDEX dtypes.u32 [186, 182]
188 Ops.LOAD dtypes.u32 [187]
189 Ops.INDEX dtypes.u64 [171, 34]
190 Ops.LOAD dtypes.u64 [189]
191 Ops.REFPARAM dtypes.i32 [1, 190] ParamArg(slot=2, dtype=dtypes.i32)
192 Ops.ADD dtypes.i32 [182, 25]
193 Ops.INDEX dtypes.i32 [191, 192]
194 Ops.LOAD dtypes.i32 [193]
195 Ops.CAST dtypes.u32 [194] dtypes.u32
196 Ops.ADD dtypes.u32 [188, 195]
197 Ops.STORE dtypes.void [183, 196]
198 Ops.END dtypes.void [197, 181]
199 Ops.SINK dtypes.void [198] KernelInfo(name="E_63", estimates=Estimates(ops=63, lds=756, mem=756), optimized=True, split=(63, 3, 4))
200 Ops.LINEAR dtypes.void [169, 170, 171, 5, 6, 172, 173, 175, 78, 79, 176, 177, 81, 82, 178, 179, 24, 25, 184, 185, 33, 34, 189, 190, 168, 174, 180, 186, 1, 191, 181, 182, 187, 188, 192, 193, 194, 183, 195, 196, 197, 198, 199]
201 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_63(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    unsigned int val5 = (*(((unsigned int*)(val3))+alu0));\n    int val6 = (*(((int*)(val4))+(alu0+1)));\n    *(((unsigned int*)(val0))+alu0) = (val5+((unsigned int)(val6)));\n  }\n}\n"
202 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_63(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    unsigned int val5 = (*(((unsigned int*)(val3))+alu0));\n    int val6 = (*(((int*)(val4))+(alu0+1)));\n    *(((unsigned int*)(val0))+alu0) = (val5+((unsigned int)(val6)));\n  }\n}\n"
203 Ops.PARAM dtypes.u32 [168] ParamArg(slot=0, dtype=dtypes.u32)
204 Ops.PARAM dtypes.u32 [168] ParamArg(slot=1, dtype=dtypes.u32)
205 Ops.PARAM dtypes.i32 [1] ParamArg(slot=2, dtype=dtypes.i32)
206 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 63), name="block_lo", addrspace=AddrSpace.ALU)
207 Ops.PARAM dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 63), name="block_hi", addrspace=AddrSpace.ALU)
208 Ops.PROGRAM dtypes.void [199, 200, 201, 202] ProgramInfo(global_size=(63, 1, 1), params=(%203, %204, %205, %206, %207), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", arch="x86_64,x86-64"))
209 Ops.EXTERN dtypes.u32 [168] ParamArg(slot=1, dtype=dtypes.u32, device="CPU")
210 Ops.SHRINK dtypes.i32 [127, 24, 168]
211 Ops.BITCAST dtypes.u32 [210] dtypes.u32
212 Ops.CALL dtypes.void [208, 209, 211, 166] CallInfo()
213 Ops.LINEAR dtypes.void [129, 167, 212]

