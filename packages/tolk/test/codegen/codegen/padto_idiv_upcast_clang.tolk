# tolk D80 D141 D151 D502 D563 golden=20a22be5ad48ab14f3d82f9583cb269a
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 10
2 Ops.PARAM dtypes.i32 [1] ParamArg(slot=0, dtype=dtypes.i32)
3 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 0)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.CONST dtypes.weakint [] 3
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.CMPLT dtypes.bool [7, 9]
11 Ops.CONST dtypes.weakint [] 1
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.CONST dtypes.weakint [] 0
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.WHERE dtypes.i32 [10, 12, 14]
16 Ops.AFTER dtypes.i32 [15, 6]
17 Ops.AFTER dtypes.i32 [16, 6]
18 Ops.RANGE dtypes.i32 [17] (AxisType.LOOP, 1)
19 Ops.AFTER dtypes.i32 [2, 18]
20 Ops.CONST dtypes.weakint [] 2
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.SHL dtypes.i32 [7, 21]
23 Ops.SHRINK dtypes.i32 [19, 22, 21]
24 Ops.CONST dtypes.weakint [] 30
25 Ops.PARAM dtypes.i32 [24] ParamArg(slot=2, dtype=dtypes.i32)
26 Ops.CONST dtypes.weakint [] 9
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.WHERE dtypes.i32 [10, 22, 27]
29 Ops.MUL dtypes.i32 [28, 9]
30 Ops.ADD dtypes.i32 [29, 12]
31 Ops.INDEX dtypes.i32 [25, 30]
32 Ops.LOAD dtypes.i32 [31]
33 Ops.ADD dtypes.i32 [22, 12]
34 Ops.WHERE dtypes.i32 [10, 33, 27]
35 Ops.MUL dtypes.i32 [34, 9]
36 Ops.ADD dtypes.i32 [35, 12]
37 Ops.INDEX dtypes.i32 [25, 36]
38 Ops.LOAD dtypes.i32 [37]
39 Ops.CMPLT dtypes.bool [7, 21]
40 Ops.ADD dtypes.i32 [22, 21]
41 Ops.WHERE dtypes.i32 [39, 40, 27]
42 Ops.MUL dtypes.i32 [41, 9]
43 Ops.ADD dtypes.i32 [42, 12]
44 Ops.INDEX dtypes.i32 [25, 43]
45 Ops.LOAD dtypes.i32 [44]
46 Ops.ADD dtypes.i32 [22, 9]
47 Ops.WHERE dtypes.i32 [39, 46, 27]
48 Ops.MUL dtypes.i32 [47, 9]
49 Ops.ADD dtypes.i32 [48, 12]
50 Ops.INDEX dtypes.i32 [25, 49]
51 Ops.LOAD dtypes.i32 [50]
52 Ops.STACK dtypes.i32 [32, 38, 45, 51]
53 Ops.STACK dtypes.i32 [14, 14, 14, 14]
54 Ops.CMPEQ dtypes.bool [52, 53]
55 Ops.PARAM dtypes.i32 [1] ParamArg(slot=1, dtype=dtypes.i32)
56 Ops.INDEX dtypes.i32 [55, 28]
57 Ops.LOAD dtypes.i32 [56]
58 Ops.INDEX dtypes.i32 [55, 34]
59 Ops.LOAD dtypes.i32 [58]
60 Ops.INDEX dtypes.i32 [55, 41]
61 Ops.LOAD dtypes.i32 [60]
62 Ops.INDEX dtypes.i32 [55, 47]
63 Ops.LOAD dtypes.i32 [62]
64 Ops.STACK dtypes.i32 [57, 59, 61, 63]
65 Ops.CMPLT dtypes.bool [64, 14]
66 Ops.STACK dtypes.i32 [12, 12, 12, 12]
67 Ops.WHERE dtypes.i32 [54, 66, 52]
68 Ops.CMPLT dtypes.bool [67, 14]
69 Ops.CMPNE dtypes.bool [65, 68]
70 Ops.CAST dtypes.u32 [64] dtypes.u32
71 Ops.NEG dtypes.u32 [70]
72 Ops.WHERE dtypes.u32 [65, 71, 70]
73 Ops.CAST dtypes.u32 [67] dtypes.u32
74 Ops.NEG dtypes.u32 [73]
75 Ops.WHERE dtypes.u32 [68, 74, 73]
76 Ops.TRUNCDIV dtypes.u32 [72, 75]
77 Ops.NEG dtypes.u32 [76]
78 Ops.WHERE dtypes.u32 [69, 77, 76]
79 Ops.CAST dtypes.i32 [78] dtypes.i32
80 Ops.WHERE dtypes.i32 [54, 53, 79]
81 Ops.INDEX dtypes.i32 [80, 14]
82 Ops.INDEX dtypes.i32 [80, 12]
83 Ops.STACK dtypes.i32 [81, 82]
84 Ops.STORE dtypes.void [23, 83]
85 Ops.END dtypes.void [84, 18]
86 Ops.WHERE dtypes.i32 [39, 12, 14]
87 Ops.AFTER dtypes.i32 [86, 6]
88 Ops.AFTER dtypes.i32 [87, 85]
89 Ops.RANGE dtypes.i32 [88] (AxisType.LOOP, 2)
90 Ops.AFTER dtypes.i32 [2, 89]
91 Ops.SHRINK dtypes.i32 [90, 40, 21]
92 Ops.INDEX dtypes.i32 [80, 21]
93 Ops.INDEX dtypes.i32 [80, 9]
94 Ops.STACK dtypes.i32 [92, 93]
95 Ops.STORE dtypes.void [91, 94]
96 Ops.END dtypes.void [95, 89]
97 Ops.AFTER dtypes.void [0, 85, 96]
98 Ops.END dtypes.void [97, 6]
99 Ops.SINK dtypes.void [98] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), optimized=True, split=(4, 3, 4))
100 Ops.CONST dtypes.weakint [] 40
101 Ops.PARAM dtypes.u8 [100] ParamArg(slot=0, dtype=dtypes.u8, name="args")
102 Ops.BITCAST dtypes.i32 [101] dtypes.i32
103 Ops.CONST dtypes.weakint [] 6
104 Ops.CAST dtypes.i32 [103] dtypes.i32
105 Ops.INDEX dtypes.i32 [102, 104]
106 Ops.LOAD dtypes.i32 [105]
107 Ops.CONST dtypes.weakint [] 7
108 Ops.CAST dtypes.i32 [107] dtypes.i32
109 Ops.INDEX dtypes.i32 [102, 108]
110 Ops.LOAD dtypes.i32 [109]
111 Ops.SUB dtypes.i32 [110, 106]
112 Ops.RANGE dtypes.i32 [111] (AxisType.WEAK, 0)
113 Ops.ADD dtypes.i32 [106, 112]
114 Ops.CMPLT dtypes.bool [113, 9]
115 Ops.IF dtypes.void [114]
116 Ops.ENDIF dtypes.void [115]
117 Ops.CMPLT dtypes.bool [113, 21]
118 Ops.IF dtypes.void [117]
119 Ops.ENDIF dtypes.void [118]
120 Ops.AFTER dtypes.void [0, 116, 119]
121 Ops.END dtypes.void [120, 112]
122 Ops.SINK dtypes.void [121] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=208, lds=192, mem=144), optimized=True, split=(4, 3, 4))
123 Ops.BITCAST dtypes.u64 [101] dtypes.u64
124 Ops.INDEX dtypes.u64 [123, 14]
125 Ops.LOAD dtypes.u64 [124]
126 Ops.INDEX dtypes.u64 [123, 21]
127 Ops.LOAD dtypes.u64 [126]
128 Ops.INDEX dtypes.u64 [123, 12]
129 Ops.LOAD dtypes.u64 [128]
130 Ops.REFPARAM dtypes.i32 [1, 125] ParamArg(slot=0, dtype=dtypes.i32)
131 Ops.REFPARAM dtypes.i32 [24, 127] ParamArg(slot=2, dtype=dtypes.i32)
132 Ops.REFPARAM dtypes.i32 [1, 129] ParamArg(slot=1, dtype=dtypes.i32)
133 Ops.SHL dtypes.i32 [113, 21]
134 Ops.WHERE dtypes.i32 [114, 133, 27]
135 Ops.MUL dtypes.i32 [134, 9]
136 Ops.ADD dtypes.i32 [135, 12]
137 Ops.INDEX dtypes.i32 [131, 136]
138 Ops.LOAD dtypes.i32 [137]
139 Ops.ADD dtypes.i32 [133, 12]
140 Ops.WHERE dtypes.i32 [114, 139, 27]
141 Ops.MUL dtypes.i32 [140, 9]
142 Ops.ADD dtypes.i32 [141, 12]
143 Ops.INDEX dtypes.i32 [131, 142]
144 Ops.LOAD dtypes.i32 [143]
145 Ops.ADD dtypes.i32 [133, 21]
146 Ops.WHERE dtypes.i32 [117, 145, 27]
147 Ops.MUL dtypes.i32 [146, 9]
148 Ops.ADD dtypes.i32 [147, 12]
149 Ops.INDEX dtypes.i32 [131, 148]
150 Ops.LOAD dtypes.i32 [149]
151 Ops.ADD dtypes.i32 [133, 9]
152 Ops.WHERE dtypes.i32 [117, 151, 27]
153 Ops.MUL dtypes.i32 [152, 9]
154 Ops.ADD dtypes.i32 [153, 12]
155 Ops.INDEX dtypes.i32 [131, 154]
156 Ops.LOAD dtypes.i32 [155]
157 Ops.INDEX dtypes.i32 [132, 134]
158 Ops.LOAD dtypes.i32 [157]
159 Ops.INDEX dtypes.i32 [132, 140]
160 Ops.LOAD dtypes.i32 [159]
161 Ops.INDEX dtypes.i32 [132, 146]
162 Ops.LOAD dtypes.i32 [161]
163 Ops.INDEX dtypes.i32 [132, 152]
164 Ops.LOAD dtypes.i32 [163]
165 Ops.STACK dtypes.i32 [138, 144, 150, 156]
166 Ops.CMPEQ dtypes.bool [165, 53]
167 Ops.STACK dtypes.i32 [158, 160, 162, 164]
168 Ops.CMPLT dtypes.bool [167, 14]
169 Ops.WHERE dtypes.i32 [166, 66, 165]
170 Ops.CMPLT dtypes.bool [169, 14]
171 Ops.CMPNE dtypes.bool [168, 170]
172 Ops.CAST dtypes.u32 [167] dtypes.u32
173 Ops.NEG dtypes.u32 [172]
174 Ops.WHERE dtypes.u32 [168, 173, 172]
175 Ops.CAST dtypes.u32 [169] dtypes.u32
176 Ops.NEG dtypes.u32 [175]
177 Ops.WHERE dtypes.u32 [170, 176, 175]
178 Ops.TRUNCDIV dtypes.u32 [174, 177]
179 Ops.NEG dtypes.u32 [178]
180 Ops.WHERE dtypes.u32 [171, 179, 178]
181 Ops.CAST dtypes.i32 [180] dtypes.i32
182 Ops.WHERE dtypes.i32 [166, 53, 181]
183 Ops.INDEX dtypes.i32 [182, 14]
184 Ops.INDEX dtypes.i32 [182, 12]
185 Ops.STACK dtypes.i32 [183, 184]
186 Ops.AFTER dtypes.i32 [14, 115]
187 Ops.AFTER dtypes.i32 [130, 186]
188 Ops.SHRINK dtypes.i32 [187, 133, 21]
189 Ops.STORE dtypes.void [188, 185]
190 Ops.INDEX dtypes.i32 [182, 21]
191 Ops.INDEX dtypes.i32 [182, 9]
192 Ops.STACK dtypes.i32 [190, 191]
193 Ops.AFTER dtypes.i32 [14, 118]
194 Ops.AFTER dtypes.i32 [130, 193]
195 Ops.SHRINK dtypes.i32 [194, 145, 21]
196 Ops.STORE dtypes.void [195, 192]
197 Ops.LINEAR dtypes.void [100, 101, 123, 13, 14, 124, 125, 102, 103, 104, 105, 106, 107, 108, 109, 110, 20, 21, 126, 127, 11, 12, 128, 129, 0, 1, 130, 111, 8, 9, 24, 131, 26, 27, 53, 132, 66, 112, 113, 114, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 117, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 13, 14, 115, 186, 187, 188, 189, 116, 190, 191, 192, 13, 14, 118, 193, 194, 195, 196, 119, 120, 121, 122]
198 Ops.SOURCE dtypes.void [] "typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef unsigned int unsigned_int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef int int2 __attribute__((aligned(4),ext_vector_type(2)));\n__attribute__((min_vector_width(512))) void E_4_4(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+2));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+1));\n  int4 cast0 = (int4){0,0,0,0};\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    _Bool alu1 = (alu0<3);\n    int alu2 = (alu0<<2);\n    int alu3 = (alu1?alu2:9);\n    int val5 = (*(((int*)(val3))+((alu3*3)+1)));\n    int alu4 = (alu1?(alu2+1):9);\n    int val6 = (*(((int*)(val3))+((alu4*3)+1)));\n    _Bool alu5 = (alu0<2);\n    int alu6 = (alu2+2);\n    int alu7 = (alu5?alu6:9);\n    int val7 = (*(((int*)(val3))+((alu7*3)+1)));\n    int alu8 = (alu5?(alu2+3):9);\n    int val8 = (*(((int*)(val3))+((alu8*3)+1)));\n    int val9 = (*(((int*)(val4))+alu3));\n    int val10 = (*(((int*)(val4))+alu4));\n    int val11 = (*(((int*)(val4))+alu7));\n    int val12 = (*(((int*)(val4))+alu8));\n    int4 cast1 = (int4){val5,val6,val7,val8};\n    int4 alu9 = (cast1==cast0);\n    int4 cast2 = (int4){val9,val10,val11,val12};\n    int4 alu10 = (cast2<0);\n    int4 alu11 = (alu9?(int4){1,1,1,1}:cast1);\n    int4 alu12 = (alu11<0);\n    unsigned_int4 cast3 = __builtin_convertvector(cast2, unsigned_int4);\n    unsigned_int4 alu13 = (alu10?(-cast3):cast3);\n    unsigned_int4 cast4 = __builtin_convertvector(alu11, unsigned_int4);\n    unsigned_int4 alu14 = (alu12?(-cast4):cast4);\n    unsigned_int4 alu15 = (alu13/alu14);\n    unsigned_int4 alu16 = ((alu10^alu12)?(-alu15):alu15);\n    int4 cast5 = __builtin_convertvector(alu16, int4);\n    int4 alu17 = (alu9?cast0:cast5);\n    if (alu1) {\n      *((int2*)((((int*)(val0))+alu2))) = ((int2)__builtin_shufflevector(alu17, alu17, 0, 1));\n    }\n    if (alu5) {\n      *((int2*)((((int*)(val0))+alu6))) = ((int2)__builtin_shufflevector(alu17, alu17, 2, 3));\n    }\n  }\n}\n"
199 Ops.PROGRAM dtypes.void [122, 197, 198] ProgramInfo(global_size=(4, 1, 1), params=(%2, %55, %25, %3, %4), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
200 Ops.SINK dtypes.void [99, 199]

