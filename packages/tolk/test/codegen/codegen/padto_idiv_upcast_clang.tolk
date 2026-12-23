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
102 Ops.BITCAST dtypes.u64 [101] dtypes.u64
103 Ops.INDEX dtypes.u64 [102, 14]
104 Ops.LOAD dtypes.u64 [103]
105 Ops.REFPARAM dtypes.i32 [1, 104] ParamArg(slot=0, dtype=dtypes.i32)
106 Ops.BITCAST dtypes.i32 [101] dtypes.i32
107 Ops.CONST dtypes.weakint [] 6
108 Ops.CAST dtypes.i32 [107] dtypes.i32
109 Ops.INDEX dtypes.i32 [106, 108]
110 Ops.LOAD dtypes.i32 [109]
111 Ops.CONST dtypes.weakint [] 7
112 Ops.CAST dtypes.i32 [111] dtypes.i32
113 Ops.INDEX dtypes.i32 [106, 112]
114 Ops.LOAD dtypes.i32 [113]
115 Ops.SUB dtypes.i32 [114, 110]
116 Ops.RANGE dtypes.i32 [115] (AxisType.WEAK, 0)
117 Ops.ADD dtypes.i32 [110, 116]
118 Ops.CMPLT dtypes.bool [117, 9]
119 Ops.WHERE dtypes.i32 [118, 12, 14]
120 Ops.AFTER dtypes.i32 [119, 116]
121 Ops.AFTER dtypes.i32 [120, 116]
122 Ops.RANGE dtypes.i32 [121] (AxisType.LOOP, 1)
123 Ops.AFTER dtypes.i32 [105, 122]
124 Ops.SHL dtypes.i32 [117, 21]
125 Ops.SHRINK dtypes.i32 [123, 124, 21]
126 Ops.INDEX dtypes.u64 [102, 21]
127 Ops.LOAD dtypes.u64 [126]
128 Ops.REFPARAM dtypes.i32 [24, 127] ParamArg(slot=2, dtype=dtypes.i32)
129 Ops.WHERE dtypes.i32 [118, 124, 27]
130 Ops.MUL dtypes.i32 [129, 9]
131 Ops.ADD dtypes.i32 [130, 12]
132 Ops.INDEX dtypes.i32 [128, 131]
133 Ops.LOAD dtypes.i32 [132]
134 Ops.ADD dtypes.i32 [124, 12]
135 Ops.WHERE dtypes.i32 [118, 134, 27]
136 Ops.MUL dtypes.i32 [135, 9]
137 Ops.ADD dtypes.i32 [136, 12]
138 Ops.INDEX dtypes.i32 [128, 137]
139 Ops.LOAD dtypes.i32 [138]
140 Ops.CMPLT dtypes.bool [117, 21]
141 Ops.ADD dtypes.i32 [124, 21]
142 Ops.WHERE dtypes.i32 [140, 141, 27]
143 Ops.MUL dtypes.i32 [142, 9]
144 Ops.ADD dtypes.i32 [143, 12]
145 Ops.INDEX dtypes.i32 [128, 144]
146 Ops.LOAD dtypes.i32 [145]
147 Ops.ADD dtypes.i32 [124, 9]
148 Ops.WHERE dtypes.i32 [140, 147, 27]
149 Ops.MUL dtypes.i32 [148, 9]
150 Ops.ADD dtypes.i32 [149, 12]
151 Ops.INDEX dtypes.i32 [128, 150]
152 Ops.LOAD dtypes.i32 [151]
153 Ops.STACK dtypes.i32 [133, 139, 146, 152]
154 Ops.CMPEQ dtypes.bool [153, 53]
155 Ops.INDEX dtypes.u64 [102, 12]
156 Ops.LOAD dtypes.u64 [155]
157 Ops.REFPARAM dtypes.i32 [1, 156] ParamArg(slot=1, dtype=dtypes.i32)
158 Ops.INDEX dtypes.i32 [157, 129]
159 Ops.LOAD dtypes.i32 [158]
160 Ops.INDEX dtypes.i32 [157, 135]
161 Ops.LOAD dtypes.i32 [160]
162 Ops.INDEX dtypes.i32 [157, 142]
163 Ops.LOAD dtypes.i32 [162]
164 Ops.INDEX dtypes.i32 [157, 148]
165 Ops.LOAD dtypes.i32 [164]
166 Ops.STACK dtypes.i32 [159, 161, 163, 165]
167 Ops.CMPLT dtypes.bool [166, 14]
168 Ops.WHERE dtypes.i32 [154, 66, 153]
169 Ops.CMPLT dtypes.bool [168, 14]
170 Ops.CMPNE dtypes.bool [167, 169]
171 Ops.CAST dtypes.u32 [166] dtypes.u32
172 Ops.NEG dtypes.u32 [171]
173 Ops.WHERE dtypes.u32 [167, 172, 171]
174 Ops.CAST dtypes.u32 [168] dtypes.u32
175 Ops.NEG dtypes.u32 [174]
176 Ops.WHERE dtypes.u32 [169, 175, 174]
177 Ops.TRUNCDIV dtypes.u32 [173, 176]
178 Ops.NEG dtypes.u32 [177]
179 Ops.WHERE dtypes.u32 [170, 178, 177]
180 Ops.CAST dtypes.i32 [179] dtypes.i32
181 Ops.WHERE dtypes.i32 [154, 53, 180]
182 Ops.INDEX dtypes.i32 [181, 14]
183 Ops.INDEX dtypes.i32 [181, 12]
184 Ops.STACK dtypes.i32 [182, 183]
185 Ops.STORE dtypes.void [125, 184]
186 Ops.END dtypes.void [185, 122]
187 Ops.WHERE dtypes.i32 [140, 12, 14]
188 Ops.AFTER dtypes.i32 [187, 116]
189 Ops.AFTER dtypes.i32 [188, 186]
190 Ops.RANGE dtypes.i32 [189] (AxisType.LOOP, 2)
191 Ops.AFTER dtypes.i32 [105, 190]
192 Ops.SHRINK dtypes.i32 [191, 141, 21]
193 Ops.INDEX dtypes.i32 [181, 21]
194 Ops.INDEX dtypes.i32 [181, 9]
195 Ops.STACK dtypes.i32 [193, 194]
196 Ops.STORE dtypes.void [192, 195]
197 Ops.END dtypes.void [196, 190]
198 Ops.AFTER dtypes.void [0, 186, 197]
199 Ops.END dtypes.void [198, 116]
200 Ops.SINK dtypes.void [199] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=216, lds=192, mem=144), optimized=True, split=(4, 3, 4))
201 Ops.LINEAR dtypes.void [100, 101, 102, 13, 14, 103, 104, 106, 107, 108, 109, 110, 111, 112, 113, 114, 20, 21, 126, 127, 11, 12, 155, 156, 0, 1, 105, 115, 8, 9, 24, 128, 26, 27, 53, 157, 66, 116, 117, 118, 124, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 158, 159, 160, 161, 162, 163, 164, 165, 119, 120, 121, 153, 154, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 122, 123, 125, 185, 186, 187, 188, 189, 193, 194, 195, 190, 191, 192, 196, 197, 198, 199, 200]
202 Ops.SOURCE dtypes.void [] "typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef unsigned int unsigned_int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef int int2 __attribute__((aligned(4),ext_vector_type(2)));\n__attribute__((min_vector_width(512))) void E_4_4(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+2));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+1));\n  int4 cast0 = (int4){0,0,0,0};\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    _Bool alu1 = (alu0<3);\n    int alu2 = (alu0<<2);\n    int alu3 = (alu1?alu2:9);\n    int val5 = (*(((int*)(val3))+((alu3*3)+1)));\n    int alu4 = (alu1?(alu2+1):9);\n    int val6 = (*(((int*)(val3))+((alu4*3)+1)));\n    _Bool alu5 = (alu0<2);\n    int alu6 = (alu2+2);\n    int alu7 = (alu5?alu6:9);\n    int val7 = (*(((int*)(val3))+((alu7*3)+1)));\n    int alu8 = (alu5?(alu2+3):9);\n    int val8 = (*(((int*)(val3))+((alu8*3)+1)));\n    int val9 = (*(((int*)(val4))+alu3));\n    int val10 = (*(((int*)(val4))+alu4));\n    int val11 = (*(((int*)(val4))+alu7));\n    int val12 = (*(((int*)(val4))+alu8));\n    int alu9 = (alu1?1:0);\n    int4 cast1 = (int4){val5,val6,val7,val8};\n    int4 alu10 = (cast1==cast0);\n    int4 cast2 = (int4){val9,val10,val11,val12};\n    int4 alu11 = (cast2<0);\n    int4 alu12 = (alu10?(int4){1,1,1,1}:cast1);\n    int4 alu13 = (alu12<0);\n    unsigned_int4 cast3 = __builtin_convertvector(cast2, unsigned_int4);\n    unsigned_int4 alu14 = (alu11?(-cast3):cast3);\n    unsigned_int4 cast4 = __builtin_convertvector(alu12, unsigned_int4);\n    unsigned_int4 alu15 = (alu13?(-cast4):cast4);\n    unsigned_int4 alu16 = (alu14/alu15);\n    unsigned_int4 alu17 = ((alu11^alu13)?(-alu16):alu16);\n    int4 cast5 = __builtin_convertvector(alu17, int4);\n    int4 alu18 = (alu10?cast0:cast5);\n    for (int Lidx1 = 0; Lidx1 < alu9; Lidx1++) {\n      *((int2*)((((int*)(val0))+alu2))) = ((int2)__builtin_shufflevector(alu18, alu18, 0, 1));\n    }\n    int alu21 = (alu5?1:0);\n    for (int Lidx2 = 0; Lidx2 < alu21; Lidx2++) {\n      *((int2*)((((int*)(val0))+alu6))) = ((int2)__builtin_shufflevector(alu18, alu18, 2, 3));\n    }\n  }\n}\n"
203 Ops.PROGRAM dtypes.void [200, 201, 202] ProgramInfo(global_size=(4, 1, 1), params=(%2, %55, %25, %3, %4), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
204 Ops.SINK dtypes.void [99, 203]

