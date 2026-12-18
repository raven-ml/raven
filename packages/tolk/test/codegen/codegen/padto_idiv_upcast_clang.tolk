# tolk D80 D141 D151 D502 golden=20a22be5ad48ab14f3d82f9583cb269a
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 10
2 Ops.PARAM dtypes.i32 [1] ParamArg(slot=0, dtype=dtypes.i32)
3 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 0)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.CONST dtypes.weakint [] 2
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SHL dtypes.i32 [7, 9]
11 Ops.SHRINK dtypes.i32 [2, 10, 9]
12 Ops.CONST dtypes.weakint [] 30
13 Ops.PARAM dtypes.i32 [12] ParamArg(slot=2, dtype=dtypes.i32)
14 Ops.CONST dtypes.weakint [] 3
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.CMPLT dtypes.bool [7, 15]
17 Ops.CONST dtypes.weakint [] 9
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.WHERE dtypes.i32 [16, 10, 18]
20 Ops.MUL dtypes.i32 [19, 15]
21 Ops.CONST dtypes.weakint [] 1
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.ADD dtypes.i32 [20, 22]
24 Ops.INDEX dtypes.i32 [13, 23]
25 Ops.LOAD dtypes.i32 [24]
26 Ops.ADD dtypes.i32 [10, 22]
27 Ops.WHERE dtypes.i32 [16, 26, 18]
28 Ops.MUL dtypes.i32 [27, 15]
29 Ops.ADD dtypes.i32 [28, 22]
30 Ops.INDEX dtypes.i32 [13, 29]
31 Ops.LOAD dtypes.i32 [30]
32 Ops.CMPLT dtypes.bool [7, 9]
33 Ops.ADD dtypes.i32 [10, 9]
34 Ops.WHERE dtypes.i32 [32, 33, 18]
35 Ops.MUL dtypes.i32 [34, 15]
36 Ops.ADD dtypes.i32 [35, 22]
37 Ops.INDEX dtypes.i32 [13, 36]
38 Ops.LOAD dtypes.i32 [37]
39 Ops.ADD dtypes.i32 [10, 15]
40 Ops.WHERE dtypes.i32 [32, 39, 18]
41 Ops.MUL dtypes.i32 [40, 15]
42 Ops.ADD dtypes.i32 [41, 22]
43 Ops.INDEX dtypes.i32 [13, 42]
44 Ops.LOAD dtypes.i32 [43]
45 Ops.STACK dtypes.i32 [25, 31, 38, 44]
46 Ops.CONST dtypes.weakint [] 0
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.STACK dtypes.i32 [47, 47, 47, 47]
49 Ops.CMPEQ dtypes.bool [45, 48]
50 Ops.PARAM dtypes.i32 [1] ParamArg(slot=1, dtype=dtypes.i32)
51 Ops.INDEX dtypes.i32 [50, 19]
52 Ops.LOAD dtypes.i32 [51]
53 Ops.INDEX dtypes.i32 [50, 27]
54 Ops.LOAD dtypes.i32 [53]
55 Ops.INDEX dtypes.i32 [50, 34]
56 Ops.LOAD dtypes.i32 [55]
57 Ops.INDEX dtypes.i32 [50, 40]
58 Ops.LOAD dtypes.i32 [57]
59 Ops.STACK dtypes.i32 [52, 54, 56, 58]
60 Ops.CMPLT dtypes.bool [59, 47]
61 Ops.STACK dtypes.i32 [22, 22, 22, 22]
62 Ops.WHERE dtypes.i32 [49, 61, 45]
63 Ops.CMPLT dtypes.bool [62, 47]
64 Ops.CMPNE dtypes.bool [60, 63]
65 Ops.CAST dtypes.u32 [59] dtypes.u32
66 Ops.NEG dtypes.u32 [65]
67 Ops.WHERE dtypes.u32 [60, 66, 65]
68 Ops.CAST dtypes.u32 [62] dtypes.u32
69 Ops.NEG dtypes.u32 [68]
70 Ops.WHERE dtypes.u32 [63, 69, 68]
71 Ops.TRUNCDIV dtypes.u32 [67, 70]
72 Ops.NEG dtypes.u32 [71]
73 Ops.WHERE dtypes.u32 [64, 72, 71]
74 Ops.CAST dtypes.i32 [73] dtypes.i32
75 Ops.WHERE dtypes.i32 [49, 48, 74]
76 Ops.INDEX dtypes.i32 [75, 47]
77 Ops.INDEX dtypes.i32 [75, 22]
78 Ops.STACK dtypes.i32 [76, 77]
79 Ops.STORE dtypes.void [11, 78, 16]
80 Ops.SHRINK dtypes.i32 [2, 33, 9]
81 Ops.INDEX dtypes.i32 [75, 9]
82 Ops.INDEX dtypes.i32 [75, 15]
83 Ops.STACK dtypes.i32 [81, 82]
84 Ops.STORE dtypes.void [80, 83, 32]
85 Ops.AFTER dtypes.void [0, 79, 84]
86 Ops.END dtypes.void [85, 6]
87 Ops.SINK dtypes.void [86] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), optimized=True, split=(4, 3, 4))
88 Ops.CONST dtypes.weakint [] 40
89 Ops.PARAM dtypes.u8 [88] ParamArg(slot=0, dtype=dtypes.u8, name="args")
90 Ops.BITCAST dtypes.u64 [89] dtypes.u64
91 Ops.INDEX dtypes.u64 [90, 47]
92 Ops.LOAD dtypes.u64 [91]
93 Ops.REFPARAM dtypes.i32 [1, 92] ParamArg(slot=0, dtype=dtypes.i32)
94 Ops.BITCAST dtypes.i32 [89] dtypes.i32
95 Ops.CONST dtypes.weakint [] 6
96 Ops.CAST dtypes.i32 [95] dtypes.i32
97 Ops.INDEX dtypes.i32 [94, 96]
98 Ops.LOAD dtypes.i32 [97]
99 Ops.CONST dtypes.weakint [] 7
100 Ops.CAST dtypes.i32 [99] dtypes.i32
101 Ops.INDEX dtypes.i32 [94, 100]
102 Ops.LOAD dtypes.i32 [101]
103 Ops.SUB dtypes.i32 [102, 98]
104 Ops.RANGE dtypes.i32 [103] (AxisType.WEAK, 0)
105 Ops.ADD dtypes.i32 [98, 104]
106 Ops.SHL dtypes.i32 [105, 9]
107 Ops.SHRINK dtypes.i32 [93, 106, 9]
108 Ops.INDEX dtypes.u64 [90, 9]
109 Ops.LOAD dtypes.u64 [108]
110 Ops.REFPARAM dtypes.i32 [12, 109] ParamArg(slot=2, dtype=dtypes.i32)
111 Ops.CMPLT dtypes.bool [105, 15]
112 Ops.WHERE dtypes.i32 [111, 106, 18]
113 Ops.MUL dtypes.i32 [112, 15]
114 Ops.ADD dtypes.i32 [113, 22]
115 Ops.INDEX dtypes.i32 [110, 114]
116 Ops.LOAD dtypes.i32 [115]
117 Ops.ADD dtypes.i32 [106, 22]
118 Ops.WHERE dtypes.i32 [111, 117, 18]
119 Ops.MUL dtypes.i32 [118, 15]
120 Ops.ADD dtypes.i32 [119, 22]
121 Ops.INDEX dtypes.i32 [110, 120]
122 Ops.LOAD dtypes.i32 [121]
123 Ops.CMPLT dtypes.bool [105, 9]
124 Ops.ADD dtypes.i32 [106, 9]
125 Ops.WHERE dtypes.i32 [123, 124, 18]
126 Ops.MUL dtypes.i32 [125, 15]
127 Ops.ADD dtypes.i32 [126, 22]
128 Ops.INDEX dtypes.i32 [110, 127]
129 Ops.LOAD dtypes.i32 [128]
130 Ops.ADD dtypes.i32 [106, 15]
131 Ops.WHERE dtypes.i32 [123, 130, 18]
132 Ops.MUL dtypes.i32 [131, 15]
133 Ops.ADD dtypes.i32 [132, 22]
134 Ops.INDEX dtypes.i32 [110, 133]
135 Ops.LOAD dtypes.i32 [134]
136 Ops.STACK dtypes.i32 [116, 122, 129, 135]
137 Ops.CMPEQ dtypes.bool [136, 48]
138 Ops.INDEX dtypes.u64 [90, 22]
139 Ops.LOAD dtypes.u64 [138]
140 Ops.REFPARAM dtypes.i32 [1, 139] ParamArg(slot=1, dtype=dtypes.i32)
141 Ops.INDEX dtypes.i32 [140, 112]
142 Ops.LOAD dtypes.i32 [141]
143 Ops.INDEX dtypes.i32 [140, 118]
144 Ops.LOAD dtypes.i32 [143]
145 Ops.INDEX dtypes.i32 [140, 125]
146 Ops.LOAD dtypes.i32 [145]
147 Ops.INDEX dtypes.i32 [140, 131]
148 Ops.LOAD dtypes.i32 [147]
149 Ops.STACK dtypes.i32 [142, 144, 146, 148]
150 Ops.CMPLT dtypes.bool [149, 47]
151 Ops.WHERE dtypes.i32 [137, 61, 136]
152 Ops.CMPLT dtypes.bool [151, 47]
153 Ops.CMPNE dtypes.bool [150, 152]
154 Ops.CAST dtypes.u32 [149] dtypes.u32
155 Ops.NEG dtypes.u32 [154]
156 Ops.WHERE dtypes.u32 [150, 155, 154]
157 Ops.CAST dtypes.u32 [151] dtypes.u32
158 Ops.NEG dtypes.u32 [157]
159 Ops.WHERE dtypes.u32 [152, 158, 157]
160 Ops.TRUNCDIV dtypes.u32 [156, 159]
161 Ops.NEG dtypes.u32 [160]
162 Ops.WHERE dtypes.u32 [153, 161, 160]
163 Ops.CAST dtypes.i32 [162] dtypes.i32
164 Ops.WHERE dtypes.i32 [137, 48, 163]
165 Ops.INDEX dtypes.i32 [164, 47]
166 Ops.INDEX dtypes.i32 [164, 22]
167 Ops.STACK dtypes.i32 [165, 166]
168 Ops.STORE dtypes.void [107, 167]
169 Ops.SHRINK dtypes.i32 [93, 124, 9]
170 Ops.INDEX dtypes.i32 [164, 9]
171 Ops.INDEX dtypes.i32 [164, 15]
172 Ops.STACK dtypes.i32 [170, 171]
173 Ops.STORE dtypes.void [169, 172]
174 Ops.AFTER dtypes.void [0, 168, 173]
175 Ops.END dtypes.void [174, 104]
176 Ops.SINK dtypes.void [175] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=208, lds=192, mem=144), optimized=True, split=(4, 3, 4))
177 Ops.IF dtypes.void [111, 107]
178 Ops.ENDIF dtypes.void [177]
179 Ops.IF dtypes.void [123, 169]
180 Ops.ENDIF dtypes.void [179]
181 Ops.LINEAR dtypes.void [88, 89, 90, 46, 47, 91, 92, 94, 95, 96, 97, 98, 99, 100, 101, 102, 8, 9, 108, 109, 21, 22, 138, 139, 0, 1, 93, 103, 12, 110, 14, 15, 17, 18, 48, 140, 61, 104, 105, 106, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 141, 142, 143, 144, 145, 146, 147, 148, 107, 136, 137, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 169, 170, 171, 172, 177, 168, 178, 179, 173, 180, 174, 175, 176]
182 Ops.SOURCE dtypes.void [] "typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef unsigned int unsigned_int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef int int2 __attribute__((aligned(4),ext_vector_type(2)));\n__attribute__((min_vector_width(512))) void E_4_4(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+2));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+1));\n  int4 cast0 = (int4){0,0,0,0};\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    int alu1 = (alu0<<2);\n    _Bool alu2 = (alu0<3);\n    int alu3 = (alu2?alu1:9);\n    int val5 = (*(((int*)(val3))+((alu3*3)+1)));\n    int alu4 = (alu2?(alu1+1):9);\n    int val6 = (*(((int*)(val3))+((alu4*3)+1)));\n    _Bool alu5 = (alu0<2);\n    int alu6 = (alu1+2);\n    int alu7 = (alu5?alu6:9);\n    int val7 = (*(((int*)(val3))+((alu7*3)+1)));\n    int alu8 = (alu5?(alu1+3):9);\n    int val8 = (*(((int*)(val3))+((alu8*3)+1)));\n    int val9 = (*(((int*)(val4))+alu3));\n    int val10 = (*(((int*)(val4))+alu4));\n    int val11 = (*(((int*)(val4))+alu7));\n    int val12 = (*(((int*)(val4))+alu8));\n    int4 cast1 = (int4){val5,val6,val7,val8};\n    int4 alu9 = (cast1==cast0);\n    int4 cast2 = (int4){val9,val10,val11,val12};\n    int4 alu10 = (cast2<0);\n    int4 alu11 = (alu9?(int4){1,1,1,1}:cast1);\n    int4 alu12 = (alu11<0);\n    unsigned_int4 cast3 = __builtin_convertvector(cast2, unsigned_int4);\n    unsigned_int4 alu13 = (alu10?(-cast3):cast3);\n    unsigned_int4 cast4 = __builtin_convertvector(alu11, unsigned_int4);\n    unsigned_int4 alu14 = (alu12?(-cast4):cast4);\n    unsigned_int4 alu15 = (alu13/alu14);\n    unsigned_int4 alu16 = ((alu10^alu12)?(-alu15):alu15);\n    int4 cast5 = __builtin_convertvector(alu16, int4);\n    int4 alu17 = (alu9?cast0:cast5);\n    if (alu2) {\n      *((int2*)((((int*)(val0))+alu1))) = ((int2)__builtin_shufflevector(alu17, alu17, 0, 1));\n    }\n    if (alu5) {\n      *((int2*)((((int*)(val0))+alu6))) = ((int2)__builtin_shufflevector(alu17, alu17, 2, 3));\n    }\n  }\n}\n"
183 Ops.PROGRAM dtypes.void [176, 181, 182] ProgramInfo(global_size=(4, 1, 1), params=(%2, %50, %13, %3, %4), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
184 Ops.SINK dtypes.void [87, 183]

