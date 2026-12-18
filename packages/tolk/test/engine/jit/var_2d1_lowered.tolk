# tolk D25 D80 D141 D151 golden=4532367e3e27672f4a58a34c0857e9ea
0 Ops.CONST dtypes.weakint [] 10
1 Ops.CONST dtypes.weakint [] 48
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.f32 [0, 7] ParamArg(slot=0, dtype=dtypes.f32)
9 Ops.BITCAST dtypes.i32 [2] dtypes.i32
10 Ops.CONST dtypes.weakint [] 6
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.INDEX dtypes.i32 [9, 11]
13 Ops.LOAD dtypes.i32 [12]
14 Ops.CONST dtypes.weakint [] 7
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.INDEX dtypes.i32 [9, 15]
17 Ops.LOAD dtypes.i32 [16]
18 Ops.SUB dtypes.i32 [17, 13]
19 Ops.RANGE dtypes.i32 [18] (AxisType.WEAK, 1)
20 Ops.ADD dtypes.i32 [13, 19]
21 Ops.INDEX dtypes.f32 [8, 20]
22 Ops.CONST dtypes.weakint [] 1
23 Ops.BUFFER dtypes.f32 [22] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
24 Ops.AFTER dtypes.f32 [23, 20]
25 Ops.INDEX dtypes.f32 [24, 5]
26 Ops.CONST dtypes.weakfloat [] 0.0
27 Ops.CAST dtypes.f32 [26] dtypes.f32
28 Ops.STORE dtypes.void [25, 27]
29 Ops.CONST dtypes.weakint [] 4
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.INDEX dtypes.i32 [9, 30]
32 Ops.LOAD dtypes.i32 [31]
33 Ops.AFTER dtypes.i32 [32, 19]
34 Ops.RANGE dtypes.i32 [33] (AxisType.WEAK, 0)
35 Ops.AFTER dtypes.f32 [23, 28, 34]
36 Ops.INDEX dtypes.f32 [35, 5]
37 Ops.LOAD dtypes.f32 [36]
38 Ops.CONST dtypes.weakint [] 100
39 Ops.CAST dtypes.i32 [22] dtypes.i32
40 Ops.INDEX dtypes.u64 [3, 39]
41 Ops.LOAD dtypes.u64 [40]
42 Ops.REFPARAM dtypes.f32 [38, 41] ParamArg(slot=2, dtype=dtypes.f32)
43 Ops.CAST dtypes.i32 [0] dtypes.i32
44 Ops.MUL dtypes.i32 [20, 43]
45 Ops.ADD dtypes.i32 [44, 34]
46 Ops.INDEX dtypes.f32 [42, 45]
47 Ops.LOAD dtypes.f32 [46]
48 Ops.ADD dtypes.f32 [37, 47]
49 Ops.STORE dtypes.void [36, 48]
50 Ops.END dtypes.void [49, 34]
51 Ops.AFTER dtypes.f32 [23, 50]
52 Ops.INDEX dtypes.f32 [51, 5]
53 Ops.LOAD dtypes.f32 [52]
54 Ops.CONST dtypes.weakfloat [] 1.0
55 Ops.CAST dtypes.f32 [54] dtypes.f32
56 Ops.CONST dtypes.weakint [] 5
57 Ops.CAST dtypes.i32 [56] dtypes.i32
58 Ops.INDEX dtypes.i32 [9, 57]
59 Ops.LOAD dtypes.i32 [58]
60 Ops.CAST dtypes.f32 [59] dtypes.f32
61 Ops.FDIV dtypes.f32 [55, 60]
62 Ops.MUL dtypes.f32 [53, 61]
63 Ops.NEG dtypes.f32 [62]
64 Ops.STORE dtypes.void [21, 63]
65 Ops.END dtypes.void [64, 19]
66 Ops.STACK dtypes.void []
67 Ops.PARAM dtypes.i32 [66] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
68 Ops.SUB dtypes.i32 [67, 4]
69 Ops.PARAM dtypes.i32 [66] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
70 Ops.MUL dtypes.i32 [68, 69]
71 Ops.CONST dtypes.weakint [] 2
72 Ops.MUL dtypes.i32 [68, 71]
73 Ops.ADD dtypes.i32 [70, 72]
74 Ops.ADD dtypes.i32 [73, 22]
75 Ops.MUL dtypes.i32 [29, 70]
76 Ops.MUL dtypes.i32 [29, 68]
77 Ops.ADD dtypes.i32 [75, 76]
78 Ops.SINK dtypes.void [65] KernelInfo(name="r_p1_p3", estimates=Estimates(ops=%74, lds=%77, mem=%77), optimized=True, split=(%67, 5, 6))
79 Ops.LINEAR dtypes.void [1, 2, 22, 23, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 29, 30, 31, 32, 39, 40, 41, 56, 57, 58, 59, 0, 8, 18, 26, 27, 38, 42, 43, 54, 55, 60, 61, 19, 20, 24, 25, 33, 44, 28, 34, 35, 36, 37, 45, 46, 47, 48, 49, 50, 51, 52, 53, 21, 62, 63, 64, 65, 78]
80 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void r_p1_p3(unsigned char* restrict args_48) {\n  float buf0[1];\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+6));\n  int val2 = (*(((int*)(args_48))+7));\n  int val3 = (*(((int*)(args_48))+4));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+1));\n  int val5 = (*(((int*)(args_48))+5));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    *(buf0+0) = 0.0f;\n    for (int Lidx0 = 0; Lidx0 < val3; Lidx0++) {\n      float val6 = (*(((float*)(val4))+((alu0*10)+Lidx0)));\n      *(buf0+0) = ((*(buf0+0))+val6);\n    }\n    *(((float*)(val0))+alu0) = (-((*(buf0+0))*(1.0f/((float)(val5)))));\n  }\n}\n"
81 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void r_p1_p3(unsigned char* restrict args_48) {\n  float buf0[1];\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+6));\n  int val2 = (*(((int*)(args_48))+7));\n  int val3 = (*(((int*)(args_48))+4));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+1));\n  int val5 = (*(((int*)(args_48))+5));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    *(buf0+0) = 0.0f;\n    for (int Lidx0 = 0; Lidx0 < val3; Lidx0++) {\n      float val6 = (*(((float*)(val4))+((alu0*10)+Lidx0)));\n      *(buf0+0) = ((*(buf0+0))+val6);\n    }\n    *(((float*)(val0))+alu0) = (-((*(buf0+0))*(1.0f/((float)(val5)))));\n  }\n}\n"
82 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
83 Ops.PARAM dtypes.f32 [38] ParamArg(slot=2, dtype=dtypes.f32)
84 Ops.PARAM dtypes.i32 [66] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
85 Ops.PARAM dtypes.i32 [66] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_lo", addrspace=AddrSpace.ALU)
86 Ops.PARAM dtypes.i32 [66] ParamArg(slot=6, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_hi", addrspace=AddrSpace.ALU)
87 Ops.PROGRAM dtypes.void [78, 79, 80, 81] ProgramInfo(global_size=(%67, 1, 1), params=(%82, %83, %69, %84, %85, %86), globals=(0, 2), outs=(0,), ins=(2,), target=Target(device="CPU", arch="x86_64,x86-64"))
88 Ops.CONST dtypes.weakint [] 256
89 Ops.ALLOC dtypes.i8 [88] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
90 Ops.CONST dtypes.weakint [] 40
91 Ops.SHRINK dtypes.i8 [89, 4, 90]
92 Ops.BITCAST dtypes.f32 [91] dtypes.f32
93 Ops.PARAM dtypes.weakint [66] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
94 Ops.PARAM dtypes.f32 [38] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
95 Ops.PARAM dtypes.weakint [66] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="j", addrspace=AddrSpace.ALU)
96 Ops.CALL dtypes.void [87, 92, 93, 94, 95, 95] CallInfo()
97 Ops.CONST dtypes.weakint [] 56
98 Ops.PARAM dtypes.u8 [97] ParamArg(slot=0, dtype=dtypes.u8, name="args")
99 Ops.BITCAST dtypes.u64 [98] dtypes.u64
100 Ops.INDEX dtypes.u64 [99, 5]
101 Ops.LOAD dtypes.u64 [100]
102 Ops.REFPARAM dtypes.f32 [0, 101] ParamArg(slot=0, dtype=dtypes.f32)
103 Ops.BITCAST dtypes.i32 [98] dtypes.i32
104 Ops.CONST dtypes.weakint [] 9
105 Ops.CAST dtypes.i32 [104] dtypes.i32
106 Ops.INDEX dtypes.i32 [103, 105]
107 Ops.LOAD dtypes.i32 [106]
108 Ops.INDEX dtypes.i32 [103, 43]
109 Ops.LOAD dtypes.i32 [108]
110 Ops.SUB dtypes.i32 [109, 107]
111 Ops.RANGE dtypes.i32 [110] (AxisType.WEAK, 1)
112 Ops.ADD dtypes.i32 [107, 111]
113 Ops.INDEX dtypes.f32 [102, 112]
114 Ops.AFTER dtypes.f32 [23, 112]
115 Ops.INDEX dtypes.f32 [114, 5]
116 Ops.STORE dtypes.void [115, 27]
117 Ops.INDEX dtypes.i32 [103, 30]
118 Ops.LOAD dtypes.i32 [117]
119 Ops.AFTER dtypes.i32 [118, 111]
120 Ops.RANGE dtypes.i32 [119] (AxisType.WEAK, 0)
121 Ops.AFTER dtypes.f32 [23, 116, 120]
122 Ops.INDEX dtypes.f32 [121, 5]
123 Ops.INDEX dtypes.u64 [99, 39]
124 Ops.LOAD dtypes.u64 [123]
125 Ops.REFPARAM dtypes.f32 [38, 124] ParamArg(slot=2, dtype=dtypes.f32)
126 Ops.MUL dtypes.i32 [112, 43]
127 Ops.ADD dtypes.i32 [126, 120]
128 Ops.INDEX dtypes.f32 [125, 127]
129 Ops.LOAD dtypes.f32 [128]
130 Ops.CONST dtypes.weakint [] 3
131 Ops.CAST dtypes.i32 [130] dtypes.i32
132 Ops.INDEX dtypes.u64 [99, 131]
133 Ops.LOAD dtypes.u64 [132]
134 Ops.REFPARAM dtypes.f32 [0, 133] ParamArg(slot=4, dtype=dtypes.f32)
135 Ops.INDEX dtypes.f32 [134, 112]
136 Ops.LOAD dtypes.f32 [135]
137 Ops.ADD dtypes.f32 [129, 136]
138 Ops.LOAD dtypes.f32 [122]
139 Ops.MULACC dtypes.f32 [137, 137, 138]
140 Ops.STORE dtypes.void [122, 139]
141 Ops.END dtypes.void [140, 120]
142 Ops.AFTER dtypes.f32 [23, 141]
143 Ops.INDEX dtypes.f32 [142, 5]
144 Ops.LOAD dtypes.f32 [143]
145 Ops.CONST dtypes.weakint [] 8
146 Ops.CAST dtypes.i32 [145] dtypes.i32
147 Ops.INDEX dtypes.i32 [103, 146]
148 Ops.LOAD dtypes.i32 [147]
149 Ops.CONST dtypes.weakint [] -1
150 Ops.CAST dtypes.i32 [149] dtypes.i32
151 Ops.ADD dtypes.i32 [148, 150]
152 Ops.CAST dtypes.f32 [151] dtypes.f32
153 Ops.FDIV dtypes.f32 [55, 152]
154 Ops.MUL dtypes.f32 [144, 153]
155 Ops.STORE dtypes.void [113, 154]
156 Ops.END dtypes.void [155, 111]
157 Ops.MUL dtypes.i32 [70, 130]
158 Ops.ADD dtypes.i32 [157, 68]
159 Ops.ADD dtypes.i32 [158, 71]
160 Ops.MUL dtypes.i32 [68, 145]
161 Ops.ADD dtypes.i32 [75, 160]
162 Ops.SINK dtypes.void [156] KernelInfo(name="r_p1_p3", estimates=Estimates(ops=%159, lds=%161, mem=%161), optimized=True, split=(%67, 6, 7))
163 Ops.LINEAR dtypes.void [97, 98, 22, 23, 99, 4, 5, 100, 101, 103, 104, 105, 106, 107, 0, 43, 108, 109, 29, 30, 117, 118, 39, 123, 124, 130, 131, 132, 133, 145, 146, 147, 148, 102, 110, 26, 27, 38, 125, 134, 54, 55, 149, 150, 151, 152, 153, 111, 112, 135, 136, 114, 115, 119, 126, 116, 120, 127, 128, 129, 121, 122, 138, 137, 139, 140, 141, 142, 143, 144, 113, 154, 155, 156, 162]
164 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void r_p1_p3(unsigned char* restrict args_56) {\n  float buf0[1];\n  unsigned long val0 = (*(((unsigned long*)(args_56))+0));\n  int val1 = (*(((int*)(args_56))+9));\n  int val2 = (*(((int*)(args_56))+10));\n  int val3 = (*(((int*)(args_56))+4));\n  unsigned long val4 = (*(((unsigned long*)(args_56))+1));\n  unsigned long val5 = (*(((unsigned long*)(args_56))+3));\n  int val6 = (*(((int*)(args_56))+8));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    float val7 = (*(((float*)(val5))+alu0));\n    *(buf0+0) = 0.0f;\n    for (int Lidx0 = 0; Lidx0 < val3; Lidx0++) {\n      float val8 = (*(((float*)(val4))+((alu0*10)+Lidx0)));\n      float alu2 = (val8+val7);\n      *(buf0+0) = __builtin_fmaf(alu2,alu2,(*(buf0+0)));\n    }\n    *(((float*)(val0))+alu0) = ((*(buf0+0))*(1.0f/((float)((val6+-1)))));\n  }\n}\n"
165 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void r_p1_p3(unsigned char* restrict args_56) {\n  float buf0[1];\n  unsigned long val0 = (*(((unsigned long*)(args_56))+0));\n  int val1 = (*(((int*)(args_56))+9));\n  int val2 = (*(((int*)(args_56))+10));\n  int val3 = (*(((int*)(args_56))+4));\n  unsigned long val4 = (*(((unsigned long*)(args_56))+1));\n  unsigned long val5 = (*(((unsigned long*)(args_56))+3));\n  int val6 = (*(((int*)(args_56))+8));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    float val7 = (*(((float*)(val5))+alu0));\n    *(buf0+0) = 0.0f;\n    for (int Lidx0 = 0; Lidx0 < val3; Lidx0++) {\n      float val8 = (*(((float*)(val4))+((alu0*10)+Lidx0)));\n      float alu2 = (val8+val7);\n      *(buf0+0) = __builtin_fmaf(alu2,alu2,(*(buf0+0)));\n    }\n    *(((float*)(val0))+alu0) = ((*(buf0+0))*(1.0f/((float)((val6+-1)))));\n  }\n}\n"
166 Ops.PARAM dtypes.f32 [0] ParamArg(slot=4, dtype=dtypes.f32)
167 Ops.PARAM dtypes.i32 [66] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
168 Ops.PARAM dtypes.i32 [66] ParamArg(slot=6, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_lo", addrspace=AddrSpace.ALU)
169 Ops.PARAM dtypes.i32 [66] ParamArg(slot=7, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_hi", addrspace=AddrSpace.ALU)
170 Ops.PROGRAM dtypes.void [162, 163, 164, 165] ProgramInfo(global_size=(%67, 1, 1), params=(%82, %83, %69, %166, %167, %168, %169), globals=(0, 2, 4), outs=(0,), ins=(2, 4), target=Target(device="CPU", arch="x86_64,x86-64"))
171 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
172 Ops.CALL dtypes.void [170, 171, 93, 94, 95, 92, 95] CallInfo()
173 Ops.LINEAR dtypes.void [96, 172]

