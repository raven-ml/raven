# tolk D41 D80 D141 D151 golden=3fbaf51739ae4240064210efe3dd1b16
0 Ops.CONST dtypes.weakint [] 5
1 Ops.CONST dtypes.weakint [] 32
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.i32 [0, 7] ParamArg(slot=0, dtype=dtypes.i32)
9 Ops.BITCAST dtypes.i32 [2] dtypes.i32
10 Ops.CONST dtypes.weakint [] 4
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.INDEX dtypes.i32 [9, 11]
13 Ops.LOAD dtypes.i32 [12]
14 Ops.CAST dtypes.i32 [0] dtypes.i32
15 Ops.INDEX dtypes.i32 [9, 14]
16 Ops.LOAD dtypes.i32 [15]
17 Ops.SUB dtypes.i32 [16, 13]
18 Ops.RANGE dtypes.i32 [17] (AxisType.WEAK, 0)
19 Ops.ADD dtypes.i32 [13, 18]
20 Ops.INDEX dtypes.i32 [8, 19]
21 Ops.CONST dtypes.weakint [] 1
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.INDEX dtypes.u64 [3, 22]
24 Ops.LOAD dtypes.u64 [23]
25 Ops.REFPARAM dtypes.i32 [0, 24] ParamArg(slot=1, dtype=dtypes.i32)
26 Ops.INDEX dtypes.i32 [25, 19]
27 Ops.LOAD dtypes.i32 [26]
28 Ops.CAST dtypes.u32 [27] dtypes.u32
29 Ops.CAST dtypes.u32 [21] dtypes.u32
30 Ops.SHL dtypes.u32 [28, 29]
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.STORE dtypes.void [20, 31]
33 Ops.END dtypes.void [32, 18]
34 Ops.SINK dtypes.void [33] KernelInfo(name="E_5", estimates=Estimates(ops=5, lds=40, mem=40), optimized=True, split=(5, 2, 3))
35 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 0, 14, 15, 16, 21, 22, 23, 24, 8, 17, 25, 29, 18, 19, 26, 27, 20, 28, 30, 31, 32, 33, 34]
36 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_5(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    int val4 = (*(((int*)(val3))+alu0));\n    *(((int*)(val0))+alu0) = ((int)((((unsigned int)(val4))<<1u)));\n  }\n}\n"
37 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_5(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    int val4 = (*(((int*)(val3))+alu0));\n    *(((int*)(val0))+alu0) = ((int)((((unsigned int)(val4))<<1u)));\n  }\n}\n"
38 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
39 Ops.PARAM dtypes.i32 [0] ParamArg(slot=1, dtype=dtypes.i32)
40 Ops.STACK dtypes.void []
41 Ops.PARAM dtypes.i32 [40] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(0, 5), name="block_lo", addrspace=AddrSpace.ALU)
42 Ops.PARAM dtypes.i32 [40] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 5), name="block_hi", addrspace=AddrSpace.ALU)
43 Ops.PROGRAM dtypes.void [34, 35, 36, 37] ProgramInfo(global_size=(5, 1, 1), params=(%38, %39, %41, %42), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
44 Ops.CONST dtypes.weakint [] 768
45 Ops.ALLOC dtypes.i8 [44] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
46 Ops.CONST dtypes.weakint [] 20
47 Ops.SHRINK dtypes.i8 [45, 4, 46]
48 Ops.BITCAST dtypes.i32 [47] dtypes.i32
49 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32, device="CPU")
50 Ops.CALL dtypes.void [43, 48, 49] CallInfo()
51 Ops.STORE dtypes.void [38, 39]
52 Ops.CONST dtypes.weakint [] 256
53 Ops.SHRINK dtypes.i8 [45, 52, 46]
54 Ops.BITCAST dtypes.i32 [53] dtypes.i32
55 Ops.EXTERN dtypes.i32 [0] ParamArg(slot=1, dtype=dtypes.i32, device="PYTHON")
56 Ops.CALL dtypes.void [51, 54, 55] CallInfo()
57 Ops.CONST dtypes.weakint [] 40
58 Ops.PARAM dtypes.u8 [57] ParamArg(slot=0, dtype=dtypes.u8, name="args")
59 Ops.BITCAST dtypes.u64 [58] dtypes.u64
60 Ops.INDEX dtypes.u64 [59, 5]
61 Ops.LOAD dtypes.u64 [60]
62 Ops.REFPARAM dtypes.i32 [0, 61] ParamArg(slot=0, dtype=dtypes.i32)
63 Ops.BITCAST dtypes.i32 [58] dtypes.i32
64 Ops.CONST dtypes.weakint [] 6
65 Ops.CAST dtypes.i32 [64] dtypes.i32
66 Ops.INDEX dtypes.i32 [63, 65]
67 Ops.LOAD dtypes.i32 [66]
68 Ops.CONST dtypes.weakint [] 7
69 Ops.CAST dtypes.i32 [68] dtypes.i32
70 Ops.INDEX dtypes.i32 [63, 69]
71 Ops.LOAD dtypes.i32 [70]
72 Ops.SUB dtypes.i32 [71, 67]
73 Ops.RANGE dtypes.i32 [72] (AxisType.WEAK, 0)
74 Ops.ADD dtypes.i32 [67, 73]
75 Ops.INDEX dtypes.i32 [62, 74]
76 Ops.INDEX dtypes.u64 [59, 22]
77 Ops.LOAD dtypes.u64 [76]
78 Ops.REFPARAM dtypes.i32 [0, 77] ParamArg(slot=1, dtype=dtypes.i32)
79 Ops.INDEX dtypes.i32 [78, 74]
80 Ops.LOAD dtypes.i32 [79]
81 Ops.CAST dtypes.u32 [80] dtypes.u32
82 Ops.CONST dtypes.weakint [] 2
83 Ops.CAST dtypes.i32 [82] dtypes.i32
84 Ops.INDEX dtypes.u64 [59, 83]
85 Ops.LOAD dtypes.u64 [84]
86 Ops.REFPARAM dtypes.i32 [0, 85] ParamArg(slot=2, dtype=dtypes.i32)
87 Ops.INDEX dtypes.i32 [86, 74]
88 Ops.LOAD dtypes.i32 [87]
89 Ops.CAST dtypes.u32 [88] dtypes.u32
90 Ops.ADD dtypes.u32 [81, 89]
91 Ops.CAST dtypes.i32 [90] dtypes.i32
92 Ops.STORE dtypes.void [75, 91]
93 Ops.END dtypes.void [92, 73]
94 Ops.SINK dtypes.void [93] KernelInfo(name="E_5", estimates=Estimates(ops=5, lds=60, mem=60), optimized=True, split=(5, 3, 4))
95 Ops.LINEAR dtypes.void [57, 58, 59, 4, 5, 60, 61, 63, 64, 65, 66, 67, 68, 69, 70, 71, 21, 22, 76, 77, 82, 83, 84, 85, 0, 62, 72, 78, 86, 73, 74, 79, 80, 87, 88, 75, 81, 89, 90, 91, 92, 93, 94]
96 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_5(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    int val5 = (*(((int*)(val3))+alu0));\n    int val6 = (*(((int*)(val4))+alu0));\n    *(((int*)(val0))+alu0) = ((int)((((unsigned int)(val5))+((unsigned int)(val6)))));\n  }\n}\n"
97 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_5(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    int val5 = (*(((int*)(val3))+alu0));\n    int val6 = (*(((int*)(val4))+alu0));\n    *(((int*)(val0))+alu0) = ((int)((((unsigned int)(val5))+((unsigned int)(val6)))));\n  }\n}\n"
98 Ops.PARAM dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32)
99 Ops.PARAM dtypes.i32 [40] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 5), name="block_lo", addrspace=AddrSpace.ALU)
100 Ops.PARAM dtypes.i32 [40] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 5), name="block_hi", addrspace=AddrSpace.ALU)
101 Ops.PROGRAM dtypes.void [94, 95, 96, 97] ProgramInfo(global_size=(5, 1, 1), params=(%38, %39, %98, %99, %100), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", arch="x86_64,x86-64"))
102 Ops.CONST dtypes.weakint [] 512
103 Ops.SHRINK dtypes.i8 [45, 102, 46]
104 Ops.BITCAST dtypes.i32 [103] dtypes.i32
105 Ops.CALL dtypes.void [101, 104, 48, 54] CallInfo()
106 Ops.CONST dtypes.weakint [] 16
107 Ops.PARAM dtypes.u8 [106] ParamArg(slot=0, dtype=dtypes.u8, name="args")
108 Ops.BITCAST dtypes.u64 [107] dtypes.u64
109 Ops.INDEX dtypes.u64 [108, 5]
110 Ops.LOAD dtypes.u64 [109]
111 Ops.REFPARAM dtypes.i32 [21, 110] ParamArg(slot=0, dtype=dtypes.i32)
112 Ops.INDEX dtypes.i32 [111, 5]
113 Ops.INDEX dtypes.u64 [108, 22]
114 Ops.LOAD dtypes.u64 [113]
115 Ops.REFPARAM dtypes.i32 [0, 114] ParamArg(slot=1, dtype=dtypes.i32)
116 Ops.SHRINK dtypes.i32 [115, 5, 11]
117 Ops.LOAD dtypes.i32 [116]
118 Ops.INDEX dtypes.i32 [117, 5]
119 Ops.CAST dtypes.u32 [118] dtypes.u32
120 Ops.INDEX dtypes.i32 [117, 22]
121 Ops.CAST dtypes.u32 [120] dtypes.u32
122 Ops.ADD dtypes.u32 [119, 121]
123 Ops.CAST dtypes.i32 [122] dtypes.i32
124 Ops.CAST dtypes.u32 [123] dtypes.u32
125 Ops.INDEX dtypes.i32 [117, 83]
126 Ops.CAST dtypes.u32 [125] dtypes.u32
127 Ops.ADD dtypes.u32 [124, 126]
128 Ops.CAST dtypes.i32 [127] dtypes.i32
129 Ops.CAST dtypes.u32 [128] dtypes.u32
130 Ops.CONST dtypes.weakint [] 3
131 Ops.CAST dtypes.i32 [130] dtypes.i32
132 Ops.INDEX dtypes.i32 [117, 131]
133 Ops.CAST dtypes.u32 [132] dtypes.u32
134 Ops.ADD dtypes.u32 [129, 133]
135 Ops.CAST dtypes.i32 [134] dtypes.i32
136 Ops.CAST dtypes.u32 [135] dtypes.u32
137 Ops.INDEX dtypes.i32 [115, 11]
138 Ops.LOAD dtypes.i32 [137]
139 Ops.CAST dtypes.u32 [138] dtypes.u32
140 Ops.ADD dtypes.u32 [136, 139]
141 Ops.CAST dtypes.i32 [140] dtypes.i32
142 Ops.STORE dtypes.void [112, 141]
143 Ops.SINK dtypes.void [142] KernelInfo(name="r_5", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)),), estimates=Estimates(ops=4, lds=24, mem=24), optimized=True)
144 Ops.LINEAR dtypes.void [106, 107, 108, 4, 5, 109, 110, 21, 22, 113, 114, 0, 115, 10, 11, 116, 117, 137, 138, 111, 112, 118, 119, 120, 121, 122, 123, 124, 82, 83, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 139, 140, 141, 142, 143]
145 Ops.SOURCE dtypes.void [] "typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void r_5(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  int4 val2 = (*((int4*)((((int*)(val1))+0))));\n  int val3 = (*(((int*)(val1))+4));\n  *(((int*)(val0))+0) = ((int)((((unsigned int)(((int)((((unsigned int)(((int)((((unsigned int)(((int)((((unsigned int)(val2[0]))+((unsigned int)(val2[1])))))))+((unsigned int)(val2[2])))))))+((unsigned int)(val2[3])))))))+((unsigned int)(val3)))));\n}\n"
146 Ops.BINARY dtypes.u8 [] b"typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void r_5(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  int4 val2 = (*((int4*)((((int*)(val1))+0))));\n  int val3 = (*(((int*)(val1))+4));\n  *(((int*)(val0))+0) = ((int)((((unsigned int)(((int)((((unsigned int)(((int)((((unsigned int)(((int)((((unsigned int)(val2[0]))+((unsigned int)(val2[1])))))))+((unsigned int)(val2[2])))))))+((unsigned int)(val2[3])))))))+((unsigned int)(val3)))));\n}\n"
147 Ops.PARAM dtypes.i32 [21] ParamArg(slot=0, dtype=dtypes.i32)
148 Ops.PROGRAM dtypes.void [143, 144, 145, 146] ProgramInfo(params=(%147, %39), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
149 Ops.EXTERN dtypes.i32 [21] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
150 Ops.CALL dtypes.void [148, 149, 104] CallInfo()
151 Ops.LINEAR dtypes.void [50, 56, 105, 150]

