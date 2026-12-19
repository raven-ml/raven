# tolk D80 D141 D151 golden=f9e519be3f805abca4c74faef205bb13
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 16
2 Ops.PARAM dtypes.i64 [1] ParamArg(slot=0, dtype=dtypes.i64)
3 Ops.PARAM dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(0, 2), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 2), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 0)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.CONST dtypes.weakint [] 3
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SHL dtypes.i32 [7, 9]
11 Ops.CONST dtypes.weakint [] 2
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.SHRINK dtypes.i64 [2, 10, 12]
14 Ops.PARAM dtypes.i64 [1] ParamArg(slot=1, dtype=dtypes.i64)
15 Ops.INDEX dtypes.i64 [14, 10]
16 Ops.LOAD dtypes.i64 [15]
17 Ops.CONST dtypes.weakint [] 1
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.ADD dtypes.i32 [10, 18]
20 Ops.INDEX dtypes.i64 [14, 19]
21 Ops.LOAD dtypes.i64 [20]
22 Ops.ADD dtypes.i32 [10, 12]
23 Ops.INDEX dtypes.i64 [14, 22]
24 Ops.LOAD dtypes.i64 [23]
25 Ops.ADD dtypes.i32 [10, 9]
26 Ops.INDEX dtypes.i64 [14, 25]
27 Ops.LOAD dtypes.i64 [26]
28 Ops.CONST dtypes.weakint [] 4
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.ADD dtypes.i32 [10, 29]
31 Ops.INDEX dtypes.i64 [14, 30]
32 Ops.LOAD dtypes.i64 [31]
33 Ops.CONST dtypes.weakint [] 5
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.ADD dtypes.i32 [10, 34]
36 Ops.INDEX dtypes.i64 [14, 35]
37 Ops.LOAD dtypes.i64 [36]
38 Ops.CONST dtypes.weakint [] 6
39 Ops.CAST dtypes.i32 [38] dtypes.i32
40 Ops.ADD dtypes.i32 [10, 39]
41 Ops.INDEX dtypes.i64 [14, 40]
42 Ops.LOAD dtypes.i64 [41]
43 Ops.CONST dtypes.weakint [] 7
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.ADD dtypes.i32 [10, 44]
46 Ops.INDEX dtypes.i64 [14, 45]
47 Ops.LOAD dtypes.i64 [46]
48 Ops.STACK dtypes.i64 [16, 21, 24, 27, 32, 37, 42, 47]
49 Ops.CAST dtypes.u64 [48] dtypes.u64
50 Ops.CAST dtypes.u64 [8] dtypes.u64
51 Ops.MUL dtypes.u64 [49, 50]
52 Ops.CAST dtypes.i64 [51] dtypes.i64
53 Ops.CAST dtypes.u64 [52] dtypes.u64
54 Ops.CAST dtypes.u64 [17] dtypes.u64
55 Ops.ADD dtypes.u64 [53, 54]
56 Ops.CAST dtypes.i64 [55] dtypes.i64
57 Ops.CONST dtypes.weakint [] 0
58 Ops.CAST dtypes.i32 [57] dtypes.i32
59 Ops.INDEX dtypes.i64 [56, 58]
60 Ops.INDEX dtypes.i64 [56, 18]
61 Ops.STACK dtypes.i64 [59, 60]
62 Ops.STORE dtypes.void [13, 61]
63 Ops.SHRINK dtypes.i64 [2, 22, 12]
64 Ops.INDEX dtypes.i64 [56, 12]
65 Ops.INDEX dtypes.i64 [56, 9]
66 Ops.STACK dtypes.i64 [64, 65]
67 Ops.STORE dtypes.void [63, 66]
68 Ops.SHRINK dtypes.i64 [2, 30, 12]
69 Ops.INDEX dtypes.i64 [56, 29]
70 Ops.INDEX dtypes.i64 [56, 34]
71 Ops.STACK dtypes.i64 [69, 70]
72 Ops.STORE dtypes.void [68, 71]
73 Ops.SHRINK dtypes.i64 [2, 40, 12]
74 Ops.INDEX dtypes.i64 [56, 39]
75 Ops.INDEX dtypes.i64 [56, 44]
76 Ops.STACK dtypes.i64 [74, 75]
77 Ops.STORE dtypes.void [73, 76]
78 Ops.AFTER dtypes.void [0, 62, 67, 72, 77]
79 Ops.END dtypes.void [78, 6]
80 Ops.SINK dtypes.void [79] KernelInfo(name="E_2_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST)),), optimized=True, split=(2, 2, 3))
81 Ops.CONST dtypes.weakint [] 32
82 Ops.PARAM dtypes.u8 [81] ParamArg(slot=0, dtype=dtypes.u8, name="args")
83 Ops.BITCAST dtypes.u64 [82] dtypes.u64
84 Ops.INDEX dtypes.u64 [83, 58]
85 Ops.LOAD dtypes.u64 [84]
86 Ops.REFPARAM dtypes.i64 [1, 85] ParamArg(slot=0, dtype=dtypes.i64)
87 Ops.BITCAST dtypes.i32 [82] dtypes.i32
88 Ops.INDEX dtypes.i32 [87, 29]
89 Ops.LOAD dtypes.i32 [88]
90 Ops.INDEX dtypes.i32 [87, 34]
91 Ops.LOAD dtypes.i32 [90]
92 Ops.SUB dtypes.i32 [91, 89]
93 Ops.RANGE dtypes.i32 [92] (AxisType.WEAK, 0)
94 Ops.ADD dtypes.i32 [89, 93]
95 Ops.SHL dtypes.i32 [94, 9]
96 Ops.SHRINK dtypes.i64 [86, 95, 12]
97 Ops.INDEX dtypes.u64 [83, 18]
98 Ops.LOAD dtypes.u64 [97]
99 Ops.REFPARAM dtypes.i64 [1, 98] ParamArg(slot=1, dtype=dtypes.i64)
100 Ops.INDEX dtypes.i64 [99, 95]
101 Ops.LOAD dtypes.i64 [100]
102 Ops.ADD dtypes.i32 [95, 18]
103 Ops.INDEX dtypes.i64 [99, 102]
104 Ops.LOAD dtypes.i64 [103]
105 Ops.ADD dtypes.i32 [95, 12]
106 Ops.INDEX dtypes.i64 [99, 105]
107 Ops.LOAD dtypes.i64 [106]
108 Ops.ADD dtypes.i32 [95, 9]
109 Ops.INDEX dtypes.i64 [99, 108]
110 Ops.LOAD dtypes.i64 [109]
111 Ops.ADD dtypes.i32 [95, 29]
112 Ops.INDEX dtypes.i64 [99, 111]
113 Ops.LOAD dtypes.i64 [112]
114 Ops.ADD dtypes.i32 [95, 34]
115 Ops.INDEX dtypes.i64 [99, 114]
116 Ops.LOAD dtypes.i64 [115]
117 Ops.ADD dtypes.i32 [95, 39]
118 Ops.INDEX dtypes.i64 [99, 117]
119 Ops.LOAD dtypes.i64 [118]
120 Ops.ADD dtypes.i32 [95, 44]
121 Ops.INDEX dtypes.i64 [99, 120]
122 Ops.LOAD dtypes.i64 [121]
123 Ops.STACK dtypes.i64 [101, 104, 107, 110, 113, 116, 119, 122]
124 Ops.CAST dtypes.u64 [123] dtypes.u64
125 Ops.MUL dtypes.u64 [124, 50]
126 Ops.CAST dtypes.i64 [125] dtypes.i64
127 Ops.CAST dtypes.u64 [126] dtypes.u64
128 Ops.ADD dtypes.u64 [127, 54]
129 Ops.CAST dtypes.i64 [128] dtypes.i64
130 Ops.INDEX dtypes.i64 [129, 58]
131 Ops.INDEX dtypes.i64 [129, 18]
132 Ops.STACK dtypes.i64 [130, 131]
133 Ops.STORE dtypes.void [96, 132]
134 Ops.SHRINK dtypes.i64 [86, 105, 12]
135 Ops.INDEX dtypes.i64 [129, 12]
136 Ops.INDEX dtypes.i64 [129, 9]
137 Ops.STACK dtypes.i64 [135, 136]
138 Ops.STORE dtypes.void [134, 137]
139 Ops.SHRINK dtypes.i64 [86, 111, 12]
140 Ops.INDEX dtypes.i64 [129, 29]
141 Ops.INDEX dtypes.i64 [129, 34]
142 Ops.STACK dtypes.i64 [140, 141]
143 Ops.STORE dtypes.void [139, 142]
144 Ops.SHRINK dtypes.i64 [86, 117, 12]
145 Ops.INDEX dtypes.i64 [129, 39]
146 Ops.INDEX dtypes.i64 [129, 44]
147 Ops.STACK dtypes.i64 [145, 146]
148 Ops.STORE dtypes.void [144, 147]
149 Ops.AFTER dtypes.void [0, 133, 138, 143, 148]
150 Ops.END dtypes.void [149, 93]
151 Ops.SINK dtypes.void [150] KernelInfo(name="E_2_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST)),), estimates=Estimates(ops=32, lds=256, mem=256), optimized=True, split=(2, 2, 3))
152 Ops.LINEAR dtypes.void [81, 82, 83, 57, 58, 84, 85, 87, 28, 29, 88, 89, 33, 34, 90, 91, 17, 18, 97, 98, 0, 1, 86, 92, 8, 9, 11, 12, 99, 38, 39, 43, 44, 50, 54, 93, 94, 95, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 96, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 134, 135, 136, 137, 139, 140, 141, 142, 144, 145, 146, 147, 133, 138, 143, 148, 149, 150, 151]
153 Ops.SOURCE dtypes.void [] "typedef long long8 __attribute__((aligned(8),ext_vector_type(8)));\ntypedef unsigned long unsigned_long8 __attribute__((aligned(8),ext_vector_type(8)));\ntypedef long long2 __attribute__((aligned(8),ext_vector_type(2)));\n__attribute__((min_vector_width(512))) void E_2_8(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<3);\n    long val4 = (*(((long*)(val3))+alu0));\n    long val5 = (*(((long*)(val3))+(alu0+1)));\n    int alu1 = (alu0+2);\n    long val6 = (*(((long*)(val3))+alu1));\n    long val7 = (*(((long*)(val3))+(alu0+3)));\n    int alu2 = (alu0+4);\n    long val8 = (*(((long*)(val3))+alu2));\n    long val9 = (*(((long*)(val3))+(alu0+5)));\n    int alu3 = (alu0+6);\n    long val10 = (*(((long*)(val3))+alu3));\n    long val11 = (*(((long*)(val3))+(alu0+7)));\n    unsigned_long8 cast0 = __builtin_convertvector((long8){val4,val5,val6,val7,val8,val9,val10,val11}, unsigned_long8);\n    long8 cast1 = __builtin_convertvector((cast0*3ul), long8);\n    unsigned_long8 cast2 = __builtin_convertvector(cast1, unsigned_long8);\n    long8 cast3 = __builtin_convertvector((cast2+1ul), long8);\n    *((long2*)((((long*)(val0))+alu0))) = ((long2)__builtin_shufflevector(cast3, cast3, 0, 1));\n    *((long2*)((((long*)(val0))+alu1))) = ((long2)__builtin_shufflevector(cast3, cast3, 2, 3));\n    *((long2*)((((long*)(val0))+alu2))) = ((long2)__builtin_shufflevector(cast3, cast3, 4, 5));\n    *((long2*)((((long*)(val0))+alu3))) = ((long2)__builtin_shufflevector(cast3, cast3, 6, 7));\n  }\n}\n"
154 Ops.PROGRAM dtypes.void [151, 152, 153] ProgramInfo(global_size=(2, 1, 1), params=(%2, %14, %3, %4), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
155 Ops.SINK dtypes.void [80, 154]

