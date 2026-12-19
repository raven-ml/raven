# tolk D80 D151 golden=49e96c3485f346a0533aae47e36e1eab
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 16
2 Ops.PARAM dtypes.u64 [1] ParamArg(slot=0, dtype=dtypes.u64)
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
13 Ops.SHRINK dtypes.u64 [2, 10, 12]
14 Ops.PARAM dtypes.u64 [1] ParamArg(slot=1, dtype=dtypes.u64)
15 Ops.INDEX dtypes.u64 [14, 10]
16 Ops.LOAD dtypes.u64 [15]
17 Ops.CONST dtypes.weakint [] 1
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.ADD dtypes.i32 [10, 18]
20 Ops.INDEX dtypes.u64 [14, 19]
21 Ops.LOAD dtypes.u64 [20]
22 Ops.ADD dtypes.i32 [10, 12]
23 Ops.INDEX dtypes.u64 [14, 22]
24 Ops.LOAD dtypes.u64 [23]
25 Ops.ADD dtypes.i32 [10, 9]
26 Ops.INDEX dtypes.u64 [14, 25]
27 Ops.LOAD dtypes.u64 [26]
28 Ops.CONST dtypes.weakint [] 4
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.ADD dtypes.i32 [10, 29]
31 Ops.INDEX dtypes.u64 [14, 30]
32 Ops.LOAD dtypes.u64 [31]
33 Ops.CONST dtypes.weakint [] 5
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.ADD dtypes.i32 [10, 34]
36 Ops.INDEX dtypes.u64 [14, 35]
37 Ops.LOAD dtypes.u64 [36]
38 Ops.CONST dtypes.weakint [] 6
39 Ops.CAST dtypes.i32 [38] dtypes.i32
40 Ops.ADD dtypes.i32 [10, 39]
41 Ops.INDEX dtypes.u64 [14, 40]
42 Ops.LOAD dtypes.u64 [41]
43 Ops.CONST dtypes.weakint [] 7
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.ADD dtypes.i32 [10, 44]
46 Ops.INDEX dtypes.u64 [14, 45]
47 Ops.LOAD dtypes.u64 [46]
48 Ops.STACK dtypes.u64 [16, 21, 24, 27, 32, 37, 42, 47]
49 Ops.CAST dtypes.u64 [8] dtypes.u64
50 Ops.SHR dtypes.u64 [48, 49]
51 Ops.CONST dtypes.weakint [] 0
52 Ops.CAST dtypes.i32 [51] dtypes.i32
53 Ops.INDEX dtypes.u64 [50, 52]
54 Ops.INDEX dtypes.u64 [50, 18]
55 Ops.STACK dtypes.u64 [53, 54]
56 Ops.STORE dtypes.void [13, 55]
57 Ops.SHRINK dtypes.u64 [2, 22, 12]
58 Ops.INDEX dtypes.u64 [50, 12]
59 Ops.INDEX dtypes.u64 [50, 9]
60 Ops.STACK dtypes.u64 [58, 59]
61 Ops.STORE dtypes.void [57, 60]
62 Ops.SHRINK dtypes.u64 [2, 30, 12]
63 Ops.INDEX dtypes.u64 [50, 29]
64 Ops.INDEX dtypes.u64 [50, 34]
65 Ops.STACK dtypes.u64 [63, 64]
66 Ops.STORE dtypes.void [62, 65]
67 Ops.SHRINK dtypes.u64 [2, 40, 12]
68 Ops.INDEX dtypes.u64 [50, 39]
69 Ops.INDEX dtypes.u64 [50, 44]
70 Ops.STACK dtypes.u64 [68, 69]
71 Ops.STORE dtypes.void [67, 70]
72 Ops.AFTER dtypes.void [0, 56, 61, 66, 71]
73 Ops.END dtypes.void [72, 6]
74 Ops.SINK dtypes.void [73] KernelInfo(name="E_2_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST)),), optimized=True, split=(2, 2, 3))
75 Ops.CONST dtypes.weakint [] 32
76 Ops.PARAM dtypes.u8 [75] ParamArg(slot=0, dtype=dtypes.u8, name="args")
77 Ops.BITCAST dtypes.u64 [76] dtypes.u64
78 Ops.INDEX dtypes.u64 [77, 52]
79 Ops.LOAD dtypes.u64 [78]
80 Ops.REFPARAM dtypes.u64 [1, 79] ParamArg(slot=0, dtype=dtypes.u64)
81 Ops.BITCAST dtypes.i32 [76] dtypes.i32
82 Ops.INDEX dtypes.i32 [81, 29]
83 Ops.LOAD dtypes.i32 [82]
84 Ops.INDEX dtypes.i32 [81, 34]
85 Ops.LOAD dtypes.i32 [84]
86 Ops.SUB dtypes.i32 [85, 83]
87 Ops.RANGE dtypes.i32 [86] (AxisType.WEAK, 0)
88 Ops.ADD dtypes.i32 [83, 87]
89 Ops.SHL dtypes.i32 [88, 9]
90 Ops.SHRINK dtypes.u64 [80, 89, 12]
91 Ops.INDEX dtypes.u64 [77, 18]
92 Ops.LOAD dtypes.u64 [91]
93 Ops.REFPARAM dtypes.u64 [1, 92] ParamArg(slot=1, dtype=dtypes.u64)
94 Ops.INDEX dtypes.u64 [93, 89]
95 Ops.LOAD dtypes.u64 [94]
96 Ops.ADD dtypes.i32 [89, 18]
97 Ops.INDEX dtypes.u64 [93, 96]
98 Ops.LOAD dtypes.u64 [97]
99 Ops.ADD dtypes.i32 [89, 12]
100 Ops.INDEX dtypes.u64 [93, 99]
101 Ops.LOAD dtypes.u64 [100]
102 Ops.ADD dtypes.i32 [89, 9]
103 Ops.INDEX dtypes.u64 [93, 102]
104 Ops.LOAD dtypes.u64 [103]
105 Ops.ADD dtypes.i32 [89, 29]
106 Ops.INDEX dtypes.u64 [93, 105]
107 Ops.LOAD dtypes.u64 [106]
108 Ops.ADD dtypes.i32 [89, 34]
109 Ops.INDEX dtypes.u64 [93, 108]
110 Ops.LOAD dtypes.u64 [109]
111 Ops.ADD dtypes.i32 [89, 39]
112 Ops.INDEX dtypes.u64 [93, 111]
113 Ops.LOAD dtypes.u64 [112]
114 Ops.ADD dtypes.i32 [89, 44]
115 Ops.INDEX dtypes.u64 [93, 114]
116 Ops.LOAD dtypes.u64 [115]
117 Ops.STACK dtypes.u64 [95, 98, 101, 104, 107, 110, 113, 116]
118 Ops.SHR dtypes.u64 [117, 49]
119 Ops.INDEX dtypes.u64 [118, 52]
120 Ops.INDEX dtypes.u64 [118, 18]
121 Ops.STACK dtypes.u64 [119, 120]
122 Ops.STORE dtypes.void [90, 121]
123 Ops.SHRINK dtypes.u64 [80, 99, 12]
124 Ops.INDEX dtypes.u64 [118, 12]
125 Ops.INDEX dtypes.u64 [118, 9]
126 Ops.STACK dtypes.u64 [124, 125]
127 Ops.STORE dtypes.void [123, 126]
128 Ops.SHRINK dtypes.u64 [80, 105, 12]
129 Ops.INDEX dtypes.u64 [118, 29]
130 Ops.INDEX dtypes.u64 [118, 34]
131 Ops.STACK dtypes.u64 [129, 130]
132 Ops.STORE dtypes.void [128, 131]
133 Ops.SHRINK dtypes.u64 [80, 111, 12]
134 Ops.INDEX dtypes.u64 [118, 39]
135 Ops.INDEX dtypes.u64 [118, 44]
136 Ops.STACK dtypes.u64 [134, 135]
137 Ops.STORE dtypes.void [133, 136]
138 Ops.AFTER dtypes.void [0, 122, 127, 132, 137]
139 Ops.END dtypes.void [138, 87]
140 Ops.SINK dtypes.void [139] KernelInfo(name="E_2_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST)),), estimates=Estimates(ops=16, lds=256, mem=256), optimized=True, split=(2, 2, 3))
141 Ops.LINEAR dtypes.void [75, 76, 77, 51, 52, 78, 79, 81, 28, 29, 82, 83, 33, 34, 84, 85, 17, 18, 91, 92, 0, 1, 80, 86, 8, 9, 11, 12, 93, 38, 39, 43, 44, 49, 87, 88, 89, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 90, 117, 118, 119, 120, 121, 123, 124, 125, 126, 128, 129, 130, 131, 133, 134, 135, 136, 122, 127, 132, 137, 138, 139, 140]
142 Ops.SOURCE dtypes.void [] "typedef unsigned long unsigned_long8 __attribute__((aligned(8),ext_vector_type(8)));\ntypedef unsigned long unsigned_long2 __attribute__((aligned(8),ext_vector_type(2)));\n__attribute__((min_vector_width(512))) void E_2_8(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<3);\n    unsigned long val4 = (*(((unsigned long*)(val3))+alu0));\n    unsigned long val5 = (*(((unsigned long*)(val3))+(alu0+1)));\n    int alu1 = (alu0+2);\n    unsigned long val6 = (*(((unsigned long*)(val3))+alu1));\n    unsigned long val7 = (*(((unsigned long*)(val3))+(alu0+3)));\n    int alu2 = (alu0+4);\n    unsigned long val8 = (*(((unsigned long*)(val3))+alu2));\n    unsigned long val9 = (*(((unsigned long*)(val3))+(alu0+5)));\n    int alu3 = (alu0+6);\n    unsigned long val10 = (*(((unsigned long*)(val3))+alu3));\n    unsigned long val11 = (*(((unsigned long*)(val3))+(alu0+7)));\n    unsigned_long8 alu4 = ((unsigned_long8){val4,val5,val6,val7,val8,val9,val10,val11}>>3ul);\n    *((unsigned_long2*)((((unsigned long*)(val0))+alu0))) = ((unsigned_long2)__builtin_shufflevector(alu4, alu4, 0, 1));\n    *((unsigned_long2*)((((unsigned long*)(val0))+alu1))) = ((unsigned_long2)__builtin_shufflevector(alu4, alu4, 2, 3));\n    *((unsigned_long2*)((((unsigned long*)(val0))+alu2))) = ((unsigned_long2)__builtin_shufflevector(alu4, alu4, 4, 5));\n    *((unsigned_long2*)((((unsigned long*)(val0))+alu3))) = ((unsigned_long2)__builtin_shufflevector(alu4, alu4, 6, 7));\n  }\n}\n"
143 Ops.PROGRAM dtypes.void [140, 141, 142] ProgramInfo(global_size=(2, 1, 1), params=(%2, %14, %3, %4), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
144 Ops.SINK dtypes.void [74, 143]

