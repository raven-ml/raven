# tolk D25 D80 D141 D151 golden=39c53078402d9f855506ff8330394f39
0 Ops.CONST dtypes.weakint [] 10
1 Ops.CONST dtypes.weakint [] 32
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.f32 [0, 7] ParamArg(slot=0, dtype=dtypes.f32)
9 Ops.BITCAST dtypes.i32 [2] dtypes.i32
10 Ops.CONST dtypes.weakint [] 4
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.INDEX dtypes.i32 [9, 11]
13 Ops.LOAD dtypes.i32 [12]
14 Ops.CONST dtypes.weakint [] 5
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.INDEX dtypes.i32 [9, 15]
17 Ops.LOAD dtypes.i32 [16]
18 Ops.SUB dtypes.i32 [17, 13]
19 Ops.RANGE dtypes.i32 [18] (AxisType.WEAK, 1)
20 Ops.ADD dtypes.i32 [13, 19]
21 Ops.INDEX dtypes.f32 [8, 20]
22 Ops.CONST dtypes.weakint [] 30
23 Ops.CONST dtypes.weakint [] 1
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.INDEX dtypes.u64 [3, 24]
26 Ops.LOAD dtypes.u64 [25]
27 Ops.REFPARAM dtypes.f32 [22, 26] ParamArg(slot=2, dtype=dtypes.f32)
28 Ops.CONST dtypes.weakint [] 3
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.MUL dtypes.i32 [20, 29]
31 Ops.INDEX dtypes.f32 [27, 30]
32 Ops.LOAD dtypes.f32 [31]
33 Ops.ADD dtypes.i32 [30, 24]
34 Ops.INDEX dtypes.f32 [27, 33]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.ADD dtypes.f32 [32, 35]
37 Ops.CONST dtypes.weakint [] 2
38 Ops.CAST dtypes.i32 [37] dtypes.i32
39 Ops.ADD dtypes.i32 [30, 38]
40 Ops.INDEX dtypes.f32 [27, 39]
41 Ops.LOAD dtypes.f32 [40]
42 Ops.ADD dtypes.f32 [36, 41]
43 Ops.CONST dtypes.weakfloat [] -0.3333333432674408
44 Ops.CAST dtypes.f32 [43] dtypes.f32
45 Ops.MUL dtypes.f32 [42, 44]
46 Ops.STORE dtypes.void [21, 45]
47 Ops.END dtypes.void [46, 19]
48 Ops.STACK dtypes.void []
49 Ops.PARAM dtypes.i32 [48] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
50 Ops.SUB dtypes.i32 [49, 4]
51 Ops.MUL dtypes.i32 [50, 28]
52 Ops.CONST dtypes.weakint [] 16
53 Ops.MUL dtypes.i32 [50, 52]
54 Ops.SINK dtypes.void [47] KernelInfo(name="r_p1_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)),), estimates=Estimates(ops=%51, lds=%53, mem=%53), optimized=True, split=(%49, 3, 4))
55 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 23, 24, 25, 26, 0, 8, 18, 22, 27, 28, 29, 37, 38, 43, 44, 19, 20, 30, 31, 32, 33, 34, 35, 39, 40, 41, 21, 36, 42, 45, 46, 47, 54]
56 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void r_p1_3(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    int alu1 = (alu0*3);\n    float val4 = (*(((float*)(val3))+alu1));\n    float val5 = (*(((float*)(val3))+(alu1+1)));\n    float val6 = (*(((float*)(val3))+(alu1+2)));\n    *(((float*)(val0))+alu0) = ((val4+val5+val6)*-0.3333333432674408f);\n  }\n}\n"
57 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void r_p1_3(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    int alu1 = (alu0*3);\n    float val4 = (*(((float*)(val3))+alu1));\n    float val5 = (*(((float*)(val3))+(alu1+1)));\n    float val6 = (*(((float*)(val3))+(alu1+2)));\n    *(((float*)(val0))+alu0) = ((val4+val5+val6)*-0.3333333432674408f);\n  }\n}\n"
58 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
59 Ops.PARAM dtypes.f32 [22] ParamArg(slot=2, dtype=dtypes.f32)
60 Ops.PARAM dtypes.i32 [48] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_lo", addrspace=AddrSpace.ALU)
61 Ops.PARAM dtypes.i32 [48] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_hi", addrspace=AddrSpace.ALU)
62 Ops.PROGRAM dtypes.void [54, 55, 56, 57] ProgramInfo(global_size=(%49, 1, 1), params=(%58, %59, %60, %61), globals=(0, 2), outs=(0,), ins=(2,), target=Target(device="CPU", arch="x86_64,x86-64"))
63 Ops.CONST dtypes.weakint [] 256
64 Ops.ALLOC dtypes.i8 [63] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
65 Ops.CONST dtypes.weakint [] 40
66 Ops.SHRINK dtypes.i8 [64, 4, 65]
67 Ops.BITCAST dtypes.f32 [66] dtypes.f32
68 Ops.PARAM dtypes.weakint [48] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
69 Ops.PARAM dtypes.f32 [22] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
70 Ops.CALL dtypes.void [62, 67, 68, 69] CallInfo()
71 Ops.PARAM dtypes.u8 [65] ParamArg(slot=0, dtype=dtypes.u8, name="args")
72 Ops.BITCAST dtypes.u64 [71] dtypes.u64
73 Ops.INDEX dtypes.u64 [72, 5]
74 Ops.LOAD dtypes.u64 [73]
75 Ops.REFPARAM dtypes.f32 [0, 74] ParamArg(slot=0, dtype=dtypes.f32)
76 Ops.BITCAST dtypes.i32 [71] dtypes.i32
77 Ops.CONST dtypes.weakint [] 6
78 Ops.CAST dtypes.i32 [77] dtypes.i32
79 Ops.INDEX dtypes.i32 [76, 78]
80 Ops.LOAD dtypes.i32 [79]
81 Ops.CONST dtypes.weakint [] 7
82 Ops.CAST dtypes.i32 [81] dtypes.i32
83 Ops.INDEX dtypes.i32 [76, 82]
84 Ops.LOAD dtypes.i32 [83]
85 Ops.SUB dtypes.i32 [84, 80]
86 Ops.RANGE dtypes.i32 [85] (AxisType.WEAK, 1)
87 Ops.ADD dtypes.i32 [80, 86]
88 Ops.INDEX dtypes.f32 [75, 87]
89 Ops.INDEX dtypes.u64 [72, 24]
90 Ops.LOAD dtypes.u64 [89]
91 Ops.REFPARAM dtypes.f32 [22, 90] ParamArg(slot=2, dtype=dtypes.f32)
92 Ops.MUL dtypes.i32 [87, 29]
93 Ops.ADD dtypes.i32 [92, 38]
94 Ops.INDEX dtypes.f32 [91, 93]
95 Ops.LOAD dtypes.f32 [94]
96 Ops.INDEX dtypes.u64 [72, 38]
97 Ops.LOAD dtypes.u64 [96]
98 Ops.REFPARAM dtypes.f32 [0, 97] ParamArg(slot=3, dtype=dtypes.f32)
99 Ops.INDEX dtypes.f32 [98, 87]
100 Ops.LOAD dtypes.f32 [99]
101 Ops.ADD dtypes.f32 [95, 100]
102 Ops.ADD dtypes.i32 [92, 24]
103 Ops.INDEX dtypes.f32 [91, 102]
104 Ops.LOAD dtypes.f32 [103]
105 Ops.ADD dtypes.f32 [104, 100]
106 Ops.INDEX dtypes.f32 [91, 92]
107 Ops.LOAD dtypes.f32 [106]
108 Ops.ADD dtypes.f32 [107, 100]
109 Ops.MUL dtypes.f32 [108, 108]
110 Ops.MULACC dtypes.f32 [105, 105, 109]
111 Ops.MULACC dtypes.f32 [101, 101, 110]
112 Ops.CONST dtypes.weakfloat [] 0.5
113 Ops.CAST dtypes.f32 [112] dtypes.f32
114 Ops.MUL dtypes.f32 [111, 113]
115 Ops.STORE dtypes.void [88, 114]
116 Ops.END dtypes.void [115, 86]
117 Ops.CONST dtypes.weakint [] 9
118 Ops.MUL dtypes.i32 [50, 117]
119 Ops.CONST dtypes.weakint [] 20
120 Ops.MUL dtypes.i32 [50, 119]
121 Ops.SINK dtypes.void [116] KernelInfo(name="r_p1_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)),), estimates=Estimates(ops=%118, lds=%120, mem=%120), optimized=True, split=(%49, 4, 5))
122 Ops.LINEAR dtypes.void [65, 71, 72, 4, 5, 73, 74, 76, 77, 78, 79, 80, 81, 82, 83, 84, 23, 24, 89, 90, 37, 38, 96, 97, 0, 75, 85, 22, 91, 28, 29, 98, 112, 113, 86, 87, 92, 93, 94, 95, 99, 100, 102, 103, 104, 106, 107, 88, 101, 105, 108, 109, 110, 111, 114, 115, 116, 121]
123 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void r_p1_3(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    int alu1 = (alu0*3);\n    float val5 = (*(((float*)(val3))+(alu1+2)));\n    float val6 = (*(((float*)(val4))+alu0));\n    float val7 = (*(((float*)(val3))+(alu1+1)));\n    float val8 = (*(((float*)(val3))+alu1));\n    float alu2 = (val5+val6);\n    float alu3 = (val7+val6);\n    float alu4 = (val8+val6);\n    *(((float*)(val0))+alu0) = (__builtin_fmaf(alu2,alu2,__builtin_fmaf(alu3,alu3,(alu4*alu4)))*0.5f);\n  }\n}\n"
124 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void r_p1_3(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    int alu1 = (alu0*3);\n    float val5 = (*(((float*)(val3))+(alu1+2)));\n    float val6 = (*(((float*)(val4))+alu0));\n    float val7 = (*(((float*)(val3))+(alu1+1)));\n    float val8 = (*(((float*)(val3))+alu1));\n    float alu2 = (val5+val6);\n    float alu3 = (val7+val6);\n    float alu4 = (val8+val6);\n    *(((float*)(val0))+alu0) = (__builtin_fmaf(alu2,alu2,__builtin_fmaf(alu3,alu3,(alu4*alu4)))*0.5f);\n  }\n}\n"
125 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
126 Ops.PARAM dtypes.i32 [48] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_lo", addrspace=AddrSpace.ALU)
127 Ops.PARAM dtypes.i32 [48] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_hi", addrspace=AddrSpace.ALU)
128 Ops.PROGRAM dtypes.void [121, 122, 123, 124] ProgramInfo(global_size=(%49, 1, 1), params=(%58, %59, %125, %126, %127), globals=(0, 2, 3), outs=(0,), ins=(2, 3), target=Target(device="CPU", arch="x86_64,x86-64"))
129 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
130 Ops.CALL dtypes.void [128, 129, 68, 69, 67] CallInfo()
131 Ops.LINEAR dtypes.void [70, 130]

