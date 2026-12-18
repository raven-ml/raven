# tolk D80 D151 golden=59fd85558c793e5c0ad79c1491d2cff3
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.STACK dtypes.void []
3 Ops.PARAM dtypes.i32 [2] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(0, 64), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [2] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 64), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 1)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.INDEX dtypes.f32 [1, 7]
9 Ops.CONST dtypes.weakint [] 1
10 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
11 Ops.AFTER dtypes.f32 [10, 7]
12 Ops.CONST dtypes.weakint [] 0
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.INDEX dtypes.f32 [11, 13]
15 Ops.CONST dtypes.weakfloat [] 0.0
16 Ops.CAST dtypes.f32 [15] dtypes.f32
17 Ops.STORE dtypes.void [14, 16]
18 Ops.CONST dtypes.weakint [] 16
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.AFTER dtypes.i32 [19, 6]
21 Ops.RANGE dtypes.i32 [20] (AxisType.WEAK, 0)
22 Ops.AFTER dtypes.f32 [10, 17, 21]
23 Ops.INDEX dtypes.f32 [22, 13]
24 Ops.LOAD dtypes.f32 [23]
25 Ops.CONST dtypes.weakint [] 4096
26 Ops.PARAM dtypes.f32 [25] ParamArg(slot=1, dtype=dtypes.f32)
27 Ops.CONST dtypes.weakint [] 2
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.SHL dtypes.i32 [21, 28]
30 Ops.CONST dtypes.weakint [] 6
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.SHL dtypes.i32 [7, 31]
33 Ops.ADD dtypes.i32 [29, 32]
34 Ops.CONST dtypes.weakint [] 4
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.SHRINK dtypes.f32 [26, 33, 35]
37 Ops.LOAD dtypes.f32 [36]
38 Ops.INDEX dtypes.f32 [37, 13]
39 Ops.CAST dtypes.i32 [9] dtypes.i32
40 Ops.INDEX dtypes.f32 [37, 39]
41 Ops.ADD dtypes.f32 [38, 40]
42 Ops.INDEX dtypes.f32 [37, 28]
43 Ops.ADD dtypes.f32 [41, 42]
44 Ops.CONST dtypes.weakint [] 3
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.INDEX dtypes.f32 [37, 45]
47 Ops.ADD dtypes.f32 [43, 46]
48 Ops.ADD dtypes.f32 [24, 47]
49 Ops.STORE dtypes.void [23, 48]
50 Ops.END dtypes.void [49, 21]
51 Ops.AFTER dtypes.f32 [10, 50]
52 Ops.INDEX dtypes.f32 [51, 13]
53 Ops.LOAD dtypes.f32 [52]
54 Ops.STORE dtypes.void [8, 53]
55 Ops.END dtypes.void [54, 6]
56 Ops.SINK dtypes.void [55] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)),), optimized=True, split=(64, 2, 3))
57 Ops.CONST dtypes.weakint [] 32
58 Ops.PARAM dtypes.u8 [57] ParamArg(slot=0, dtype=dtypes.u8, name="args")
59 Ops.BITCAST dtypes.u64 [58] dtypes.u64
60 Ops.INDEX dtypes.u64 [59, 13]
61 Ops.LOAD dtypes.u64 [60]
62 Ops.REFPARAM dtypes.f32 [0, 61] ParamArg(slot=0, dtype=dtypes.f32)
63 Ops.BITCAST dtypes.i32 [58] dtypes.i32
64 Ops.INDEX dtypes.i32 [63, 35]
65 Ops.LOAD dtypes.i32 [64]
66 Ops.CONST dtypes.weakint [] 5
67 Ops.CAST dtypes.i32 [66] dtypes.i32
68 Ops.INDEX dtypes.i32 [63, 67]
69 Ops.LOAD dtypes.i32 [68]
70 Ops.SUB dtypes.i32 [69, 65]
71 Ops.RANGE dtypes.i32 [70] (AxisType.WEAK, 1)
72 Ops.ADD dtypes.i32 [65, 71]
73 Ops.INDEX dtypes.f32 [62, 72]
74 Ops.AFTER dtypes.f32 [10, 72]
75 Ops.INDEX dtypes.f32 [74, 13]
76 Ops.STORE dtypes.void [75, 16]
77 Ops.AFTER dtypes.i32 [19, 71]
78 Ops.RANGE dtypes.i32 [77] (AxisType.WEAK, 0)
79 Ops.AFTER dtypes.f32 [10, 76, 78]
80 Ops.INDEX dtypes.f32 [79, 13]
81 Ops.LOAD dtypes.f32 [80]
82 Ops.INDEX dtypes.u64 [59, 39]
83 Ops.LOAD dtypes.u64 [82]
84 Ops.REFPARAM dtypes.f32 [25, 83] ParamArg(slot=1, dtype=dtypes.f32)
85 Ops.SHL dtypes.i32 [78, 28]
86 Ops.SHL dtypes.i32 [72, 31]
87 Ops.ADD dtypes.i32 [85, 86]
88 Ops.SHRINK dtypes.f32 [84, 87, 35]
89 Ops.LOAD dtypes.f32 [88]
90 Ops.INDEX dtypes.f32 [89, 13]
91 Ops.INDEX dtypes.f32 [89, 39]
92 Ops.ADD dtypes.f32 [90, 91]
93 Ops.INDEX dtypes.f32 [89, 28]
94 Ops.ADD dtypes.f32 [92, 93]
95 Ops.INDEX dtypes.f32 [89, 45]
96 Ops.ADD dtypes.f32 [94, 95]
97 Ops.ADD dtypes.f32 [81, 96]
98 Ops.STORE dtypes.void [80, 97]
99 Ops.END dtypes.void [98, 78]
100 Ops.AFTER dtypes.f32 [10, 99]
101 Ops.INDEX dtypes.f32 [100, 13]
102 Ops.LOAD dtypes.f32 [101]
103 Ops.STORE dtypes.void [73, 102]
104 Ops.END dtypes.void [103, 71]
105 Ops.SINK dtypes.void [104] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)),), estimates=Estimates(ops=4096, lds=16640, mem=16640), optimized=True, split=(64, 2, 3))
106 Ops.LINEAR dtypes.void [57, 58, 9, 10, 59, 12, 13, 60, 61, 63, 34, 35, 64, 65, 66, 67, 68, 69, 39, 82, 83, 0, 62, 70, 15, 16, 18, 19, 25, 84, 27, 28, 30, 31, 44, 45, 71, 72, 74, 75, 77, 86, 76, 78, 79, 80, 81, 85, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 73, 103, 104, 105]
107 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void r_64_16_4(unsigned char* restrict args_32) {\n  float buf0[1];\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    *(buf0+0) = 0.0f;\n    for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n      float4 val4 = (*((float4*)((((float*)(val3))+((Lidx0<<2)+(alu0<<6))))));\n      *(buf0+0) = ((*(buf0+0))+(val4[0]+val4[1]+val4[2]+val4[3]));\n    }\n    *(((float*)(val0))+alu0) = (*(buf0+0));\n  }\n}\n"
108 Ops.PROGRAM dtypes.void [105, 106, 107] ProgramInfo(global_size=(64, 1, 1), params=(%1, %26, %3, %4), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
109 Ops.SINK dtypes.void [56, 108]

