# tolk D80 D151 golden=b105bc2a160d73a30370bbb83cff7f8b
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.STACK dtypes.void []
3 Ops.PARAM dtypes.i32 [2] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [2] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 0)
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
18 Ops.CONST dtypes.weakint [] 8
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.BUFFER dtypes.f32 [18] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
21 Ops.AFTER dtypes.i32 [19, 6]
22 Ops.RANGE dtypes.i32 [21] (AxisType.LOOP, 1)
23 Ops.INDEX dtypes.f32 [20, 22]
24 Ops.CONST dtypes.weakint [] 32
25 Ops.PARAM dtypes.f32 [24] ParamArg(slot=1, dtype=dtypes.f32)
26 Ops.CONST dtypes.weakint [] 3
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.SHL dtypes.i32 [7, 27]
29 Ops.ADD dtypes.i32 [28, 22]
30 Ops.INDEX dtypes.f32 [25, 29]
31 Ops.LOAD dtypes.f32 [30]
32 Ops.CONST dtypes.weakfloat [] 2.0
33 Ops.CAST dtypes.f32 [32] dtypes.f32
34 Ops.MUL dtypes.f32 [31, 33]
35 Ops.STORE dtypes.void [23, 34]
36 Ops.END dtypes.void [35, 22]
37 Ops.AFTER dtypes.i32 [19, 36]
38 Ops.RANGE dtypes.i32 [37] (AxisType.LOOP, 2)
39 Ops.AFTER dtypes.f32 [10, 17, 38]
40 Ops.INDEX dtypes.f32 [39, 13]
41 Ops.LOAD dtypes.f32 [40]
42 Ops.AFTER dtypes.f32 [20, 36]
43 Ops.INDEX dtypes.f32 [42, 38]
44 Ops.LOAD dtypes.f32 [43]
45 Ops.ADD dtypes.f32 [41, 44]
46 Ops.STORE dtypes.void [40, 45]
47 Ops.END dtypes.void [46, 38]
48 Ops.AFTER dtypes.f32 [10, 47]
49 Ops.INDEX dtypes.f32 [48, 13]
50 Ops.LOAD dtypes.f32 [49]
51 Ops.STORE dtypes.void [8, 50]
52 Ops.END dtypes.void [51, 6]
53 Ops.SINK dtypes.void [52] KernelInfo(name="r_4_8_8", optimized=True, split=(4, 2, 3))
54 Ops.PARAM dtypes.u8 [24] ParamArg(slot=0, dtype=dtypes.u8, name="args")
55 Ops.BITCAST dtypes.u64 [54] dtypes.u64
56 Ops.INDEX dtypes.u64 [55, 13]
57 Ops.LOAD dtypes.u64 [56]
58 Ops.REFPARAM dtypes.f32 [0, 57] ParamArg(slot=0, dtype=dtypes.f32)
59 Ops.BITCAST dtypes.i32 [54] dtypes.i32
60 Ops.CAST dtypes.i32 [0] dtypes.i32
61 Ops.INDEX dtypes.i32 [59, 60]
62 Ops.LOAD dtypes.i32 [61]
63 Ops.CONST dtypes.weakint [] 5
64 Ops.CAST dtypes.i32 [63] dtypes.i32
65 Ops.INDEX dtypes.i32 [59, 64]
66 Ops.LOAD dtypes.i32 [65]
67 Ops.SUB dtypes.i32 [66, 62]
68 Ops.RANGE dtypes.i32 [67] (AxisType.WEAK, 0)
69 Ops.ADD dtypes.i32 [62, 68]
70 Ops.INDEX dtypes.f32 [58, 69]
71 Ops.AFTER dtypes.f32 [10, 69]
72 Ops.INDEX dtypes.f32 [71, 13]
73 Ops.STORE dtypes.void [72, 16]
74 Ops.AFTER dtypes.i32 [19, 68]
75 Ops.RANGE dtypes.i32 [74] (AxisType.LOOP, 1)
76 Ops.INDEX dtypes.f32 [20, 75]
77 Ops.CAST dtypes.i32 [9] dtypes.i32
78 Ops.INDEX dtypes.u64 [55, 77]
79 Ops.LOAD dtypes.u64 [78]
80 Ops.REFPARAM dtypes.f32 [24, 79] ParamArg(slot=1, dtype=dtypes.f32)
81 Ops.SHL dtypes.i32 [69, 27]
82 Ops.ADD dtypes.i32 [81, 75]
83 Ops.INDEX dtypes.f32 [80, 82]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.MUL dtypes.f32 [84, 33]
86 Ops.STORE dtypes.void [76, 85]
87 Ops.END dtypes.void [86, 75]
88 Ops.AFTER dtypes.i32 [19, 87]
89 Ops.RANGE dtypes.i32 [88] (AxisType.LOOP, 2)
90 Ops.AFTER dtypes.f32 [10, 73, 89]
91 Ops.INDEX dtypes.f32 [90, 13]
92 Ops.LOAD dtypes.f32 [91]
93 Ops.AFTER dtypes.f32 [20, 87]
94 Ops.INDEX dtypes.f32 [93, 89]
95 Ops.LOAD dtypes.f32 [94]
96 Ops.ADD dtypes.f32 [92, 95]
97 Ops.STORE dtypes.void [91, 96]
98 Ops.END dtypes.void [97, 89]
99 Ops.AFTER dtypes.f32 [10, 98]
100 Ops.INDEX dtypes.f32 [99, 13]
101 Ops.LOAD dtypes.f32 [100]
102 Ops.STORE dtypes.void [70, 101]
103 Ops.END dtypes.void [102, 68]
104 Ops.SINK dtypes.void [103] KernelInfo(name="r_4_8_8", estimates=Estimates(ops=64, lds=144, mem=144), optimized=True, split=(4, 2, 3))
105 Ops.LINEAR dtypes.void [24, 54, 9, 10, 18, 20, 55, 12, 13, 56, 57, 0, 59, 60, 61, 62, 63, 64, 65, 66, 77, 78, 79, 58, 67, 15, 16, 19, 80, 26, 27, 32, 33, 68, 69, 74, 81, 75, 82, 83, 84, 76, 85, 86, 87, 71, 72, 88, 93, 73, 89, 90, 91, 92, 94, 95, 96, 97, 98, 99, 100, 101, 70, 102, 103, 104]
106 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void r_4_8_8(unsigned char* restrict args_32) {\n  float buf0[1];\n  float buf1[8];\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    for (int Lidx1 = 0; Lidx1 < 8; Lidx1++) {\n      float val4 = (*(((float*)(val3))+((alu0<<3)+Lidx1)));\n      *(buf1+Lidx1) = (val4*2.0f);\n    }\n    *(buf0+0) = 0.0f;\n    for (int Lidx2 = 0; Lidx2 < 8; Lidx2++) {\n      *(buf0+0) = ((*(buf0+0))+(*(buf1+Lidx2)));\n    }\n    *(((float*)(val0))+alu0) = (*(buf0+0));\n  }\n}\n"
107 Ops.PROGRAM dtypes.void [104, 105, 106] ProgramInfo(global_size=(4, 1, 1), params=(%1, %25, %3, %4), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
108 Ops.SINK dtypes.void [53, 107]

