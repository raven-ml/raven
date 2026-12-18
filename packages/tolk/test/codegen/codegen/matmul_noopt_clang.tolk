# tolk D25 D80 D151 golden=f7aa646c8d5d9bcf033b4af75ef35915
0 Ops.CONST dtypes.weakint [] 256
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.STACK dtypes.void []
3 Ops.PARAM dtypes.i32 [2] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 16), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [2] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 16), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 1)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.CONST dtypes.weakint [] 4
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SHL dtypes.i32 [7, 9]
11 Ops.CONST dtypes.weakint [] 16
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.AFTER dtypes.i32 [12, 6]
14 Ops.RANGE dtypes.i32 [13] (AxisType.WEAK, 2)
15 Ops.ADD dtypes.i32 [10, 14]
16 Ops.INDEX dtypes.f32 [1, 15]
17 Ops.CONST dtypes.weakint [] 1
18 Ops.BUFFER dtypes.f32 [17] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
19 Ops.AFTER dtypes.f32 [18, 7, 14]
20 Ops.CONST dtypes.weakint [] 0
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.INDEX dtypes.f32 [19, 21]
23 Ops.CONST dtypes.weakfloat [] 0.0
24 Ops.CAST dtypes.f32 [23] dtypes.f32
25 Ops.STORE dtypes.void [22, 24]
26 Ops.AFTER dtypes.i32 [12, 14]
27 Ops.RANGE dtypes.i32 [26] (AxisType.WEAK, 0)
28 Ops.AFTER dtypes.f32 [18, 25, 27]
29 Ops.INDEX dtypes.f32 [28, 21]
30 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
31 Ops.ADD dtypes.i32 [10, 27]
32 Ops.INDEX dtypes.f32 [30, 31]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
35 Ops.SHL dtypes.i32 [27, 9]
36 Ops.ADD dtypes.i32 [35, 14]
37 Ops.INDEX dtypes.f32 [34, 36]
38 Ops.LOAD dtypes.f32 [37]
39 Ops.LOAD dtypes.f32 [29]
40 Ops.MULACC dtypes.f32 [33, 38, 39]
41 Ops.STORE dtypes.void [29, 40]
42 Ops.END dtypes.void [41, 27]
43 Ops.AFTER dtypes.f32 [18, 42]
44 Ops.INDEX dtypes.f32 [43, 21]
45 Ops.LOAD dtypes.f32 [44]
46 Ops.STORE dtypes.void [16, 45]
47 Ops.END dtypes.void [46, 14]
48 Ops.END dtypes.void [47, 6]
49 Ops.SINK dtypes.void [48] KernelInfo(name="r_16_16_16", optimized=True, split=(16, 3, 4))
50 Ops.CONST dtypes.weakint [] 40
51 Ops.PARAM dtypes.u8 [50] ParamArg(slot=0, dtype=dtypes.u8, name="args")
52 Ops.BITCAST dtypes.u64 [51] dtypes.u64
53 Ops.INDEX dtypes.u64 [52, 21]
54 Ops.LOAD dtypes.u64 [53]
55 Ops.REFPARAM dtypes.f32 [0, 54] ParamArg(slot=0, dtype=dtypes.f32)
56 Ops.BITCAST dtypes.i32 [51] dtypes.i32
57 Ops.CONST dtypes.weakint [] 6
58 Ops.CAST dtypes.i32 [57] dtypes.i32
59 Ops.INDEX dtypes.i32 [56, 58]
60 Ops.LOAD dtypes.i32 [59]
61 Ops.CONST dtypes.weakint [] 7
62 Ops.CAST dtypes.i32 [61] dtypes.i32
63 Ops.INDEX dtypes.i32 [56, 62]
64 Ops.LOAD dtypes.i32 [63]
65 Ops.SUB dtypes.i32 [64, 60]
66 Ops.RANGE dtypes.i32 [65] (AxisType.WEAK, 1)
67 Ops.ADD dtypes.i32 [60, 66]
68 Ops.SHL dtypes.i32 [67, 9]
69 Ops.AFTER dtypes.i32 [12, 66]
70 Ops.RANGE dtypes.i32 [69] (AxisType.WEAK, 2)
71 Ops.ADD dtypes.i32 [68, 70]
72 Ops.INDEX dtypes.f32 [55, 71]
73 Ops.AFTER dtypes.f32 [18, 67, 70]
74 Ops.INDEX dtypes.f32 [73, 21]
75 Ops.STORE dtypes.void [74, 24]
76 Ops.AFTER dtypes.i32 [12, 70]
77 Ops.RANGE dtypes.i32 [76] (AxisType.WEAK, 0)
78 Ops.AFTER dtypes.f32 [18, 75, 77]
79 Ops.INDEX dtypes.f32 [78, 21]
80 Ops.CAST dtypes.i32 [17] dtypes.i32
81 Ops.INDEX dtypes.u64 [52, 80]
82 Ops.LOAD dtypes.u64 [81]
83 Ops.REFPARAM dtypes.f32 [0, 82] ParamArg(slot=1, dtype=dtypes.f32)
84 Ops.ADD dtypes.i32 [68, 77]
85 Ops.INDEX dtypes.f32 [83, 84]
86 Ops.LOAD dtypes.f32 [85]
87 Ops.CONST dtypes.weakint [] 2
88 Ops.CAST dtypes.i32 [87] dtypes.i32
89 Ops.INDEX dtypes.u64 [52, 88]
90 Ops.LOAD dtypes.u64 [89]
91 Ops.REFPARAM dtypes.f32 [0, 90] ParamArg(slot=2, dtype=dtypes.f32)
92 Ops.SHL dtypes.i32 [77, 9]
93 Ops.ADD dtypes.i32 [92, 70]
94 Ops.INDEX dtypes.f32 [91, 93]
95 Ops.LOAD dtypes.f32 [94]
96 Ops.LOAD dtypes.f32 [79]
97 Ops.MULACC dtypes.f32 [86, 95, 96]
98 Ops.STORE dtypes.void [79, 97]
99 Ops.END dtypes.void [98, 77]
100 Ops.AFTER dtypes.f32 [18, 99]
101 Ops.INDEX dtypes.f32 [100, 21]
102 Ops.LOAD dtypes.f32 [101]
103 Ops.STORE dtypes.void [72, 102]
104 Ops.END dtypes.void [103, 70]
105 Ops.END dtypes.void [104, 66]
106 Ops.SINK dtypes.void [105] KernelInfo(name="r_16_16_16", estimates=Estimates(ops=8192, lds=33792, mem=3072), optimized=True, split=(16, 3, 4))
107 Ops.LINEAR dtypes.void [50, 51, 17, 18, 52, 20, 21, 53, 54, 56, 57, 58, 59, 60, 61, 62, 63, 64, 80, 81, 82, 87, 88, 89, 90, 0, 55, 65, 8, 9, 11, 12, 23, 24, 83, 91, 66, 67, 68, 69, 70, 73, 74, 76, 75, 77, 84, 85, 86, 92, 93, 94, 95, 78, 79, 96, 97, 98, 99, 100, 101, 102, 71, 72, 103, 104, 105, 106]
108 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void r_16_16_16(unsigned char* restrict args_40) {\n  float buf0[1];\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    int alu1 = (alu0<<4);\n    for (int Lidx2 = 0; Lidx2 < 16; Lidx2++) {\n      *(buf0+0) = 0.0f;\n      for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n        float val5 = (*(((float*)(val3))+(alu1+Lidx0)));\n        float val6 = (*(((float*)(val4))+((Lidx0<<4)+Lidx2)));\n        *(buf0+0) = __builtin_fmaf(val5,val6,(*(buf0+0)));\n      }\n      *(((float*)(val0))+(alu1+Lidx2)) = (*(buf0+0));\n    }\n  }\n}\n"
109 Ops.PROGRAM dtypes.void [106, 107, 108] ProgramInfo(global_size=(16, 1, 1), params=(%1, %30, %34, %3, %4), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
110 Ops.SINK dtypes.void [49, 109]

