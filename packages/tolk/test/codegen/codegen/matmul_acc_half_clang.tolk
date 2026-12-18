# tolk D80 D151 golden=42ecccf79a11c96fa398aad02e191a8a
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f16 [0] ParamArg(slot=0, dtype=dtypes.f16)
2 Ops.STACK dtypes.void []
3 Ops.PARAM dtypes.i32 [2] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 8), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [2] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 8), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 1)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.CONST dtypes.weakint [] 3
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SHL dtypes.i32 [7, 9]
11 Ops.CONST dtypes.weakint [] 8
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.AFTER dtypes.i32 [12, 6]
14 Ops.RANGE dtypes.i32 [13] (AxisType.WEAK, 2)
15 Ops.ADD dtypes.i32 [10, 14]
16 Ops.INDEX dtypes.f16 [1, 15]
17 Ops.CONST dtypes.weakint [] 1
18 Ops.BUFFER dtypes.f16 [17] ParamArg(slot=1, dtype=dtypes.f16, addrspace=AddrSpace.REG)
19 Ops.AFTER dtypes.f16 [18, 7, 14]
20 Ops.CONST dtypes.weakint [] 0
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.INDEX dtypes.f16 [19, 21]
23 Ops.CONST dtypes.weakfloat [] 0.0
24 Ops.CAST dtypes.f16 [23] dtypes.f16
25 Ops.STORE dtypes.void [22, 24]
26 Ops.AFTER dtypes.i32 [12, 14]
27 Ops.RANGE dtypes.i32 [26] (AxisType.WEAK, 0)
28 Ops.AFTER dtypes.f16 [18, 25, 27]
29 Ops.INDEX dtypes.f16 [28, 21]
30 Ops.LOAD dtypes.f16 [29]
31 Ops.PARAM dtypes.f16 [0] ParamArg(slot=1, dtype=dtypes.f16)
32 Ops.ADD dtypes.i32 [10, 27]
33 Ops.INDEX dtypes.f16 [31, 32]
34 Ops.LOAD dtypes.f16 [33]
35 Ops.PARAM dtypes.f16 [0] ParamArg(slot=2, dtype=dtypes.f16)
36 Ops.SHL dtypes.i32 [27, 9]
37 Ops.ADD dtypes.i32 [36, 14]
38 Ops.INDEX dtypes.f16 [35, 37]
39 Ops.LOAD dtypes.f16 [38]
40 Ops.MUL dtypes.f16 [34, 39]
41 Ops.ADD dtypes.f16 [30, 40]
42 Ops.STORE dtypes.void [29, 41]
43 Ops.END dtypes.void [42, 27]
44 Ops.AFTER dtypes.f16 [18, 43]
45 Ops.INDEX dtypes.f16 [44, 21]
46 Ops.LOAD dtypes.f16 [45]
47 Ops.STORE dtypes.void [16, 46]
48 Ops.END dtypes.void [47, 14]
49 Ops.END dtypes.void [48, 6]
50 Ops.SINK dtypes.void [49] KernelInfo(name="r_8_8_8", optimized=True, split=(8, 3, 4))
51 Ops.CONST dtypes.weakint [] 40
52 Ops.PARAM dtypes.u8 [51] ParamArg(slot=0, dtype=dtypes.u8, name="args")
53 Ops.BITCAST dtypes.u64 [52] dtypes.u64
54 Ops.INDEX dtypes.u64 [53, 21]
55 Ops.LOAD dtypes.u64 [54]
56 Ops.REFPARAM dtypes.f16 [0, 55] ParamArg(slot=0, dtype=dtypes.f16)
57 Ops.BITCAST dtypes.i32 [52] dtypes.i32
58 Ops.CONST dtypes.weakint [] 6
59 Ops.CAST dtypes.i32 [58] dtypes.i32
60 Ops.INDEX dtypes.i32 [57, 59]
61 Ops.LOAD dtypes.i32 [60]
62 Ops.CONST dtypes.weakint [] 7
63 Ops.CAST dtypes.i32 [62] dtypes.i32
64 Ops.INDEX dtypes.i32 [57, 63]
65 Ops.LOAD dtypes.i32 [64]
66 Ops.SUB dtypes.i32 [65, 61]
67 Ops.RANGE dtypes.i32 [66] (AxisType.WEAK, 1)
68 Ops.ADD dtypes.i32 [61, 67]
69 Ops.SHL dtypes.i32 [68, 9]
70 Ops.AFTER dtypes.i32 [12, 67]
71 Ops.RANGE dtypes.i32 [70] (AxisType.WEAK, 2)
72 Ops.ADD dtypes.i32 [69, 71]
73 Ops.INDEX dtypes.f16 [56, 72]
74 Ops.AFTER dtypes.f16 [18, 68, 71]
75 Ops.INDEX dtypes.f16 [74, 21]
76 Ops.STORE dtypes.void [75, 24]
77 Ops.AFTER dtypes.i32 [12, 71]
78 Ops.RANGE dtypes.i32 [77] (AxisType.WEAK, 0)
79 Ops.AFTER dtypes.f16 [18, 76, 78]
80 Ops.INDEX dtypes.f16 [79, 21]
81 Ops.LOAD dtypes.f16 [80]
82 Ops.CAST dtypes.i32 [17] dtypes.i32
83 Ops.INDEX dtypes.u64 [53, 82]
84 Ops.LOAD dtypes.u64 [83]
85 Ops.REFPARAM dtypes.f16 [0, 84] ParamArg(slot=1, dtype=dtypes.f16)
86 Ops.ADD dtypes.i32 [69, 78]
87 Ops.INDEX dtypes.f16 [85, 86]
88 Ops.LOAD dtypes.f16 [87]
89 Ops.CONST dtypes.weakint [] 2
90 Ops.CAST dtypes.i32 [89] dtypes.i32
91 Ops.INDEX dtypes.u64 [53, 90]
92 Ops.LOAD dtypes.u64 [91]
93 Ops.REFPARAM dtypes.f16 [0, 92] ParamArg(slot=2, dtype=dtypes.f16)
94 Ops.SHL dtypes.i32 [78, 9]
95 Ops.ADD dtypes.i32 [94, 71]
96 Ops.INDEX dtypes.f16 [93, 95]
97 Ops.LOAD dtypes.f16 [96]
98 Ops.MUL dtypes.f16 [88, 97]
99 Ops.ADD dtypes.f16 [81, 98]
100 Ops.STORE dtypes.void [80, 99]
101 Ops.END dtypes.void [100, 78]
102 Ops.AFTER dtypes.f16 [18, 101]
103 Ops.INDEX dtypes.f16 [102, 21]
104 Ops.LOAD dtypes.f16 [103]
105 Ops.STORE dtypes.void [73, 104]
106 Ops.END dtypes.void [105, 71]
107 Ops.END dtypes.void [106, 67]
108 Ops.SINK dtypes.void [107] KernelInfo(name="r_8_8_8", estimates=Estimates(ops=1024, lds=2176, mem=384), optimized=True, split=(8, 3, 4))
109 Ops.LINEAR dtypes.void [51, 52, 17, 18, 53, 20, 21, 54, 55, 57, 58, 59, 60, 61, 62, 63, 64, 65, 82, 83, 84, 89, 90, 91, 92, 0, 56, 66, 8, 9, 11, 12, 23, 24, 85, 93, 67, 68, 69, 70, 71, 74, 75, 77, 76, 78, 79, 80, 81, 86, 87, 88, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 72, 73, 105, 106, 107, 108]
110 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void r_8_8_8(unsigned char* restrict args_40) {\n  __fp16 buf0[1];\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    int alu1 = (alu0<<3);\n    for (int Lidx2 = 0; Lidx2 < 8; Lidx2++) {\n      *(buf0+0) = ((__fp16)(0.0f));\n      for (int Lidx0 = 0; Lidx0 < 8; Lidx0++) {\n        __fp16 val5 = (*(((__fp16*)(val3))+(alu1+Lidx0)));\n        __fp16 val6 = (*(((__fp16*)(val4))+((Lidx0<<3)+Lidx2)));\n        *(buf0+0) = ((*(buf0+0))+((__fp16)((val5*val6))));\n      }\n      *(((__fp16*)(val0))+(alu1+Lidx2)) = (*(buf0+0));\n    }\n  }\n}\n"
111 Ops.PROGRAM dtypes.void [108, 109, 110] ProgramInfo(global_size=(8, 1, 1), params=(%1, %31, %35, %3, %4), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
112 Ops.SINK dtypes.void [50, 111]

