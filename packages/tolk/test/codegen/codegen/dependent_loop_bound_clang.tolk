# tolk D151 D342 golden=22d2c1de2ddfb2ef2ccb420f6e4f01d8
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=1, dtype=dtypes.i32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.PARAM dtypes.i32 [2] ParamArg(slot=0, dtype=dtypes.i32)
4 Ops.CAST dtypes.i32 [0] dtypes.i32
5 Ops.RANGE dtypes.i32 [4] (AxisType.LOOP, 0)
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.PARAM dtypes.i32 [0] ParamArg(slot=2, dtype=dtypes.i32)
10 Ops.INDEX dtypes.i32 [9, 5]
11 Ops.LOAD dtypes.i32 [10]
12 Ops.CONST dtypes.weakint [] 0
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.CMPLT dtypes.bool [11, 13]
15 Ops.WHERE dtypes.i32 [14, 13, 11]
16 Ops.CONST dtypes.weakint [] -1
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.XOR dtypes.i32 [15, 17]
19 Ops.CONST dtypes.weakint [] -5
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.CMPLT dtypes.bool [18, 20]
22 Ops.WHERE dtypes.i32 [21, 20, 18]
23 Ops.XOR dtypes.i32 [22, 17]
24 Ops.AFTER dtypes.i32 [23, 5]
25 Ops.RANGE dtypes.i32 [24] (AxisType.WEAK, 1)
26 Ops.ADD dtypes.i32 [8, 25]
27 Ops.INDEX dtypes.i32 [3, 26]
28 Ops.CONST dtypes.weakint [] 1
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.STORE dtypes.void [27, 29]
31 Ops.END dtypes.void [30, 25]
32 Ops.AFTER dtypes.i32 [1, 31]
33 Ops.INDEX dtypes.i32 [32, 5]
34 Ops.STORE dtypes.void [33, 7]
35 Ops.END dtypes.void [34, 5]
36 Ops.SINK dtypes.void [35] KernelInfo(name="E_(weakint)((max((max(p2[r0], 0)^-1), -5)^-1))_4", optimized=True)
37 Ops.CONST dtypes.weakint [] 24
38 Ops.PARAM dtypes.u8 [37] ParamArg(slot=0, dtype=dtypes.u8, name="args")
39 Ops.BITCAST dtypes.u64 [38] dtypes.u64
40 Ops.INDEX dtypes.u64 [39, 29]
41 Ops.LOAD dtypes.u64 [40]
42 Ops.REFPARAM dtypes.i32 [0, 41] ParamArg(slot=1, dtype=dtypes.i32)
43 Ops.INDEX dtypes.u64 [39, 13]
44 Ops.LOAD dtypes.u64 [43]
45 Ops.REFPARAM dtypes.i32 [2, 44] ParamArg(slot=0, dtype=dtypes.i32)
46 Ops.INDEX dtypes.u64 [39, 7]
47 Ops.LOAD dtypes.u64 [46]
48 Ops.REFPARAM dtypes.i32 [0, 47] ParamArg(slot=2, dtype=dtypes.i32)
49 Ops.INDEX dtypes.i32 [48, 5]
50 Ops.LOAD dtypes.i32 [49]
51 Ops.CMPLT dtypes.bool [50, 13]
52 Ops.WHERE dtypes.i32 [51, 13, 50]
53 Ops.XOR dtypes.i32 [52, 17]
54 Ops.CMPLT dtypes.bool [53, 20]
55 Ops.WHERE dtypes.i32 [54, 20, 53]
56 Ops.XOR dtypes.i32 [55, 17]
57 Ops.AFTER dtypes.i32 [56, 5]
58 Ops.RANGE dtypes.i32 [57] (AxisType.WEAK, 1)
59 Ops.ADD dtypes.i32 [8, 58]
60 Ops.INDEX dtypes.i32 [45, 59]
61 Ops.STORE dtypes.void [60, 29]
62 Ops.END dtypes.void [61, 58]
63 Ops.AFTER dtypes.i32 [42, 62]
64 Ops.INDEX dtypes.i32 [63, 5]
65 Ops.STORE dtypes.void [64, 7]
66 Ops.END dtypes.void [65, 5]
67 Ops.SINK dtypes.void [66] KernelInfo(name="E_(weakint)((max((max(p2[r0], 0)^-1), -5)^-1))_4", estimates=Estimates(lds=96, mem=96), optimized=True)
68 Ops.LINEAR dtypes.void [37, 38, 39, 28, 29, 40, 41, 12, 13, 43, 44, 6, 7, 46, 47, 0, 42, 2, 45, 4, 48, 16, 17, 19, 20, 5, 49, 50, 8, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67]
69 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_28weakint292828max2828max28p25Br05D2C200295E2D1292C202D5295E2D12929_4(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+0));\n  unsigned long val2 = (*(((unsigned long*)(args_24))+2));\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int val3 = (*(((int*)(val2))+Lidx0));\n    int alu0 = ((val3<0)?0:val3);\n    int alu1 = (alu0^-1);\n    int alu2 = ((alu1<-5)?-5:alu1);\n    for (int Lidx1 = 0; Lidx1 < (alu2^-1); Lidx1++) {\n      *(((int*)(val1))+((Lidx0<<2)+Lidx1)) = 1;\n    }\n    *(((int*)(val0))+Lidx0) = 2;\n  }\n}\n"
70 Ops.PROGRAM dtypes.void [67, 68, 69] ProgramInfo(params=(%3, %1, %9), globals=(0, 1, 2), outs=(0, 1), ins=(2,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
71 Ops.SINK dtypes.void [36, 70]

