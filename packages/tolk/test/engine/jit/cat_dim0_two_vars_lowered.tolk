# tolk D80 D141 D151 golden=45c187f216f301bad1bbca42d8adccd7
0 Ops.CONST dtypes.weakint [] 60
1 Ops.CONST dtypes.weakint [] 56
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.f32 [0, 7] ParamArg(slot=0, dtype=dtypes.f32)
9 Ops.BITCAST dtypes.i32 [2] dtypes.i32
10 Ops.CONST dtypes.weakint [] 10
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.INDEX dtypes.i32 [9, 11]
13 Ops.LOAD dtypes.i32 [12]
14 Ops.CONST dtypes.weakint [] 11
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.INDEX dtypes.i32 [9, 15]
17 Ops.LOAD dtypes.i32 [16]
18 Ops.SUB dtypes.i32 [17, 13]
19 Ops.RANGE dtypes.i32 [18] (AxisType.WEAK, 0)
20 Ops.ADD dtypes.i32 [13, 19]
21 Ops.CONST dtypes.weakint [] 3
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.MUL dtypes.i32 [20, 22]
24 Ops.AFTER dtypes.i32 [22, 19]
25 Ops.RANGE dtypes.i32 [24] (AxisType.WEAK, 1)
26 Ops.ADD dtypes.i32 [23, 25]
27 Ops.INDEX dtypes.f32 [8, 26]
28 Ops.CONST dtypes.weakint [] 30
29 Ops.CONST dtypes.weakint [] 2
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.INDEX dtypes.u64 [3, 30]
32 Ops.LOAD dtypes.u64 [31]
33 Ops.REFPARAM dtypes.f32 [28, 32] ParamArg(slot=4, dtype=dtypes.f32)
34 Ops.INDEX dtypes.f32 [33, 26]
35 Ops.CONST dtypes.weakfloat [] 0.0
36 Ops.CAST dtypes.f32 [35] dtypes.f32
37 Ops.INDEX dtypes.i32 [9, 30]
38 Ops.LOAD dtypes.i32 [37]
39 Ops.CMPLT dtypes.bool [20, 38]
40 Ops.LOAD dtypes.f32 [34, 36, 39]
41 Ops.CONST dtypes.weakint [] 4
42 Ops.CAST dtypes.i32 [41] dtypes.i32
43 Ops.INDEX dtypes.u64 [3, 42]
44 Ops.LOAD dtypes.u64 [43]
45 Ops.REFPARAM dtypes.f32 [28, 44] ParamArg(slot=6, dtype=dtypes.f32)
46 Ops.CONST dtypes.weakint [] -3
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.MUL dtypes.i32 [38, 47]
49 Ops.ADD dtypes.i32 [48, 23]
50 Ops.ADD dtypes.i32 [49, 25]
51 Ops.CAST dtypes.i32 [28] dtypes.i32
52 Ops.TRUNCMOD dtypes.i32 [50, 51]
53 Ops.CMPNE dtypes.bool [52, 5]
54 Ops.CMPLT dtypes.bool [50, 5]
55 Ops.AND dtypes.bool [53, 54]
56 Ops.WHERE dtypes.i32 [55, 51, 5]
57 Ops.ADD dtypes.i32 [52, 56]
58 Ops.INDEX dtypes.f32 [45, 57]
59 Ops.CONST dtypes.bool [] False
60 Ops.CAST dtypes.bool [59] dtypes.bool
61 Ops.CMPEQ dtypes.bool [39, 60]
62 Ops.CONST dtypes.weakint [] 6
63 Ops.CAST dtypes.i32 [62] dtypes.i32
64 Ops.INDEX dtypes.i32 [9, 63]
65 Ops.LOAD dtypes.i32 [64]
66 Ops.ADD dtypes.i32 [38, 65]
67 Ops.CMPLT dtypes.bool [20, 66]
68 Ops.AND dtypes.bool [61, 67]
69 Ops.LOAD dtypes.f32 [58, 36, 68]
70 Ops.ADD dtypes.f32 [40, 69]
71 Ops.STORE dtypes.void [27, 70]
72 Ops.END dtypes.void [71, 25]
73 Ops.END dtypes.void [72, 19]
74 Ops.CONST dtypes.weakint [] 1
75 Ops.STACK dtypes.void []
76 Ops.PARAM dtypes.i32 [75] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
77 Ops.PARAM dtypes.i32 [75] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
78 Ops.ADD dtypes.i32 [76, 77]
79 Ops.SUB dtypes.i32 [78, 4]
80 Ops.CONST dtypes.weakint [] 7
81 Ops.MUL dtypes.i32 [79, 80]
82 Ops.ADD dtypes.i32 [74, 81]
83 Ops.CONST dtypes.weakint [] 36
84 Ops.MUL dtypes.i32 [79, 83]
85 Ops.CONST dtypes.weakint [] 12
86 Ops.MUL dtypes.i32 [79, 85]
87 Ops.CONST dtypes.weakint [] -1
88 Ops.XOR dtypes.i32 [86, 87]
89 Ops.CONST dtypes.weakint [] -121
90 Ops.MAX dtypes.i32 [88, 89]
91 Ops.XOR dtypes.i32 [90, 87]
92 Ops.MUL dtypes.i32 [91, 29]
93 Ops.ADD dtypes.i32 [92, 86]
94 Ops.SINK dtypes.void [73] KernelInfo(name="E_(p1+p2)_3", estimates=Estimates(ops=%82, lds=%84, mem=%93), optimized=True, split=(%78, 7, 8))
95 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 29, 30, 31, 32, 37, 38, 41, 42, 43, 44, 62, 63, 64, 65, 0, 8, 18, 21, 22, 28, 33, 35, 36, 45, 46, 47, 48, 51, 59, 60, 66, 19, 20, 23, 24, 39, 49, 61, 67, 68, 25, 26, 34, 40, 50, 52, 53, 54, 55, 56, 57, 58, 69, 27, 70, 71, 72, 73, 94]
96 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_28p12Bp229_3(unsigned char* restrict args_56) {\n  unsigned long val0 = (*(((unsigned long*)(args_56))+0));\n  int val1 = (*(((int*)(args_56))+10));\n  int val2 = (*(((int*)(args_56))+11));\n  unsigned long val3 = (*(((unsigned long*)(args_56))+2));\n  int val4 = (*(((int*)(args_56))+2));\n  unsigned long val5 = (*(((unsigned long*)(args_56))+4));\n  int val6 = (*(((int*)(args_56))+6));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    int alu1 = (alu0*3);\n    _Bool alu2 = (alu0<val4);\n    for (int Lidx1 = 0; Lidx1 < 3; Lidx1++) {\n      int alu3 = (alu1+Lidx1);\n      float val7 = (alu2?*(((float*)(val3))+alu3):0.0f);\n      int alu4 = ((val4*-3)+alu1+Lidx1);\n      int alu5 = (alu4%30);\n      int alu6 = (((alu5!=0)&(alu4<0))?30:0);\n      float val8 = (((alu2==0)&(alu0<(val4+val6)))?*(((float*)(val5))+(alu5+alu6)):0.0f);\n      *(((float*)(val0))+alu3) = (val7+val8);\n    }\n  }\n}\n"
97 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_28p12Bp229_3(unsigned char* restrict args_56) {\n  unsigned long val0 = (*(((unsigned long*)(args_56))+0));\n  int val1 = (*(((int*)(args_56))+10));\n  int val2 = (*(((int*)(args_56))+11));\n  unsigned long val3 = (*(((unsigned long*)(args_56))+2));\n  int val4 = (*(((int*)(args_56))+2));\n  unsigned long val5 = (*(((unsigned long*)(args_56))+4));\n  int val6 = (*(((int*)(args_56))+6));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    int alu1 = (alu0*3);\n    _Bool alu2 = (alu0<val4);\n    for (int Lidx1 = 0; Lidx1 < 3; Lidx1++) {\n      int alu3 = (alu1+Lidx1);\n      float val7 = (alu2?*(((float*)(val3))+alu3):0.0f);\n      int alu4 = ((val4*-3)+alu1+Lidx1);\n      int alu5 = (alu4%30);\n      int alu6 = (((alu5!=0)&(alu4<0))?30:0);\n      float val8 = (((alu2==0)&(alu0<(val4+val6)))?*(((float*)(val5))+(alu5+alu6)):0.0f);\n      *(((float*)(val0))+alu3) = (val7+val8);\n    }\n  }\n}\n"
98 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
99 Ops.PARAM dtypes.i32 [75] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
100 Ops.PARAM dtypes.f32 [28] ParamArg(slot=4, dtype=dtypes.f32)
101 Ops.PARAM dtypes.i32 [75] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
102 Ops.PARAM dtypes.f32 [28] ParamArg(slot=6, dtype=dtypes.f32)
103 Ops.PARAM dtypes.i32 [75] ParamArg(slot=7, dtype=dtypes.i32, vmin_vmax=(0, 20), name="block_lo", addrspace=AddrSpace.ALU)
104 Ops.PARAM dtypes.i32 [75] ParamArg(slot=8, dtype=dtypes.i32, vmin_vmax=(0, 20), name="block_hi", addrspace=AddrSpace.ALU)
105 Ops.PROGRAM dtypes.void [94, 95, 96, 97] ProgramInfo(global_size=(%78, 1, 1), params=(%98, %99, %100, %101, %102, %103, %104), globals=(0, 4, 6), outs=(0,), ins=(4, 6), target=Target(device="CPU", arch="x86_64,x86-64"))
106 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
107 Ops.PARAM dtypes.weakint [75] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
108 Ops.PARAM dtypes.weakint [75] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="j", addrspace=AddrSpace.ALU)
109 Ops.PARAM dtypes.f32 [28] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
110 Ops.PARAM dtypes.f32 [28] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
111 Ops.CALL dtypes.void [105, 106, 107, 108, 107, 109, 108, 110] CallInfo()
112 Ops.LINEAR dtypes.void [111]

