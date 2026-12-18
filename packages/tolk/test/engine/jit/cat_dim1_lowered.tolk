# tolk D80 D141 D151 golden=6a3541f61801b091c87973f36da99b55
0 Ops.CONST dtypes.weakint [] 36
1 Ops.CONST dtypes.weakint [] 48
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.f32 [0, 7] ParamArg(slot=0, dtype=dtypes.f32)
9 Ops.CONST dtypes.weakint [] 3
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.RANGE dtypes.i32 [10] (AxisType.WEAK, 0)
12 Ops.CONST dtypes.weakint [] 12
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.MUL dtypes.i32 [11, 13]
15 Ops.BITCAST dtypes.i32 [2] dtypes.i32
16 Ops.CONST dtypes.weakint [] 8
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.INDEX dtypes.i32 [15, 17]
19 Ops.LOAD dtypes.i32 [18]
20 Ops.CONST dtypes.weakint [] 9
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.INDEX dtypes.i32 [15, 21]
23 Ops.LOAD dtypes.i32 [22]
24 Ops.SUB dtypes.i32 [23, 19]
25 Ops.AFTER dtypes.i32 [24, 11]
26 Ops.RANGE dtypes.i32 [25] (AxisType.WEAK, 1)
27 Ops.ADD dtypes.i32 [19, 26]
28 Ops.ADD dtypes.i32 [14, 27]
29 Ops.INDEX dtypes.f32 [8, 28]
30 Ops.CONST dtypes.weakint [] 30
31 Ops.CONST dtypes.weakint [] 2
32 Ops.CAST dtypes.i32 [31] dtypes.i32
33 Ops.INDEX dtypes.u64 [3, 32]
34 Ops.LOAD dtypes.u64 [33]
35 Ops.REFPARAM dtypes.f32 [30, 34] ParamArg(slot=3, dtype=dtypes.f32)
36 Ops.CONST dtypes.weakint [] 10
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.MUL dtypes.i32 [11, 37]
39 Ops.ADD dtypes.i32 [38, 27]
40 Ops.INDEX dtypes.f32 [35, 39]
41 Ops.CONST dtypes.weakfloat [] 0.0
42 Ops.CAST dtypes.f32 [41] dtypes.f32
43 Ops.INDEX dtypes.i32 [15, 32]
44 Ops.LOAD dtypes.i32 [43]
45 Ops.CMPLT dtypes.bool [27, 44]
46 Ops.LOAD dtypes.f32 [40, 42, 45]
47 Ops.CONST dtypes.weakint [] 6
48 Ops.INDEX dtypes.u64 [3, 10]
49 Ops.LOAD dtypes.u64 [48]
50 Ops.REFPARAM dtypes.f32 [47, 49] ParamArg(slot=4, dtype=dtypes.f32)
51 Ops.SUB dtypes.i32 [27, 44]
52 Ops.CONST dtypes.weakint [] 1
53 Ops.CAST dtypes.i32 [52] dtypes.i32
54 Ops.SHL dtypes.i32 [11, 53]
55 Ops.ADD dtypes.i32 [51, 54]
56 Ops.CAST dtypes.i32 [47] dtypes.i32
57 Ops.TRUNCMOD dtypes.i32 [55, 56]
58 Ops.CMPNE dtypes.bool [57, 5]
59 Ops.CMPLT dtypes.bool [55, 5]
60 Ops.AND dtypes.bool [58, 59]
61 Ops.WHERE dtypes.i32 [60, 56, 5]
62 Ops.ADD dtypes.i32 [57, 61]
63 Ops.INDEX dtypes.f32 [50, 62]
64 Ops.CONST dtypes.bool [] False
65 Ops.CAST dtypes.bool [64] dtypes.bool
66 Ops.CMPEQ dtypes.bool [45, 65]
67 Ops.ADD dtypes.i32 [44, 32]
68 Ops.CMPLT dtypes.bool [27, 67]
69 Ops.AND dtypes.bool [66, 68]
70 Ops.LOAD dtypes.f32 [63, 42, 69]
71 Ops.ADD dtypes.f32 [46, 70]
72 Ops.STORE dtypes.void [29, 71]
73 Ops.END dtypes.void [72, 26]
74 Ops.END dtypes.void [73, 11]
75 Ops.STACK dtypes.void []
76 Ops.PARAM dtypes.i32 [75] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
77 Ops.ADD dtypes.i32 [76, 31]
78 Ops.SUB dtypes.i32 [77, 4]
79 Ops.CONST dtypes.weakint [] 15
80 Ops.MUL dtypes.i32 [78, 79]
81 Ops.ADD dtypes.i32 [52, 80]
82 Ops.MUL dtypes.i32 [78, 0]
83 Ops.MUL dtypes.i32 [78, 12]
84 Ops.CONST dtypes.weakint [] -1
85 Ops.XOR dtypes.i32 [83, 84]
86 Ops.CONST dtypes.weakint [] -121
87 Ops.MAX dtypes.i32 [85, 86]
88 Ops.XOR dtypes.i32 [87, 84]
89 Ops.ADD dtypes.i32 [88, 83]
90 Ops.CONST dtypes.weakint [] 24
91 Ops.ADD dtypes.i32 [89, 90]
92 Ops.SINK dtypes.void [74] KernelInfo(name="E_3_(p1+2)", estimates=Estimates(ops=%81, lds=%82, mem=%91), optimized=True, split=(%77, 5, 6))
93 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 15, 16, 17, 18, 19, 20, 21, 22, 23, 31, 32, 33, 34, 43, 44, 9, 10, 48, 49, 0, 8, 12, 13, 24, 30, 35, 36, 37, 41, 42, 47, 50, 52, 53, 56, 64, 65, 67, 11, 14, 25, 38, 54, 26, 27, 39, 40, 45, 46, 51, 55, 57, 58, 59, 60, 61, 62, 63, 66, 68, 69, 70, 28, 29, 71, 72, 73, 74, 92]
94 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_3_28p12B229(unsigned char* restrict args_48) {\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  unsigned long val3 = (*(((unsigned long*)(args_48))+2));\n  int val4 = (*(((int*)(args_48))+2));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+3));\n  for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n    for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n      int alu0 = (val1+Lidx1);\n      _Bool alu1 = (alu0<val4);\n      float val6 = (alu1?*(((float*)(val3))+((Lidx0*10)+alu0)):0.0f);\n      int alu2 = ((alu0-val4)+(Lidx0<<1));\n      int alu3 = (alu2%6);\n      int alu4 = (((alu3!=0)&(alu2<0))?6:0);\n      float val7 = (((alu1==0)&(alu0<(val4+2)))?*(((float*)(val5))+(alu3+alu4)):0.0f);\n      *(((float*)(val0))+((Lidx0*12)+alu0)) = (val6+val7);\n    }\n  }\n}\n"
95 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_3_28p12B229(unsigned char* restrict args_48) {\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  unsigned long val3 = (*(((unsigned long*)(args_48))+2));\n  int val4 = (*(((int*)(args_48))+2));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+3));\n  for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n    for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n      int alu0 = (val1+Lidx1);\n      _Bool alu1 = (alu0<val4);\n      float val6 = (alu1?*(((float*)(val3))+((Lidx0*10)+alu0)):0.0f);\n      int alu2 = ((alu0-val4)+(Lidx0<<1));\n      int alu3 = (alu2%6);\n      int alu4 = (((alu3!=0)&(alu2<0))?6:0);\n      float val7 = (((alu1==0)&(alu0<(val4+2)))?*(((float*)(val5))+(alu3+alu4)):0.0f);\n      *(((float*)(val0))+((Lidx0*12)+alu0)) = (val6+val7);\n    }\n  }\n}\n"
96 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
97 Ops.PARAM dtypes.i32 [75] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
98 Ops.PARAM dtypes.f32 [30] ParamArg(slot=3, dtype=dtypes.f32)
99 Ops.PARAM dtypes.f32 [47] ParamArg(slot=4, dtype=dtypes.f32)
100 Ops.PARAM dtypes.i32 [75] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(0, 12), name="block_lo", addrspace=AddrSpace.ALU)
101 Ops.PARAM dtypes.i32 [75] ParamArg(slot=6, dtype=dtypes.i32, vmin_vmax=(0, 12), name="block_hi", addrspace=AddrSpace.ALU)
102 Ops.PROGRAM dtypes.void [92, 93, 94, 95] ProgramInfo(global_size=(%77, 1, 1), params=(%96, %97, %98, %99, %100, %101), globals=(0, 3, 4), outs=(0,), ins=(3, 4), target=Target(device="CPU", arch="x86_64,x86-64"))
103 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
104 Ops.PARAM dtypes.weakint [75] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
105 Ops.PARAM dtypes.f32 [30] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
106 Ops.PARAM dtypes.f32 [47] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
107 Ops.CALL dtypes.void [102, 103, 104, 104, 105, 106] CallInfo()
108 Ops.LINEAR dtypes.void [107]

