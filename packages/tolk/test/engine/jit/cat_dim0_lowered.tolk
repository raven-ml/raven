# tolk D80 D141 D151 golden=90640895f1b6c3d2880f8d7f37df91d4
0 Ops.CONST dtypes.weakint [] 36
1 Ops.CONST dtypes.weakint [] 48
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.f32 [0, 7] ParamArg(slot=0, dtype=dtypes.f32)
9 Ops.BITCAST dtypes.i32 [2] dtypes.i32
10 Ops.CONST dtypes.weakint [] 8
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.INDEX dtypes.i32 [9, 11]
13 Ops.LOAD dtypes.i32 [12]
14 Ops.CONST dtypes.weakint [] 9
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
33 Ops.REFPARAM dtypes.f32 [28, 32] ParamArg(slot=3, dtype=dtypes.f32)
34 Ops.INDEX dtypes.f32 [33, 26]
35 Ops.CONST dtypes.weakfloat [] 0.0
36 Ops.CAST dtypes.f32 [35] dtypes.f32
37 Ops.INDEX dtypes.i32 [9, 30]
38 Ops.LOAD dtypes.i32 [37]
39 Ops.CMPLT dtypes.bool [20, 38]
40 Ops.LOAD dtypes.f32 [34, 36, 39]
41 Ops.CONST dtypes.weakint [] 6
42 Ops.INDEX dtypes.u64 [3, 22]
43 Ops.LOAD dtypes.u64 [42]
44 Ops.REFPARAM dtypes.f32 [41, 43] ParamArg(slot=4, dtype=dtypes.f32)
45 Ops.CONST dtypes.weakint [] -3
46 Ops.CAST dtypes.i32 [45] dtypes.i32
47 Ops.MUL dtypes.i32 [38, 46]
48 Ops.ADD dtypes.i32 [47, 23]
49 Ops.ADD dtypes.i32 [48, 25]
50 Ops.CAST dtypes.i32 [41] dtypes.i32
51 Ops.TRUNCMOD dtypes.i32 [49, 50]
52 Ops.CMPNE dtypes.bool [51, 5]
53 Ops.CMPLT dtypes.bool [49, 5]
54 Ops.AND dtypes.bool [52, 53]
55 Ops.WHERE dtypes.i32 [54, 50, 5]
56 Ops.ADD dtypes.i32 [51, 55]
57 Ops.INDEX dtypes.f32 [44, 56]
58 Ops.CONST dtypes.bool [] False
59 Ops.CAST dtypes.bool [58] dtypes.bool
60 Ops.CMPEQ dtypes.bool [39, 59]
61 Ops.ADD dtypes.i32 [38, 30]
62 Ops.CMPLT dtypes.bool [20, 61]
63 Ops.AND dtypes.bool [60, 62]
64 Ops.LOAD dtypes.f32 [57, 36, 63]
65 Ops.ADD dtypes.f32 [40, 64]
66 Ops.STORE dtypes.void [27, 65]
67 Ops.END dtypes.void [66, 25]
68 Ops.END dtypes.void [67, 19]
69 Ops.CONST dtypes.weakint [] 1
70 Ops.STACK dtypes.void []
71 Ops.PARAM dtypes.i32 [70] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
72 Ops.ADD dtypes.i32 [71, 29]
73 Ops.SUB dtypes.i32 [72, 4]
74 Ops.CONST dtypes.weakint [] 7
75 Ops.MUL dtypes.i32 [73, 74]
76 Ops.ADD dtypes.i32 [69, 75]
77 Ops.MUL dtypes.i32 [73, 0]
78 Ops.CONST dtypes.weakint [] 12
79 Ops.MUL dtypes.i32 [73, 78]
80 Ops.CONST dtypes.weakint [] -1
81 Ops.XOR dtypes.i32 [79, 80]
82 Ops.CONST dtypes.weakint [] -121
83 Ops.MAX dtypes.i32 [81, 82]
84 Ops.XOR dtypes.i32 [83, 80]
85 Ops.ADD dtypes.i32 [84, 79]
86 Ops.CONST dtypes.weakint [] 24
87 Ops.ADD dtypes.i32 [85, 86]
88 Ops.SINK dtypes.void [68] KernelInfo(name="E_(p1+2)_3", estimates=Estimates(ops=%76, lds=%77, mem=%87), optimized=True, split=(%72, 5, 6))
89 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 29, 30, 31, 32, 37, 38, 21, 22, 42, 43, 0, 8, 18, 28, 33, 35, 36, 41, 44, 45, 46, 47, 50, 58, 59, 61, 19, 20, 23, 24, 39, 48, 60, 62, 63, 25, 26, 34, 40, 49, 51, 52, 53, 54, 55, 56, 57, 64, 27, 65, 66, 67, 68, 88]
90 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_28p12B229_3(unsigned char* restrict args_48) {\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  unsigned long val3 = (*(((unsigned long*)(args_48))+2));\n  int val4 = (*(((int*)(args_48))+2));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+3));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    int alu1 = (alu0*3);\n    _Bool alu2 = (alu0<val4);\n    for (int Lidx1 = 0; Lidx1 < 3; Lidx1++) {\n      int alu3 = (alu1+Lidx1);\n      float val6 = (alu2?*(((float*)(val3))+alu3):0.0f);\n      int alu4 = ((val4*-3)+alu1+Lidx1);\n      int alu5 = (alu4%6);\n      int alu6 = (((alu5!=0)&(alu4<0))?6:0);\n      float val7 = (((alu2==0)&(alu0<(val4+2)))?*(((float*)(val5))+(alu5+alu6)):0.0f);\n      *(((float*)(val0))+alu3) = (val6+val7);\n    }\n  }\n}\n"
91 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_28p12B229_3(unsigned char* restrict args_48) {\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  unsigned long val3 = (*(((unsigned long*)(args_48))+2));\n  int val4 = (*(((int*)(args_48))+2));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+3));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    int alu1 = (alu0*3);\n    _Bool alu2 = (alu0<val4);\n    for (int Lidx1 = 0; Lidx1 < 3; Lidx1++) {\n      int alu3 = (alu1+Lidx1);\n      float val6 = (alu2?*(((float*)(val3))+alu3):0.0f);\n      int alu4 = ((val4*-3)+alu1+Lidx1);\n      int alu5 = (alu4%6);\n      int alu6 = (((alu5!=0)&(alu4<0))?6:0);\n      float val7 = (((alu2==0)&(alu0<(val4+2)))?*(((float*)(val5))+(alu5+alu6)):0.0f);\n      *(((float*)(val0))+alu3) = (val6+val7);\n    }\n  }\n}\n"
92 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
93 Ops.PARAM dtypes.i32 [70] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
94 Ops.PARAM dtypes.f32 [28] ParamArg(slot=3, dtype=dtypes.f32)
95 Ops.PARAM dtypes.f32 [41] ParamArg(slot=4, dtype=dtypes.f32)
96 Ops.PARAM dtypes.i32 [70] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(0, 12), name="block_lo", addrspace=AddrSpace.ALU)
97 Ops.PARAM dtypes.i32 [70] ParamArg(slot=6, dtype=dtypes.i32, vmin_vmax=(0, 12), name="block_hi", addrspace=AddrSpace.ALU)
98 Ops.PROGRAM dtypes.void [88, 89, 90, 91] ProgramInfo(global_size=(%72, 1, 1), params=(%92, %93, %94, %95, %96, %97), globals=(0, 3, 4), outs=(0,), ins=(3, 4), target=Target(device="CPU", arch="x86_64,x86-64"))
99 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
100 Ops.PARAM dtypes.weakint [70] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
101 Ops.PARAM dtypes.f32 [28] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
102 Ops.PARAM dtypes.f32 [41] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
103 Ops.CALL dtypes.void [98, 99, 100, 100, 101, 102] CallInfo()
104 Ops.LINEAR dtypes.void [103]

