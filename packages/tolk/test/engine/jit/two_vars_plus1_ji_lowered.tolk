# tolk D25 D80 D141 D151 golden=7033403a71be1befa3e991ef4ea1edb3
0 Ops.CONST dtypes.weakint [] 100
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
19 Ops.RANGE dtypes.i32 [18] (AxisType.WEAK, 1)
20 Ops.ADD dtypes.i32 [13, 19]
21 Ops.CONST dtypes.weakint [] 10
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.MUL dtypes.i32 [20, 22]
24 Ops.CONST dtypes.weakint [] 2
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.INDEX dtypes.i32 [9, 25]
27 Ops.LOAD dtypes.i32 [26]
28 Ops.AFTER dtypes.i32 [27, 19]
29 Ops.RANGE dtypes.i32 [28] (AxisType.WEAK, 2)
30 Ops.ADD dtypes.i32 [23, 29]
31 Ops.INDEX dtypes.f32 [8, 30]
32 Ops.CONST dtypes.weakint [] 30
33 Ops.INDEX dtypes.u64 [3, 25]
34 Ops.LOAD dtypes.u64 [33]
35 Ops.REFPARAM dtypes.f32 [32, 34] ParamArg(slot=3, dtype=dtypes.f32)
36 Ops.CONST dtypes.weakint [] 3
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.MUL dtypes.i32 [20, 37]
39 Ops.ADD dtypes.i32 [38, 25]
40 Ops.INDEX dtypes.f32 [35, 39]
41 Ops.LOAD dtypes.f32 [40]
42 Ops.INDEX dtypes.u64 [3, 37]
43 Ops.LOAD dtypes.u64 [42]
44 Ops.REFPARAM dtypes.f32 [32, 43] ParamArg(slot=4, dtype=dtypes.f32)
45 Ops.CONST dtypes.weakint [] 20
46 Ops.CAST dtypes.i32 [45] dtypes.i32
47 Ops.ADD dtypes.i32 [29, 46]
48 Ops.INDEX dtypes.f32 [44, 47]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.CONST dtypes.weakint [] 1
51 Ops.CAST dtypes.i32 [50] dtypes.i32
52 Ops.ADD dtypes.i32 [38, 51]
53 Ops.INDEX dtypes.f32 [35, 52]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.ADD dtypes.i32 [29, 22]
56 Ops.INDEX dtypes.f32 [44, 55]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.INDEX dtypes.f32 [35, 38]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.INDEX dtypes.f32 [44, 29]
61 Ops.LOAD dtypes.f32 [60]
62 Ops.MUL dtypes.f32 [59, 61]
63 Ops.MULACC dtypes.f32 [54, 57, 62]
64 Ops.MULACC dtypes.f32 [41, 49, 63]
65 Ops.CONST dtypes.weakfloat [] 1.0
66 Ops.CAST dtypes.f32 [65] dtypes.f32
67 Ops.ADD dtypes.f32 [64, 66]
68 Ops.STORE dtypes.void [31, 67]
69 Ops.END dtypes.void [68, 29]
70 Ops.END dtypes.void [69, 19]
71 Ops.STACK dtypes.void []
72 Ops.PARAM dtypes.i32 [71] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
73 Ops.SUB dtypes.i32 [72, 4]
74 Ops.PARAM dtypes.i32 [71] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
75 Ops.MUL dtypes.i32 [73, 74]
76 Ops.CONST dtypes.weakint [] 6
77 Ops.MUL dtypes.i32 [75, 76]
78 Ops.CONST dtypes.weakint [] 12
79 Ops.MUL dtypes.i32 [73, 78]
80 Ops.CONST dtypes.weakint [] 16
81 Ops.MUL dtypes.i32 [75, 80]
82 Ops.ADD dtypes.i32 [79, 81]
83 Ops.CONST dtypes.weakint [] 4
84 Ops.MUL dtypes.i32 [83, 75]
85 Ops.CONST dtypes.weakint [] -1
86 Ops.XOR dtypes.i32 [84, 85]
87 Ops.CONST dtypes.weakint [] -121
88 Ops.MAX dtypes.i32 [86, 87]
89 Ops.XOR dtypes.i32 [88, 85]
90 Ops.ADD dtypes.i32 [89, 84]
91 Ops.XOR dtypes.i32 [90, 85]
92 Ops.MAX dtypes.i32 [91, 87]
93 Ops.XOR dtypes.i32 [92, 85]
94 Ops.ADD dtypes.i32 [93, 84]
95 Ops.XOR dtypes.i32 [94, 85]
96 Ops.MAX dtypes.i32 [95, 87]
97 Ops.XOR dtypes.i32 [96, 85]
98 Ops.ADD dtypes.i32 [79, 97]
99 Ops.ADD dtypes.i32 [98, 84]
100 Ops.SINK dtypes.void [70] KernelInfo(name="r_p1_p2_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST)),), estimates=Estimates(ops=%77, lds=%82, mem=%99), optimized=True, split=(%72, 5, 6))
101 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 24, 25, 26, 27, 33, 34, 36, 37, 42, 43, 0, 8, 18, 21, 22, 32, 35, 44, 45, 46, 50, 51, 65, 66, 19, 20, 38, 39, 40, 41, 52, 53, 54, 58, 59, 23, 28, 29, 47, 48, 49, 55, 56, 57, 60, 61, 30, 31, 62, 63, 64, 67, 68, 69, 70, 100]
102 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void r_p1_p2_3(unsigned char* restrict args_48) {\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  int val3 = (*(((int*)(args_48))+2));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+2));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+3));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    int alu1 = (alu0*3);\n    float val6 = (*(((float*)(val4))+(alu1+2)));\n    float val7 = (*(((float*)(val4))+(alu1+1)));\n    float val8 = (*(((float*)(val4))+alu1));\n    for (int Lidx2 = 0; Lidx2 < val3; Lidx2++) {\n      float val9 = (*(((float*)(val5))+(Lidx2+20)));\n      float val10 = (*(((float*)(val5))+(Lidx2+10)));\n      float val11 = (*(((float*)(val5))+Lidx2));\n      *(((float*)(val0))+((alu0*10)+Lidx2)) = (__builtin_fmaf(val6,val9,__builtin_fmaf(val7,val10,(val8*val11)))+1.0f);\n    }\n  }\n}\n"
103 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void r_p1_p2_3(unsigned char* restrict args_48) {\n  unsigned long val0 = (*(((unsigned long*)(args_48))+0));\n  int val1 = (*(((int*)(args_48))+8));\n  int val2 = (*(((int*)(args_48))+9));\n  int val3 = (*(((int*)(args_48))+2));\n  unsigned long val4 = (*(((unsigned long*)(args_48))+2));\n  unsigned long val5 = (*(((unsigned long*)(args_48))+3));\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    int alu1 = (alu0*3);\n    float val6 = (*(((float*)(val4))+(alu1+2)));\n    float val7 = (*(((float*)(val4))+(alu1+1)));\n    float val8 = (*(((float*)(val4))+alu1));\n    for (int Lidx2 = 0; Lidx2 < val3; Lidx2++) {\n      float val9 = (*(((float*)(val5))+(Lidx2+20)));\n      float val10 = (*(((float*)(val5))+(Lidx2+10)));\n      float val11 = (*(((float*)(val5))+Lidx2));\n      *(((float*)(val0))+((alu0*10)+Lidx2)) = (__builtin_fmaf(val6,val9,__builtin_fmaf(val7,val10,(val8*val11)))+1.0f);\n    }\n  }\n}\n"
104 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
105 Ops.PARAM dtypes.f32 [32] ParamArg(slot=3, dtype=dtypes.f32)
106 Ops.PARAM dtypes.f32 [32] ParamArg(slot=4, dtype=dtypes.f32)
107 Ops.PARAM dtypes.i32 [71] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_lo", addrspace=AddrSpace.ALU)
108 Ops.PARAM dtypes.i32 [71] ParamArg(slot=6, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_hi", addrspace=AddrSpace.ALU)
109 Ops.PROGRAM dtypes.void [100, 101, 102, 103] ProgramInfo(global_size=(%72, 1, 1), params=(%104, %74, %105, %106, %107, %108), globals=(0, 3, 4), outs=(0,), ins=(3, 4), target=Target(device="CPU", arch="x86_64,x86-64"))
110 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
111 Ops.PARAM dtypes.weakint [71] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="j", addrspace=AddrSpace.ALU)
112 Ops.PARAM dtypes.weakint [71] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
113 Ops.PARAM dtypes.f32 [32] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
114 Ops.PARAM dtypes.f32 [32] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
115 Ops.CALL dtypes.void [109, 110, 111, 112, 113, 114] CallInfo()
116 Ops.LINEAR dtypes.void [115]

