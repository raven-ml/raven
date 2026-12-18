# tolk D80 D141 D151 golden=63f2a1f316353d1fcfd042a1e5c8493d
0 Ops.CONST dtypes.weakint [] 60
1 Ops.CONST dtypes.weakint [] 56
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
12 Ops.CONST dtypes.weakint [] 20
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.MUL dtypes.i32 [11, 13]
15 Ops.BITCAST dtypes.i32 [2] dtypes.i32
16 Ops.CONST dtypes.weakint [] 10
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.INDEX dtypes.i32 [15, 17]
19 Ops.LOAD dtypes.i32 [18]
20 Ops.CONST dtypes.weakint [] 11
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
35 Ops.REFPARAM dtypes.f32 [30, 34] ParamArg(slot=4, dtype=dtypes.f32)
36 Ops.MUL dtypes.i32 [11, 17]
37 Ops.ADD dtypes.i32 [36, 27]
38 Ops.INDEX dtypes.f32 [35, 37]
39 Ops.CONST dtypes.weakfloat [] 0.0
40 Ops.CAST dtypes.f32 [39] dtypes.f32
41 Ops.INDEX dtypes.i32 [15, 32]
42 Ops.LOAD dtypes.i32 [41]
43 Ops.CMPLT dtypes.bool [27, 42]
44 Ops.LOAD dtypes.f32 [38, 40, 43]
45 Ops.CONST dtypes.weakint [] 4
46 Ops.CAST dtypes.i32 [45] dtypes.i32
47 Ops.INDEX dtypes.u64 [3, 46]
48 Ops.LOAD dtypes.u64 [47]
49 Ops.REFPARAM dtypes.f32 [30, 48] ParamArg(slot=6, dtype=dtypes.f32)
50 Ops.SUB dtypes.i32 [27, 42]
51 Ops.ADD dtypes.i32 [50, 36]
52 Ops.CAST dtypes.i32 [30] dtypes.i32
53 Ops.TRUNCMOD dtypes.i32 [51, 52]
54 Ops.CMPNE dtypes.bool [53, 5]
55 Ops.CMPLT dtypes.bool [51, 5]
56 Ops.AND dtypes.bool [54, 55]
57 Ops.WHERE dtypes.i32 [56, 52, 5]
58 Ops.ADD dtypes.i32 [53, 57]
59 Ops.INDEX dtypes.f32 [49, 58]
60 Ops.CONST dtypes.bool [] False
61 Ops.CAST dtypes.bool [60] dtypes.bool
62 Ops.CMPEQ dtypes.bool [43, 61]
63 Ops.CONST dtypes.weakint [] 6
64 Ops.CAST dtypes.i32 [63] dtypes.i32
65 Ops.INDEX dtypes.i32 [15, 64]
66 Ops.LOAD dtypes.i32 [65]
67 Ops.ADD dtypes.i32 [42, 66]
68 Ops.CMPLT dtypes.bool [27, 67]
69 Ops.AND dtypes.bool [62, 68]
70 Ops.LOAD dtypes.f32 [59, 40, 69]
71 Ops.ADD dtypes.f32 [44, 70]
72 Ops.STORE dtypes.void [29, 71]
73 Ops.END dtypes.void [72, 26]
74 Ops.END dtypes.void [73, 11]
75 Ops.CONST dtypes.weakint [] 1
76 Ops.STACK dtypes.void []
77 Ops.PARAM dtypes.i32 [76] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
78 Ops.PARAM dtypes.i32 [76] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
79 Ops.ADD dtypes.i32 [77, 78]
80 Ops.SUB dtypes.i32 [79, 4]
81 Ops.CONST dtypes.weakint [] 15
82 Ops.MUL dtypes.i32 [80, 81]
83 Ops.ADD dtypes.i32 [75, 82]
84 Ops.CONST dtypes.weakint [] 36
85 Ops.MUL dtypes.i32 [80, 84]
86 Ops.CONST dtypes.weakint [] 12
87 Ops.MUL dtypes.i32 [80, 86]
88 Ops.CONST dtypes.weakint [] -1
89 Ops.XOR dtypes.i32 [87, 88]
90 Ops.CONST dtypes.weakint [] -121
91 Ops.MAX dtypes.i32 [89, 90]
92 Ops.XOR dtypes.i32 [91, 88]
93 Ops.MUL dtypes.i32 [92, 31]
94 Ops.ADD dtypes.i32 [93, 87]
95 Ops.SINK dtypes.void [74] KernelInfo(name="E_3_(p1+p2)", estimates=Estimates(ops=%83, lds=%85, mem=%94), optimized=True, split=(%79, 7, 8))
96 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 15, 16, 17, 18, 19, 20, 21, 22, 23, 31, 32, 33, 34, 41, 42, 45, 46, 47, 48, 63, 64, 65, 66, 0, 8, 9, 10, 12, 13, 24, 30, 35, 39, 40, 49, 52, 60, 61, 67, 11, 14, 25, 36, 26, 27, 37, 38, 43, 44, 50, 51, 53, 54, 55, 56, 57, 58, 59, 62, 68, 69, 70, 28, 29, 71, 72, 73, 74, 95]
97 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_3_28p12Bp229(unsigned char* restrict args_56) {\n  unsigned long val0 = (*(((unsigned long*)(args_56))+0));\n  int val1 = (*(((int*)(args_56))+10));\n  int val2 = (*(((int*)(args_56))+11));\n  unsigned long val3 = (*(((unsigned long*)(args_56))+2));\n  int val4 = (*(((int*)(args_56))+2));\n  unsigned long val5 = (*(((unsigned long*)(args_56))+4));\n  int val6 = (*(((int*)(args_56))+6));\n  for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n    int alu0 = (Lidx0*10);\n    for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n      int alu1 = (val1+Lidx1);\n      _Bool alu2 = (alu1<val4);\n      float val7 = (alu2?*(((float*)(val3))+(alu0+alu1)):0.0f);\n      int alu3 = ((alu1-val4)+alu0);\n      int alu4 = (alu3%30);\n      int alu5 = (((alu4!=0)&(alu3<0))?30:0);\n      float val8 = (((alu2==0)&(alu1<(val4+val6)))?*(((float*)(val5))+(alu4+alu5)):0.0f);\n      *(((float*)(val0))+((Lidx0*20)+alu1)) = (val7+val8);\n    }\n  }\n}\n"
98 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_3_28p12Bp229(unsigned char* restrict args_56) {\n  unsigned long val0 = (*(((unsigned long*)(args_56))+0));\n  int val1 = (*(((int*)(args_56))+10));\n  int val2 = (*(((int*)(args_56))+11));\n  unsigned long val3 = (*(((unsigned long*)(args_56))+2));\n  int val4 = (*(((int*)(args_56))+2));\n  unsigned long val5 = (*(((unsigned long*)(args_56))+4));\n  int val6 = (*(((int*)(args_56))+6));\n  for (int Lidx0 = 0; Lidx0 < 3; Lidx0++) {\n    int alu0 = (Lidx0*10);\n    for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n      int alu1 = (val1+Lidx1);\n      _Bool alu2 = (alu1<val4);\n      float val7 = (alu2?*(((float*)(val3))+(alu0+alu1)):0.0f);\n      int alu3 = ((alu1-val4)+alu0);\n      int alu4 = (alu3%30);\n      int alu5 = (((alu4!=0)&(alu3<0))?30:0);\n      float val8 = (((alu2==0)&(alu1<(val4+val6)))?*(((float*)(val5))+(alu4+alu5)):0.0f);\n      *(((float*)(val0))+((Lidx0*20)+alu1)) = (val7+val8);\n    }\n  }\n}\n"
99 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
100 Ops.PARAM dtypes.i32 [76] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
101 Ops.PARAM dtypes.f32 [30] ParamArg(slot=4, dtype=dtypes.f32)
102 Ops.PARAM dtypes.i32 [76] ParamArg(slot=5, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
103 Ops.PARAM dtypes.f32 [30] ParamArg(slot=6, dtype=dtypes.f32)
104 Ops.PARAM dtypes.i32 [76] ParamArg(slot=7, dtype=dtypes.i32, vmin_vmax=(0, 20), name="block_lo", addrspace=AddrSpace.ALU)
105 Ops.PARAM dtypes.i32 [76] ParamArg(slot=8, dtype=dtypes.i32, vmin_vmax=(0, 20), name="block_hi", addrspace=AddrSpace.ALU)
106 Ops.PROGRAM dtypes.void [95, 96, 97, 98] ProgramInfo(global_size=(%79, 1, 1), params=(%99, %100, %101, %102, %103, %104, %105), globals=(0, 4, 6), outs=(0,), ins=(4, 6), target=Target(device="CPU", arch="x86_64,x86-64"))
107 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
108 Ops.PARAM dtypes.weakint [76] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="i", addrspace=AddrSpace.ALU)
109 Ops.PARAM dtypes.weakint [76] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="j", addrspace=AddrSpace.ALU)
110 Ops.PARAM dtypes.f32 [30] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
111 Ops.PARAM dtypes.f32 [30] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
112 Ops.CALL dtypes.void [106, 107, 108, 109, 108, 110, 109, 111] CallInfo()
113 Ops.LINEAR dtypes.void [112]

