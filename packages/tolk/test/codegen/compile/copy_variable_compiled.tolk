# tolk D80 D141 D151 golden=fdd9196033c05000229591b3f6def011
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 10
2 Ops.CONST dtypes.weakint [] 40
3 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
4 Ops.BITCAST dtypes.u64 [3] dtypes.u64
5 Ops.CONST dtypes.weakint [] 0
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.INDEX dtypes.u64 [4, 6]
8 Ops.LOAD dtypes.u64 [7]
9 Ops.REFPARAM dtypes.f32 [1, 8] ParamArg(slot=0, dtype=dtypes.f32)
10 Ops.BITCAST dtypes.i32 [3] dtypes.i32
11 Ops.CONST dtypes.weakint [] 6
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.INDEX dtypes.i32 [10, 12]
14 Ops.LOAD dtypes.i32 [13]
15 Ops.CONST dtypes.weakint [] 7
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.INDEX dtypes.i32 [10, 16]
18 Ops.LOAD dtypes.i32 [17]
19 Ops.SUB dtypes.i32 [18, 14]
20 Ops.RANGE dtypes.i32 [19] (AxisType.WEAK, 0)
21 Ops.ADD dtypes.i32 [14, 20]
22 Ops.CONST dtypes.weakint [] 1
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.SHL dtypes.i32 [21, 23]
25 Ops.CONST dtypes.weakint [] 2
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.SHRINK dtypes.f32 [9, 24, 26]
28 Ops.INDEX dtypes.u64 [4, 26]
29 Ops.LOAD dtypes.u64 [28]
30 Ops.REFPARAM dtypes.f32 [1, 29] ParamArg(slot=2, dtype=dtypes.f32)
31 Ops.INDEX dtypes.f32 [30, 24]
32 Ops.CONST dtypes.weakfloat [] 0.0
33 Ops.CAST dtypes.f32 [32] dtypes.f32
34 Ops.INDEX dtypes.i32 [10, 26]
35 Ops.LOAD dtypes.i32 [34]
36 Ops.CMPLT dtypes.bool [24, 35]
37 Ops.LOAD dtypes.f32 [31, 33, 36]
38 Ops.ADD dtypes.i32 [24, 23]
39 Ops.INDEX dtypes.f32 [30, 38]
40 Ops.CMPLT dtypes.bool [38, 35]
41 Ops.LOAD dtypes.f32 [39, 33, 40]
42 Ops.STACK dtypes.f32 [37, 41]
43 Ops.STORE dtypes.void [27, 42]
44 Ops.AFTER dtypes.void [0, 43]
45 Ops.END dtypes.void [44, 20]
46 Ops.SINK dtypes.void [45] KernelInfo(name="E_5_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)),), estimates=Estimates(ops=10, lds=80, mem=80), optimized=True, split=(5, 3, 4))
47 Ops.LINEAR dtypes.void [2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 25, 26, 28, 29, 34, 35, 0, 1, 9, 19, 22, 23, 30, 32, 33, 20, 21, 24, 31, 36, 37, 38, 39, 40, 41, 27, 42, 43, 44, 45, 46]
48 Ops.SOURCE dtypes.void [] "typedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\n__attribute__((min_vector_width(512))) void E_5_2(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+2));\n  int val4 = (*(((int*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<1);\n    float val5 = ((alu0<val4)?*(((float*)(val3))+alu0):0.0f);\n    int alu1 = (alu0+1);\n    float val6 = ((alu1<val4)?*(((float*)(val3))+alu1):0.0f);\n    *((float2*)((((float*)(val0))+alu0))) = (float2){val5,val6};\n  }\n}\n"
49 Ops.BINARY dtypes.u8 [] b"typedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\n__attribute__((min_vector_width(512))) void E_5_2(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+2));\n  int val4 = (*(((int*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<1);\n    float val5 = ((alu0<val4)?*(((float*)(val3))+alu0):0.0f);\n    int alu1 = (alu0+1);\n    float val6 = ((alu1<val4)?*(((float*)(val3))+alu1):0.0f);\n    *((float2*)((((float*)(val0))+alu0))) = (float2){val5,val6};\n  }\n}\n"
50 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
51 Ops.PARAM dtypes.i32 [0] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
52 Ops.PARAM dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32)
53 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 5), name="block_lo", addrspace=AddrSpace.ALU)
54 Ops.PARAM dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 5), name="block_hi", addrspace=AddrSpace.ALU)
55 Ops.PROGRAM dtypes.void [46, 47, 48, 49] ProgramInfo(global_size=(5, 1, 1), params=(%50, %51, %52, %53, %54), globals=(0, 2), outs=(0,), ins=(2,), target=Target(device="CPU", arch="x86_64,x86-64"))
56 Ops.CONST dtypes.weakint [] 256
57 Ops.ALLOC dtypes.i8 [56] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
58 Ops.SHRINK dtypes.i8 [57, 5, 2]
59 Ops.BITCAST dtypes.f32 [58] dtypes.f32
60 Ops.PARAM dtypes.weakint [0] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(1, 10), name="v", addrspace=AddrSpace.ALU, val=3)
61 Ops.BUFFER dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
62 Ops.CALL dtypes.void [55, 59, 60, 61] CallInfo()
63 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
64 Ops.STORE dtypes.void [50, 63]
65 Ops.ALLOC dtypes.i8 [56] ParamArg(slot=-2, dtype=dtypes.i8, device="CPU:1")
66 Ops.SHRINK dtypes.i8 [65, 5, 2]
67 Ops.BITCAST dtypes.f32 [66] dtypes.f32
68 Ops.CALL dtypes.void [64, 67, 59] CallInfo()
69 Ops.CONST dtypes.weakint [] 32
70 Ops.PARAM dtypes.u8 [69] ParamArg(slot=0, dtype=dtypes.u8, name="args")
71 Ops.BITCAST dtypes.u64 [70] dtypes.u64
72 Ops.INDEX dtypes.u64 [71, 6]
73 Ops.LOAD dtypes.u64 [72]
74 Ops.REFPARAM dtypes.f32 [1, 73] ParamArg(slot=0, dtype=dtypes.f32)
75 Ops.BITCAST dtypes.i32 [70] dtypes.i32
76 Ops.CONST dtypes.weakint [] 4
77 Ops.CAST dtypes.i32 [76] dtypes.i32
78 Ops.INDEX dtypes.i32 [75, 77]
79 Ops.LOAD dtypes.i32 [78]
80 Ops.CONST dtypes.weakint [] 5
81 Ops.CAST dtypes.i32 [80] dtypes.i32
82 Ops.INDEX dtypes.i32 [75, 81]
83 Ops.LOAD dtypes.i32 [82]
84 Ops.SUB dtypes.i32 [83, 79]
85 Ops.RANGE dtypes.i32 [84] (AxisType.WEAK, 0)
86 Ops.ADD dtypes.i32 [79, 85]
87 Ops.INDEX dtypes.f32 [74, 86]
88 Ops.INDEX dtypes.u64 [71, 23]
89 Ops.LOAD dtypes.u64 [88]
90 Ops.REFPARAM dtypes.f32 [1, 89] ParamArg(slot=2, dtype=dtypes.f32)
91 Ops.INDEX dtypes.f32 [90, 86]
92 Ops.LOAD dtypes.f32 [91]
93 Ops.CONST dtypes.weakfloat [] 1.0
94 Ops.CAST dtypes.f32 [93] dtypes.f32
95 Ops.ADD dtypes.f32 [92, 94]
96 Ops.STORE dtypes.void [87, 95]
97 Ops.END dtypes.void [96, 85]
98 Ops.SUB dtypes.i32 [51, 5]
99 Ops.CONST dtypes.weakint [] 8
100 Ops.MUL dtypes.i32 [98, 99]
101 Ops.SINK dtypes.void [97] KernelInfo(name="E_p1", estimates=Estimates(ops=%98, lds=%100, mem=%100), optimized=True, split=(%51, 3, 4))
102 Ops.LINEAR dtypes.void [69, 70, 71, 5, 6, 72, 73, 75, 76, 77, 78, 79, 80, 81, 82, 83, 22, 23, 88, 89, 1, 74, 84, 90, 93, 94, 85, 86, 91, 92, 87, 95, 96, 97, 101]
103 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_p1(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val4 = (*(((float*)(val3))+alu0));\n    *(((float*)(val0))+alu0) = (val4+1.0f);\n  }\n}\n"
104 Ops.BINARY dtypes.u8 [] b"\n__attribute__((min_vector_width(512))) void E_p1(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    float val4 = (*(((float*)(val3))+alu0));\n    *(((float*)(val0))+alu0) = (val4+1.0f);\n  }\n}\n"
105 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_lo", addrspace=AddrSpace.ALU)
106 Ops.PARAM dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 10), name="block_hi", addrspace=AddrSpace.ALU)
107 Ops.PROGRAM dtypes.void [101, 102, 103, 104] ProgramInfo(global_size=(%51, 1, 1), params=(%50, %52, %105, %106), globals=(0, 2), outs=(0,), ins=(2,), target=Target(device="CPU", arch="x86_64,x86-64"))
108 Ops.BUFFER dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32, device="CPU:1")
109 Ops.CALL dtypes.void [107, 108, 60, 67] CallInfo()
110 Ops.LINEAR dtypes.void [62, 68, 109]

