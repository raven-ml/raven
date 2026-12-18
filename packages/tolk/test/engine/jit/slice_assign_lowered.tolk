# tolk D141 D151 golden=230817c3d469d887f3f88a36e6ced09d
0 Ops.CONST dtypes.weakint [] 4
1 Ops.CONST dtypes.weakint [] 8
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8, name="args")
3 Ops.BITCAST dtypes.u64 [2] dtypes.u64
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.INDEX dtypes.u64 [3, 5]
7 Ops.LOAD dtypes.u64 [6]
8 Ops.REFPARAM dtypes.f32 [0, 7] ParamArg(slot=0, dtype=dtypes.f32)
9 Ops.CAST dtypes.i32 [0] dtypes.i32
10 Ops.SHRINK dtypes.f32 [8, 5, 9]
11 Ops.CONST dtypes.weakfloat [] 1.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.STACK dtypes.f32 [12, 12, 12, 12]
14 Ops.STORE dtypes.void [10, 13]
15 Ops.SINK dtypes.void [14, 14, 14, 14] KernelInfo(name="E_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),), estimates=Estimates(lds=16, mem=16), optimized=True)
16 Ops.LINEAR dtypes.void [1, 2, 3, 4, 5, 6, 7, 0, 8, 9, 10, 11, 12, 13, 14, 15]
17 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void E_4(unsigned char* restrict args_8) {\n  unsigned long val0 = (*(((unsigned long*)(args_8))+0));\n  *((float4*)((((float*)(val0))+0))) = (float4){1.0f,1.0f,1.0f,1.0f};\n}\n"
18 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void E_4(unsigned char* restrict args_8) {\n  unsigned long val0 = (*(((unsigned long*)(args_8))+0));\n  *((float4*)((((float*)(val0))+0))) = (float4){1.0f,1.0f,1.0f,1.0f};\n}\n"
19 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
20 Ops.PROGRAM dtypes.void [15, 16, 17, 18] ProgramInfo(params=(%19,), globals=(0,), outs=(0,), target=Target(device="CPU", arch="x86_64,x86-64"))
21 Ops.CONST dtypes.weakint [] 256
22 Ops.ALLOC dtypes.i8 [21] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU")
23 Ops.CONST dtypes.weakint [] 16
24 Ops.SHRINK dtypes.i8 [22, 4, 23]
25 Ops.BITCAST dtypes.f32 [24] dtypes.f32
26 Ops.CALL dtypes.void [20, 25] CallInfo()
27 Ops.CONST dtypes.weakint [] 24
28 Ops.PARAM dtypes.u8 [27] ParamArg(slot=0, dtype=dtypes.u8, name="args")
29 Ops.BITCAST dtypes.u64 [28] dtypes.u64
30 Ops.INDEX dtypes.u64 [29, 5]
31 Ops.LOAD dtypes.u64 [30]
32 Ops.REFPARAM dtypes.f32 [23, 31] ParamArg(slot=0, dtype=dtypes.f32)
33 Ops.BITCAST dtypes.i32 [28] dtypes.i32
34 Ops.CONST dtypes.weakint [] 2
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.INDEX dtypes.i32 [33, 35]
37 Ops.LOAD dtypes.i32 [36]
38 Ops.SHL dtypes.i32 [37, 35]
39 Ops.SHRINK dtypes.f32 [32, 38, 9]
40 Ops.INDEX dtypes.u64 [29, 35]
41 Ops.LOAD dtypes.u64 [40]
42 Ops.REFPARAM dtypes.f32 [0, 41] ParamArg(slot=2, dtype=dtypes.f32)
43 Ops.SHRINK dtypes.f32 [42, 5, 9]
44 Ops.LOAD dtypes.f32 [43]
45 Ops.STORE dtypes.void [39, 44]
46 Ops.SINK dtypes.void [45, 45, 45, 45] KernelInfo(name="E_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),), estimates=Estimates(lds=32, mem=32), optimized=True)
47 Ops.LINEAR dtypes.void [27, 28, 29, 4, 5, 30, 31, 33, 34, 35, 36, 37, 40, 41, 0, 9, 42, 43, 44, 23, 32, 38, 39, 45, 46]
48 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void E_4(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  int val1 = (*(((int*)(args_24))+2));\n  unsigned long val2 = (*(((unsigned long*)(args_24))+2));\n  float4 val3 = (*((float4*)((((float*)(val2))+0))));\n  *((float4*)((((float*)(val0))+(val1<<2)))) = val3;\n}\n"
49 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void E_4(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  int val1 = (*(((int*)(args_24))+2));\n  unsigned long val2 = (*(((unsigned long*)(args_24))+2));\n  float4 val3 = (*((float4*)((((float*)(val2))+0))));\n  *((float4*)((((float*)(val0))+(val1<<2)))) = val3;\n}\n"
50 Ops.PARAM dtypes.f32 [23] ParamArg(slot=0, dtype=dtypes.f32)
51 Ops.STACK dtypes.void []
52 Ops.PARAM dtypes.i32 [51] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(0, 3), addrspace=AddrSpace.ALU)
53 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
54 Ops.PROGRAM dtypes.void [46, 47, 48, 49] ProgramInfo(params=(%50, %52, %53), globals=(0, 2), outs=(0,), ins=(2,), target=Target(device="CPU", arch="x86_64,x86-64"))
55 Ops.EXTERN dtypes.f32 [23] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
56 Ops.PARAM dtypes.weakint [51] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(0, 3), name="pos", addrspace=AddrSpace.ALU)
57 Ops.CALL dtypes.void [54, 55, 56, 25] CallInfo()
58 Ops.CONST dtypes.weakint [] 1
59 Ops.PARAM dtypes.u8 [23] ParamArg(slot=0, dtype=dtypes.u8, name="args")
60 Ops.BITCAST dtypes.u64 [59] dtypes.u64
61 Ops.INDEX dtypes.u64 [60, 5]
62 Ops.LOAD dtypes.u64 [61]
63 Ops.REFPARAM dtypes.f32 [58, 62] ParamArg(slot=0, dtype=dtypes.f32)
64 Ops.INDEX dtypes.f32 [63, 5]
65 Ops.CAST dtypes.i32 [58] dtypes.i32
66 Ops.INDEX dtypes.u64 [60, 65]
67 Ops.LOAD dtypes.u64 [66]
68 Ops.REFPARAM dtypes.f32 [23, 67] ParamArg(slot=1, dtype=dtypes.f32)
69 Ops.SHRINK dtypes.f32 [68, 5, 9]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.INDEX dtypes.f32 [70, 5]
72 Ops.INDEX dtypes.f32 [70, 65]
73 Ops.ADD dtypes.f32 [71, 72]
74 Ops.INDEX dtypes.f32 [70, 35]
75 Ops.ADD dtypes.f32 [73, 74]
76 Ops.CONST dtypes.weakint [] 3
77 Ops.CAST dtypes.i32 [76] dtypes.i32
78 Ops.INDEX dtypes.f32 [70, 77]
79 Ops.ADD dtypes.f32 [75, 78]
80 Ops.SHRINK dtypes.f32 [68, 9, 9]
81 Ops.LOAD dtypes.f32 [80]
82 Ops.INDEX dtypes.f32 [81, 5]
83 Ops.ADD dtypes.f32 [79, 82]
84 Ops.INDEX dtypes.f32 [81, 65]
85 Ops.ADD dtypes.f32 [83, 84]
86 Ops.INDEX dtypes.f32 [81, 35]
87 Ops.ADD dtypes.f32 [85, 86]
88 Ops.INDEX dtypes.f32 [81, 77]
89 Ops.ADD dtypes.f32 [87, 88]
90 Ops.CAST dtypes.i32 [1] dtypes.i32
91 Ops.SHRINK dtypes.f32 [68, 90, 9]
92 Ops.LOAD dtypes.f32 [91]
93 Ops.INDEX dtypes.f32 [92, 5]
94 Ops.ADD dtypes.f32 [89, 93]
95 Ops.INDEX dtypes.f32 [92, 65]
96 Ops.ADD dtypes.f32 [94, 95]
97 Ops.INDEX dtypes.f32 [92, 35]
98 Ops.ADD dtypes.f32 [96, 97]
99 Ops.INDEX dtypes.f32 [92, 77]
100 Ops.ADD dtypes.f32 [98, 99]
101 Ops.CONST dtypes.weakint [] 12
102 Ops.CAST dtypes.i32 [101] dtypes.i32
103 Ops.SHRINK dtypes.f32 [68, 102, 9]
104 Ops.LOAD dtypes.f32 [103]
105 Ops.INDEX dtypes.f32 [104, 5]
106 Ops.ADD dtypes.f32 [100, 105]
107 Ops.INDEX dtypes.f32 [104, 65]
108 Ops.ADD dtypes.f32 [106, 107]
109 Ops.INDEX dtypes.f32 [104, 35]
110 Ops.ADD dtypes.f32 [108, 109]
111 Ops.INDEX dtypes.f32 [104, 77]
112 Ops.ADD dtypes.f32 [110, 111]
113 Ops.STORE dtypes.void [64, 112]
114 Ops.SINK dtypes.void [113] KernelInfo(name="r_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)),), estimates=Estimates(ops=15, lds=68, mem=68), optimized=True)
115 Ops.LINEAR dtypes.void [23, 59, 60, 4, 5, 61, 62, 58, 65, 66, 67, 68, 0, 9, 69, 70, 80, 81, 1, 90, 91, 92, 101, 102, 103, 104, 63, 64, 71, 72, 73, 34, 35, 74, 75, 76, 77, 78, 79, 82, 83, 84, 85, 86, 87, 88, 89, 93, 94, 95, 96, 97, 98, 99, 100, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114]
116 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void r_16(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  float4 val3 = (*((float4*)((((float*)(val1))+4))));\n  float4 val4 = (*((float4*)((((float*)(val1))+8))));\n  float4 val5 = (*((float4*)((((float*)(val1))+12))));\n  *(((float*)(val0))+0) = (val2[0]+val2[1]+val2[2]+val2[3]+val3[0]+val3[1]+val3[2]+val3[3]+val4[0]+val4[1]+val4[2]+val4[3]+val5[0]+val5[1]+val5[2]+val5[3]);\n}\n"
117 Ops.BINARY dtypes.u8 [] b"typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void r_16(unsigned char* restrict args_16) {\n  unsigned long val0 = (*(((unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_16))+1));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  float4 val3 = (*((float4*)((((float*)(val1))+4))));\n  float4 val4 = (*((float4*)((((float*)(val1))+8))));\n  float4 val5 = (*((float4*)((((float*)(val1))+12))));\n  *(((float*)(val0))+0) = (val2[0]+val2[1]+val2[2]+val2[3]+val3[0]+val3[1]+val3[2]+val3[3]+val4[0]+val4[1]+val4[2]+val4[3]+val5[0]+val5[1]+val5[2]+val5[3]);\n}\n"
118 Ops.PARAM dtypes.f32 [58] ParamArg(slot=0, dtype=dtypes.f32)
119 Ops.PARAM dtypes.f32 [23] ParamArg(slot=1, dtype=dtypes.f32)
120 Ops.PROGRAM dtypes.void [114, 115, 116, 117] ProgramInfo(params=(%118, %119), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64"))
121 Ops.EXTERN dtypes.f32 [58] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
122 Ops.CALL dtypes.void [120, 121, 55] CallInfo()
123 Ops.LINEAR dtypes.void [26, 57, 122]

