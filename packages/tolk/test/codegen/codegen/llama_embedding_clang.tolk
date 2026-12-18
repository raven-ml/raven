# tolk D151 D342 golden=4be12104cec25866cf88cdd5a01fc245
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.CONST dtypes.weakint [] 4
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.SHRINK dtypes.f32 [1, 3, 5]
7 Ops.CONST dtypes.weakint [] 256
8 Ops.PARAM dtypes.f32 [7] ParamArg(slot=2, dtype=dtypes.f32)
9 Ops.CONST dtypes.weakint [] 2
10 Ops.PARAM dtypes.i32 [9] ParamArg(slot=1, dtype=dtypes.i32)
11 Ops.CAST dtypes.i32 [9] dtypes.i32
12 Ops.SHRINK dtypes.i32 [10, 3, 11]
13 Ops.LOAD dtypes.i32 [12]
14 Ops.INDEX dtypes.i32 [13, 3]
15 Ops.CAST dtypes.i64 [14] dtypes.i64
16 Ops.CAST dtypes.u64 [15] dtypes.u64
17 Ops.CONST dtypes.weakint [] 3
18 Ops.CAST dtypes.u64 [17] dtypes.u64
19 Ops.SHL dtypes.u64 [16, 18]
20 Ops.CAST dtypes.i64 [19] dtypes.i64
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.SHRINK dtypes.f32 [8, 21, 5]
23 Ops.CONST dtypes.weakfloat [] 0.0
24 Ops.CAST dtypes.f32 [23] dtypes.f32
25 Ops.STACK dtypes.f32 [24, 24, 24, 24]
26 Ops.CONST dtypes.weakint [] -1
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.CMPLT dtypes.bool [27, 14]
29 Ops.CONST dtypes.weakint [] 32
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.CMPLT dtypes.bool [14, 30]
32 Ops.AND dtypes.bool [28, 31]
33 Ops.LOAD dtypes.f32 [22, 25, 32]
34 Ops.STORE dtypes.void [6, 33]
35 Ops.SHRINK dtypes.f32 [1, 5, 5]
36 Ops.CAST dtypes.u64 [20] dtypes.u64
37 Ops.CAST dtypes.u64 [4] dtypes.u64
38 Ops.ADD dtypes.u64 [36, 37]
39 Ops.CAST dtypes.i64 [38] dtypes.i64
40 Ops.CAST dtypes.i32 [39] dtypes.i32
41 Ops.SHRINK dtypes.f32 [8, 40, 5]
42 Ops.LOAD dtypes.f32 [41, 25, 32]
43 Ops.STORE dtypes.void [35, 42]
44 Ops.CONST dtypes.weakint [] 8
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.SHRINK dtypes.f32 [1, 45, 5]
47 Ops.CONST dtypes.weakint [] 1
48 Ops.CAST dtypes.i32 [47] dtypes.i32
49 Ops.INDEX dtypes.i32 [13, 48]
50 Ops.CAST dtypes.i64 [49] dtypes.i64
51 Ops.CAST dtypes.u64 [50] dtypes.u64
52 Ops.SHL dtypes.u64 [51, 18]
53 Ops.CAST dtypes.i64 [52] dtypes.i64
54 Ops.CAST dtypes.i32 [53] dtypes.i32
55 Ops.SHRINK dtypes.f32 [8, 54, 5]
56 Ops.CMPLT dtypes.bool [27, 49]
57 Ops.CMPLT dtypes.bool [49, 30]
58 Ops.AND dtypes.bool [56, 57]
59 Ops.LOAD dtypes.f32 [55, 25, 58]
60 Ops.STORE dtypes.void [46, 59]
61 Ops.CONST dtypes.weakint [] 12
62 Ops.CAST dtypes.i32 [61] dtypes.i32
63 Ops.SHRINK dtypes.f32 [1, 62, 5]
64 Ops.CAST dtypes.u64 [53] dtypes.u64
65 Ops.ADD dtypes.u64 [64, 37]
66 Ops.CAST dtypes.i64 [65] dtypes.i64
67 Ops.CAST dtypes.i32 [66] dtypes.i32
68 Ops.SHRINK dtypes.f32 [8, 67, 5]
69 Ops.LOAD dtypes.f32 [68, 25, 58]
70 Ops.STORE dtypes.void [63, 69]
71 Ops.SINK dtypes.void [34, 34, 34, 34, 43, 43, 43, 43, 60, 60, 60, 60, 70, 70, 70, 70] KernelInfo(name="E_2_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST))), optimized=True)
72 Ops.CONST dtypes.weakint [] 24
73 Ops.PARAM dtypes.u8 [72] ParamArg(slot=0, dtype=dtypes.u8, name="args")
74 Ops.BITCAST dtypes.u64 [73] dtypes.u64
75 Ops.INDEX dtypes.u64 [74, 3]
76 Ops.LOAD dtypes.u64 [75]
77 Ops.REFPARAM dtypes.f32 [0, 76] ParamArg(slot=0, dtype=dtypes.f32)
78 Ops.SHRINK dtypes.f32 [77, 3, 5]
79 Ops.INDEX dtypes.u64 [74, 11]
80 Ops.LOAD dtypes.u64 [79]
81 Ops.REFPARAM dtypes.f32 [7, 80] ParamArg(slot=2, dtype=dtypes.f32)
82 Ops.INDEX dtypes.u64 [74, 48]
83 Ops.LOAD dtypes.u64 [82]
84 Ops.REFPARAM dtypes.i32 [9, 83] ParamArg(slot=1, dtype=dtypes.i32)
85 Ops.SHRINK dtypes.i32 [84, 3, 11]
86 Ops.LOAD dtypes.i32 [85]
87 Ops.INDEX dtypes.i32 [86, 3]
88 Ops.CAST dtypes.i64 [87] dtypes.i64
89 Ops.CAST dtypes.u64 [88] dtypes.u64
90 Ops.SHL dtypes.u64 [89, 18]
91 Ops.CAST dtypes.i64 [90] dtypes.i64
92 Ops.CAST dtypes.i32 [91] dtypes.i32
93 Ops.SHRINK dtypes.f32 [81, 92, 5]
94 Ops.CMPLT dtypes.bool [27, 87]
95 Ops.CMPLT dtypes.bool [87, 30]
96 Ops.AND dtypes.bool [94, 95]
97 Ops.LOAD dtypes.f32 [93, 25, 96]
98 Ops.STORE dtypes.void [78, 97]
99 Ops.SHRINK dtypes.f32 [77, 5, 5]
100 Ops.CAST dtypes.u64 [91] dtypes.u64
101 Ops.ADD dtypes.u64 [100, 37]
102 Ops.CAST dtypes.i64 [101] dtypes.i64
103 Ops.CAST dtypes.i32 [102] dtypes.i32
104 Ops.SHRINK dtypes.f32 [81, 103, 5]
105 Ops.LOAD dtypes.f32 [104, 25, 96]
106 Ops.STORE dtypes.void [99, 105]
107 Ops.SHRINK dtypes.f32 [77, 45, 5]
108 Ops.INDEX dtypes.i32 [86, 48]
109 Ops.CAST dtypes.i64 [108] dtypes.i64
110 Ops.CAST dtypes.u64 [109] dtypes.u64
111 Ops.SHL dtypes.u64 [110, 18]
112 Ops.CAST dtypes.i64 [111] dtypes.i64
113 Ops.CAST dtypes.i32 [112] dtypes.i32
114 Ops.SHRINK dtypes.f32 [81, 113, 5]
115 Ops.CMPLT dtypes.bool [27, 108]
116 Ops.CMPLT dtypes.bool [108, 30]
117 Ops.AND dtypes.bool [115, 116]
118 Ops.LOAD dtypes.f32 [114, 25, 117]
119 Ops.STORE dtypes.void [107, 118]
120 Ops.SHRINK dtypes.f32 [77, 62, 5]
121 Ops.CAST dtypes.u64 [112] dtypes.u64
122 Ops.ADD dtypes.u64 [121, 37]
123 Ops.CAST dtypes.i64 [122] dtypes.i64
124 Ops.CAST dtypes.i32 [123] dtypes.i32
125 Ops.SHRINK dtypes.f32 [81, 124, 5]
126 Ops.LOAD dtypes.f32 [125, 25, 117]
127 Ops.STORE dtypes.void [120, 126]
128 Ops.SINK dtypes.void [98, 98, 98, 98, 106, 106, 106, 106, 119, 119, 119, 119, 127, 127, 127, 127] KernelInfo(name="E_2_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.UPCAST))), estimates=Estimates(ops=6, lds=136, mem=136), optimized=True)
129 Ops.LINEAR dtypes.void [72, 73, 74, 2, 3, 75, 76, 9, 11, 79, 80, 47, 48, 82, 83, 84, 85, 86, 4, 5, 7, 81, 87, 88, 89, 17, 18, 90, 91, 92, 93, 23, 24, 25, 26, 27, 94, 29, 30, 95, 96, 97, 100, 37, 101, 102, 103, 104, 105, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 121, 122, 123, 124, 125, 126, 0, 77, 78, 99, 44, 45, 107, 61, 62, 120, 98, 106, 119, 127, 128]
130 Ops.SOURCE dtypes.void [] "typedef int int2 __attribute__((aligned(4),ext_vector_type(2)));\ntypedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\n__attribute__((min_vector_width(512))) void E_2_8(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+2));\n  unsigned long val2 = (*(((unsigned long*)(args_24))+1));\n  int2 val3 = (*((int2*)((((int*)(val2))+0))));\n  long cast0 = ((long)((((unsigned long)(((long)(val3[0]))))<<3ul)));\n  float4 cast1 = (float4){0.0f,0.0f,0.0f,0.0f};\n  _Bool alu0 = ((-1<val3[0])&(val3[0]<32));\n  float4 val4 = (alu0?*((float4*)((((float*)(val1))+((int)(cast0))))):cast1);\n  float4 val5 = (alu0?*((float4*)((((float*)(val1))+((int)(((long)((((unsigned long)(cast0))+4ul)))))))):cast1);\n  long cast2 = ((long)((((unsigned long)(((long)(val3[1]))))<<3ul)));\n  _Bool alu1 = ((-1<val3[1])&(val3[1]<32));\n  float4 val6 = (alu1?*((float4*)((((float*)(val1))+((int)(cast2))))):cast1);\n  float4 val7 = (alu1?*((float4*)((((float*)(val1))+((int)(((long)((((unsigned long)(cast2))+4ul)))))))):cast1);\n  *((float4*)((((float*)(val0))+0))) = val4;\n  *((float4*)((((float*)(val0))+4))) = val5;\n  *((float4*)((((float*)(val0))+8))) = val6;\n  *((float4*)((((float*)(val0))+12))) = val7;\n}\n"
131 Ops.PROGRAM dtypes.void [128, 129, 130] ProgramInfo(params=(%1, %10, %8), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
132 Ops.SINK dtypes.void [71, 131]

