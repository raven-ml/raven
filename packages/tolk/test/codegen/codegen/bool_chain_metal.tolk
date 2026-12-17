# tolk D88 golden=d1de7bc475ad1926bcbb8b5d7879412d
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 16
2 Ops.PARAM dtypes.bool [1] ParamArg(slot=0, dtype=dtypes.bool)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.INDEX dtypes.bool [2, 8]
10 Ops.CONST dtypes.weakfloat [] 0.0
11 Ops.CAST dtypes.f32 [10] dtypes.f32
12 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
13 Ops.SHRINK dtypes.f32 [12, 8, 4]
14 Ops.LOAD dtypes.f32 [13]
15 Ops.CONST dtypes.weakint [] 0
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.INDEX dtypes.f32 [14, 16]
18 Ops.CMPLT dtypes.bool [11, 17]
19 Ops.PARAM dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32)
20 Ops.SHRINK dtypes.f32 [19, 8, 4]
21 Ops.LOAD dtypes.f32 [20]
22 Ops.INDEX dtypes.f32 [21, 16]
23 Ops.CONST dtypes.weakfloat [] 1.0
24 Ops.CAST dtypes.f32 [23] dtypes.f32
25 Ops.CMPLT dtypes.bool [22, 24]
26 Ops.AND dtypes.bool [18, 25]
27 Ops.PARAM dtypes.f32 [1] ParamArg(slot=3, dtype=dtypes.f32)
28 Ops.SHRINK dtypes.f32 [27, 8, 4]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.INDEX dtypes.f32 [29, 16]
31 Ops.CONST dtypes.weakfloat [] 0.5
32 Ops.CAST dtypes.f32 [31] dtypes.f32
33 Ops.CMPEQ dtypes.bool [30, 32]
34 Ops.OR dtypes.bool [26, 33]
35 Ops.STORE dtypes.void [9, 34]
36 Ops.CONST dtypes.weakint [] 1
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.ADD dtypes.i32 [8, 37]
39 Ops.INDEX dtypes.bool [2, 38]
40 Ops.INDEX dtypes.f32 [14, 37]
41 Ops.CMPLT dtypes.bool [11, 40]
42 Ops.INDEX dtypes.f32 [21, 37]
43 Ops.CMPLT dtypes.bool [42, 24]
44 Ops.AND dtypes.bool [41, 43]
45 Ops.INDEX dtypes.f32 [29, 37]
46 Ops.CMPEQ dtypes.bool [45, 32]
47 Ops.OR dtypes.bool [44, 46]
48 Ops.STORE dtypes.void [39, 47]
49 Ops.ADD dtypes.i32 [8, 7]
50 Ops.INDEX dtypes.bool [2, 49]
51 Ops.INDEX dtypes.f32 [14, 7]
52 Ops.CMPLT dtypes.bool [11, 51]
53 Ops.INDEX dtypes.f32 [21, 7]
54 Ops.CMPLT dtypes.bool [53, 24]
55 Ops.AND dtypes.bool [52, 54]
56 Ops.INDEX dtypes.f32 [29, 7]
57 Ops.CMPEQ dtypes.bool [56, 32]
58 Ops.OR dtypes.bool [55, 57]
59 Ops.STORE dtypes.void [50, 58]
60 Ops.CONST dtypes.weakint [] 3
61 Ops.CAST dtypes.i32 [60] dtypes.i32
62 Ops.ADD dtypes.i32 [8, 61]
63 Ops.INDEX dtypes.bool [2, 62]
64 Ops.INDEX dtypes.f32 [14, 61]
65 Ops.CMPLT dtypes.bool [11, 64]
66 Ops.INDEX dtypes.f32 [21, 61]
67 Ops.CMPLT dtypes.bool [66, 24]
68 Ops.AND dtypes.bool [65, 67]
69 Ops.INDEX dtypes.f32 [29, 61]
70 Ops.CMPEQ dtypes.bool [69, 32]
71 Ops.OR dtypes.bool [68, 70]
72 Ops.STORE dtypes.void [63, 71]
73 Ops.AFTER dtypes.void [0, 35, 48, 59, 72]
74 Ops.SINK dtypes.void [73] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
75 Ops.CONST dtypes.weakint [] 32
76 Ops.PARAM dtypes.u8 [75] ParamArg(slot=0, dtype=dtypes.u8, name="args")
77 Ops.BITCAST dtypes.u64 [76] dtypes.u64
78 Ops.INDEX dtypes.u64 [77, 16]
79 Ops.LOAD dtypes.u64 [78]
80 Ops.REFPARAM dtypes.bool [1, 79] ParamArg(slot=0, dtype=dtypes.bool)
81 Ops.INDEX dtypes.bool [80, 8]
82 Ops.INDEX dtypes.u64 [77, 37]
83 Ops.LOAD dtypes.u64 [82]
84 Ops.REFPARAM dtypes.f32 [1, 83] ParamArg(slot=1, dtype=dtypes.f32)
85 Ops.SHRINK dtypes.f32 [84, 8, 4]
86 Ops.LOAD dtypes.f32 [85]
87 Ops.INDEX dtypes.f32 [86, 16]
88 Ops.CMPLT dtypes.bool [11, 87]
89 Ops.INDEX dtypes.u64 [77, 7]
90 Ops.LOAD dtypes.u64 [89]
91 Ops.REFPARAM dtypes.f32 [1, 90] ParamArg(slot=2, dtype=dtypes.f32)
92 Ops.SHRINK dtypes.f32 [91, 8, 4]
93 Ops.LOAD dtypes.f32 [92]
94 Ops.INDEX dtypes.f32 [93, 16]
95 Ops.CMPLT dtypes.bool [94, 24]
96 Ops.AND dtypes.bool [88, 95]
97 Ops.INDEX dtypes.u64 [77, 61]
98 Ops.LOAD dtypes.u64 [97]
99 Ops.REFPARAM dtypes.f32 [1, 98] ParamArg(slot=3, dtype=dtypes.f32)
100 Ops.SHRINK dtypes.f32 [99, 8, 4]
101 Ops.LOAD dtypes.f32 [100]
102 Ops.INDEX dtypes.f32 [101, 16]
103 Ops.CMPEQ dtypes.bool [102, 32]
104 Ops.OR dtypes.bool [96, 103]
105 Ops.STORE dtypes.void [81, 104]
106 Ops.INDEX dtypes.bool [80, 38]
107 Ops.INDEX dtypes.f32 [86, 37]
108 Ops.CMPLT dtypes.bool [11, 107]
109 Ops.INDEX dtypes.f32 [93, 37]
110 Ops.CMPLT dtypes.bool [109, 24]
111 Ops.AND dtypes.bool [108, 110]
112 Ops.INDEX dtypes.f32 [101, 37]
113 Ops.CMPEQ dtypes.bool [112, 32]
114 Ops.OR dtypes.bool [111, 113]
115 Ops.STORE dtypes.void [106, 114]
116 Ops.INDEX dtypes.bool [80, 49]
117 Ops.INDEX dtypes.f32 [86, 7]
118 Ops.CMPLT dtypes.bool [11, 117]
119 Ops.INDEX dtypes.f32 [93, 7]
120 Ops.CMPLT dtypes.bool [119, 24]
121 Ops.AND dtypes.bool [118, 120]
122 Ops.INDEX dtypes.f32 [101, 7]
123 Ops.CMPEQ dtypes.bool [122, 32]
124 Ops.OR dtypes.bool [121, 123]
125 Ops.STORE dtypes.void [116, 124]
126 Ops.INDEX dtypes.bool [80, 62]
127 Ops.INDEX dtypes.f32 [86, 61]
128 Ops.CMPLT dtypes.bool [11, 127]
129 Ops.INDEX dtypes.f32 [93, 61]
130 Ops.CMPLT dtypes.bool [129, 24]
131 Ops.AND dtypes.bool [128, 130]
132 Ops.INDEX dtypes.f32 [101, 61]
133 Ops.CMPEQ dtypes.bool [132, 32]
134 Ops.OR dtypes.bool [131, 133]
135 Ops.STORE dtypes.void [126, 134]
136 Ops.AFTER dtypes.void [0, 105, 115, 125, 135]
137 Ops.SINK dtypes.void [136] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=80, lds=208, mem=208), optimized=True)
138 Ops.LINEAR dtypes.void [75, 76, 15, 16, 77, 78, 79, 36, 37, 82, 83, 6, 7, 89, 90, 60, 61, 97, 98, 3, 4, 5, 1, 84, 8, 85, 86, 91, 92, 93, 99, 100, 101, 80, 0, 38, 106, 49, 116, 62, 126, 81, 87, 107, 117, 127, 94, 109, 119, 129, 102, 112, 122, 132, 10, 11, 31, 32, 23, 24, 95, 110, 120, 130, 88, 108, 118, 128, 103, 113, 123, 133, 96, 104, 111, 114, 121, 124, 131, 134, 115, 125, 135, 105, 136, 137]
139 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_4_4(device unsigned char* args_32, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_32))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_32))+1));\n  unsigned long val2 = (*(((device unsigned long*)(args_32))+2));\n  unsigned long val3 = (*(((device unsigned long*)(args_32))+3));\n  int lidx0 = lid.x; /* 4 */\n  int alu0 = (lidx0<<2);\n  float4 val4 = (*((device float4*)((((device float*)(val1))+alu0))));\n  float4 val5 = (*((device float4*)((((device float*)(val2))+alu0))));\n  float4 val6 = (*((device float4*)((((device float*)(val3))+alu0))));\n  *(((device bool*)(val0))+(alu0+1)) = (((({volatile float z = 0.0f; z;})<val4.y)&(val5.y<({volatile float z = 1.0f; z;})))|(val6.y==({volatile float z = 0.5f; z;})));\n  *(((device bool*)(val0))+(alu0+2)) = (((({volatile float z = 0.0f; z;})<val4.z)&(val5.z<({volatile float z = 1.0f; z;})))|(val6.z==({volatile float z = 0.5f; z;})));\n  *(((device bool*)(val0))+(alu0+3)) = (((({volatile float z = 0.0f; z;})<val4.w)&(val5.w<({volatile float z = 1.0f; z;})))|(val6.w==({volatile float z = 0.5f; z;})));\n  *(((device bool*)(val0))+alu0) = (((({volatile float z = 0.0f; z;})<val4.x)&(val5.x<({volatile float z = 1.0f; z;})))|(val6.x==({volatile float z = 0.5f; z;})));\n}"
140 Ops.PROGRAM dtypes.void [137, 138, 139] ProgramInfo(local_size=(4, 1, 1), params=(%2, %12, %19, %27), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
141 Ops.SINK dtypes.void [74, 140]

