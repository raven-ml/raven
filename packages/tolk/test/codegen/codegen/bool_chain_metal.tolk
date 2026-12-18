# tolk D88 golden=ee04ea532b78edc99f84ed86d87135f9
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 16
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.INDEX dtypes.u8 [2, 8]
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
35 Ops.CAST dtypes.u8 [34] dtypes.u8
36 Ops.STORE dtypes.void [9, 35]
37 Ops.CONST dtypes.weakint [] 1
38 Ops.CAST dtypes.i32 [37] dtypes.i32
39 Ops.ADD dtypes.i32 [8, 38]
40 Ops.INDEX dtypes.u8 [2, 39]
41 Ops.INDEX dtypes.f32 [14, 38]
42 Ops.CMPLT dtypes.bool [11, 41]
43 Ops.INDEX dtypes.f32 [21, 38]
44 Ops.CMPLT dtypes.bool [43, 24]
45 Ops.AND dtypes.bool [42, 44]
46 Ops.INDEX dtypes.f32 [29, 38]
47 Ops.CMPEQ dtypes.bool [46, 32]
48 Ops.OR dtypes.bool [45, 47]
49 Ops.CAST dtypes.u8 [48] dtypes.u8
50 Ops.STORE dtypes.void [40, 49]
51 Ops.ADD dtypes.i32 [8, 7]
52 Ops.INDEX dtypes.u8 [2, 51]
53 Ops.INDEX dtypes.f32 [14, 7]
54 Ops.CMPLT dtypes.bool [11, 53]
55 Ops.INDEX dtypes.f32 [21, 7]
56 Ops.CMPLT dtypes.bool [55, 24]
57 Ops.AND dtypes.bool [54, 56]
58 Ops.INDEX dtypes.f32 [29, 7]
59 Ops.CMPEQ dtypes.bool [58, 32]
60 Ops.OR dtypes.bool [57, 59]
61 Ops.CAST dtypes.u8 [60] dtypes.u8
62 Ops.STORE dtypes.void [52, 61]
63 Ops.CONST dtypes.weakint [] 3
64 Ops.CAST dtypes.i32 [63] dtypes.i32
65 Ops.ADD dtypes.i32 [8, 64]
66 Ops.INDEX dtypes.u8 [2, 65]
67 Ops.INDEX dtypes.f32 [14, 64]
68 Ops.CMPLT dtypes.bool [11, 67]
69 Ops.INDEX dtypes.f32 [21, 64]
70 Ops.CMPLT dtypes.bool [69, 24]
71 Ops.AND dtypes.bool [68, 70]
72 Ops.INDEX dtypes.f32 [29, 64]
73 Ops.CMPEQ dtypes.bool [72, 32]
74 Ops.OR dtypes.bool [71, 73]
75 Ops.CAST dtypes.u8 [74] dtypes.u8
76 Ops.STORE dtypes.void [66, 75]
77 Ops.AFTER dtypes.void [0, 36, 50, 62, 76]
78 Ops.SINK dtypes.void [77] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
79 Ops.CONST dtypes.weakint [] 32
80 Ops.PARAM dtypes.u8 [79] ParamArg(slot=0, dtype=dtypes.u8, name="args")
81 Ops.BITCAST dtypes.u64 [80] dtypes.u64
82 Ops.INDEX dtypes.u64 [81, 16]
83 Ops.LOAD dtypes.u64 [82]
84 Ops.REFPARAM dtypes.u8 [1, 83] ParamArg(slot=0, dtype=dtypes.u8)
85 Ops.INDEX dtypes.u8 [84, 8]
86 Ops.INDEX dtypes.u64 [81, 38]
87 Ops.LOAD dtypes.u64 [86]
88 Ops.REFPARAM dtypes.f32 [1, 87] ParamArg(slot=1, dtype=dtypes.f32)
89 Ops.SHRINK dtypes.f32 [88, 8, 4]
90 Ops.LOAD dtypes.f32 [89]
91 Ops.INDEX dtypes.f32 [90, 16]
92 Ops.CMPLT dtypes.bool [11, 91]
93 Ops.INDEX dtypes.u64 [81, 7]
94 Ops.LOAD dtypes.u64 [93]
95 Ops.REFPARAM dtypes.f32 [1, 94] ParamArg(slot=2, dtype=dtypes.f32)
96 Ops.SHRINK dtypes.f32 [95, 8, 4]
97 Ops.LOAD dtypes.f32 [96]
98 Ops.INDEX dtypes.f32 [97, 16]
99 Ops.CMPLT dtypes.bool [98, 24]
100 Ops.AND dtypes.bool [92, 99]
101 Ops.INDEX dtypes.u64 [81, 64]
102 Ops.LOAD dtypes.u64 [101]
103 Ops.REFPARAM dtypes.f32 [1, 102] ParamArg(slot=3, dtype=dtypes.f32)
104 Ops.SHRINK dtypes.f32 [103, 8, 4]
105 Ops.LOAD dtypes.f32 [104]
106 Ops.INDEX dtypes.f32 [105, 16]
107 Ops.CMPEQ dtypes.bool [106, 32]
108 Ops.OR dtypes.bool [100, 107]
109 Ops.CAST dtypes.u8 [108] dtypes.u8
110 Ops.STORE dtypes.void [85, 109]
111 Ops.INDEX dtypes.u8 [84, 39]
112 Ops.INDEX dtypes.f32 [90, 38]
113 Ops.CMPLT dtypes.bool [11, 112]
114 Ops.INDEX dtypes.f32 [97, 38]
115 Ops.CMPLT dtypes.bool [114, 24]
116 Ops.AND dtypes.bool [113, 115]
117 Ops.INDEX dtypes.f32 [105, 38]
118 Ops.CMPEQ dtypes.bool [117, 32]
119 Ops.OR dtypes.bool [116, 118]
120 Ops.CAST dtypes.u8 [119] dtypes.u8
121 Ops.STORE dtypes.void [111, 120]
122 Ops.INDEX dtypes.u8 [84, 51]
123 Ops.INDEX dtypes.f32 [90, 7]
124 Ops.CMPLT dtypes.bool [11, 123]
125 Ops.INDEX dtypes.f32 [97, 7]
126 Ops.CMPLT dtypes.bool [125, 24]
127 Ops.AND dtypes.bool [124, 126]
128 Ops.INDEX dtypes.f32 [105, 7]
129 Ops.CMPEQ dtypes.bool [128, 32]
130 Ops.OR dtypes.bool [127, 129]
131 Ops.CAST dtypes.u8 [130] dtypes.u8
132 Ops.STORE dtypes.void [122, 131]
133 Ops.INDEX dtypes.u8 [84, 65]
134 Ops.INDEX dtypes.f32 [90, 64]
135 Ops.CMPLT dtypes.bool [11, 134]
136 Ops.INDEX dtypes.f32 [97, 64]
137 Ops.CMPLT dtypes.bool [136, 24]
138 Ops.AND dtypes.bool [135, 137]
139 Ops.INDEX dtypes.f32 [105, 64]
140 Ops.CMPEQ dtypes.bool [139, 32]
141 Ops.OR dtypes.bool [138, 140]
142 Ops.CAST dtypes.u8 [141] dtypes.u8
143 Ops.STORE dtypes.void [133, 142]
144 Ops.AFTER dtypes.void [0, 110, 121, 132, 143]
145 Ops.SINK dtypes.void [144] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=80, lds=208, mem=208), optimized=True)
146 Ops.LINEAR dtypes.void [79, 80, 81, 15, 16, 82, 83, 37, 38, 86, 87, 1, 3, 4, 5, 6, 7, 8, 88, 89, 90, 93, 94, 95, 96, 97, 63, 64, 101, 102, 103, 104, 105, 0, 84, 85, 10, 11, 91, 92, 98, 23, 24, 99, 100, 106, 31, 32, 107, 108, 109, 39, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 51, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 65, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 110, 121, 132, 143, 144, 145]
147 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_4_4(device unsigned char* args_32, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_32))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_32))+1));\n  int lidx0 = lid.x; /* 4 */\n  int alu0 = (lidx0<<2);\n  float4 val2 = (*((device float4*)((((device float*)(val1))+alu0))));\n  unsigned long val3 = (*(((device unsigned long*)(args_32))+2));\n  float4 val4 = (*((device float4*)((((device float*)(val3))+alu0))));\n  unsigned long val5 = (*(((device unsigned long*)(args_32))+3));\n  float4 val6 = (*((device float4*)((((device float*)(val5))+alu0))));\n  *(((device unsigned char*)(val0))+alu0) = ((unsigned char)((((({volatile float z = 0.0f; z;})<val2.x)&(val4.x<({volatile float z = 1.0f; z;})))|(val6.x==({volatile float z = 0.5f; z;})))));\n  *(((device unsigned char*)(val0))+(alu0+1)) = ((unsigned char)((((({volatile float z = 0.0f; z;})<val2.y)&(val4.y<({volatile float z = 1.0f; z;})))|(val6.y==({volatile float z = 0.5f; z;})))));\n  *(((device unsigned char*)(val0))+(alu0+2)) = ((unsigned char)((((({volatile float z = 0.0f; z;})<val2.z)&(val4.z<({volatile float z = 1.0f; z;})))|(val6.z==({volatile float z = 0.5f; z;})))));\n  *(((device unsigned char*)(val0))+(alu0+3)) = ((unsigned char)((((({volatile float z = 0.0f; z;})<val2.w)&(val4.w<({volatile float z = 1.0f; z;})))|(val6.w==({volatile float z = 0.5f; z;})))));\n}"
148 Ops.PROGRAM dtypes.void [145, 146, 147] ProgramInfo(local_size=(4, 1, 1), params=(%2, %12, %19, %27), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
149 Ops.SINK dtypes.void [78, 148]

