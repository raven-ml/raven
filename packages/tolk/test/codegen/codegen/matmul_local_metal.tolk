# tolk D25 D89 golden=7d4e4535b66e45d1782a02768419b34c
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 256
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.SPECIAL dtypes.i32 [4] "lidx1"
10 Ops.ADD dtypes.i32 [8, 9]
11 Ops.SPECIAL dtypes.i32 [7] "gidx1"
12 Ops.CONST dtypes.weakint [] 7
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.SHL dtypes.i32 [11, 13]
15 Ops.SPECIAL dtypes.i32 [4] "lidx0"
16 Ops.SHL dtypes.i32 [15, 4]
17 Ops.ADD dtypes.i32 [14, 16]
18 Ops.ADD dtypes.i32 [10, 17]
19 Ops.INDEX dtypes.f32 [2, 18]
20 Ops.BUFFER dtypes.f32 [6] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
21 Ops.AFTER dtypes.f32 [20, 11, 15, 5, 9]
22 Ops.CONST dtypes.weakint [] 0
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.INDEX dtypes.f32 [21, 23]
25 Ops.CONST dtypes.weakfloat [] 0.0
26 Ops.CAST dtypes.f32 [25] dtypes.f32
27 Ops.STORE dtypes.void [24, 26]
28 Ops.CONST dtypes.weakint [] 1
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.INDEX dtypes.f32 [21, 29]
31 Ops.STORE dtypes.void [30, 26]
32 Ops.RANGE dtypes.i32 [4] (AxisType.WEAK, 0)
33 Ops.AFTER dtypes.f32 [20, 27, 31, 32]
34 Ops.INDEX dtypes.f32 [33, 23]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
37 Ops.SHL dtypes.i32 [32, 7]
38 Ops.ADD dtypes.i32 [17, 37]
39 Ops.SHRINK dtypes.f32 [36, 38, 4]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.CONST dtypes.weakint [] 3
42 Ops.CAST dtypes.i32 [41] dtypes.i32
43 Ops.INDEX dtypes.f32 [40, 42]
44 Ops.PARAM dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32)
45 Ops.CONST dtypes.weakint [] 6
46 Ops.CAST dtypes.i32 [45] dtypes.i32
47 Ops.SHL dtypes.i32 [32, 46]
48 Ops.ADD dtypes.i32 [10, 47]
49 Ops.CONST dtypes.weakint [] 48
50 Ops.CAST dtypes.i32 [49] dtypes.i32
51 Ops.ADD dtypes.i32 [48, 50]
52 Ops.INDEX dtypes.f32 [44, 51]
53 Ops.LOAD dtypes.f32 [52]
54 Ops.INDEX dtypes.f32 [40, 7]
55 Ops.CONST dtypes.weakint [] 32
56 Ops.CAST dtypes.i32 [55] dtypes.i32
57 Ops.ADD dtypes.i32 [48, 56]
58 Ops.INDEX dtypes.f32 [44, 57]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.INDEX dtypes.f32 [40, 29]
61 Ops.CONST dtypes.weakint [] 16
62 Ops.CAST dtypes.i32 [61] dtypes.i32
63 Ops.ADD dtypes.i32 [48, 62]
64 Ops.INDEX dtypes.f32 [44, 63]
65 Ops.LOAD dtypes.f32 [64]
66 Ops.INDEX dtypes.f32 [40, 23]
67 Ops.INDEX dtypes.f32 [44, 48]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.MUL dtypes.f32 [66, 68]
70 Ops.MULACC dtypes.f32 [60, 65, 69]
71 Ops.MULACC dtypes.f32 [54, 59, 70]
72 Ops.MULACC dtypes.f32 [43, 53, 71]
73 Ops.ADD dtypes.f32 [35, 72]
74 Ops.STORE dtypes.void [34, 73]
75 Ops.INDEX dtypes.f32 [33, 29]
76 Ops.LOAD dtypes.f32 [75]
77 Ops.CONST dtypes.weakint [] 64
78 Ops.CAST dtypes.i32 [77] dtypes.i32
79 Ops.ADD dtypes.i32 [38, 78]
80 Ops.SHRINK dtypes.f32 [36, 79, 4]
81 Ops.LOAD dtypes.f32 [80]
82 Ops.INDEX dtypes.f32 [81, 42]
83 Ops.INDEX dtypes.f32 [81, 7]
84 Ops.INDEX dtypes.f32 [81, 29]
85 Ops.INDEX dtypes.f32 [81, 23]
86 Ops.MUL dtypes.f32 [85, 68]
87 Ops.MULACC dtypes.f32 [84, 65, 86]
88 Ops.MULACC dtypes.f32 [83, 59, 87]
89 Ops.MULACC dtypes.f32 [82, 53, 88]
90 Ops.ADD dtypes.f32 [76, 89]
91 Ops.STORE dtypes.void [75, 90]
92 Ops.AFTER dtypes.void [0, 74, 91]
93 Ops.END dtypes.void [92, 32]
94 Ops.AFTER dtypes.f32 [20, 93]
95 Ops.INDEX dtypes.f32 [94, 23]
96 Ops.LOAD dtypes.f32 [95]
97 Ops.STORE dtypes.void [19, 96]
98 Ops.ADD dtypes.i32 [18, 78]
99 Ops.INDEX dtypes.f32 [2, 98]
100 Ops.INDEX dtypes.f32 [94, 29]
101 Ops.LOAD dtypes.f32 [100]
102 Ops.STORE dtypes.void [99, 101]
103 Ops.AFTER dtypes.void [0, 97, 102]
104 Ops.SINK dtypes.void [103] KernelInfo(name="r_2_4_4_4_2_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST))), optimized=True)
105 Ops.CONST dtypes.weakint [] 24
106 Ops.PARAM dtypes.u8 [105] ParamArg(slot=0, dtype=dtypes.u8, name="args")
107 Ops.BITCAST dtypes.u64 [106] dtypes.u64
108 Ops.INDEX dtypes.u64 [107, 23]
109 Ops.LOAD dtypes.u64 [108]
110 Ops.REFPARAM dtypes.f32 [1, 109] ParamArg(slot=0, dtype=dtypes.f32)
111 Ops.INDEX dtypes.f32 [110, 18]
112 Ops.INDEX dtypes.u64 [107, 29]
113 Ops.LOAD dtypes.u64 [112]
114 Ops.REFPARAM dtypes.f32 [1, 113] ParamArg(slot=1, dtype=dtypes.f32)
115 Ops.SHRINK dtypes.f32 [114, 38, 4]
116 Ops.LOAD dtypes.f32 [115]
117 Ops.INDEX dtypes.f32 [116, 42]
118 Ops.INDEX dtypes.u64 [107, 7]
119 Ops.LOAD dtypes.u64 [118]
120 Ops.REFPARAM dtypes.f32 [1, 119] ParamArg(slot=2, dtype=dtypes.f32)
121 Ops.INDEX dtypes.f32 [120, 51]
122 Ops.LOAD dtypes.f32 [121]
123 Ops.INDEX dtypes.f32 [116, 7]
124 Ops.INDEX dtypes.f32 [120, 57]
125 Ops.LOAD dtypes.f32 [124]
126 Ops.INDEX dtypes.f32 [116, 29]
127 Ops.INDEX dtypes.f32 [120, 63]
128 Ops.LOAD dtypes.f32 [127]
129 Ops.INDEX dtypes.f32 [116, 23]
130 Ops.INDEX dtypes.f32 [120, 48]
131 Ops.LOAD dtypes.f32 [130]
132 Ops.MUL dtypes.f32 [129, 131]
133 Ops.MULACC dtypes.f32 [126, 128, 132]
134 Ops.MULACC dtypes.f32 [123, 125, 133]
135 Ops.MULACC dtypes.f32 [117, 122, 134]
136 Ops.ADD dtypes.f32 [35, 135]
137 Ops.STORE dtypes.void [34, 136]
138 Ops.SHRINK dtypes.f32 [114, 79, 4]
139 Ops.LOAD dtypes.f32 [138]
140 Ops.INDEX dtypes.f32 [139, 42]
141 Ops.INDEX dtypes.f32 [139, 7]
142 Ops.INDEX dtypes.f32 [139, 29]
143 Ops.INDEX dtypes.f32 [139, 23]
144 Ops.MUL dtypes.f32 [143, 131]
145 Ops.MULACC dtypes.f32 [142, 128, 144]
146 Ops.MULACC dtypes.f32 [141, 125, 145]
147 Ops.MULACC dtypes.f32 [140, 122, 146]
148 Ops.ADD dtypes.f32 [76, 147]
149 Ops.STORE dtypes.void [75, 148]
150 Ops.AFTER dtypes.void [0, 137, 149]
151 Ops.END dtypes.void [150, 32]
152 Ops.AFTER dtypes.f32 [20, 151]
153 Ops.INDEX dtypes.f32 [152, 23]
154 Ops.LOAD dtypes.f32 [153]
155 Ops.STORE dtypes.void [111, 154]
156 Ops.INDEX dtypes.f32 [110, 98]
157 Ops.INDEX dtypes.f32 [152, 29]
158 Ops.LOAD dtypes.f32 [157]
159 Ops.STORE dtypes.void [156, 158]
160 Ops.AFTER dtypes.void [0, 155, 159]
161 Ops.SINK dtypes.void [160] KernelInfo(name="r_2_4_4_4_2_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST))), estimates=Estimates(ops=8192, lds=25600, mem=3072), optimized=True)
162 Ops.LINEAR dtypes.void [105, 106, 6, 20, 107, 28, 29, 112, 113, 7, 118, 119, 0, 1, 22, 23, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 21, 24, 25, 26, 30, 114, 41, 42, 120, 45, 46, 49, 50, 55, 56, 61, 62, 77, 78, 27, 31, 32, 33, 34, 35, 37, 38, 115, 116, 47, 48, 51, 121, 122, 57, 124, 125, 63, 127, 128, 130, 131, 75, 76, 79, 138, 139, 117, 123, 126, 129, 132, 133, 134, 135, 136, 140, 141, 142, 143, 144, 145, 146, 147, 148, 137, 149, 150, 151, 108, 109, 152, 153, 154, 157, 158, 110, 18, 111, 98, 156, 155, 159, 160, 161]
163 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_2_4_4_4_2_4_4(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[2];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int gidx0 = gid.x; /* 4 */\n  int lidx1 = lid.y; /* 4 */\n  int alu0 = ((gidx0<<2)+lidx1);\n  int gidx1 = gid.y; /* 2 */\n  int lidx0 = lid.x; /* 4 */\n  int alu1 = ((gidx1<<7)+(lidx0<<4));\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int alu4 = (alu1+(Lidx0<<2));\n    float4 val2 = (*((device float4*)((((device float*)(val0))+alu4))));\n    int alu5 = (alu0+(Lidx0<<6));\n    float val3 = (*(((device float*)(val1))+(alu5+48)));\n    float val4 = (*(((device float*)(val1))+(alu5+32)));\n    float val5 = (*(((device float*)(val1))+(alu5+16)));\n    float val6 = (*(((device float*)(val1))+alu5));\n    float4 val7 = (*((device float4*)((((device float*)(val0))+(alu4+64)))));\n    *(buf0+0) = ((*(buf0+0))+fma(val2.w,val3,fma(val2.z,val4,fma(val2.y,val5,(val2.x*val6)))));\n    *(buf0+1) = ((*(buf0+1))+fma(val7.w,val3,fma(val7.z,val4,fma(val7.y,val5,(val7.x*val6)))));\n  }\n  unsigned long val8 = (*(((device unsigned long*)(args_24))+0));\n  int alu9 = (alu0+alu1);\n  *(((device float*)(val8))+alu9) = (*(buf0+0));\n  *(((device float*)(val8))+(alu9+64)) = (*(buf0+1));\n}"
164 Ops.PROGRAM dtypes.void [161, 162, 163] ProgramInfo(global_size=(4, 2, 1), local_size=(4, 4, 1), params=(%2, %36, %44), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
165 Ops.SINK dtypes.void [104, 164]

