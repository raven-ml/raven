# tolk D89 golden=d997ac19993304babd52e3493cdadfc1
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 512
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 32
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 4
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHR dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 7
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHL dtypes.i32 [8, 10]
12 Ops.CONST dtypes.weakint [] 1
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.SHR dtypes.i32 [5, 13]
15 Ops.CONST dtypes.weakint [] 3
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.AND dtypes.i32 [14, 16]
18 Ops.CONST dtypes.weakint [] 5
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.SHL dtypes.i32 [17, 19]
21 Ops.ADD dtypes.i32 [11, 20]
22 Ops.CONST dtypes.weakint [] 2
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.SPECIAL dtypes.i32 [23] "gidx1"
25 Ops.CONST dtypes.weakint [] 8
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.SHL dtypes.i32 [24, 26]
28 Ops.ADD dtypes.i32 [21, 27]
29 Ops.SHR dtypes.i32 [5, 16]
30 Ops.AND dtypes.i32 [29, 13]
31 Ops.SHL dtypes.i32 [30, 23]
32 Ops.SPECIAL dtypes.i32 [7] "gidx0"
33 Ops.SHL dtypes.i32 [32, 16]
34 Ops.ADD dtypes.i32 [31, 33]
35 Ops.AND dtypes.i32 [5, 13]
36 Ops.SHL dtypes.i32 [35, 13]
37 Ops.ADD dtypes.i32 [34, 36]
38 Ops.ADD dtypes.i32 [28, 37]
39 Ops.SHRINK dtypes.f32 [2, 38, 23]
40 Ops.BUFFER dtypes.f32 [22] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
41 Ops.AFTER dtypes.f32 [40, 5, 24, 32]
42 Ops.CONST dtypes.weakint [] 0
43 Ops.CAST dtypes.i32 [42] dtypes.i32
44 Ops.INDEX dtypes.f32 [41, 43]
45 Ops.CONST dtypes.weakfloat [] 0.0
46 Ops.CAST dtypes.f32 [45] dtypes.f32
47 Ops.STORE dtypes.void [44, 46]
48 Ops.INDEX dtypes.f32 [41, 13]
49 Ops.STORE dtypes.void [48, 46]
50 Ops.RANGE dtypes.i32 [23] (AxisType.WEAK, 0)
51 Ops.AFTER dtypes.f32 [40, 47, 49, 50]
52 Ops.INDEX dtypes.f32 [51, 43]
53 Ops.CONST dtypes.weakint [] 256
54 Ops.PARAM dtypes.f32 [53] ParamArg(slot=1, dtype=dtypes.f32)
55 Ops.CONST dtypes.weakint [] 6
56 Ops.CAST dtypes.i32 [55] dtypes.i32
57 Ops.SHL dtypes.i32 [8, 56]
58 Ops.SHL dtypes.i32 [17, 7]
59 Ops.ADD dtypes.i32 [57, 58]
60 Ops.SHL dtypes.i32 [24, 10]
61 Ops.ADD dtypes.i32 [59, 60]
62 Ops.SHL dtypes.i32 [50, 16]
63 Ops.ADD dtypes.i32 [31, 62]
64 Ops.ADD dtypes.i32 [63, 36]
65 Ops.ADD dtypes.i32 [61, 64]
66 Ops.SHRINK dtypes.f32 [54, 65, 23]
67 Ops.LOAD dtypes.f32 [66]
68 Ops.INDEX dtypes.f32 [67, 43]
69 Ops.CONST dtypes.weakint [] 16
70 Ops.PARAM dtypes.f32 [69] ParamArg(slot=2, dtype=dtypes.f32)
71 Ops.SHL dtypes.i32 [8, 23]
72 Ops.ADD dtypes.i32 [71, 17]
73 Ops.SHL dtypes.i32 [24, 16]
74 Ops.ADD dtypes.i32 [72, 73]
75 Ops.INDEX dtypes.f32 [70, 74]
76 Ops.LOAD dtypes.f32 [75]
77 Ops.ADD dtypes.f32 [68, 76]
78 Ops.CONST dtypes.weakfloat [] 1.4426950216293335
79 Ops.CAST dtypes.f32 [78] dtypes.f32
80 Ops.MUL dtypes.f32 [77, 79]
81 Ops.EXP2 dtypes.f32 [80]
82 Ops.PARAM dtypes.f32 [69] ParamArg(slot=3, dtype=dtypes.f32)
83 Ops.INDEX dtypes.f32 [82, 74]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.MUL dtypes.f32 [81, 84]
86 Ops.INDEX dtypes.f32 [67, 13]
87 Ops.ADD dtypes.f32 [86, 76]
88 Ops.MUL dtypes.f32 [87, 79]
89 Ops.EXP2 dtypes.f32 [88]
90 Ops.MUL dtypes.f32 [89, 84]
91 Ops.STACK dtypes.f32 [85, 90]
92 Ops.PARAM dtypes.f32 [1] ParamArg(slot=4, dtype=dtypes.f32)
93 Ops.SHL dtypes.i32 [50, 26]
94 Ops.ADD dtypes.i32 [21, 93]
95 Ops.ADD dtypes.i32 [94, 37]
96 Ops.SHRINK dtypes.f32 [92, 95, 23]
97 Ops.LOAD dtypes.f32 [96]
98 Ops.LOAD dtypes.f32 [52]
99 Ops.INDEX dtypes.f32 [51, 13]
100 Ops.LOAD dtypes.f32 [99]
101 Ops.STACK dtypes.f32 [98, 100]
102 Ops.WMMA dtypes.f32 [91, 97, 101] ((8, 8, 8), dtypes.f32, 32, None)
103 Ops.INDEX dtypes.f32 [102, 43]
104 Ops.STORE dtypes.void [52, 103]
105 Ops.INDEX dtypes.f32 [102, 13]
106 Ops.STORE dtypes.void [99, 105]
107 Ops.AFTER dtypes.void [0, 104, 106]
108 Ops.END dtypes.void [107, 50]
109 Ops.AFTER dtypes.f32 [40, 108]
110 Ops.INDEX dtypes.f32 [109, 43]
111 Ops.LOAD dtypes.f32 [110]
112 Ops.INDEX dtypes.f32 [109, 13]
113 Ops.LOAD dtypes.f32 [112]
114 Ops.STACK dtypes.f32 [111, 113]
115 Ops.STORE dtypes.void [39, 114]
116 Ops.AFTER dtypes.void [0, 115]
117 Ops.SINK dtypes.void [116] KernelInfo(name="r_2_4_32_2_2", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),), optimized=True)
118 Ops.CONST dtypes.weakint [] 40
119 Ops.PARAM dtypes.u8 [118] ParamArg(slot=0, dtype=dtypes.u8, name="args")
120 Ops.BITCAST dtypes.u64 [119] dtypes.u64
121 Ops.INDEX dtypes.u64 [120, 43]
122 Ops.LOAD dtypes.u64 [121]
123 Ops.REFPARAM dtypes.f32 [1, 122] ParamArg(slot=0, dtype=dtypes.f32)
124 Ops.SHRINK dtypes.f32 [123, 38, 23]
125 Ops.INDEX dtypes.u64 [120, 13]
126 Ops.LOAD dtypes.u64 [125]
127 Ops.REFPARAM dtypes.f32 [53, 126] ParamArg(slot=1, dtype=dtypes.f32)
128 Ops.SHRINK dtypes.f32 [127, 65, 23]
129 Ops.LOAD dtypes.f32 [128]
130 Ops.INDEX dtypes.f32 [129, 43]
131 Ops.INDEX dtypes.u64 [120, 23]
132 Ops.LOAD dtypes.u64 [131]
133 Ops.REFPARAM dtypes.f32 [69, 132] ParamArg(slot=2, dtype=dtypes.f32)
134 Ops.INDEX dtypes.f32 [133, 74]
135 Ops.LOAD dtypes.f32 [134]
136 Ops.ADD dtypes.f32 [130, 135]
137 Ops.MUL dtypes.f32 [136, 79]
138 Ops.EXP2 dtypes.f32 [137]
139 Ops.INDEX dtypes.u64 [120, 16]
140 Ops.LOAD dtypes.u64 [139]
141 Ops.REFPARAM dtypes.f32 [69, 140] ParamArg(slot=3, dtype=dtypes.f32)
142 Ops.INDEX dtypes.f32 [141, 74]
143 Ops.LOAD dtypes.f32 [142]
144 Ops.MUL dtypes.f32 [138, 143]
145 Ops.INDEX dtypes.f32 [129, 13]
146 Ops.ADD dtypes.f32 [145, 135]
147 Ops.MUL dtypes.f32 [146, 79]
148 Ops.EXP2 dtypes.f32 [147]
149 Ops.MUL dtypes.f32 [148, 143]
150 Ops.STACK dtypes.f32 [144, 149]
151 Ops.INDEX dtypes.u64 [120, 7]
152 Ops.LOAD dtypes.u64 [151]
153 Ops.REFPARAM dtypes.f32 [1, 152] ParamArg(slot=4, dtype=dtypes.f32)
154 Ops.SHRINK dtypes.f32 [153, 95, 23]
155 Ops.LOAD dtypes.f32 [154]
156 Ops.WMMA dtypes.f32 [150, 155, 101] ((8, 8, 8), dtypes.f32, 32, None)
157 Ops.INDEX dtypes.f32 [156, 43]
158 Ops.STORE dtypes.void [52, 157]
159 Ops.INDEX dtypes.f32 [156, 13]
160 Ops.STORE dtypes.void [99, 159]
161 Ops.AFTER dtypes.void [0, 158, 160]
162 Ops.END dtypes.void [161, 50]
163 Ops.AFTER dtypes.f32 [40, 162]
164 Ops.INDEX dtypes.f32 [163, 43]
165 Ops.LOAD dtypes.f32 [164]
166 Ops.INDEX dtypes.f32 [163, 13]
167 Ops.LOAD dtypes.f32 [166]
168 Ops.STACK dtypes.f32 [165, 167]
169 Ops.STORE dtypes.void [124, 168]
170 Ops.AFTER dtypes.void [0, 169]
171 Ops.SINK dtypes.void [170] KernelInfo(name="r_2_4_32_2_2", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),), estimates=Estimates(ops=20480, lds=10752, mem=5248), optimized=True)
172 Ops.LINEAR dtypes.void [118, 119, 22, 40, 120, 12, 13, 125, 126, 23, 131, 132, 3, 4, 5, 6, 7, 8, 14, 15, 16, 17, 24, 69, 133, 71, 72, 73, 74, 134, 135, 139, 140, 141, 142, 143, 151, 152, 0, 1, 42, 43, 9, 10, 11, 18, 19, 20, 21, 25, 26, 29, 30, 31, 32, 33, 34, 35, 36, 37, 41, 44, 45, 46, 48, 53, 127, 55, 56, 57, 58, 59, 60, 61, 78, 79, 153, 47, 49, 50, 62, 63, 64, 65, 128, 129, 93, 94, 95, 154, 155, 51, 52, 98, 99, 100, 130, 136, 137, 138, 144, 145, 146, 147, 148, 149, 150, 101, 156, 157, 159, 158, 160, 161, 162, 121, 122, 163, 164, 165, 166, 167, 123, 27, 28, 38, 124, 168, 169, 170, 171]
173 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nfloat2 __WMMA_8_8_8_f32_f32(float2 a, float2 b, float2 c){\n  simdgroup_float8x8 mat_a, mat_b; simdgroup_float8x8 mat_c;\n  mat_a.thread_elements()[0] = a[0]; mat_b.thread_elements()[0] = b[0]; mat_c.thread_elements()[0] = c[0];\n  mat_a.thread_elements()[1] = a[1]; mat_b.thread_elements()[1] = b[1]; mat_c.thread_elements()[1] = c[1];\n  simdgroup_multiply_accumulate(mat_c, mat_a, mat_b, mat_c);\n  return float2(mat_c.thread_elements()[0], mat_c.thread_elements()[1]);\n}\nkernel void r_2_4_32_2_2(device unsigned char* args_40, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[2];\n  unsigned long val0 = (*(((device unsigned long*)(args_40))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_40))+2));\n  int lidx0 = lid.x; /* 32 */\n  int alu0 = (lidx0>>4);\n  int alu1 = ((lidx0>>1)&3);\n  int gidx1 = gid.y; /* 2 */\n  int alu2 = ((alu0<<2)+alu1+(gidx1<<3));\n  float val2 = (*(((device float*)(val1))+alu2));\n  unsigned long val3 = (*(((device unsigned long*)(args_40))+3));\n  float val4 = (*(((device float*)(val3))+alu2));\n  unsigned long val5 = (*(((device unsigned long*)(args_40))+4));\n  int alu3 = ((alu0<<7)+(alu1<<5));\n  int alu4 = (((lidx0>>3)&1)<<2);\n  int gidx0 = gid.x; /* 4 */\n  int alu5 = ((lidx0&1)<<1);\n  int alu6 = (alu4+(gidx0<<3)+alu5);\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 2; Lidx0++) {\n    float2 val6 = (*((device float2*)((((device float*)(val0))+((alu0<<6)+(alu1<<4)+(gidx1<<7)+(alu4+(Lidx0<<3)+alu5))))));\n    float2 val7 = (*((device float2*)((((device float*)(val5))+(alu3+(Lidx0<<8)+alu6)))));\n    float2 wmma0 = __WMMA_8_8_8_f32_f32(float2((exp2(((val6.x+val2)*1.4426950216293335f))*val4),(exp2(((val6.y+val2)*1.4426950216293335f))*val4)), val7, float2((*(buf0+0)),(*(buf0+1))));\n    *(buf0+0) = wmma0.x;\n    *(buf0+1) = wmma0.y;\n  }\n  unsigned long val8 = (*(((device unsigned long*)(args_40))+0));\n  *((device float2*)((((device float*)(val8))+(alu3+(gidx1<<8)+alu6)))) = float2((*(buf0+0)),(*(buf0+1)));\n}"
174 Ops.PROGRAM dtypes.void [171, 172, 173] ProgramInfo(global_size=(4, 2, 1), local_size=(32, 1, 1), params=(%2, %54, %70, %82, %92), globals=(0, 1, 2, 3, 4), outs=(0,), ins=(1, 2, 3, 4), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
175 Ops.SINK dtypes.void [117, 174]

