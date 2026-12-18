# tolk D25 D89 golden=38a392d78749b1e90dd7d02abf61620a
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 1024
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 16
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 6
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 32
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SPECIAL dtypes.i32 [10] "lidx0"
12 Ops.ADD dtypes.i32 [8, 11]
13 Ops.INDEX dtypes.f32 [2, 12]
14 Ops.CONST dtypes.weakint [] 2
15 Ops.BUFFER dtypes.f32 [14] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
16 Ops.AFTER dtypes.f32 [15, 5, 11]
17 Ops.CONST dtypes.weakint [] 0
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.INDEX dtypes.f32 [16, 18]
20 Ops.CONST dtypes.weakfloat [] 0.0
21 Ops.CAST dtypes.f32 [20] dtypes.f32
22 Ops.STORE dtypes.void [19, 21]
23 Ops.CONST dtypes.weakint [] 1
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.INDEX dtypes.f32 [16, 24]
26 Ops.STORE dtypes.void [25, 21]
27 Ops.BUFFER dtypes.f32 [14] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
28 Ops.SPECIAL dtypes.i32 [10] "lidx1"
29 Ops.AFTER dtypes.f32 [27, 28, 5, 11]
30 Ops.INDEX dtypes.f32 [29, 18]
31 Ops.STORE dtypes.void [30, 21]
32 Ops.INDEX dtypes.f32 [29, 24]
33 Ops.STORE dtypes.void [32, 21]
34 Ops.RANGE dtypes.i32 [10] (AxisType.WEAK, 0)
35 Ops.AFTER dtypes.f32 [27, 31, 33, 34]
36 Ops.INDEX dtypes.f32 [35, 18]
37 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
38 Ops.CONST dtypes.weakint [] 5
39 Ops.CAST dtypes.i32 [38] dtypes.i32
40 Ops.SHL dtypes.i32 [34, 39]
41 Ops.ADD dtypes.i32 [40, 28]
42 Ops.INDEX dtypes.f32 [37, 41]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.CONST dtypes.weakint [] 1048576
45 Ops.PARAM dtypes.f32 [44] ParamArg(slot=2, dtype=dtypes.f32)
46 Ops.CONST dtypes.weakint [] 10
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.SHL dtypes.i32 [28, 47]
49 Ops.CONST dtypes.weakint [] 15
50 Ops.CAST dtypes.i32 [49] dtypes.i32
51 Ops.SHL dtypes.i32 [34, 50]
52 Ops.ADD dtypes.i32 [48, 51]
53 Ops.ADD dtypes.i32 [12, 52]
54 Ops.INDEX dtypes.f32 [45, 53]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.LOAD dtypes.f32 [36]
57 Ops.MULACC dtypes.f32 [43, 55, 56]
58 Ops.STORE dtypes.void [36, 57]
59 Ops.INDEX dtypes.f32 [35, 24]
60 Ops.ADD dtypes.i32 [53, 10]
61 Ops.INDEX dtypes.f32 [45, 60]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.LOAD dtypes.f32 [59]
64 Ops.MULACC dtypes.f32 [43, 62, 63]
65 Ops.STORE dtypes.void [59, 64]
66 Ops.AFTER dtypes.void [0, 58, 65]
67 Ops.END dtypes.void [66, 34]
68 Ops.AFTER dtypes.i32 [10, 67]
69 Ops.RANGE dtypes.i32 [68] (AxisType.WEAK, 104)
70 Ops.AFTER dtypes.f32 [15, 22, 26, 69]
71 Ops.INDEX dtypes.f32 [70, 18]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.CONST dtypes.weakint [] 2048
74 Ops.BUFFER dtypes.f32 [73] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
75 Ops.SHL dtypes.i32 [11, 7]
76 Ops.SHL dtypes.i32 [28, 24]
77 Ops.ADD dtypes.i32 [75, 76]
78 Ops.CAST dtypes.i32 [14] dtypes.i32
79 Ops.SHRINK dtypes.f32 [74, 77, 78]
80 Ops.AFTER dtypes.f32 [27, 67]
81 Ops.INDEX dtypes.f32 [80, 18]
82 Ops.LOAD dtypes.f32 [81]
83 Ops.INDEX dtypes.f32 [80, 24]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.STACK dtypes.f32 [82, 84]
86 Ops.STORE dtypes.void [79, 85]
87 Ops.AFTER dtypes.void [0, 86]
88 Ops.BARRIER dtypes.void [87]
89 Ops.AFTER dtypes.f32 [74, 88]
90 Ops.SHL dtypes.i32 [69, 24]
91 Ops.ADD dtypes.i32 [75, 90]
92 Ops.SHRINK dtypes.f32 [89, 91, 78]
93 Ops.LOAD dtypes.f32 [92]
94 Ops.INDEX dtypes.f32 [93, 18]
95 Ops.ADD dtypes.f32 [72, 94]
96 Ops.STORE dtypes.void [71, 95]
97 Ops.INDEX dtypes.f32 [70, 24]
98 Ops.LOAD dtypes.f32 [97]
99 Ops.INDEX dtypes.f32 [93, 24]
100 Ops.ADD dtypes.f32 [98, 99]
101 Ops.STORE dtypes.void [97, 100]
102 Ops.AFTER dtypes.void [0, 96, 101]
103 Ops.END dtypes.void [102, 69]
104 Ops.AFTER dtypes.f32 [15, 103]
105 Ops.INDEX dtypes.f32 [104, 18]
106 Ops.LOAD dtypes.f32 [105]
107 Ops.CMPEQ dtypes.bool [28, 18]
108 Ops.STORE dtypes.void [13, 106, 107]
109 Ops.ADD dtypes.i32 [12, 10]
110 Ops.INDEX dtypes.f32 [2, 109]
111 Ops.INDEX dtypes.f32 [104, 24]
112 Ops.LOAD dtypes.f32 [111]
113 Ops.STORE dtypes.void [110, 112, 107]
114 Ops.AFTER dtypes.void [0, 108, 113]
115 Ops.SINK dtypes.void [114] KernelInfo(name="r_16_32_32_2_32", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(32, AxisType.LOCAL))), optimized=True)
116 Ops.CONST dtypes.weakint [] 24
117 Ops.PARAM dtypes.u8 [116] ParamArg(slot=0, dtype=dtypes.u8, name="args")
118 Ops.BITCAST dtypes.u64 [117] dtypes.u64
119 Ops.INDEX dtypes.u64 [118, 18]
120 Ops.LOAD dtypes.u64 [119]
121 Ops.REFPARAM dtypes.f32 [1, 120] ParamArg(slot=0, dtype=dtypes.f32)
122 Ops.INDEX dtypes.f32 [121, 12]
123 Ops.INDEX dtypes.u64 [118, 24]
124 Ops.LOAD dtypes.u64 [123]
125 Ops.REFPARAM dtypes.f32 [1, 124] ParamArg(slot=1, dtype=dtypes.f32)
126 Ops.INDEX dtypes.f32 [125, 41]
127 Ops.LOAD dtypes.f32 [126]
128 Ops.INDEX dtypes.u64 [118, 78]
129 Ops.LOAD dtypes.u64 [128]
130 Ops.REFPARAM dtypes.f32 [44, 129] ParamArg(slot=2, dtype=dtypes.f32)
131 Ops.INDEX dtypes.f32 [130, 53]
132 Ops.LOAD dtypes.f32 [131]
133 Ops.MULACC dtypes.f32 [127, 132, 56]
134 Ops.STORE dtypes.void [36, 133]
135 Ops.INDEX dtypes.f32 [130, 60]
136 Ops.LOAD dtypes.f32 [135]
137 Ops.MULACC dtypes.f32 [127, 136, 63]
138 Ops.STORE dtypes.void [59, 137]
139 Ops.AFTER dtypes.void [0, 134, 138]
140 Ops.END dtypes.void [139, 34]
141 Ops.AFTER dtypes.i32 [10, 140]
142 Ops.RANGE dtypes.i32 [141] (AxisType.WEAK, 104)
143 Ops.AFTER dtypes.f32 [15, 22, 26, 142]
144 Ops.INDEX dtypes.f32 [143, 18]
145 Ops.LOAD dtypes.f32 [144]
146 Ops.AFTER dtypes.f32 [27, 140]
147 Ops.INDEX dtypes.f32 [146, 18]
148 Ops.LOAD dtypes.f32 [147]
149 Ops.INDEX dtypes.f32 [146, 24]
150 Ops.LOAD dtypes.f32 [149]
151 Ops.STACK dtypes.f32 [148, 150]
152 Ops.STORE dtypes.void [79, 151]
153 Ops.AFTER dtypes.void [0, 152]
154 Ops.BARRIER dtypes.void [153]
155 Ops.AFTER dtypes.f32 [74, 154]
156 Ops.SHL dtypes.i32 [142, 24]
157 Ops.ADD dtypes.i32 [75, 156]
158 Ops.SHRINK dtypes.f32 [155, 157, 78]
159 Ops.LOAD dtypes.f32 [158]
160 Ops.INDEX dtypes.f32 [159, 18]
161 Ops.ADD dtypes.f32 [145, 160]
162 Ops.STORE dtypes.void [144, 161]
163 Ops.INDEX dtypes.f32 [143, 24]
164 Ops.LOAD dtypes.f32 [163]
165 Ops.INDEX dtypes.f32 [159, 24]
166 Ops.ADD dtypes.f32 [164, 165]
167 Ops.STORE dtypes.void [163, 166]
168 Ops.AFTER dtypes.void [0, 162, 167]
169 Ops.END dtypes.void [168, 142]
170 Ops.AFTER dtypes.f32 [15, 169]
171 Ops.INDEX dtypes.f32 [170, 18]
172 Ops.LOAD dtypes.f32 [171]
173 Ops.STORE dtypes.void [122, 172]
174 Ops.INDEX dtypes.f32 [121, 109]
175 Ops.INDEX dtypes.f32 [170, 24]
176 Ops.LOAD dtypes.f32 [175]
177 Ops.STORE dtypes.void [174, 176]
178 Ops.AFTER dtypes.void [0, 173, 177]
179 Ops.SINK dtypes.void [178] KernelInfo(name="r_16_32_32_2_32", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(32, AxisType.LOCAL))), estimates=Estimates(ops=3162112, lds=10747904, mem=4202496), optimized=True)
180 Ops.IF dtypes.void [107, 122]
181 Ops.ENDIF dtypes.void [180]
182 Ops.IF dtypes.void [107, 174]
183 Ops.ENDIF dtypes.void [182]
184 Ops.LINEAR dtypes.void [116, 117, 14, 15, 27, 73, 74, 118, 23, 24, 123, 124, 78, 128, 129, 0, 1, 17, 18, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 20, 21, 28, 29, 30, 32, 125, 38, 39, 44, 130, 46, 47, 48, 49, 50, 31, 33, 34, 40, 41, 126, 127, 51, 52, 53, 131, 132, 35, 36, 56, 60, 135, 136, 59, 63, 133, 137, 134, 138, 139, 140, 146, 147, 148, 149, 150, 16, 19, 25, 141, 75, 76, 77, 79, 151, 152, 153, 154, 155, 22, 26, 142, 143, 144, 145, 156, 157, 158, 159, 163, 164, 160, 161, 165, 166, 162, 167, 168, 169, 119, 120, 170, 171, 172, 175, 176, 121, 122, 107, 109, 174, 180, 173, 181, 182, 177, 183, 178, 179]
185 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_16_32_32_2_32(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[2];\n  float buf1[2];\n  threadgroup __attribute__((aligned(16))) float buf2[2048];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int gidx0 = gid.x; /* 16 */\n  int lidx0 = lid.x; /* 32 */\n  int alu0 = ((gidx0<<6)+lidx0);\n  int lidx1 = lid.y; /* 32 */\n  *(buf1+0) = 0.0f;\n  *(buf1+1) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 32; Lidx0++) {\n    float val2 = (*(((device float*)(val0))+((Lidx0<<5)+lidx1)));\n    int alu3 = (alu0+((lidx1<<10)+(Lidx0<<15)));\n    float val3 = (*(((device float*)(val1))+alu3));\n    float val4 = (*(((device float*)(val1))+(alu3+32)));\n    *(buf1+0) = fma(val2,val3,(*(buf1+0)));\n    *(buf1+1) = fma(val2,val4,(*(buf1+1)));\n  }\n  int alu7 = (lidx0<<6);\n  *((threadgroup __attribute__((aligned(16))) float2*)((buf2+(alu7+(lidx1<<1))))) = float2((*(buf1+0)),(*(buf1+1)));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  for (int Lidx104 = 0; Lidx104 < 32; Lidx104++) {\n    float2 val5 = (*((threadgroup __attribute__((aligned(16))) float2*)((buf2+(alu7+(Lidx104<<1))))));\n    *(buf0+0) = ((*(buf0+0))+val5.x);\n    *(buf0+1) = ((*(buf0+1))+val5.y);\n  }\n  unsigned long val6 = (*(((device unsigned long*)(args_24))+0));\n  bool alu15 = (lidx1==0);\n  if (alu15) {\n    *(((device float*)(val6))+alu0) = (*(buf0+0));\n  }\n  if (alu15) {\n    *(((device float*)(val6))+(alu0+32)) = (*(buf0+1));\n  }\n}"
186 Ops.PROGRAM dtypes.void [179, 184, 185] ProgramInfo(global_size=(16, 1, 1), local_size=(32, 32, 1), params=(%2, %37, %45), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
187 Ops.SINK dtypes.void [115, 186]

