# tolk D25 D89 D563 golden=38a392d78749b1e90dd7d02abf61620a
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 1024
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 32
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx1"
6 Ops.AFTER dtypes.f32 [2, 5]
7 Ops.CONST dtypes.weakint [] 16
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.SPECIAL dtypes.i32 [8] "gidx0"
10 Ops.CONST dtypes.weakint [] 6
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.SHL dtypes.i32 [9, 11]
13 Ops.SPECIAL dtypes.i32 [4] "lidx0"
14 Ops.ADD dtypes.i32 [12, 13]
15 Ops.INDEX dtypes.f32 [6, 14]
16 Ops.CONST dtypes.weakint [] 2
17 Ops.BUFFER dtypes.f32 [16] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
18 Ops.CONST dtypes.weakint [] 0
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.CMPEQ dtypes.bool [5, 19]
21 Ops.CONST dtypes.weakint [] 1
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.WHERE dtypes.i32 [20, 22, 19]
24 Ops.CONST dtypes.weakint [] 2048
25 Ops.BUFFER dtypes.f32 [24] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
26 Ops.SHL dtypes.i32 [13, 11]
27 Ops.SHL dtypes.i32 [5, 22]
28 Ops.ADD dtypes.i32 [26, 27]
29 Ops.CAST dtypes.i32 [16] dtypes.i32
30 Ops.SHRINK dtypes.f32 [25, 28, 29]
31 Ops.BUFFER dtypes.f32 [16] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
32 Ops.AFTER dtypes.f32 [31, 5, 9, 13]
33 Ops.INDEX dtypes.f32 [32, 19]
34 Ops.CONST dtypes.weakfloat [] 0.0
35 Ops.CAST dtypes.f32 [34] dtypes.f32
36 Ops.STORE dtypes.void [33, 35]
37 Ops.INDEX dtypes.f32 [32, 22]
38 Ops.STORE dtypes.void [37, 35]
39 Ops.RANGE dtypes.i32 [4] (AxisType.WEAK, 0)
40 Ops.AFTER dtypes.f32 [31, 36, 38, 39]
41 Ops.INDEX dtypes.f32 [40, 19]
42 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
43 Ops.CONST dtypes.weakint [] 5
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.SHL dtypes.i32 [39, 44]
46 Ops.ADD dtypes.i32 [45, 5]
47 Ops.INDEX dtypes.f32 [42, 46]
48 Ops.LOAD dtypes.f32 [47]
49 Ops.CONST dtypes.weakint [] 1048576
50 Ops.PARAM dtypes.f32 [49] ParamArg(slot=2, dtype=dtypes.f32)
51 Ops.CONST dtypes.weakint [] 10
52 Ops.CAST dtypes.i32 [51] dtypes.i32
53 Ops.SHL dtypes.i32 [5, 52]
54 Ops.CONST dtypes.weakint [] 15
55 Ops.CAST dtypes.i32 [54] dtypes.i32
56 Ops.SHL dtypes.i32 [39, 55]
57 Ops.ADD dtypes.i32 [53, 56]
58 Ops.ADD dtypes.i32 [14, 57]
59 Ops.INDEX dtypes.f32 [50, 58]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.LOAD dtypes.f32 [41]
62 Ops.MULACC dtypes.f32 [48, 60, 61]
63 Ops.STORE dtypes.void [41, 62]
64 Ops.INDEX dtypes.f32 [40, 22]
65 Ops.ADD dtypes.i32 [58, 4]
66 Ops.INDEX dtypes.f32 [50, 65]
67 Ops.LOAD dtypes.f32 [66]
68 Ops.LOAD dtypes.f32 [64]
69 Ops.MULACC dtypes.f32 [48, 67, 68]
70 Ops.STORE dtypes.void [64, 69]
71 Ops.AFTER dtypes.void [0, 63, 70]
72 Ops.END dtypes.void [71, 39]
73 Ops.AFTER dtypes.f32 [31, 72]
74 Ops.INDEX dtypes.f32 [73, 19]
75 Ops.LOAD dtypes.f32 [74]
76 Ops.INDEX dtypes.f32 [73, 22]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.STACK dtypes.f32 [75, 77]
79 Ops.STORE dtypes.void [30, 78]
80 Ops.AFTER dtypes.void [0, 79]
81 Ops.BARRIER dtypes.void [80]
82 Ops.AFTER dtypes.i32 [23, 9, 13, 5, 81]
83 Ops.AFTER dtypes.i32 [82, 72]
84 Ops.RANGE dtypes.i32 [83] (AxisType.LOOP, 105)
85 Ops.AFTER dtypes.f32 [17, 9, 13, 84]
86 Ops.INDEX dtypes.f32 [85, 19]
87 Ops.STORE dtypes.void [86, 35]
88 Ops.INDEX dtypes.f32 [85, 22]
89 Ops.STORE dtypes.void [88, 35]
90 Ops.AFTER dtypes.i32 [4, 84]
91 Ops.AFTER dtypes.i32 [90, 84]
92 Ops.RANGE dtypes.i32 [91] (AxisType.WEAK, 104)
93 Ops.AFTER dtypes.f32 [17, 87, 89, 92]
94 Ops.INDEX dtypes.f32 [93, 19]
95 Ops.LOAD dtypes.f32 [94]
96 Ops.AFTER dtypes.f32 [25, 81]
97 Ops.SHL dtypes.i32 [92, 22]
98 Ops.ADD dtypes.i32 [26, 97]
99 Ops.SHRINK dtypes.f32 [96, 98, 29]
100 Ops.LOAD dtypes.f32 [99]
101 Ops.INDEX dtypes.f32 [100, 19]
102 Ops.ADD dtypes.f32 [95, 101]
103 Ops.STORE dtypes.void [94, 102]
104 Ops.INDEX dtypes.f32 [93, 22]
105 Ops.LOAD dtypes.f32 [104]
106 Ops.INDEX dtypes.f32 [100, 22]
107 Ops.ADD dtypes.f32 [105, 106]
108 Ops.STORE dtypes.void [104, 107]
109 Ops.AFTER dtypes.void [0, 103, 108]
110 Ops.END dtypes.void [109, 92]
111 Ops.AFTER dtypes.f32 [17, 110]
112 Ops.INDEX dtypes.f32 [111, 19]
113 Ops.LOAD dtypes.f32 [112]
114 Ops.STORE dtypes.void [15, 113]
115 Ops.ADD dtypes.i32 [14, 4]
116 Ops.INDEX dtypes.f32 [6, 115]
117 Ops.INDEX dtypes.f32 [111, 22]
118 Ops.LOAD dtypes.f32 [117]
119 Ops.STORE dtypes.void [116, 118]
120 Ops.AFTER dtypes.void [0, 114, 119]
121 Ops.END dtypes.void [120, 84]
122 Ops.AFTER dtypes.void [0, 121, 121]
123 Ops.SINK dtypes.void [122] KernelInfo(name="r_16_32_32_2_32", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(32, AxisType.LOCAL))), optimized=True)
124 Ops.CONST dtypes.weakint [] 24
125 Ops.PARAM dtypes.u8 [124] ParamArg(slot=0, dtype=dtypes.u8, name="args")
126 Ops.BITCAST dtypes.u64 [125] dtypes.u64
127 Ops.INDEX dtypes.u64 [126, 19]
128 Ops.LOAD dtypes.u64 [127]
129 Ops.REFPARAM dtypes.f32 [1, 128] ParamArg(slot=0, dtype=dtypes.f32)
130 Ops.AFTER dtypes.f32 [129, 5]
131 Ops.INDEX dtypes.f32 [130, 14]
132 Ops.INDEX dtypes.u64 [126, 22]
133 Ops.LOAD dtypes.u64 [132]
134 Ops.REFPARAM dtypes.f32 [1, 133] ParamArg(slot=1, dtype=dtypes.f32)
135 Ops.INDEX dtypes.f32 [134, 46]
136 Ops.LOAD dtypes.f32 [135]
137 Ops.INDEX dtypes.u64 [126, 29]
138 Ops.LOAD dtypes.u64 [137]
139 Ops.REFPARAM dtypes.f32 [49, 138] ParamArg(slot=2, dtype=dtypes.f32)
140 Ops.INDEX dtypes.f32 [139, 58]
141 Ops.LOAD dtypes.f32 [140]
142 Ops.MULACC dtypes.f32 [136, 141, 61]
143 Ops.STORE dtypes.void [41, 142]
144 Ops.INDEX dtypes.f32 [139, 65]
145 Ops.LOAD dtypes.f32 [144]
146 Ops.MULACC dtypes.f32 [136, 145, 68]
147 Ops.STORE dtypes.void [64, 146]
148 Ops.AFTER dtypes.void [0, 143, 147]
149 Ops.END dtypes.void [148, 39]
150 Ops.AFTER dtypes.f32 [31, 149]
151 Ops.INDEX dtypes.f32 [150, 19]
152 Ops.LOAD dtypes.f32 [151]
153 Ops.INDEX dtypes.f32 [150, 22]
154 Ops.LOAD dtypes.f32 [153]
155 Ops.STACK dtypes.f32 [152, 154]
156 Ops.STORE dtypes.void [30, 155]
157 Ops.AFTER dtypes.void [0, 156]
158 Ops.BARRIER dtypes.void [157]
159 Ops.AFTER dtypes.i32 [23, 9, 13, 5, 158]
160 Ops.AFTER dtypes.i32 [159, 149]
161 Ops.RANGE dtypes.i32 [160] (AxisType.LOOP, 105)
162 Ops.AFTER dtypes.f32 [17, 9, 13, 161]
163 Ops.INDEX dtypes.f32 [162, 19]
164 Ops.STORE dtypes.void [163, 35]
165 Ops.INDEX dtypes.f32 [162, 22]
166 Ops.STORE dtypes.void [165, 35]
167 Ops.AFTER dtypes.i32 [4, 161]
168 Ops.AFTER dtypes.i32 [167, 161]
169 Ops.RANGE dtypes.i32 [168] (AxisType.WEAK, 104)
170 Ops.AFTER dtypes.f32 [17, 164, 166, 169]
171 Ops.INDEX dtypes.f32 [170, 19]
172 Ops.LOAD dtypes.f32 [171]
173 Ops.AFTER dtypes.f32 [25, 158]
174 Ops.SHL dtypes.i32 [169, 22]
175 Ops.ADD dtypes.i32 [26, 174]
176 Ops.SHRINK dtypes.f32 [173, 175, 29]
177 Ops.LOAD dtypes.f32 [176]
178 Ops.INDEX dtypes.f32 [177, 19]
179 Ops.ADD dtypes.f32 [172, 178]
180 Ops.STORE dtypes.void [171, 179]
181 Ops.INDEX dtypes.f32 [170, 22]
182 Ops.LOAD dtypes.f32 [181]
183 Ops.INDEX dtypes.f32 [177, 22]
184 Ops.ADD dtypes.f32 [182, 183]
185 Ops.STORE dtypes.void [181, 184]
186 Ops.AFTER dtypes.void [0, 180, 185]
187 Ops.END dtypes.void [186, 169]
188 Ops.AFTER dtypes.f32 [17, 187]
189 Ops.INDEX dtypes.f32 [188, 19]
190 Ops.LOAD dtypes.f32 [189]
191 Ops.STORE dtypes.void [131, 190]
192 Ops.INDEX dtypes.f32 [130, 115]
193 Ops.INDEX dtypes.f32 [188, 22]
194 Ops.LOAD dtypes.f32 [193]
195 Ops.STORE dtypes.void [192, 194]
196 Ops.AFTER dtypes.void [0, 191, 195]
197 Ops.END dtypes.void [196, 161]
198 Ops.AFTER dtypes.void [0, 197, 197]
199 Ops.SINK dtypes.void [198] KernelInfo(name="r_16_32_32_2_32", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(32, AxisType.LOCAL))), estimates=Estimates(ops=3178496, lds=10747904, mem=4202496), optimized=True)
200 Ops.LINEAR dtypes.void [124, 125, 16, 17, 31, 24, 25, 126, 21, 22, 132, 133, 29, 137, 138, 0, 1, 18, 19, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 32, 33, 34, 35, 37, 134, 43, 44, 49, 139, 51, 52, 53, 54, 55, 36, 38, 39, 45, 46, 135, 136, 56, 57, 58, 140, 141, 40, 41, 61, 65, 144, 145, 64, 68, 142, 146, 143, 147, 148, 149, 127, 128, 150, 151, 152, 153, 154, 129, 130, 131, 20, 23, 26, 27, 28, 30, 155, 156, 157, 158, 159, 160, 173, 115, 192, 161, 162, 163, 165, 167, 168, 164, 166, 169, 170, 171, 172, 174, 175, 176, 177, 181, 182, 178, 179, 183, 184, 180, 185, 186, 187, 188, 189, 190, 193, 194, 191, 195, 196, 197, 198, 199]
201 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_16_32_32_2_32(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[2];\n  float buf1[2];\n  threadgroup __attribute__((aligned(16))) float buf2[2048];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int lidx1 = lid.y; /* 32 */\n  int gidx0 = gid.x; /* 16 */\n  int lidx0 = lid.x; /* 32 */\n  int alu0 = ((gidx0<<6)+lidx0);\n  *(buf1+0) = 0.0f;\n  *(buf1+1) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 32; Lidx0++) {\n    float val2 = (*(((device float*)(val0))+((Lidx0<<5)+lidx1)));\n    int alu3 = (alu0+((lidx1<<10)+(Lidx0<<15)));\n    float val3 = (*(((device float*)(val1))+alu3));\n    float val4 = (*(((device float*)(val1))+(alu3+32)));\n    *(buf1+0) = fma(val2,val3,(*(buf1+0)));\n    *(buf1+1) = fma(val2,val4,(*(buf1+1)));\n  }\n  unsigned long val5 = (*(((device unsigned long*)(args_24))+0));\n  int alu7 = ((lidx1==0)?1:0);\n  int alu8 = (lidx0<<6);\n  *((threadgroup __attribute__((aligned(16))) float2*)((buf2+(alu8+(lidx1<<1))))) = float2((*(buf1+0)),(*(buf1+1)));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  for (int Lidx105 = 0; Lidx105 < alu7; Lidx105++) {\n    *(buf0+0) = 0.0f;\n    *(buf0+1) = 0.0f;\n    for (int Lidx104 = 0; Lidx104 < 32; Lidx104++) {\n      float2 val6 = (*((threadgroup __attribute__((aligned(16))) float2*)((buf2+(alu8+(Lidx104<<1))))));\n      *(buf0+0) = ((*(buf0+0))+val6.x);\n      *(buf0+1) = ((*(buf0+1))+val6.y);\n    }\n    *(((device float*)(val5))+alu0) = (*(buf0+0));\n    *(((device float*)(val5))+(alu0+32)) = (*(buf0+1));\n  }\n}"
202 Ops.PROGRAM dtypes.void [199, 200, 201] ProgramInfo(global_size=(16, 1, 1), local_size=(32, 32, 1), params=(%2, %42, %50), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
203 Ops.SINK dtypes.void [123, 202]

