# tolk D738 golden=f27ec05bf636c9f0bbbb0430324497ab
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.RANGE dtypes.i32 [2] (AxisType.LOOP, 0)
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
7 Ops.AFTER dtypes.f32 [6, 3]
8 Ops.CONST dtypes.weakint [] 0
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.INDEX dtypes.f32 [7, 9]
11 Ops.CONST dtypes.weakfloat [] 0.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.STORE dtypes.void [10, 12]
14 Ops.CONST dtypes.weakint [] 16
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.AFTER dtypes.i32 [15, 3]
17 Ops.RANGE dtypes.i32 [16] (AxisType.WEAK, 3)
18 Ops.AFTER dtypes.f32 [6, 13, 17]
19 Ops.INDEX dtypes.f32 [18, 9]
20 Ops.LOAD dtypes.f32 [19]
21 Ops.CONST dtypes.weakint [] 64
22 Ops.PARAM dtypes.f32 [21] ParamArg(slot=0, dtype=dtypes.f32)
23 Ops.SHL dtypes.i32 [3, 2]
24 Ops.ADD dtypes.i32 [23, 17]
25 Ops.INDEX dtypes.f32 [22, 24]
26 Ops.LOAD dtypes.f32 [25]
27 Ops.ADD dtypes.f32 [20, 26]
28 Ops.STORE dtypes.void [19, 27]
29 Ops.END dtypes.void [28, 17]
30 Ops.AFTER dtypes.f32 [6, 29]
31 Ops.INDEX dtypes.f32 [30, 9]
32 Ops.LOAD dtypes.f32 [31]
33 Ops.STORE dtypes.void [4, 32]
34 Ops.END dtypes.void [33, 3]
35 Ops.PARAM dtypes.f32 [0] ParamArg(slot=4, dtype=dtypes.f32)
36 Ops.AFTER dtypes.i32 [2, 34]
37 Ops.RANGE dtypes.i32 [36] (AxisType.LOOP, 1)
38 Ops.INDEX dtypes.f32 [35, 37]
39 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=4, dtype=dtypes.f32, addrspace=AddrSpace.REG)
40 Ops.AFTER dtypes.f32 [39, 37]
41 Ops.INDEX dtypes.f32 [40, 9]
42 Ops.STORE dtypes.void [41, 12]
43 Ops.AFTER dtypes.i32 [15, 37]
44 Ops.RANGE dtypes.i32 [43] (AxisType.WEAK, 3, -1)
45 Ops.AFTER dtypes.f32 [39, 42, 44]
46 Ops.INDEX dtypes.f32 [45, 9]
47 Ops.LOAD dtypes.f32 [46]
48 Ops.PARAM dtypes.f32 [21] ParamArg(slot=1, dtype=dtypes.f32)
49 Ops.SHL dtypes.i32 [37, 2]
50 Ops.ADD dtypes.i32 [49, 44]
51 Ops.INDEX dtypes.f32 [48, 50]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.ADD dtypes.f32 [47, 52]
54 Ops.STORE dtypes.void [46, 53]
55 Ops.END dtypes.void [54, 44]
56 Ops.AFTER dtypes.f32 [39, 55]
57 Ops.INDEX dtypes.f32 [56, 9]
58 Ops.LOAD dtypes.f32 [57]
59 Ops.STORE dtypes.void [38, 58]
60 Ops.END dtypes.void [59, 37]
61 Ops.PARAM dtypes.f32 [0] ParamArg(slot=5, dtype=dtypes.f32)
62 Ops.AFTER dtypes.i32 [2, 60]
63 Ops.RANGE dtypes.i32 [62] (AxisType.LOOP, 2)
64 Ops.INDEX dtypes.f32 [61, 63]
65 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.REG)
66 Ops.AFTER dtypes.f32 [65, 63]
67 Ops.INDEX dtypes.f32 [66, 9]
68 Ops.STORE dtypes.void [67, 12]
69 Ops.AFTER dtypes.i32 [15, 63]
70 Ops.RANGE dtypes.i32 [69] (AxisType.WEAK, 3, -2)
71 Ops.AFTER dtypes.f32 [65, 68, 70]
72 Ops.INDEX dtypes.f32 [71, 9]
73 Ops.LOAD dtypes.f32 [72]
74 Ops.PARAM dtypes.f32 [21] ParamArg(slot=2, dtype=dtypes.f32)
75 Ops.SHL dtypes.i32 [63, 2]
76 Ops.ADD dtypes.i32 [75, 70]
77 Ops.INDEX dtypes.f32 [74, 76]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.ADD dtypes.f32 [73, 78]
80 Ops.STORE dtypes.void [72, 79]
81 Ops.END dtypes.void [80, 70]
82 Ops.AFTER dtypes.f32 [65, 81]
83 Ops.INDEX dtypes.f32 [82, 9]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.STORE dtypes.void [64, 84]
86 Ops.END dtypes.void [85, 63]
87 Ops.SINK dtypes.void [34, 60, 86] KernelInfo(name="r_4_4_4_16", optimized=True)
88 Ops.CONST dtypes.weakint [] 48
89 Ops.PARAM dtypes.u8 [88] ParamArg(slot=0, dtype=dtypes.u8, name="args")
90 Ops.BITCAST dtypes.u64 [89] dtypes.u64
91 Ops.CONST dtypes.weakint [] 3
92 Ops.CAST dtypes.i32 [91] dtypes.i32
93 Ops.INDEX dtypes.u64 [90, 92]
94 Ops.LOAD dtypes.u64 [93]
95 Ops.REFPARAM dtypes.f32 [0, 94] ParamArg(slot=3, dtype=dtypes.f32)
96 Ops.INDEX dtypes.f32 [95, 3]
97 Ops.INDEX dtypes.u64 [90, 9]
98 Ops.LOAD dtypes.u64 [97]
99 Ops.REFPARAM dtypes.f32 [21, 98] ParamArg(slot=0, dtype=dtypes.f32)
100 Ops.INDEX dtypes.f32 [99, 24]
101 Ops.LOAD dtypes.f32 [100]
102 Ops.ADD dtypes.f32 [20, 101]
103 Ops.STORE dtypes.void [19, 102]
104 Ops.END dtypes.void [103, 17]
105 Ops.AFTER dtypes.f32 [6, 104]
106 Ops.INDEX dtypes.f32 [105, 9]
107 Ops.LOAD dtypes.f32 [106]
108 Ops.STORE dtypes.void [96, 107]
109 Ops.END dtypes.void [108, 3]
110 Ops.INDEX dtypes.u64 [90, 2]
111 Ops.LOAD dtypes.u64 [110]
112 Ops.REFPARAM dtypes.f32 [0, 111] ParamArg(slot=4, dtype=dtypes.f32)
113 Ops.AFTER dtypes.i32 [2, 109]
114 Ops.RANGE dtypes.i32 [113] (AxisType.LOOP, 1)
115 Ops.INDEX dtypes.f32 [112, 114]
116 Ops.AFTER dtypes.f32 [39, 114]
117 Ops.INDEX dtypes.f32 [116, 9]
118 Ops.STORE dtypes.void [117, 12]
119 Ops.AFTER dtypes.i32 [15, 114]
120 Ops.RANGE dtypes.i32 [119] (AxisType.WEAK, 3, -1)
121 Ops.AFTER dtypes.f32 [39, 118, 120]
122 Ops.INDEX dtypes.f32 [121, 9]
123 Ops.LOAD dtypes.f32 [122]
124 Ops.CAST dtypes.i32 [5] dtypes.i32
125 Ops.INDEX dtypes.u64 [90, 124]
126 Ops.LOAD dtypes.u64 [125]
127 Ops.REFPARAM dtypes.f32 [21, 126] ParamArg(slot=1, dtype=dtypes.f32)
128 Ops.SHL dtypes.i32 [114, 2]
129 Ops.ADD dtypes.i32 [128, 120]
130 Ops.INDEX dtypes.f32 [127, 129]
131 Ops.LOAD dtypes.f32 [130]
132 Ops.ADD dtypes.f32 [123, 131]
133 Ops.STORE dtypes.void [122, 132]
134 Ops.END dtypes.void [133, 120]
135 Ops.AFTER dtypes.f32 [39, 134]
136 Ops.INDEX dtypes.f32 [135, 9]
137 Ops.LOAD dtypes.f32 [136]
138 Ops.STORE dtypes.void [115, 137]
139 Ops.END dtypes.void [138, 114]
140 Ops.CONST dtypes.weakint [] 5
141 Ops.CAST dtypes.i32 [140] dtypes.i32
142 Ops.INDEX dtypes.u64 [90, 141]
143 Ops.LOAD dtypes.u64 [142]
144 Ops.REFPARAM dtypes.f32 [0, 143] ParamArg(slot=5, dtype=dtypes.f32)
145 Ops.AFTER dtypes.i32 [2, 139]
146 Ops.RANGE dtypes.i32 [145] (AxisType.LOOP, 2)
147 Ops.INDEX dtypes.f32 [144, 146]
148 Ops.AFTER dtypes.f32 [65, 146]
149 Ops.INDEX dtypes.f32 [148, 9]
150 Ops.STORE dtypes.void [149, 12]
151 Ops.AFTER dtypes.i32 [15, 146]
152 Ops.RANGE dtypes.i32 [151] (AxisType.WEAK, 3, -2)
153 Ops.AFTER dtypes.f32 [65, 150, 152]
154 Ops.INDEX dtypes.f32 [153, 9]
155 Ops.LOAD dtypes.f32 [154]
156 Ops.CONST dtypes.weakint [] 2
157 Ops.CAST dtypes.i32 [156] dtypes.i32
158 Ops.INDEX dtypes.u64 [90, 157]
159 Ops.LOAD dtypes.u64 [158]
160 Ops.REFPARAM dtypes.f32 [21, 159] ParamArg(slot=2, dtype=dtypes.f32)
161 Ops.SHL dtypes.i32 [146, 2]
162 Ops.ADD dtypes.i32 [161, 152]
163 Ops.INDEX dtypes.f32 [160, 162]
164 Ops.LOAD dtypes.f32 [163]
165 Ops.ADD dtypes.f32 [155, 164]
166 Ops.STORE dtypes.void [154, 165]
167 Ops.END dtypes.void [166, 152]
168 Ops.AFTER dtypes.f32 [65, 167]
169 Ops.INDEX dtypes.f32 [168, 9]
170 Ops.LOAD dtypes.f32 [169]
171 Ops.STORE dtypes.void [147, 170]
172 Ops.END dtypes.void [171, 146]
173 Ops.SINK dtypes.void [109, 139, 172] KernelInfo(name="r_4_4_4_16", estimates=Estimates(ops=192, lds=816, mem=816), optimized=True)
174 Ops.LINEAR dtypes.void [88, 89, 5, 6, 39, 65, 90, 91, 92, 93, 94, 8, 9, 97, 98, 0, 95, 2, 11, 12, 14, 15, 21, 99, 3, 7, 10, 16, 23, 13, 17, 18, 19, 20, 24, 100, 101, 102, 103, 104, 105, 106, 107, 96, 108, 109, 110, 111, 124, 125, 126, 112, 113, 127, 114, 116, 117, 119, 128, 118, 120, 121, 122, 123, 129, 130, 131, 132, 133, 134, 135, 136, 137, 115, 138, 139, 140, 141, 142, 143, 156, 157, 158, 159, 144, 145, 160, 146, 148, 149, 151, 161, 150, 152, 153, 154, 155, 162, 163, 164, 165, 166, 167, 168, 169, 170, 147, 171, 172, 173]
175 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_4_4_4_16(device unsigned char* args_48, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  float buf2[1];\n  unsigned long val0 = (*(((device unsigned long*)(args_48))+3));\n  unsigned long val1 = (*(((device unsigned long*)(args_48))+0));\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx3 = 0; Lidx3 < 16; Lidx3++) {\n      float val2 = (*(((device float*)(val1))+((Lidx0<<4)+Lidx3)));\n      *(buf0+0) = ((*(buf0+0))+val2);\n    }\n    *(((device float*)(val0))+Lidx0) = (*(buf0+0));\n  }\n  unsigned long val3 = (*(((device unsigned long*)(args_48))+4));\n  unsigned long val4 = (*(((device unsigned long*)(args_48))+1));\n  for (int Lidx1 = 0; Lidx1 < 4; Lidx1++) {\n    *(buf1+0) = 0.0f;\n    for (int Lidx3_m1 = 0; Lidx3_m1 < 16; Lidx3_m1++) {\n      float val5 = (*(((device float*)(val4))+((Lidx1<<4)+Lidx3_m1)));\n      *(buf1+0) = ((*(buf1+0))+val5);\n    }\n    *(((device float*)(val3))+Lidx1) = (*(buf1+0));\n  }\n  unsigned long val6 = (*(((device unsigned long*)(args_48))+5));\n  unsigned long val7 = (*(((device unsigned long*)(args_48))+2));\n  for (int Lidx2 = 0; Lidx2 < 4; Lidx2++) {\n    *(buf2+0) = 0.0f;\n    for (int Lidx3_m2 = 0; Lidx3_m2 < 16; Lidx3_m2++) {\n      float val8 = (*(((device float*)(val7))+((Lidx2<<4)+Lidx3_m2)));\n      *(buf2+0) = ((*(buf2+0))+val8);\n    }\n    *(((device float*)(val6))+Lidx2) = (*(buf2+0));\n  }\n}"
176 Ops.PROGRAM dtypes.void [173, 174, 175] ProgramInfo(params=(%22, %48, %74, %1, %35, %61), globals=(0, 1, 2, 3, 4, 5), outs=(3, 4, 5), ins=(0, 1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
177 Ops.SINK dtypes.void [87, 176]

