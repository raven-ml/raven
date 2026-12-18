# tolk D25 D89 golden=d64c5be43d770a45ace3904947a7553b
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=4, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.STACK dtypes.void []
7 Ops.INDEX dtypes.f32 [5, 3]
8 Ops.CONST dtypes.weakfloat [] 0.0
9 Ops.CAST dtypes.f32 [8] dtypes.f32
10 Ops.STORE dtypes.void [7, 9]
11 Ops.CONST dtypes.weakint [] 16
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.REG)
14 Ops.SPECIAL dtypes.i32 [12] "lidx0"
15 Ops.AFTER dtypes.f32 [13, 14]
16 Ops.INDEX dtypes.f32 [15, 3]
17 Ops.STORE dtypes.void [16, 9]
18 Ops.CONST dtypes.weakint [] 8
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.RANGE dtypes.i32 [19] (AxisType.WEAK, 0)
21 Ops.AFTER dtypes.f32 [13, 17, 20]
22 Ops.INDEX dtypes.f32 [21, 3]
23 Ops.LOAD dtypes.f32 [22]
24 Ops.CONST dtypes.weakint [] 128
25 Ops.PARAM dtypes.f32 [24] ParamArg(slot=0, dtype=dtypes.f32)
26 Ops.CONST dtypes.weakint [] 4
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.SHL dtypes.i32 [20, 27]
29 Ops.ADD dtypes.i32 [28, 14]
30 Ops.INDEX dtypes.f32 [25, 29]
31 Ops.LOAD dtypes.f32 [30]
32 Ops.ADD dtypes.f32 [23, 31]
33 Ops.STORE dtypes.void [22, 32]
34 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=6, dtype=dtypes.f32, addrspace=AddrSpace.REG)
35 Ops.AFTER dtypes.f32 [34, 14]
36 Ops.INDEX dtypes.f32 [35, 3]
37 Ops.STORE dtypes.void [36, 9]
38 Ops.AFTER dtypes.f32 [34, 37, 20]
39 Ops.INDEX dtypes.f32 [38, 3]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.MULACC dtypes.f32 [31, 31, 40]
42 Ops.STORE dtypes.void [39, 41]
43 Ops.AFTER dtypes.void [6, 33, 42]
44 Ops.END dtypes.void [43, 20]
45 Ops.AFTER dtypes.i32 [12, 44]
46 Ops.RANGE dtypes.i32 [45] (AxisType.WEAK, 101)
47 Ops.AFTER dtypes.f32 [5, 10, 46]
48 Ops.INDEX dtypes.f32 [47, 3]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.BUFFER dtypes.f32 [11] ParamArg(slot=8, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
51 Ops.INDEX dtypes.f32 [50, 14]
52 Ops.AFTER dtypes.f32 [13, 44]
53 Ops.INDEX dtypes.f32 [52, 3]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.STORE dtypes.void [51, 54]
56 Ops.BARRIER dtypes.void [55]
57 Ops.AFTER dtypes.f32 [50, 56]
58 Ops.INDEX dtypes.f32 [57, 46]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.ADD dtypes.f32 [49, 59]
61 Ops.STORE dtypes.void [48, 60]
62 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=9, dtype=dtypes.f32, addrspace=AddrSpace.REG)
63 Ops.INDEX dtypes.f32 [62, 3]
64 Ops.STORE dtypes.void [63, 9]
65 Ops.AFTER dtypes.f32 [62, 64, 46]
66 Ops.INDEX dtypes.f32 [65, 3]
67 Ops.LOAD dtypes.f32 [66]
68 Ops.BUFFER dtypes.f32 [11] ParamArg(slot=11, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
69 Ops.INDEX dtypes.f32 [68, 14]
70 Ops.AFTER dtypes.f32 [34, 44]
71 Ops.INDEX dtypes.f32 [70, 3]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.STORE dtypes.void [69, 72]
74 Ops.BARRIER dtypes.void [73]
75 Ops.AFTER dtypes.f32 [68, 74]
76 Ops.INDEX dtypes.f32 [75, 46]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.ADD dtypes.f32 [67, 77]
79 Ops.STORE dtypes.void [66, 78]
80 Ops.AFTER dtypes.void [6, 61, 79]
81 Ops.END dtypes.void [80, 46]
82 Ops.AFTER dtypes.f32 [5, 81]
83 Ops.INDEX dtypes.f32 [82, 3]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.CMPEQ dtypes.bool [14, 3]
86 Ops.STORE dtypes.void [4, 84, 85]
87 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
88 Ops.INDEX dtypes.f32 [87, 3]
89 Ops.AFTER dtypes.f32 [62, 81]
90 Ops.INDEX dtypes.f32 [89, 3]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.STORE dtypes.void [88, 91, 85]
93 Ops.SINK dtypes.void [86, 92] KernelInfo(name="parallel_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)),), optimized=True)
94 Ops.CONST dtypes.weakint [] 24
95 Ops.PARAM dtypes.u8 [94] ParamArg(slot=0, dtype=dtypes.u8, name="args")
96 Ops.BITCAST dtypes.u64 [95] dtypes.u64
97 Ops.CAST dtypes.i32 [0] dtypes.i32
98 Ops.INDEX dtypes.u64 [96, 97]
99 Ops.LOAD dtypes.u64 [98]
100 Ops.REFPARAM dtypes.f32 [0, 99] ParamArg(slot=1, dtype=dtypes.f32)
101 Ops.INDEX dtypes.f32 [100, 3]
102 Ops.INDEX dtypes.u64 [96, 3]
103 Ops.LOAD dtypes.u64 [102]
104 Ops.REFPARAM dtypes.f32 [24, 103] ParamArg(slot=0, dtype=dtypes.f32)
105 Ops.INDEX dtypes.f32 [104, 29]
106 Ops.LOAD dtypes.f32 [105]
107 Ops.ADD dtypes.f32 [23, 106]
108 Ops.STORE dtypes.void [22, 107]
109 Ops.MULACC dtypes.f32 [106, 106, 40]
110 Ops.STORE dtypes.void [39, 109]
111 Ops.AFTER dtypes.void [6, 108, 110]
112 Ops.END dtypes.void [111, 20]
113 Ops.AFTER dtypes.i32 [12, 112]
114 Ops.RANGE dtypes.i32 [113] (AxisType.WEAK, 101)
115 Ops.AFTER dtypes.f32 [5, 10, 114]
116 Ops.INDEX dtypes.f32 [115, 3]
117 Ops.LOAD dtypes.f32 [116]
118 Ops.AFTER dtypes.f32 [13, 112]
119 Ops.INDEX dtypes.f32 [118, 3]
120 Ops.LOAD dtypes.f32 [119]
121 Ops.STORE dtypes.void [51, 120]
122 Ops.BARRIER dtypes.void [121]
123 Ops.AFTER dtypes.f32 [50, 122]
124 Ops.INDEX dtypes.f32 [123, 114]
125 Ops.LOAD dtypes.f32 [124]
126 Ops.ADD dtypes.f32 [117, 125]
127 Ops.STORE dtypes.void [116, 126]
128 Ops.AFTER dtypes.f32 [62, 64, 114]
129 Ops.INDEX dtypes.f32 [128, 3]
130 Ops.LOAD dtypes.f32 [129]
131 Ops.AFTER dtypes.f32 [34, 112]
132 Ops.INDEX dtypes.f32 [131, 3]
133 Ops.LOAD dtypes.f32 [132]
134 Ops.STORE dtypes.void [69, 133]
135 Ops.BARRIER dtypes.void [134]
136 Ops.AFTER dtypes.f32 [68, 135]
137 Ops.INDEX dtypes.f32 [136, 114]
138 Ops.LOAD dtypes.f32 [137]
139 Ops.ADD dtypes.f32 [130, 138]
140 Ops.STORE dtypes.void [129, 139]
141 Ops.AFTER dtypes.void [6, 127, 140]
142 Ops.END dtypes.void [141, 114]
143 Ops.AFTER dtypes.f32 [5, 142]
144 Ops.INDEX dtypes.f32 [143, 3]
145 Ops.LOAD dtypes.f32 [144]
146 Ops.STORE dtypes.void [101, 145]
147 Ops.CONST dtypes.weakint [] 2
148 Ops.CAST dtypes.i32 [147] dtypes.i32
149 Ops.INDEX dtypes.u64 [96, 148]
150 Ops.LOAD dtypes.u64 [149]
151 Ops.REFPARAM dtypes.f32 [0, 150] ParamArg(slot=2, dtype=dtypes.f32)
152 Ops.INDEX dtypes.f32 [151, 3]
153 Ops.AFTER dtypes.f32 [62, 142]
154 Ops.INDEX dtypes.f32 [153, 3]
155 Ops.LOAD dtypes.f32 [154]
156 Ops.STORE dtypes.void [152, 155]
157 Ops.SINK dtypes.void [146, 156] KernelInfo(name="parallel_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)),), estimates=Estimates(ops=912, lds=2816, mem=520), optimized=True)
158 Ops.IF dtypes.void [85, 101]
159 Ops.ENDIF dtypes.void [158]
160 Ops.IF dtypes.void [85, 152]
161 Ops.ENDIF dtypes.void [160]
162 Ops.LINEAR dtypes.void [94, 95, 0, 5, 13, 34, 62, 11, 50, 68, 96, 2, 3, 102, 103, 6, 8, 9, 12, 14, 15, 16, 18, 19, 24, 104, 26, 27, 35, 36, 17, 37, 20, 21, 22, 23, 28, 29, 105, 106, 38, 39, 40, 107, 109, 108, 110, 111, 112, 118, 119, 120, 131, 132, 133, 7, 113, 51, 121, 122, 123, 63, 69, 134, 135, 136, 10, 64, 114, 115, 116, 117, 124, 125, 128, 129, 130, 137, 138, 126, 139, 127, 140, 141, 142, 97, 98, 99, 143, 144, 145, 147, 148, 149, 150, 153, 154, 155, 100, 101, 85, 151, 152, 158, 146, 159, 160, 156, 161, 157]
163 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void parallel_reduce(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  float buf2[1];\n  float buf3[1];\n  threadgroup __attribute__((aligned(16))) float buf4[16];\n  threadgroup __attribute__((aligned(16))) float buf5[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  int lidx0 = lid.x; /* 16 */\n  *(buf1+0) = 0.0f;\n  *(buf2+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 8; Lidx0++) {\n    float val1 = (*(((device float*)(val0))+((Lidx0<<4)+lidx0)));\n    *(buf1+0) = ((*(buf1+0))+val1);\n    *(buf2+0) = fma(val1,val1,(*(buf2+0)));\n  }\n  *(buf4+lidx0) = (*(buf1+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf5+lidx0) = (*(buf2+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  *(buf3+0) = 0.0f;\n  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n    float val2 = (*(buf4+Lidx101));\n    float val3 = (*(buf5+Lidx101));\n    *(buf0+0) = ((*(buf0+0))+val2);\n    *(buf3+0) = ((*(buf3+0))+val3);\n  }\n  unsigned long val4 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val5 = (*(((device unsigned long*)(args_24))+2));\n  bool alu14 = (lidx0==0);\n  if (alu14) {\n    *(((device float*)(val4))+0) = (*(buf0+0));\n  }\n  if (alu14) {\n    *(((device float*)(val5))+0) = (*(buf3+0));\n  }\n}"
164 Ops.PROGRAM dtypes.void [157, 162, 163] ProgramInfo(local_size=(16, 1, 1), params=(%25, %1, %87), globals=(0, 1, 2), outs=(1, 2), ins=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
165 Ops.SINK dtypes.void [93, 164]

