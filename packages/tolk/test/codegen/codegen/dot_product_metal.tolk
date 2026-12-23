# tolk D25 D89 D735 golden=f6ea19437a9a9f8c1901df1750d1ccb4
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] 0.0
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.STORE dtypes.void [6, 8]
10 Ops.CONST dtypes.weakint [] 16
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.RANGE dtypes.i32 [11] (AxisType.WEAK, 101)
13 Ops.AFTER dtypes.f32 [5, 9, 12]
14 Ops.INDEX dtypes.f32 [13, 3]
15 Ops.LOAD dtypes.f32 [14]
16 Ops.BUFFER dtypes.f32 [10] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
17 Ops.SPECIAL dtypes.i32 [11] "lidx0"
18 Ops.INDEX dtypes.f32 [16, 17]
19 Ops.CONST dtypes.weakint [] 128
20 Ops.PARAM dtypes.f32 [19] ParamArg(slot=0, dtype=dtypes.f32)
21 Ops.CONST dtypes.weakint [] 112
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.ADD dtypes.i32 [17, 22]
24 Ops.INDEX dtypes.f32 [20, 23]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.PARAM dtypes.f32 [19] ParamArg(slot=1, dtype=dtypes.f32)
27 Ops.INDEX dtypes.f32 [26, 23]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.CONST dtypes.weakint [] 96
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.ADD dtypes.i32 [17, 30]
32 Ops.INDEX dtypes.f32 [20, 31]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.INDEX dtypes.f32 [26, 31]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.CONST dtypes.weakint [] 80
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.ADD dtypes.i32 [17, 37]
39 Ops.INDEX dtypes.f32 [20, 38]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.INDEX dtypes.f32 [26, 38]
42 Ops.LOAD dtypes.f32 [41]
43 Ops.CONST dtypes.weakint [] 64
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.ADD dtypes.i32 [17, 44]
46 Ops.INDEX dtypes.f32 [20, 45]
47 Ops.LOAD dtypes.f32 [46]
48 Ops.INDEX dtypes.f32 [26, 45]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.CONST dtypes.weakint [] 48
51 Ops.CAST dtypes.i32 [50] dtypes.i32
52 Ops.ADD dtypes.i32 [17, 51]
53 Ops.INDEX dtypes.f32 [20, 52]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.INDEX dtypes.f32 [26, 52]
56 Ops.LOAD dtypes.f32 [55]
57 Ops.CONST dtypes.weakint [] 32
58 Ops.CAST dtypes.i32 [57] dtypes.i32
59 Ops.ADD dtypes.i32 [17, 58]
60 Ops.INDEX dtypes.f32 [20, 59]
61 Ops.LOAD dtypes.f32 [60]
62 Ops.INDEX dtypes.f32 [26, 59]
63 Ops.LOAD dtypes.f32 [62]
64 Ops.ADD dtypes.i32 [17, 11]
65 Ops.INDEX dtypes.f32 [20, 64]
66 Ops.LOAD dtypes.f32 [65]
67 Ops.INDEX dtypes.f32 [26, 64]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.INDEX dtypes.f32 [20, 17]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.INDEX dtypes.f32 [26, 17]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.MUL dtypes.f32 [70, 72]
74 Ops.MULACC dtypes.f32 [66, 68, 73]
75 Ops.MULACC dtypes.f32 [61, 63, 74]
76 Ops.MULACC dtypes.f32 [54, 56, 75]
77 Ops.MULACC dtypes.f32 [47, 49, 76]
78 Ops.MULACC dtypes.f32 [40, 42, 77]
79 Ops.MULACC dtypes.f32 [33, 35, 78]
80 Ops.MULACC dtypes.f32 [25, 28, 79]
81 Ops.STORE dtypes.void [18, 80]
82 Ops.BARRIER dtypes.void [81]
83 Ops.AFTER dtypes.f32 [16, 82]
84 Ops.INDEX dtypes.f32 [83, 12]
85 Ops.LOAD dtypes.f32 [84]
86 Ops.ADD dtypes.f32 [15, 85]
87 Ops.STORE dtypes.void [14, 86]
88 Ops.END dtypes.void [87, 12]
89 Ops.AFTER dtypes.f32 [5, 88]
90 Ops.INDEX dtypes.f32 [89, 3]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.CMPEQ dtypes.bool [17, 3]
93 Ops.STORE dtypes.void [4, 91, 92]
94 Ops.SINK dtypes.void [93] KernelInfo(name="dot_product", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
95 Ops.CONST dtypes.weakint [] 24
96 Ops.PARAM dtypes.u8 [95] ParamArg(slot=0, dtype=dtypes.u8, name="args")
97 Ops.BITCAST dtypes.u64 [96] dtypes.u64
98 Ops.CONST dtypes.weakint [] 2
99 Ops.CAST dtypes.i32 [98] dtypes.i32
100 Ops.INDEX dtypes.u64 [97, 99]
101 Ops.LOAD dtypes.u64 [100]
102 Ops.REFPARAM dtypes.f32 [0, 101] ParamArg(slot=2, dtype=dtypes.f32)
103 Ops.INDEX dtypes.f32 [102, 3]
104 Ops.INDEX dtypes.u64 [97, 3]
105 Ops.LOAD dtypes.u64 [104]
106 Ops.REFPARAM dtypes.f32 [19, 105] ParamArg(slot=0, dtype=dtypes.f32)
107 Ops.INDEX dtypes.f32 [106, 23]
108 Ops.LOAD dtypes.f32 [107]
109 Ops.CAST dtypes.i32 [0] dtypes.i32
110 Ops.INDEX dtypes.u64 [97, 109]
111 Ops.LOAD dtypes.u64 [110]
112 Ops.REFPARAM dtypes.f32 [19, 111] ParamArg(slot=1, dtype=dtypes.f32)
113 Ops.INDEX dtypes.f32 [112, 23]
114 Ops.LOAD dtypes.f32 [113]
115 Ops.INDEX dtypes.f32 [106, 31]
116 Ops.LOAD dtypes.f32 [115]
117 Ops.INDEX dtypes.f32 [112, 31]
118 Ops.LOAD dtypes.f32 [117]
119 Ops.INDEX dtypes.f32 [106, 38]
120 Ops.LOAD dtypes.f32 [119]
121 Ops.INDEX dtypes.f32 [112, 38]
122 Ops.LOAD dtypes.f32 [121]
123 Ops.INDEX dtypes.f32 [106, 45]
124 Ops.LOAD dtypes.f32 [123]
125 Ops.INDEX dtypes.f32 [112, 45]
126 Ops.LOAD dtypes.f32 [125]
127 Ops.INDEX dtypes.f32 [106, 52]
128 Ops.LOAD dtypes.f32 [127]
129 Ops.INDEX dtypes.f32 [112, 52]
130 Ops.LOAD dtypes.f32 [129]
131 Ops.INDEX dtypes.f32 [106, 59]
132 Ops.LOAD dtypes.f32 [131]
133 Ops.INDEX dtypes.f32 [112, 59]
134 Ops.LOAD dtypes.f32 [133]
135 Ops.INDEX dtypes.f32 [106, 64]
136 Ops.LOAD dtypes.f32 [135]
137 Ops.INDEX dtypes.f32 [112, 64]
138 Ops.LOAD dtypes.f32 [137]
139 Ops.INDEX dtypes.f32 [106, 17]
140 Ops.LOAD dtypes.f32 [139]
141 Ops.INDEX dtypes.f32 [112, 17]
142 Ops.LOAD dtypes.f32 [141]
143 Ops.MUL dtypes.f32 [140, 142]
144 Ops.MULACC dtypes.f32 [136, 138, 143]
145 Ops.MULACC dtypes.f32 [132, 134, 144]
146 Ops.MULACC dtypes.f32 [128, 130, 145]
147 Ops.MULACC dtypes.f32 [124, 126, 146]
148 Ops.MULACC dtypes.f32 [120, 122, 147]
149 Ops.MULACC dtypes.f32 [116, 118, 148]
150 Ops.MULACC dtypes.f32 [108, 114, 149]
151 Ops.STORE dtypes.void [18, 150]
152 Ops.BARRIER dtypes.void [151]
153 Ops.AFTER dtypes.f32 [16, 152]
154 Ops.INDEX dtypes.f32 [153, 12]
155 Ops.LOAD dtypes.f32 [154]
156 Ops.ADD dtypes.f32 [15, 155]
157 Ops.STORE dtypes.void [14, 156]
158 Ops.END dtypes.void [157, 12]
159 Ops.AFTER dtypes.f32 [5, 158]
160 Ops.INDEX dtypes.f32 [159, 3]
161 Ops.LOAD dtypes.f32 [160]
162 Ops.STORE dtypes.void [103, 161]
163 Ops.SINK dtypes.void [162] KernelInfo(name="dot_product", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=512, lds=2176, mem=1028), optimized=True)
164 Ops.IF dtypes.void [92, 103]
165 Ops.ENDIF dtypes.void [164]
166 Ops.LINEAR dtypes.void [95, 96, 0, 5, 10, 16, 97, 2, 3, 104, 105, 11, 17, 19, 106, 21, 22, 23, 107, 108, 109, 110, 111, 112, 113, 114, 29, 30, 31, 115, 116, 117, 118, 36, 37, 38, 119, 120, 121, 122, 43, 44, 45, 123, 124, 125, 126, 50, 51, 52, 127, 128, 129, 130, 57, 58, 59, 131, 132, 133, 134, 64, 135, 136, 137, 138, 139, 140, 141, 142, 6, 7, 8, 18, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 9, 12, 13, 14, 15, 154, 155, 156, 157, 158, 98, 99, 100, 101, 159, 160, 161, 102, 103, 92, 164, 162, 165, 163]
167 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void dot_product(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  int lidx0 = lid.x; /* 16 */\n  int alu0 = (lidx0+112);\n  float val1 = (*(((device float*)(val0))+alu0));\n  unsigned long val2 = (*(((device unsigned long*)(args_24))+1));\n  float val3 = (*(((device float*)(val2))+alu0));\n  int alu1 = (lidx0+96);\n  float val4 = (*(((device float*)(val0))+alu1));\n  float val5 = (*(((device float*)(val2))+alu1));\n  int alu2 = (lidx0+80);\n  float val6 = (*(((device float*)(val0))+alu2));\n  float val7 = (*(((device float*)(val2))+alu2));\n  int alu3 = (lidx0+64);\n  float val8 = (*(((device float*)(val0))+alu3));\n  float val9 = (*(((device float*)(val2))+alu3));\n  int alu4 = (lidx0+48);\n  float val10 = (*(((device float*)(val0))+alu4));\n  float val11 = (*(((device float*)(val2))+alu4));\n  int alu5 = (lidx0+32);\n  float val12 = (*(((device float*)(val0))+alu5));\n  float val13 = (*(((device float*)(val2))+alu5));\n  int alu6 = (lidx0+16);\n  float val14 = (*(((device float*)(val0))+alu6));\n  float val15 = (*(((device float*)(val2))+alu6));\n  float val16 = (*(((device float*)(val0))+lidx0));\n  float val17 = (*(((device float*)(val2))+lidx0));\n  *(buf1+lidx0) = fma(val1,val3,fma(val4,val5,fma(val6,val7,fma(val8,val9,fma(val10,val11,fma(val12,val13,fma(val14,val15,(val16*val17))))))));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n    float val18 = (*(buf1+Lidx101));\n    *(buf0+0) = ((*(buf0+0))+val18);\n  }\n  unsigned long val19 = (*(((device unsigned long*)(args_24))+2));\n  if ((lidx0==0)) {\n    *(((device float*)(val19))+0) = (*(buf0+0));\n  }\n}"
168 Ops.PROGRAM dtypes.void [163, 166, 167] ProgramInfo(local_size=(16, 1, 1), params=(%20, %26, %1), globals=(0, 1, 2), outs=(2,), ins=(0, 1), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
169 Ops.SINK dtypes.void [94, 168]

