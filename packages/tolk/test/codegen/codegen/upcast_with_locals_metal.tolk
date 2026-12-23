# tolk D88 D89 D563 golden=f99029f1927e96083c9ad030e3688fea
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 128
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CAST dtypes.i32 [1] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx1"
5 Ops.AFTER dtypes.f32 [2, 4]
6 Ops.CONST dtypes.weakint [] 8
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SPECIAL dtypes.i32 [7] "gidx0"
9 Ops.CONST dtypes.weakint [] 4
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHL dtypes.i32 [8, 10]
12 Ops.SPECIAL dtypes.i32 [7] "lidx0"
13 Ops.ADD dtypes.i32 [11, 12]
14 Ops.INDEX dtypes.f32 [5, 13]
15 Ops.CONST dtypes.weakfloat [] 0.0
16 Ops.CAST dtypes.f32 [15] dtypes.f32
17 Ops.CONST dtypes.weakint [] 2
18 Ops.BUFFER dtypes.f32 [17] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
19 Ops.CONST dtypes.weakint [] 0
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.CMPEQ dtypes.bool [4, 20]
22 Ops.CONST dtypes.weakint [] 1
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.WHERE dtypes.i32 [21, 23, 20]
25 Ops.CONST dtypes.weakint [] 2048
26 Ops.BUFFER dtypes.f32 [25] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
27 Ops.SHL dtypes.i32 [12, 7]
28 Ops.SHL dtypes.i32 [4, 23]
29 Ops.ADD dtypes.i32 [27, 28]
30 Ops.CAST dtypes.i32 [17] dtypes.i32
31 Ops.SHRINK dtypes.f32 [26, 29, 30]
32 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
33 Ops.INDEX dtypes.f32 [32, 4]
34 Ops.LOAD dtypes.f32 [33]
35 Ops.CONST dtypes.weakint [] 16384
36 Ops.PARAM dtypes.f32 [35] ParamArg(slot=2, dtype=dtypes.f32)
37 Ops.CONST dtypes.weakint [] 7
38 Ops.CAST dtypes.i32 [37] dtypes.i32
39 Ops.SHL dtypes.i32 [4, 38]
40 Ops.ADD dtypes.i32 [13, 39]
41 Ops.INDEX dtypes.f32 [36, 40]
42 Ops.LOAD dtypes.f32 [41]
43 Ops.MUL dtypes.f32 [34, 42]
44 Ops.ADD dtypes.i32 [40, 7]
45 Ops.INDEX dtypes.f32 [36, 44]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.MUL dtypes.f32 [34, 46]
48 Ops.STACK dtypes.f32 [43, 47]
49 Ops.STORE dtypes.void [31, 48]
50 Ops.AFTER dtypes.void [0, 49]
51 Ops.BARRIER dtypes.void [50]
52 Ops.AFTER dtypes.i32 [24, 8, 12, 4, 51]
53 Ops.RANGE dtypes.i32 [52] (AxisType.LOOP, 105)
54 Ops.AFTER dtypes.f32 [18, 8, 12, 53]
55 Ops.INDEX dtypes.f32 [54, 20]
56 Ops.STORE dtypes.void [55, 16]
57 Ops.INDEX dtypes.f32 [54, 23]
58 Ops.STORE dtypes.void [57, 16]
59 Ops.AFTER dtypes.i32 [3, 53]
60 Ops.AFTER dtypes.i32 [59, 53]
61 Ops.RANGE dtypes.i32 [60] (AxisType.WEAK, 104)
62 Ops.AFTER dtypes.f32 [18, 56, 58, 61]
63 Ops.INDEX dtypes.f32 [62, 20]
64 Ops.LOAD dtypes.f32 [63]
65 Ops.AFTER dtypes.f32 [26, 51]
66 Ops.SHL dtypes.i32 [61, 23]
67 Ops.ADD dtypes.i32 [27, 66]
68 Ops.SHRINK dtypes.f32 [65, 67, 30]
69 Ops.LOAD dtypes.f32 [68]
70 Ops.INDEX dtypes.f32 [69, 20]
71 Ops.ADD dtypes.f32 [64, 70]
72 Ops.STORE dtypes.void [63, 71]
73 Ops.INDEX dtypes.f32 [62, 23]
74 Ops.LOAD dtypes.f32 [73]
75 Ops.INDEX dtypes.f32 [69, 23]
76 Ops.ADD dtypes.f32 [74, 75]
77 Ops.STORE dtypes.void [73, 76]
78 Ops.AFTER dtypes.void [0, 72, 77]
79 Ops.END dtypes.void [78, 61]
80 Ops.AFTER dtypes.f32 [18, 79]
81 Ops.INDEX dtypes.f32 [80, 20]
82 Ops.LOAD dtypes.f32 [81]
83 Ops.CMPLT dtypes.bool [16, 82]
84 Ops.WHERE dtypes.f32 [83, 82, 16]
85 Ops.STORE dtypes.void [14, 84]
86 Ops.ADD dtypes.i32 [13, 7]
87 Ops.INDEX dtypes.f32 [5, 86]
88 Ops.INDEX dtypes.f32 [80, 23]
89 Ops.LOAD dtypes.f32 [88]
90 Ops.CMPLT dtypes.bool [16, 89]
91 Ops.WHERE dtypes.f32 [90, 89, 16]
92 Ops.STORE dtypes.void [87, 91]
93 Ops.AFTER dtypes.void [0, 85, 92]
94 Ops.END dtypes.void [93, 53]
95 Ops.AFTER dtypes.void [0, 94, 94]
96 Ops.SINK dtypes.void [95] KernelInfo(name="r_8_8_128_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(128, AxisType.LOCAL))), optimized=True)
97 Ops.CONST dtypes.weakint [] 24
98 Ops.PARAM dtypes.u8 [97] ParamArg(slot=0, dtype=dtypes.u8, name="args")
99 Ops.BITCAST dtypes.u64 [98] dtypes.u64
100 Ops.INDEX dtypes.u64 [99, 20]
101 Ops.LOAD dtypes.u64 [100]
102 Ops.REFPARAM dtypes.f32 [1, 101] ParamArg(slot=0, dtype=dtypes.f32)
103 Ops.AFTER dtypes.f32 [102, 4]
104 Ops.INDEX dtypes.f32 [103, 13]
105 Ops.INDEX dtypes.u64 [99, 23]
106 Ops.LOAD dtypes.u64 [105]
107 Ops.REFPARAM dtypes.f32 [1, 106] ParamArg(slot=1, dtype=dtypes.f32)
108 Ops.INDEX dtypes.f32 [107, 4]
109 Ops.LOAD dtypes.f32 [108]
110 Ops.INDEX dtypes.u64 [99, 30]
111 Ops.LOAD dtypes.u64 [110]
112 Ops.REFPARAM dtypes.f32 [35, 111] ParamArg(slot=2, dtype=dtypes.f32)
113 Ops.INDEX dtypes.f32 [112, 40]
114 Ops.LOAD dtypes.f32 [113]
115 Ops.MUL dtypes.f32 [109, 114]
116 Ops.INDEX dtypes.f32 [112, 44]
117 Ops.LOAD dtypes.f32 [116]
118 Ops.MUL dtypes.f32 [109, 117]
119 Ops.STACK dtypes.f32 [115, 118]
120 Ops.STORE dtypes.void [31, 119]
121 Ops.AFTER dtypes.void [0, 120]
122 Ops.BARRIER dtypes.void [121]
123 Ops.AFTER dtypes.i32 [24, 8, 12, 4, 122]
124 Ops.RANGE dtypes.i32 [123] (AxisType.LOOP, 105)
125 Ops.AFTER dtypes.f32 [18, 8, 12, 124]
126 Ops.INDEX dtypes.f32 [125, 20]
127 Ops.STORE dtypes.void [126, 16]
128 Ops.INDEX dtypes.f32 [125, 23]
129 Ops.STORE dtypes.void [128, 16]
130 Ops.AFTER dtypes.i32 [3, 124]
131 Ops.AFTER dtypes.i32 [130, 124]
132 Ops.RANGE dtypes.i32 [131] (AxisType.WEAK, 104)
133 Ops.AFTER dtypes.f32 [18, 127, 129, 132]
134 Ops.INDEX dtypes.f32 [133, 20]
135 Ops.LOAD dtypes.f32 [134]
136 Ops.AFTER dtypes.f32 [26, 122]
137 Ops.SHL dtypes.i32 [132, 23]
138 Ops.ADD dtypes.i32 [27, 137]
139 Ops.SHRINK dtypes.f32 [136, 138, 30]
140 Ops.LOAD dtypes.f32 [139]
141 Ops.INDEX dtypes.f32 [140, 20]
142 Ops.ADD dtypes.f32 [135, 141]
143 Ops.STORE dtypes.void [134, 142]
144 Ops.INDEX dtypes.f32 [133, 23]
145 Ops.LOAD dtypes.f32 [144]
146 Ops.INDEX dtypes.f32 [140, 23]
147 Ops.ADD dtypes.f32 [145, 146]
148 Ops.STORE dtypes.void [144, 147]
149 Ops.AFTER dtypes.void [0, 143, 148]
150 Ops.END dtypes.void [149, 132]
151 Ops.AFTER dtypes.f32 [18, 150]
152 Ops.INDEX dtypes.f32 [151, 20]
153 Ops.LOAD dtypes.f32 [152]
154 Ops.CMPLT dtypes.bool [16, 153]
155 Ops.WHERE dtypes.f32 [154, 153, 16]
156 Ops.STORE dtypes.void [104, 155]
157 Ops.INDEX dtypes.f32 [103, 86]
158 Ops.INDEX dtypes.f32 [151, 23]
159 Ops.LOAD dtypes.f32 [158]
160 Ops.CMPLT dtypes.bool [16, 159]
161 Ops.WHERE dtypes.f32 [160, 159, 16]
162 Ops.STORE dtypes.void [157, 161]
163 Ops.AFTER dtypes.void [0, 156, 162]
164 Ops.END dtypes.void [163, 124]
165 Ops.AFTER dtypes.void [0, 164, 164]
166 Ops.SINK dtypes.void [165] KernelInfo(name="r_8_8_128_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(128, AxisType.LOCAL))), estimates=Estimates(ops=2162688, lds=8585728, mem=66560), optimized=True)
167 Ops.LINEAR dtypes.void [97, 98, 17, 18, 25, 26, 99, 19, 20, 100, 101, 22, 23, 105, 106, 1, 3, 4, 107, 108, 109, 30, 110, 111, 6, 7, 8, 9, 10, 11, 12, 13, 35, 112, 37, 38, 39, 40, 113, 114, 44, 116, 117, 0, 102, 103, 104, 15, 16, 21, 24, 27, 28, 29, 31, 115, 118, 119, 120, 121, 122, 123, 136, 86, 157, 124, 125, 126, 128, 130, 131, 127, 129, 132, 133, 134, 135, 137, 138, 139, 140, 144, 145, 141, 142, 146, 147, 143, 148, 149, 150, 151, 152, 153, 158, 159, 154, 155, 160, 161, 156, 162, 163, 164, 165, 166]
168 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_8_8_128_2(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[2];\n  threadgroup __attribute__((aligned(16))) float buf1[2048];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+1));\n  int lidx1 = lid.y; /* 128 */\n  float val2 = (*(((device float*)(val1))+lidx1));\n  unsigned long val3 = (*(((device unsigned long*)(args_24))+2));\n  int gidx0 = gid.x; /* 8 */\n  int lidx0 = lid.x; /* 8 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int alu1 = (alu0+(lidx1<<7));\n  float val4 = (*(((device float*)(val3))+alu1));\n  float val5 = (*(((device float*)(val3))+(alu1+8)));\n  int alu2 = ((lidx1==0)?1:0);\n  int alu3 = (lidx0<<8);\n  *((threadgroup __attribute__((aligned(16))) float2*)((buf1+(alu3+(lidx1<<1))))) = float2((val2*val4),(val2*val5));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  for (int Lidx105 = 0; Lidx105 < alu2; Lidx105++) {\n    *(buf0+0) = 0.0f;\n    *(buf0+1) = 0.0f;\n    for (int Lidx104 = 0; Lidx104 < 128; Lidx104++) {\n      float2 val6 = (*((threadgroup __attribute__((aligned(16))) float2*)((buf1+(alu3+(Lidx104<<1))))));\n      *(buf0+0) = ((*(buf0+0))+val6.x);\n      *(buf0+1) = ((*(buf0+1))+val6.y);\n    }\n    float val7 = (*(buf0+0));\n    float val8 = (*(buf0+1));\n    float alu11 = ((({volatile float z = 0.0f; z;})<val7)?val7:0.0f);\n    float alu12 = ((({volatile float z = 0.0f; z;})<val8)?val8:0.0f);\n    *(((device float*)(val0))+alu0) = alu11;\n    *(((device float*)(val0))+(alu0+8)) = alu12;\n  }\n}"
169 Ops.PROGRAM dtypes.void [166, 167, 168] ProgramInfo(global_size=(8, 1, 1), local_size=(8, 128, 1), params=(%2, %32, %36), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
170 Ops.SINK dtypes.void [96, 169]

