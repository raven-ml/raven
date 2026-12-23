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
97 Ops.IF dtypes.void [21]
98 Ops.ENDIF dtypes.void [97]
99 Ops.AFTER dtypes.void [0, 98, 98]
100 Ops.SINK dtypes.void [99] KernelInfo(name="r_8_8_128_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(128, AxisType.LOCAL))), estimates=Estimates(ops=2154496, lds=8585728, mem=66560), optimized=True)
101 Ops.CONST dtypes.weakint [] 24
102 Ops.PARAM dtypes.u8 [101] ParamArg(slot=0, dtype=dtypes.u8, name="args")
103 Ops.BITCAST dtypes.u64 [102] dtypes.u64
104 Ops.INDEX dtypes.u64 [103, 20]
105 Ops.LOAD dtypes.u64 [104]
106 Ops.INDEX dtypes.u64 [103, 23]
107 Ops.LOAD dtypes.u64 [106]
108 Ops.REFPARAM dtypes.f32 [1, 107] ParamArg(slot=1, dtype=dtypes.f32)
109 Ops.INDEX dtypes.f32 [108, 4]
110 Ops.LOAD dtypes.f32 [109]
111 Ops.INDEX dtypes.u64 [103, 30]
112 Ops.LOAD dtypes.u64 [111]
113 Ops.REFPARAM dtypes.f32 [35, 112] ParamArg(slot=2, dtype=dtypes.f32)
114 Ops.INDEX dtypes.f32 [113, 40]
115 Ops.LOAD dtypes.f32 [114]
116 Ops.INDEX dtypes.f32 [113, 44]
117 Ops.LOAD dtypes.f32 [116]
118 Ops.REFPARAM dtypes.f32 [1, 105] ParamArg(slot=0, dtype=dtypes.f32)
119 Ops.AFTER dtypes.f32 [118, 4]
120 Ops.INDEX dtypes.f32 [119, 13]
121 Ops.MUL dtypes.f32 [110, 115]
122 Ops.MUL dtypes.f32 [110, 117]
123 Ops.STACK dtypes.f32 [121, 122]
124 Ops.STORE dtypes.void [31, 123]
125 Ops.AFTER dtypes.void [0, 124]
126 Ops.BARRIER dtypes.void [125]
127 Ops.AFTER dtypes.f32 [26, 126]
128 Ops.INDEX dtypes.f32 [119, 86]
129 Ops.AFTER dtypes.i32 [20, 97]
130 Ops.AFTER dtypes.f32 [18, 8, 12, 129]
131 Ops.INDEX dtypes.f32 [130, 20]
132 Ops.INDEX dtypes.f32 [130, 23]
133 Ops.AFTER dtypes.i32 [3, 129]
134 Ops.AFTER dtypes.i32 [133, 129]
135 Ops.STORE dtypes.void [131, 16]
136 Ops.STORE dtypes.void [132, 16]
137 Ops.RANGE dtypes.i32 [134] (AxisType.WEAK, 104)
138 Ops.AFTER dtypes.f32 [18, 135, 136, 137]
139 Ops.INDEX dtypes.f32 [138, 20]
140 Ops.LOAD dtypes.f32 [139]
141 Ops.SHL dtypes.i32 [137, 23]
142 Ops.ADD dtypes.i32 [27, 141]
143 Ops.SHRINK dtypes.f32 [127, 142, 30]
144 Ops.LOAD dtypes.f32 [143]
145 Ops.INDEX dtypes.f32 [138, 23]
146 Ops.LOAD dtypes.f32 [145]
147 Ops.INDEX dtypes.f32 [144, 20]
148 Ops.ADD dtypes.f32 [140, 147]
149 Ops.INDEX dtypes.f32 [144, 23]
150 Ops.ADD dtypes.f32 [146, 149]
151 Ops.STORE dtypes.void [139, 148]
152 Ops.STORE dtypes.void [145, 150]
153 Ops.AFTER dtypes.void [0, 151, 152]
154 Ops.END dtypes.void [153, 137]
155 Ops.AFTER dtypes.f32 [18, 154]
156 Ops.INDEX dtypes.f32 [155, 20]
157 Ops.LOAD dtypes.f32 [156]
158 Ops.INDEX dtypes.f32 [155, 23]
159 Ops.LOAD dtypes.f32 [158]
160 Ops.CMPLT dtypes.bool [16, 157]
161 Ops.WHERE dtypes.f32 [160, 157, 16]
162 Ops.CMPLT dtypes.bool [16, 159]
163 Ops.WHERE dtypes.f32 [162, 159, 16]
164 Ops.STORE dtypes.void [120, 161]
165 Ops.STORE dtypes.void [128, 163]
166 Ops.AFTER dtypes.void [0, 164, 165]
167 Ops.LINEAR dtypes.void [101, 102, 17, 18, 25, 26, 103, 19, 20, 104, 105, 22, 23, 106, 107, 1, 3, 4, 108, 109, 110, 30, 111, 112, 6, 7, 8, 9, 10, 11, 12, 13, 35, 113, 37, 38, 39, 40, 114, 115, 44, 116, 117, 0, 118, 119, 120, 15, 16, 21, 27, 28, 29, 31, 121, 122, 123, 124, 125, 126, 127, 86, 128, 19, 20, 97, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 98, 99, 100]
168 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_8_8_128_2(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[2];\n  threadgroup __attribute__((aligned(16))) float buf1[2048];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+1));\n  int lidx1 = lid.y; /* 128 */\n  float val2 = (*(((device float*)(val1))+lidx1));\n  unsigned long val3 = (*(((device unsigned long*)(args_24))+2));\n  int gidx0 = gid.x; /* 8 */\n  int lidx0 = lid.x; /* 8 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int alu1 = (alu0+(lidx1<<7));\n  float val4 = (*(((device float*)(val3))+alu1));\n  float val5 = (*(((device float*)(val3))+(alu1+8)));\n  int alu2 = (lidx0<<8);\n  *((threadgroup __attribute__((aligned(16))) float2*)((buf1+(alu2+(lidx1<<1))))) = float2((val2*val4),(val2*val5));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if ((lidx1==0)) {\n    *(buf0+0) = 0.0f;\n    *(buf0+1) = 0.0f;\n    for (int Lidx104 = 0; Lidx104 < 128; Lidx104++) {\n      float2 val6 = (*((threadgroup __attribute__((aligned(16))) float2*)((buf1+(alu2+(Lidx104<<1))))));\n      *(buf0+0) = ((*(buf0+0))+val6.x);\n      *(buf0+1) = ((*(buf0+1))+val6.y);\n    }\n    float val7 = (*(buf0+0));\n    float val8 = (*(buf0+1));\n    float alu11 = ((({volatile float z = 0.0f; z;})<val7)?val7:0.0f);\n    float alu12 = ((({volatile float z = 0.0f; z;})<val8)?val8:0.0f);\n    *(((device float*)(val0))+alu0) = alu11;\n    *(((device float*)(val0))+(alu0+8)) = alu12;\n  }\n}"
169 Ops.PROGRAM dtypes.void [100, 167, 168] ProgramInfo(global_size=(8, 1, 1), local_size=(8, 128, 1), params=(%2, %32, %36), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
170 Ops.SINK dtypes.void [96, 169]

