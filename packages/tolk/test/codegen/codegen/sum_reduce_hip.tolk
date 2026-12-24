# tolk D89 D563 D735 golden=370afd938872175bc223fc020d0fb434
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CONST dtypes.weakint [] 0
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.INDEX dtypes.f32 [5, 7]
9 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
10 Ops.CMPEQ dtypes.bool [4, 7]
11 Ops.CAST dtypes.i32 [0] dtypes.i32
12 Ops.WHERE dtypes.i32 [10, 11, 7]
13 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
14 Ops.INDEX dtypes.f32 [13, 4]
15 Ops.CONST dtypes.weakint [] 256
16 Ops.PARAM dtypes.f32 [15] ParamArg(slot=0, dtype=dtypes.f32)
17 Ops.INDEX dtypes.f32 [16, 4]
18 Ops.LOAD dtypes.f32 [17]
19 Ops.ADD dtypes.i32 [4, 3]
20 Ops.INDEX dtypes.f32 [16, 19]
21 Ops.LOAD dtypes.f32 [20]
22 Ops.ADD dtypes.f32 [18, 21]
23 Ops.CONST dtypes.weakint [] 32
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.ADD dtypes.i32 [4, 24]
26 Ops.INDEX dtypes.f32 [16, 25]
27 Ops.LOAD dtypes.f32 [26]
28 Ops.ADD dtypes.f32 [22, 27]
29 Ops.CONST dtypes.weakint [] 48
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.ADD dtypes.i32 [4, 30]
32 Ops.INDEX dtypes.f32 [16, 31]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.ADD dtypes.f32 [28, 33]
35 Ops.CONST dtypes.weakint [] 64
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.ADD dtypes.i32 [4, 36]
38 Ops.INDEX dtypes.f32 [16, 37]
39 Ops.LOAD dtypes.f32 [38]
40 Ops.ADD dtypes.f32 [34, 39]
41 Ops.CONST dtypes.weakint [] 80
42 Ops.CAST dtypes.i32 [41] dtypes.i32
43 Ops.ADD dtypes.i32 [4, 42]
44 Ops.INDEX dtypes.f32 [16, 43]
45 Ops.LOAD dtypes.f32 [44]
46 Ops.ADD dtypes.f32 [40, 45]
47 Ops.CONST dtypes.weakint [] 96
48 Ops.CAST dtypes.i32 [47] dtypes.i32
49 Ops.ADD dtypes.i32 [4, 48]
50 Ops.INDEX dtypes.f32 [16, 49]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.ADD dtypes.f32 [46, 51]
53 Ops.CONST dtypes.weakint [] 112
54 Ops.CAST dtypes.i32 [53] dtypes.i32
55 Ops.ADD dtypes.i32 [4, 54]
56 Ops.INDEX dtypes.f32 [16, 55]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.ADD dtypes.f32 [52, 57]
59 Ops.CONST dtypes.weakint [] 128
60 Ops.CAST dtypes.i32 [59] dtypes.i32
61 Ops.ADD dtypes.i32 [4, 60]
62 Ops.INDEX dtypes.f32 [16, 61]
63 Ops.LOAD dtypes.f32 [62]
64 Ops.ADD dtypes.f32 [58, 63]
65 Ops.CONST dtypes.weakint [] 144
66 Ops.CAST dtypes.i32 [65] dtypes.i32
67 Ops.ADD dtypes.i32 [4, 66]
68 Ops.INDEX dtypes.f32 [16, 67]
69 Ops.LOAD dtypes.f32 [68]
70 Ops.ADD dtypes.f32 [64, 69]
71 Ops.CONST dtypes.weakint [] 160
72 Ops.CAST dtypes.i32 [71] dtypes.i32
73 Ops.ADD dtypes.i32 [4, 72]
74 Ops.INDEX dtypes.f32 [16, 73]
75 Ops.LOAD dtypes.f32 [74]
76 Ops.ADD dtypes.f32 [70, 75]
77 Ops.CONST dtypes.weakint [] 176
78 Ops.CAST dtypes.i32 [77] dtypes.i32
79 Ops.ADD dtypes.i32 [4, 78]
80 Ops.INDEX dtypes.f32 [16, 79]
81 Ops.LOAD dtypes.f32 [80]
82 Ops.ADD dtypes.f32 [76, 81]
83 Ops.CONST dtypes.weakint [] 192
84 Ops.CAST dtypes.i32 [83] dtypes.i32
85 Ops.ADD dtypes.i32 [4, 84]
86 Ops.INDEX dtypes.f32 [16, 85]
87 Ops.LOAD dtypes.f32 [86]
88 Ops.ADD dtypes.f32 [82, 87]
89 Ops.CONST dtypes.weakint [] 208
90 Ops.CAST dtypes.i32 [89] dtypes.i32
91 Ops.ADD dtypes.i32 [4, 90]
92 Ops.INDEX dtypes.f32 [16, 91]
93 Ops.LOAD dtypes.f32 [92]
94 Ops.ADD dtypes.f32 [88, 93]
95 Ops.CONST dtypes.weakint [] 224
96 Ops.CAST dtypes.i32 [95] dtypes.i32
97 Ops.ADD dtypes.i32 [4, 96]
98 Ops.INDEX dtypes.f32 [16, 97]
99 Ops.LOAD dtypes.f32 [98]
100 Ops.ADD dtypes.f32 [94, 99]
101 Ops.CONST dtypes.weakint [] 240
102 Ops.CAST dtypes.i32 [101] dtypes.i32
103 Ops.ADD dtypes.i32 [4, 102]
104 Ops.INDEX dtypes.f32 [16, 103]
105 Ops.LOAD dtypes.f32 [104]
106 Ops.ADD dtypes.f32 [100, 105]
107 Ops.STORE dtypes.void [14, 106]
108 Ops.BARRIER dtypes.void [107]
109 Ops.AFTER dtypes.i32 [12, 4, 108]
110 Ops.RANGE dtypes.i32 [109] (AxisType.LOOP, 102)
111 Ops.AFTER dtypes.f32 [9, 110]
112 Ops.INDEX dtypes.f32 [111, 7]
113 Ops.CONST dtypes.weakfloat [] 0.0
114 Ops.CAST dtypes.f32 [113] dtypes.f32
115 Ops.STORE dtypes.void [112, 114]
116 Ops.AFTER dtypes.i32 [3, 110]
117 Ops.AFTER dtypes.i32 [116, 110]
118 Ops.RANGE dtypes.i32 [117] (AxisType.WEAK, 101)
119 Ops.AFTER dtypes.f32 [9, 115, 118]
120 Ops.INDEX dtypes.f32 [119, 7]
121 Ops.LOAD dtypes.f32 [120]
122 Ops.AFTER dtypes.f32 [13, 108]
123 Ops.INDEX dtypes.f32 [122, 118]
124 Ops.LOAD dtypes.f32 [123]
125 Ops.ADD dtypes.f32 [121, 124]
126 Ops.STORE dtypes.void [120, 125]
127 Ops.END dtypes.void [126, 118]
128 Ops.AFTER dtypes.f32 [9, 127]
129 Ops.INDEX dtypes.f32 [128, 7]
130 Ops.LOAD dtypes.f32 [129]
131 Ops.STORE dtypes.void [8, 130]
132 Ops.END dtypes.void [131, 110]
133 Ops.SINK dtypes.void [132] KernelInfo(name="sum_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
134 Ops.IF dtypes.void [10]
135 Ops.ENDIF dtypes.void [134]
136 Ops.SINK dtypes.void [135] KernelInfo(name="sum_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=512, lds=2176, mem=1028), optimized=True)
137 Ops.AFTER dtypes.i32 [7, 134]
138 Ops.AFTER dtypes.f32 [9, 137]
139 Ops.INDEX dtypes.f32 [138, 7]
140 Ops.AFTER dtypes.i32 [3, 137]
141 Ops.AFTER dtypes.i32 [140, 137]
142 Ops.STORE dtypes.void [139, 114]
143 Ops.RANGE dtypes.i32 [141] (AxisType.WEAK, 101)
144 Ops.AFTER dtypes.f32 [9, 142, 143]
145 Ops.INDEX dtypes.f32 [144, 7]
146 Ops.LOAD dtypes.f32 [145]
147 Ops.INDEX dtypes.f32 [122, 143]
148 Ops.LOAD dtypes.f32 [147]
149 Ops.ADD dtypes.f32 [146, 148]
150 Ops.STORE dtypes.void [145, 149]
151 Ops.END dtypes.void [150, 143]
152 Ops.AFTER dtypes.f32 [9, 151]
153 Ops.INDEX dtypes.f32 [152, 7]
154 Ops.LOAD dtypes.f32 [153]
155 Ops.STORE dtypes.void [8, 154]
156 Ops.LINEAR dtypes.void [15, 16, 0, 1, 9, 2, 13, 3, 4, 17, 18, 19, 20, 21, 23, 24, 25, 26, 27, 29, 30, 31, 32, 33, 35, 36, 37, 38, 39, 41, 42, 43, 44, 45, 47, 48, 49, 50, 51, 53, 54, 55, 56, 57, 59, 60, 61, 62, 63, 65, 66, 67, 68, 69, 71, 72, 73, 74, 75, 77, 78, 79, 80, 81, 83, 84, 85, 86, 87, 89, 90, 91, 92, 93, 95, 96, 97, 98, 99, 101, 102, 103, 104, 105, 5, 6, 7, 8, 10, 14, 22, 28, 34, 40, 46, 52, 58, 64, 70, 76, 82, 88, 94, 100, 106, 107, 108, 113, 114, 122, 6, 7, 134, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 135, 136]
157 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) sum_reduce(float* data0_256, float* data1_1) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  float val0 = (*(data0_256+lidx0));\n  float val1 = (*(data0_256+(lidx0+16)));\n  float val2 = (*(data0_256+(lidx0+32)));\n  float val3 = (*(data0_256+(lidx0+48)));\n  float val4 = (*(data0_256+(lidx0+64)));\n  float val5 = (*(data0_256+(lidx0+80)));\n  float val6 = (*(data0_256+(lidx0+96)));\n  float val7 = (*(data0_256+(lidx0+112)));\n  float val8 = (*(data0_256+(lidx0+128)));\n  float val9 = (*(data0_256+(lidx0+144)));\n  float val10 = (*(data0_256+(lidx0+160)));\n  float val11 = (*(data0_256+(lidx0+176)));\n  float val12 = (*(data0_256+(lidx0+192)));\n  float val13 = (*(data0_256+(lidx0+208)));\n  float val14 = (*(data0_256+(lidx0+224)));\n  float val15 = (*(data0_256+(lidx0+240)));\n  *(buf1+lidx0) = (val0+val1+val2+val3+val4+val5+val6+val7+val8+val9+val10+val11+val12+val13+val14+val15);\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  if ((lidx0==0)) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n      float val16 = (*(buf1+Lidx101));\n      *(buf0+0) = ((*(buf0+0))+val16);\n    }\n    *(data1_1+0) = (*(buf0+0));\n  }\n}"
158 Ops.PROGRAM dtypes.void [136, 156, 157] ProgramInfo(local_size=(16, 1, 1), params=(%16, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
159 Ops.SINK dtypes.void [133, 158]

