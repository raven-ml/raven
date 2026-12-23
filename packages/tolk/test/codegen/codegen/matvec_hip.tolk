# tolk D25 D89 D563 golden=9d98c374292855c13e4a77dd74f78d95
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 1024
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 64
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx1"
6 Ops.AFTER dtypes.f32 [2, 5]
7 Ops.CONST dtypes.weakint [] 32
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.SPECIAL dtypes.i32 [8] "gidx0"
10 Ops.CONST dtypes.weakint [] 5
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.SHL dtypes.i32 [9, 11]
13 Ops.CONST dtypes.weakint [] 16
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.SPECIAL dtypes.i32 [14] "lidx0"
16 Ops.ADD dtypes.i32 [12, 15]
17 Ops.INDEX dtypes.f32 [6, 16]
18 Ops.CONST dtypes.weakint [] 2
19 Ops.BUFFER dtypes.f32 [18] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
20 Ops.CONST dtypes.weakint [] 0
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.CMPEQ dtypes.bool [5, 21]
23 Ops.CONST dtypes.weakint [] 1
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.WHERE dtypes.i32 [22, 24, 21]
26 Ops.CONST dtypes.weakint [] 2048
27 Ops.BUFFER dtypes.f32 [26] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
28 Ops.CONST dtypes.weakint [] 7
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.SHL dtypes.i32 [15, 29]
31 Ops.SHL dtypes.i32 [5, 24]
32 Ops.ADD dtypes.i32 [30, 31]
33 Ops.CAST dtypes.i32 [18] dtypes.i32
34 Ops.SHRINK dtypes.f32 [27, 32, 33]
35 Ops.BUFFER dtypes.f32 [18] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
36 Ops.AFTER dtypes.f32 [35, 5, 9, 15]
37 Ops.INDEX dtypes.f32 [36, 21]
38 Ops.CONST dtypes.weakfloat [] 0.0
39 Ops.CAST dtypes.f32 [38] dtypes.f32
40 Ops.STORE dtypes.void [37, 39]
41 Ops.INDEX dtypes.f32 [36, 24]
42 Ops.STORE dtypes.void [41, 39]
43 Ops.RANGE dtypes.i32 [14] (AxisType.WEAK, 0)
44 Ops.AFTER dtypes.f32 [35, 40, 42, 43]
45 Ops.INDEX dtypes.f32 [44, 21]
46 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
47 Ops.CONST dtypes.weakint [] 6
48 Ops.CAST dtypes.i32 [47] dtypes.i32
49 Ops.SHL dtypes.i32 [43, 48]
50 Ops.ADD dtypes.i32 [49, 5]
51 Ops.INDEX dtypes.f32 [46, 50]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.CONST dtypes.weakint [] 1048576
54 Ops.PARAM dtypes.f32 [53] ParamArg(slot=2, dtype=dtypes.f32)
55 Ops.CONST dtypes.weakint [] 10
56 Ops.CAST dtypes.i32 [55] dtypes.i32
57 Ops.SHL dtypes.i32 [5, 56]
58 Ops.SHL dtypes.i32 [43, 14]
59 Ops.ADD dtypes.i32 [57, 58]
60 Ops.ADD dtypes.i32 [16, 59]
61 Ops.INDEX dtypes.f32 [54, 60]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.LOAD dtypes.f32 [45]
64 Ops.MULACC dtypes.f32 [52, 62, 63]
65 Ops.STORE dtypes.void [45, 64]
66 Ops.INDEX dtypes.f32 [44, 24]
67 Ops.ADD dtypes.i32 [60, 14]
68 Ops.INDEX dtypes.f32 [54, 67]
69 Ops.LOAD dtypes.f32 [68]
70 Ops.LOAD dtypes.f32 [66]
71 Ops.MULACC dtypes.f32 [52, 69, 70]
72 Ops.STORE dtypes.void [66, 71]
73 Ops.AFTER dtypes.void [0, 65, 72]
74 Ops.END dtypes.void [73, 43]
75 Ops.AFTER dtypes.f32 [35, 74]
76 Ops.INDEX dtypes.f32 [75, 21]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.INDEX dtypes.f32 [75, 24]
79 Ops.LOAD dtypes.f32 [78]
80 Ops.STACK dtypes.f32 [77, 79]
81 Ops.STORE dtypes.void [34, 80]
82 Ops.AFTER dtypes.void [0, 81]
83 Ops.BARRIER dtypes.void [82]
84 Ops.AFTER dtypes.i32 [25, 9, 15, 5, 83]
85 Ops.AFTER dtypes.i32 [84, 74]
86 Ops.RANGE dtypes.i32 [85] (AxisType.LOOP, 105)
87 Ops.AFTER dtypes.f32 [19, 9, 15, 86]
88 Ops.INDEX dtypes.f32 [87, 21]
89 Ops.STORE dtypes.void [88, 39]
90 Ops.INDEX dtypes.f32 [87, 24]
91 Ops.STORE dtypes.void [90, 39]
92 Ops.AFTER dtypes.i32 [4, 86]
93 Ops.AFTER dtypes.i32 [92, 86]
94 Ops.RANGE dtypes.i32 [93] (AxisType.WEAK, 104)
95 Ops.AFTER dtypes.f32 [19, 89, 91, 94]
96 Ops.INDEX dtypes.f32 [95, 21]
97 Ops.LOAD dtypes.f32 [96]
98 Ops.AFTER dtypes.f32 [27, 83]
99 Ops.SHL dtypes.i32 [94, 24]
100 Ops.ADD dtypes.i32 [30, 99]
101 Ops.SHRINK dtypes.f32 [98, 100, 33]
102 Ops.LOAD dtypes.f32 [101]
103 Ops.INDEX dtypes.f32 [102, 21]
104 Ops.ADD dtypes.f32 [97, 103]
105 Ops.STORE dtypes.void [96, 104]
106 Ops.INDEX dtypes.f32 [95, 24]
107 Ops.LOAD dtypes.f32 [106]
108 Ops.INDEX dtypes.f32 [102, 24]
109 Ops.ADD dtypes.f32 [107, 108]
110 Ops.STORE dtypes.void [106, 109]
111 Ops.AFTER dtypes.void [0, 105, 110]
112 Ops.END dtypes.void [111, 94]
113 Ops.AFTER dtypes.f32 [19, 112]
114 Ops.INDEX dtypes.f32 [113, 21]
115 Ops.LOAD dtypes.f32 [114]
116 Ops.STORE dtypes.void [17, 115]
117 Ops.ADD dtypes.i32 [16, 14]
118 Ops.INDEX dtypes.f32 [6, 117]
119 Ops.INDEX dtypes.f32 [113, 24]
120 Ops.LOAD dtypes.f32 [119]
121 Ops.STORE dtypes.void [118, 120]
122 Ops.AFTER dtypes.void [0, 116, 121]
123 Ops.END dtypes.void [122, 86]
124 Ops.AFTER dtypes.void [0, 123, 123]
125 Ops.SINK dtypes.void [124] KernelInfo(name="r_32_16_64_2_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(64, AxisType.LOCAL))), optimized=True)
126 Ops.IF dtypes.void [22]
127 Ops.ENDIF dtypes.void [126]
128 Ops.AFTER dtypes.void [0, 127, 127]
129 Ops.SINK dtypes.void [128] KernelInfo(name="r_32_16_64_2_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(64, AxisType.LOCAL))), estimates=Estimates(ops=6324224, lds=23592960, mem=4202496), optimized=True)
130 Ops.AFTER dtypes.i32 [21, 126]
131 Ops.AFTER dtypes.f32 [19, 9, 15, 130]
132 Ops.INDEX dtypes.f32 [131, 21]
133 Ops.INDEX dtypes.f32 [131, 24]
134 Ops.AFTER dtypes.i32 [4, 130]
135 Ops.AFTER dtypes.i32 [134, 130]
136 Ops.STORE dtypes.void [132, 39]
137 Ops.STORE dtypes.void [133, 39]
138 Ops.RANGE dtypes.i32 [135] (AxisType.WEAK, 104)
139 Ops.AFTER dtypes.f32 [19, 136, 137, 138]
140 Ops.INDEX dtypes.f32 [139, 21]
141 Ops.LOAD dtypes.f32 [140]
142 Ops.SHL dtypes.i32 [138, 24]
143 Ops.ADD dtypes.i32 [30, 142]
144 Ops.SHRINK dtypes.f32 [98, 143, 33]
145 Ops.LOAD dtypes.f32 [144]
146 Ops.INDEX dtypes.f32 [139, 24]
147 Ops.LOAD dtypes.f32 [146]
148 Ops.INDEX dtypes.f32 [145, 21]
149 Ops.ADD dtypes.f32 [141, 148]
150 Ops.INDEX dtypes.f32 [145, 24]
151 Ops.ADD dtypes.f32 [147, 150]
152 Ops.STORE dtypes.void [140, 149]
153 Ops.STORE dtypes.void [146, 151]
154 Ops.AFTER dtypes.void [0, 152, 153]
155 Ops.END dtypes.void [154, 138]
156 Ops.AFTER dtypes.f32 [19, 155]
157 Ops.INDEX dtypes.f32 [156, 21]
158 Ops.LOAD dtypes.f32 [157]
159 Ops.INDEX dtypes.f32 [156, 24]
160 Ops.LOAD dtypes.f32 [159]
161 Ops.STORE dtypes.void [17, 158]
162 Ops.STORE dtypes.void [118, 160]
163 Ops.AFTER dtypes.void [0, 161, 162]
164 Ops.LINEAR dtypes.void [1, 2, 46, 53, 54, 18, 19, 35, 26, 27, 0, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 21, 23, 24, 36, 37, 38, 39, 41, 47, 48, 55, 56, 57, 40, 42, 43, 49, 50, 51, 52, 58, 59, 60, 61, 62, 44, 45, 63, 67, 68, 69, 66, 70, 64, 71, 65, 72, 73, 74, 75, 76, 77, 78, 79, 6, 17, 22, 28, 29, 30, 31, 32, 33, 34, 80, 81, 82, 83, 98, 117, 118, 20, 21, 126, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 127, 128, 129]
165 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float2 __attribute__((ext_vector_type(2)));\nstatic inline __attribute__((device)) float2 make_float2(float x, float y) { return { x, y }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 1024))) r_32_16_64_2_16(float* data0_1024, float* data1_1024, float* data2_1048576) {\n  float buf0[2];\n  float buf1[2];\n  __attribute__((shared, aligned(16)))float buf2[2048];\n  int lidx1 = __ockl_get_local_id(1); /* 64 */\n  int gidx0 = __ockl_get_group_id(0); /* 32 */\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int alu0 = ((gidx0<<5)+lidx0);\n  *(buf1+0) = 0.0f;\n  *(buf1+1) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    float val0 = (*(data1_1024+((Lidx0<<6)+lidx1)));\n    int alu3 = (alu0+((lidx1<<10)+(Lidx0<<16)));\n    float val1 = (*(data2_1048576+alu3));\n    float val2 = (*(data2_1048576+(alu3+16)));\n    *(buf1+0) = __builtin_fmaf(val0,val1,(*(buf1+0)));\n    *(buf1+1) = __builtin_fmaf(val0,val2,(*(buf1+1)));\n  }\n  int alu7 = (lidx0<<7);\n  *((float2*)((buf2+(alu7+(lidx1<<1))))) = make_float2((*(buf1+0)),(*(buf1+1)));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  if ((lidx1==0)) {\n    *(buf0+0) = 0.0f;\n    *(buf0+1) = 0.0f;\n    for (int Lidx104 = 0; Lidx104 < 64; Lidx104++) {\n      float2 val3 = (*((float2*)((buf2+(alu7+(Lidx104<<1))))));\n      *(buf0+0) = ((*(buf0+0))+val3.x);\n      *(buf0+1) = ((*(buf0+1))+val3.y);\n    }\n    *(data0_1024+alu0) = (*(buf0+0));\n    *(data0_1024+(alu0+16)) = (*(buf0+1));\n  }\n}"
166 Ops.PROGRAM dtypes.void [129, 164, 165] ProgramInfo(global_size=(32, 1, 1), local_size=(16, 64, 1), params=(%2, %46, %54), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
167 Ops.SINK dtypes.void [125, 166]

