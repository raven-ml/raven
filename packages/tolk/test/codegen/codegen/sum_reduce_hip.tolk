# tolk D89 D735 golden=370afd938872175bc223fc020d0fb434
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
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
19 Ops.CONST dtypes.weakint [] 256
20 Ops.PARAM dtypes.f32 [19] ParamArg(slot=0, dtype=dtypes.f32)
21 Ops.INDEX dtypes.f32 [20, 17]
22 Ops.LOAD dtypes.f32 [21]
23 Ops.ADD dtypes.i32 [17, 11]
24 Ops.INDEX dtypes.f32 [20, 23]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.ADD dtypes.f32 [22, 25]
27 Ops.CONST dtypes.weakint [] 32
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.ADD dtypes.i32 [17, 28]
30 Ops.INDEX dtypes.f32 [20, 29]
31 Ops.LOAD dtypes.f32 [30]
32 Ops.ADD dtypes.f32 [26, 31]
33 Ops.CONST dtypes.weakint [] 48
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.ADD dtypes.i32 [17, 34]
36 Ops.INDEX dtypes.f32 [20, 35]
37 Ops.LOAD dtypes.f32 [36]
38 Ops.ADD dtypes.f32 [32, 37]
39 Ops.CONST dtypes.weakint [] 64
40 Ops.CAST dtypes.i32 [39] dtypes.i32
41 Ops.ADD dtypes.i32 [17, 40]
42 Ops.INDEX dtypes.f32 [20, 41]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.ADD dtypes.f32 [38, 43]
45 Ops.CONST dtypes.weakint [] 80
46 Ops.CAST dtypes.i32 [45] dtypes.i32
47 Ops.ADD dtypes.i32 [17, 46]
48 Ops.INDEX dtypes.f32 [20, 47]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.ADD dtypes.f32 [44, 49]
51 Ops.CONST dtypes.weakint [] 96
52 Ops.CAST dtypes.i32 [51] dtypes.i32
53 Ops.ADD dtypes.i32 [17, 52]
54 Ops.INDEX dtypes.f32 [20, 53]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.ADD dtypes.f32 [50, 55]
57 Ops.CONST dtypes.weakint [] 112
58 Ops.CAST dtypes.i32 [57] dtypes.i32
59 Ops.ADD dtypes.i32 [17, 58]
60 Ops.INDEX dtypes.f32 [20, 59]
61 Ops.LOAD dtypes.f32 [60]
62 Ops.ADD dtypes.f32 [56, 61]
63 Ops.CONST dtypes.weakint [] 128
64 Ops.CAST dtypes.i32 [63] dtypes.i32
65 Ops.ADD dtypes.i32 [17, 64]
66 Ops.INDEX dtypes.f32 [20, 65]
67 Ops.LOAD dtypes.f32 [66]
68 Ops.ADD dtypes.f32 [62, 67]
69 Ops.CONST dtypes.weakint [] 144
70 Ops.CAST dtypes.i32 [69] dtypes.i32
71 Ops.ADD dtypes.i32 [17, 70]
72 Ops.INDEX dtypes.f32 [20, 71]
73 Ops.LOAD dtypes.f32 [72]
74 Ops.ADD dtypes.f32 [68, 73]
75 Ops.CONST dtypes.weakint [] 160
76 Ops.CAST dtypes.i32 [75] dtypes.i32
77 Ops.ADD dtypes.i32 [17, 76]
78 Ops.INDEX dtypes.f32 [20, 77]
79 Ops.LOAD dtypes.f32 [78]
80 Ops.ADD dtypes.f32 [74, 79]
81 Ops.CONST dtypes.weakint [] 176
82 Ops.CAST dtypes.i32 [81] dtypes.i32
83 Ops.ADD dtypes.i32 [17, 82]
84 Ops.INDEX dtypes.f32 [20, 83]
85 Ops.LOAD dtypes.f32 [84]
86 Ops.ADD dtypes.f32 [80, 85]
87 Ops.CONST dtypes.weakint [] 192
88 Ops.CAST dtypes.i32 [87] dtypes.i32
89 Ops.ADD dtypes.i32 [17, 88]
90 Ops.INDEX dtypes.f32 [20, 89]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.ADD dtypes.f32 [86, 91]
93 Ops.CONST dtypes.weakint [] 208
94 Ops.CAST dtypes.i32 [93] dtypes.i32
95 Ops.ADD dtypes.i32 [17, 94]
96 Ops.INDEX dtypes.f32 [20, 95]
97 Ops.LOAD dtypes.f32 [96]
98 Ops.ADD dtypes.f32 [92, 97]
99 Ops.CONST dtypes.weakint [] 224
100 Ops.CAST dtypes.i32 [99] dtypes.i32
101 Ops.ADD dtypes.i32 [17, 100]
102 Ops.INDEX dtypes.f32 [20, 101]
103 Ops.LOAD dtypes.f32 [102]
104 Ops.ADD dtypes.f32 [98, 103]
105 Ops.CONST dtypes.weakint [] 240
106 Ops.CAST dtypes.i32 [105] dtypes.i32
107 Ops.ADD dtypes.i32 [17, 106]
108 Ops.INDEX dtypes.f32 [20, 107]
109 Ops.LOAD dtypes.f32 [108]
110 Ops.ADD dtypes.f32 [104, 109]
111 Ops.STORE dtypes.void [18, 110]
112 Ops.BARRIER dtypes.void [111]
113 Ops.AFTER dtypes.f32 [16, 112]
114 Ops.INDEX dtypes.f32 [113, 12]
115 Ops.LOAD dtypes.f32 [114]
116 Ops.ADD dtypes.f32 [15, 115]
117 Ops.STORE dtypes.void [14, 116]
118 Ops.END dtypes.void [117, 12]
119 Ops.AFTER dtypes.f32 [5, 118]
120 Ops.INDEX dtypes.f32 [119, 3]
121 Ops.LOAD dtypes.f32 [120]
122 Ops.CMPEQ dtypes.bool [17, 3]
123 Ops.STORE dtypes.void [4, 121, 122]
124 Ops.SINK dtypes.void [123] KernelInfo(name="sum_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
125 Ops.STORE dtypes.void [4, 121]
126 Ops.SINK dtypes.void [125] KernelInfo(name="sum_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=512, lds=2176, mem=1028), optimized=True)
127 Ops.IF dtypes.void [122, 4]
128 Ops.ENDIF dtypes.void [127]
129 Ops.LINEAR dtypes.void [19, 20, 0, 1, 5, 10, 16, 11, 17, 21, 22, 23, 24, 25, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 39, 40, 41, 42, 43, 45, 46, 47, 48, 49, 51, 52, 53, 54, 55, 57, 58, 59, 60, 61, 63, 64, 65, 66, 67, 69, 70, 71, 72, 73, 75, 76, 77, 78, 79, 81, 82, 83, 84, 85, 87, 88, 89, 90, 91, 93, 94, 95, 96, 97, 99, 100, 101, 102, 103, 105, 106, 107, 108, 109, 2, 3, 6, 7, 8, 18, 26, 32, 38, 44, 50, 56, 62, 68, 74, 80, 86, 92, 98, 104, 110, 111, 112, 113, 9, 12, 13, 14, 15, 114, 115, 116, 117, 118, 119, 120, 121, 4, 122, 127, 125, 128, 126]
130 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) sum_reduce(float* data0_256, float* data1_1) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  float val0 = (*(data0_256+lidx0));\n  float val1 = (*(data0_256+(lidx0+16)));\n  float val2 = (*(data0_256+(lidx0+32)));\n  float val3 = (*(data0_256+(lidx0+48)));\n  float val4 = (*(data0_256+(lidx0+64)));\n  float val5 = (*(data0_256+(lidx0+80)));\n  float val6 = (*(data0_256+(lidx0+96)));\n  float val7 = (*(data0_256+(lidx0+112)));\n  float val8 = (*(data0_256+(lidx0+128)));\n  float val9 = (*(data0_256+(lidx0+144)));\n  float val10 = (*(data0_256+(lidx0+160)));\n  float val11 = (*(data0_256+(lidx0+176)));\n  float val12 = (*(data0_256+(lidx0+192)));\n  float val13 = (*(data0_256+(lidx0+208)));\n  float val14 = (*(data0_256+(lidx0+224)));\n  float val15 = (*(data0_256+(lidx0+240)));\n  *(buf1+lidx0) = (val0+val1+val2+val3+val4+val5+val6+val7+val8+val9+val10+val11+val12+val13+val14+val15);\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n    float val16 = (*(buf1+Lidx101));\n    *(buf0+0) = ((*(buf0+0))+val16);\n  }\n  if ((lidx0==0)) {\n    *(data1_1+0) = (*(buf0+0));\n  }\n}"
131 Ops.PROGRAM dtypes.void [126, 129, 130] ProgramInfo(local_size=(16, 1, 1), params=(%20, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
132 Ops.SINK dtypes.void [124, 131]

