# tolk D25 D89 golden=9d98c374292855c13e4a77dd74f78d95
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 1024
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 32
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 5
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 16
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
27 Ops.CONST dtypes.weakint [] 64
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.BUFFER dtypes.f32 [14] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
30 Ops.SPECIAL dtypes.i32 [28] "lidx1"
31 Ops.AFTER dtypes.f32 [29, 30, 5, 11]
32 Ops.INDEX dtypes.f32 [31, 18]
33 Ops.STORE dtypes.void [32, 21]
34 Ops.INDEX dtypes.f32 [31, 24]
35 Ops.STORE dtypes.void [34, 21]
36 Ops.RANGE dtypes.i32 [10] (AxisType.WEAK, 0)
37 Ops.AFTER dtypes.f32 [29, 33, 35, 36]
38 Ops.INDEX dtypes.f32 [37, 18]
39 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
40 Ops.CONST dtypes.weakint [] 6
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.SHL dtypes.i32 [36, 41]
43 Ops.ADD dtypes.i32 [42, 30]
44 Ops.INDEX dtypes.f32 [39, 43]
45 Ops.LOAD dtypes.f32 [44]
46 Ops.CONST dtypes.weakint [] 1048576
47 Ops.PARAM dtypes.f32 [46] ParamArg(slot=2, dtype=dtypes.f32)
48 Ops.CONST dtypes.weakint [] 10
49 Ops.CAST dtypes.i32 [48] dtypes.i32
50 Ops.SHL dtypes.i32 [30, 49]
51 Ops.SHL dtypes.i32 [36, 10]
52 Ops.ADD dtypes.i32 [50, 51]
53 Ops.ADD dtypes.i32 [12, 52]
54 Ops.INDEX dtypes.f32 [47, 53]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.LOAD dtypes.f32 [38]
57 Ops.MULACC dtypes.f32 [45, 55, 56]
58 Ops.STORE dtypes.void [38, 57]
59 Ops.INDEX dtypes.f32 [37, 24]
60 Ops.ADD dtypes.i32 [53, 10]
61 Ops.INDEX dtypes.f32 [47, 60]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.LOAD dtypes.f32 [59]
64 Ops.MULACC dtypes.f32 [45, 62, 63]
65 Ops.STORE dtypes.void [59, 64]
66 Ops.AFTER dtypes.void [0, 58, 65]
67 Ops.END dtypes.void [66, 36]
68 Ops.AFTER dtypes.i32 [28, 67]
69 Ops.RANGE dtypes.i32 [68] (AxisType.WEAK, 104)
70 Ops.AFTER dtypes.f32 [15, 22, 26, 69]
71 Ops.INDEX dtypes.f32 [70, 18]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.CONST dtypes.weakint [] 2048
74 Ops.BUFFER dtypes.f32 [73] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
75 Ops.CONST dtypes.weakint [] 7
76 Ops.CAST dtypes.i32 [75] dtypes.i32
77 Ops.SHL dtypes.i32 [11, 76]
78 Ops.SHL dtypes.i32 [30, 24]
79 Ops.ADD dtypes.i32 [77, 78]
80 Ops.CAST dtypes.i32 [14] dtypes.i32
81 Ops.SHRINK dtypes.f32 [74, 79, 80]
82 Ops.AFTER dtypes.f32 [29, 67]
83 Ops.INDEX dtypes.f32 [82, 18]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.INDEX dtypes.f32 [82, 24]
86 Ops.LOAD dtypes.f32 [85]
87 Ops.STACK dtypes.f32 [84, 86]
88 Ops.STORE dtypes.void [81, 87]
89 Ops.AFTER dtypes.void [0, 88]
90 Ops.BARRIER dtypes.void [89]
91 Ops.AFTER dtypes.f32 [74, 90]
92 Ops.SHL dtypes.i32 [69, 24]
93 Ops.ADD dtypes.i32 [77, 92]
94 Ops.SHRINK dtypes.f32 [91, 93, 80]
95 Ops.LOAD dtypes.f32 [94]
96 Ops.INDEX dtypes.f32 [95, 18]
97 Ops.ADD dtypes.f32 [72, 96]
98 Ops.STORE dtypes.void [71, 97]
99 Ops.INDEX dtypes.f32 [70, 24]
100 Ops.LOAD dtypes.f32 [99]
101 Ops.INDEX dtypes.f32 [95, 24]
102 Ops.ADD dtypes.f32 [100, 101]
103 Ops.STORE dtypes.void [99, 102]
104 Ops.AFTER dtypes.void [0, 98, 103]
105 Ops.END dtypes.void [104, 69]
106 Ops.AFTER dtypes.f32 [15, 105]
107 Ops.INDEX dtypes.f32 [106, 18]
108 Ops.LOAD dtypes.f32 [107]
109 Ops.CMPEQ dtypes.bool [30, 18]
110 Ops.STORE dtypes.void [13, 108, 109]
111 Ops.ADD dtypes.i32 [12, 10]
112 Ops.INDEX dtypes.f32 [2, 111]
113 Ops.INDEX dtypes.f32 [106, 24]
114 Ops.LOAD dtypes.f32 [113]
115 Ops.STORE dtypes.void [112, 114, 109]
116 Ops.AFTER dtypes.void [0, 110, 115]
117 Ops.SINK dtypes.void [116] KernelInfo(name="r_32_16_64_2_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(64, AxisType.LOCAL))), optimized=True)
118 Ops.STORE dtypes.void [13, 108]
119 Ops.STORE dtypes.void [112, 114]
120 Ops.AFTER dtypes.void [0, 118, 119]
121 Ops.SINK dtypes.void [120] KernelInfo(name="r_32_16_64_2_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(64, AxisType.LOCAL))), estimates=Estimates(ops=6324224, lds=23592960, mem=4202496), optimized=True)
122 Ops.IF dtypes.void [109, 13]
123 Ops.ENDIF dtypes.void [122]
124 Ops.IF dtypes.void [109, 112]
125 Ops.ENDIF dtypes.void [124]
126 Ops.LINEAR dtypes.void [1, 2, 39, 46, 47, 14, 15, 29, 73, 74, 0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 17, 18, 20, 21, 23, 24, 27, 28, 30, 31, 32, 34, 40, 41, 48, 49, 50, 33, 35, 36, 42, 43, 44, 45, 51, 52, 53, 54, 55, 37, 38, 56, 60, 61, 62, 59, 63, 57, 64, 58, 65, 66, 67, 82, 83, 84, 85, 86, 16, 19, 25, 68, 75, 76, 77, 78, 79, 80, 81, 87, 88, 89, 90, 91, 22, 26, 69, 70, 71, 72, 92, 93, 94, 95, 99, 100, 96, 97, 101, 102, 98, 103, 104, 105, 106, 107, 108, 113, 114, 13, 109, 111, 112, 122, 118, 123, 124, 119, 125, 120, 121]
127 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float2 __attribute__((ext_vector_type(2)));\nstatic inline __attribute__((device)) float2 make_float2(float x, float y) { return { x, y }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 1024))) r_32_16_64_2_16(float* data0_1024, float* data1_1024, float* data2_1048576) {\n  float buf0[2];\n  float buf1[2];\n  __attribute__((shared, aligned(16)))float buf2[2048];\n  int gidx0 = __ockl_get_group_id(0); /* 32 */\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int alu0 = ((gidx0<<5)+lidx0);\n  int lidx1 = __ockl_get_local_id(1); /* 64 */\n  *(buf1+0) = 0.0f;\n  *(buf1+1) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    float val0 = (*(data1_1024+((Lidx0<<6)+lidx1)));\n    int alu3 = (alu0+((lidx1<<10)+(Lidx0<<16)));\n    float val1 = (*(data2_1048576+alu3));\n    float val2 = (*(data2_1048576+(alu3+16)));\n    *(buf1+0) = __builtin_fmaf(val0,val1,(*(buf1+0)));\n    *(buf1+1) = __builtin_fmaf(val0,val2,(*(buf1+1)));\n  }\n  int alu7 = (lidx0<<7);\n  *((float2*)((buf2+(alu7+(lidx1<<1))))) = make_float2((*(buf1+0)),(*(buf1+1)));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  for (int Lidx104 = 0; Lidx104 < 64; Lidx104++) {\n    float2 val3 = (*((float2*)((buf2+(alu7+(Lidx104<<1))))));\n    *(buf0+0) = ((*(buf0+0))+val3.x);\n    *(buf0+1) = ((*(buf0+1))+val3.y);\n  }\n  bool alu15 = (lidx1==0);\n  if (alu15) {\n    *(data0_1024+alu0) = (*(buf0+0));\n  }\n  if (alu15) {\n    *(data0_1024+(alu0+16)) = (*(buf0+1));\n  }\n}"
128 Ops.PROGRAM dtypes.void [121, 126, 127] ProgramInfo(global_size=(32, 1, 1), local_size=(16, 64, 1), params=(%2, %39, %47), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
129 Ops.SINK dtypes.void [117, 128]

