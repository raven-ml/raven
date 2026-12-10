# tolk D88 D89 golden=2e38063bbadc27079fbe7bd52f38b7cf
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 128
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 8
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 4
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.SPECIAL dtypes.i32 [4] "lidx0"
10 Ops.ADD dtypes.i32 [8, 9]
11 Ops.INDEX dtypes.f32 [2, 10]
12 Ops.CONST dtypes.weakfloat [] 0.0
13 Ops.CAST dtypes.f32 [12] dtypes.f32
14 Ops.CONST dtypes.weakint [] 2
15 Ops.ALLOC dtypes.f32 [14] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
16 Ops.AFTER dtypes.f32 [15, 5, 9]
17 Ops.CONST dtypes.weakint [] 0
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.INDEX dtypes.f32 [16, 18]
20 Ops.STORE dtypes.void [19, 13]
21 Ops.CONST dtypes.weakint [] 1
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.INDEX dtypes.f32 [16, 22]
24 Ops.STORE dtypes.void [23, 13]
25 Ops.CAST dtypes.i32 [1] dtypes.i32
26 Ops.RANGE dtypes.i32 [25] (AxisType.WEAK, 104)
27 Ops.AFTER dtypes.f32 [15, 20, 24, 26]
28 Ops.INDEX dtypes.f32 [27, 18]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.CONST dtypes.weakint [] 2048
31 Ops.ALLOC dtypes.f32 [30] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
32 Ops.SHL dtypes.i32 [9, 4]
33 Ops.SPECIAL dtypes.i32 [25] "lidx1"
34 Ops.SHL dtypes.i32 [33, 22]
35 Ops.ADD dtypes.i32 [32, 34]
36 Ops.CAST dtypes.i32 [14] dtypes.i32
37 Ops.SHRINK dtypes.f32 [31, 35, 36]
38 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
39 Ops.INDEX dtypes.f32 [38, 33]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.CONST dtypes.weakint [] 16384
42 Ops.PARAM dtypes.f32 [41] ParamArg(slot=2, dtype=dtypes.f32)
43 Ops.CONST dtypes.weakint [] 7
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.SHL dtypes.i32 [33, 44]
46 Ops.ADD dtypes.i32 [10, 45]
47 Ops.INDEX dtypes.f32 [42, 46]
48 Ops.LOAD dtypes.f32 [47]
49 Ops.MUL dtypes.f32 [40, 48]
50 Ops.ADD dtypes.i32 [46, 4]
51 Ops.INDEX dtypes.f32 [42, 50]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.MUL dtypes.f32 [40, 52]
54 Ops.STACK dtypes.f32 [49, 53]
55 Ops.STORE dtypes.void [37, 54]
56 Ops.AFTER dtypes.void [0, 55]
57 Ops.BARRIER dtypes.void [56]
58 Ops.AFTER dtypes.f32 [31, 57]
59 Ops.SHL dtypes.i32 [26, 22]
60 Ops.ADD dtypes.i32 [32, 59]
61 Ops.SHRINK dtypes.f32 [58, 60, 36]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.INDEX dtypes.f32 [62, 18]
64 Ops.ADD dtypes.f32 [29, 63]
65 Ops.STORE dtypes.void [28, 64]
66 Ops.INDEX dtypes.f32 [27, 22]
67 Ops.LOAD dtypes.f32 [66]
68 Ops.INDEX dtypes.f32 [62, 22]
69 Ops.ADD dtypes.f32 [67, 68]
70 Ops.STORE dtypes.void [66, 69]
71 Ops.AFTER dtypes.void [0, 65, 70]
72 Ops.END dtypes.void [71, 26]
73 Ops.AFTER dtypes.f32 [15, 72]
74 Ops.INDEX dtypes.f32 [73, 18]
75 Ops.LOAD dtypes.f32 [74]
76 Ops.CMPLT dtypes.bool [13, 75]
77 Ops.WHERE dtypes.f32 [76, 75, 13]
78 Ops.CMPEQ dtypes.bool [33, 18]
79 Ops.STORE dtypes.void [11, 77, 78]
80 Ops.ADD dtypes.i32 [10, 4]
81 Ops.INDEX dtypes.f32 [2, 80]
82 Ops.INDEX dtypes.f32 [73, 22]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.CMPLT dtypes.bool [13, 83]
85 Ops.WHERE dtypes.f32 [84, 83, 13]
86 Ops.STORE dtypes.void [81, 85, 78]
87 Ops.AFTER dtypes.void [0, 79, 86]
88 Ops.SINK dtypes.void [87] KernelInfo(name="r_8_8_128_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(128, AxisType.LOCAL))), optimized=True)
89 Ops.BUFFER dtypes.f32 [14] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
90 Ops.AFTER dtypes.f32 [89, 5, 9]
91 Ops.INDEX dtypes.f32 [90, 18]
92 Ops.STORE dtypes.void [91, 13]
93 Ops.INDEX dtypes.f32 [90, 22]
94 Ops.STORE dtypes.void [93, 13]
95 Ops.AFTER dtypes.f32 [89, 92, 94, 26]
96 Ops.INDEX dtypes.f32 [95, 18]
97 Ops.LOAD dtypes.f32 [96]
98 Ops.BUFFER dtypes.f32 [30] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
99 Ops.SHRINK dtypes.f32 [98, 35, 36]
100 Ops.STORE dtypes.void [99, 54]
101 Ops.AFTER dtypes.void [0, 100]
102 Ops.BARRIER dtypes.void [101]
103 Ops.AFTER dtypes.f32 [98, 102]
104 Ops.SHRINK dtypes.f32 [103, 60, 36]
105 Ops.LOAD dtypes.f32 [104]
106 Ops.INDEX dtypes.f32 [105, 18]
107 Ops.ADD dtypes.f32 [97, 106]
108 Ops.STORE dtypes.void [96, 107]
109 Ops.INDEX dtypes.f32 [95, 22]
110 Ops.LOAD dtypes.f32 [109]
111 Ops.INDEX dtypes.f32 [105, 22]
112 Ops.ADD dtypes.f32 [110, 111]
113 Ops.STORE dtypes.void [109, 112]
114 Ops.AFTER dtypes.void [0, 108, 113]
115 Ops.END dtypes.void [114, 26]
116 Ops.AFTER dtypes.f32 [89, 115]
117 Ops.INDEX dtypes.f32 [116, 18]
118 Ops.LOAD dtypes.f32 [117]
119 Ops.CMPLT dtypes.bool [13, 118]
120 Ops.WHERE dtypes.f32 [119, 118, 13]
121 Ops.STORE dtypes.void [11, 120]
122 Ops.INDEX dtypes.f32 [116, 22]
123 Ops.LOAD dtypes.f32 [122]
124 Ops.CMPLT dtypes.bool [13, 123]
125 Ops.WHERE dtypes.f32 [124, 123, 13]
126 Ops.STORE dtypes.void [81, 125]
127 Ops.AFTER dtypes.void [0, 121, 126]
128 Ops.SINK dtypes.void [127] KernelInfo(name="r_8_8_128_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(128, AxisType.LOCAL))), estimates=Estimates(ops=2154496, lds=8585728, mem=66560), optimized=True)
129 Ops.IF dtypes.void [78, 81]
130 Ops.ENDIF dtypes.void [129]
131 Ops.IF dtypes.void [78, 11]
132 Ops.ENDIF dtypes.void [131]
133 Ops.LINEAR dtypes.void [1, 2, 38, 41, 42, 14, 89, 30, 98, 25, 33, 39, 40, 3, 4, 5, 9, 6, 7, 43, 44, 8, 10, 45, 46, 50, 51, 52, 47, 48, 0, 53, 49, 54, 21, 22, 36, 32, 34, 35, 99, 100, 101, 90, 102, 103, 17, 18, 91, 93, 12, 13, 92, 94, 26, 95, 96, 97, 109, 110, 59, 60, 104, 105, 106, 111, 107, 112, 108, 113, 114, 115, 116, 117, 118, 122, 123, 80, 81, 11, 119, 124, 78, 120, 125, 129, 126, 130, 131, 121, 132, 127, 128]
134 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float2 __attribute__((ext_vector_type(2)));\nstatic inline __attribute__((device)) float2 make_float2(float x, float y) { return { x, y }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 1024))) r_8_8_128_2(float* data0_128, float* data1_128, float* data2_16384) {\n  float buf0[2];\n  __attribute__((shared, aligned(16)))float buf1[2048];\n  int lidx1 = __ockl_get_local_id(1); /* 128 */\n  float val0 = (*(data1_128+lidx1));\n  int gidx0 = __ockl_get_group_id(0); /* 8 */\n  int lidx0 = __ockl_get_local_id(0); /* 8 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int alu1 = (alu0+(lidx1<<7));\n  float val1 = (*(data2_16384+(alu1+8)));\n  float val2 = (*(data2_16384+alu1));\n  int alu2 = (lidx0<<8);\n  *((float2*)((buf1+(alu2+(lidx1<<1))))) = make_float2((val0*val2),(val0*val1));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  for (int Lidx104 = 0; Lidx104 < 128; Lidx104++) {\n    float2 val3 = (*((float2*)((buf1+(alu2+(Lidx104<<1))))));\n    *(buf0+0) = ((*(buf0+0))+val3.x);\n    *(buf0+1) = ((*(buf0+1))+val3.y);\n  }\n  float val4 = (*(buf0+0));\n  float val5 = (*(buf0+1));\n  bool alu10 = (lidx1==0);\n  float alu11 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val4)?val4:0.0f);\n  float alu12 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val5)?val5:0.0f);\n  if (alu10) {\n    *(data0_128+(alu0+8)) = alu12;\n  }\n  if (alu10) {\n    *(data0_128+alu0) = alu11;\n  }\n}"
135 Ops.PROGRAM dtypes.void [128, 133, 134] ProgramInfo(global_size=(8, 1, 1), local_size=(8, 128, 1), params=(%2, %38, %42), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
136 Ops.SINK dtypes.void [88, 135]

