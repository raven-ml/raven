# tolk D563 golden=aa022411cb51d3ae23910212b027edb1
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "lidx0"
4 Ops.AFTER dtypes.f32 [1, 3]
5 Ops.SPECIAL dtypes.i32 [2] "gidx0"
6 Ops.INDEX dtypes.f32 [4, 5]
7 Ops.CONST dtypes.weakint [] 1
8 Ops.BUFFER dtypes.f32 [7] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
9 Ops.CONST dtypes.weakint [] 0
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.CMPEQ dtypes.bool [3, 10]
12 Ops.CONST dtypes.weakint [] 2
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.SPECIAL dtypes.i32 [13] "lidx1"
15 Ops.CMPEQ dtypes.bool [14, 10]
16 Ops.AND dtypes.bool [11, 15]
17 Ops.CAST dtypes.i32 [7] dtypes.i32
18 Ops.WHERE dtypes.i32 [16, 17, 10]
19 Ops.CONST dtypes.weakint [] 8
20 Ops.BUFFER dtypes.f32 [19] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
21 Ops.SHL dtypes.i32 [3, 17]
22 Ops.ADD dtypes.i32 [21, 14]
23 Ops.INDEX dtypes.f32 [20, 22]
24 Ops.CONST dtypes.weakint [] 32
25 Ops.PARAM dtypes.f32 [24] ParamArg(slot=1, dtype=dtypes.f32)
26 Ops.CONST dtypes.weakint [] 3
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.SHL dtypes.i32 [5, 27]
29 Ops.ADD dtypes.i32 [22, 28]
30 Ops.INDEX dtypes.f32 [25, 29]
31 Ops.LOAD dtypes.f32 [30]
32 Ops.CAST dtypes.f32 [14] dtypes.f32
33 Ops.MUL dtypes.f32 [31, 32]
34 Ops.STORE dtypes.void [23, 33]
35 Ops.BARRIER dtypes.void [34]
36 Ops.AFTER dtypes.i32 [18, 5, 3, 14, 35]
37 Ops.RANGE dtypes.i32 [36] (AxisType.LOOP, 102)
38 Ops.AFTER dtypes.f32 [8, 5, 37]
39 Ops.INDEX dtypes.f32 [38, 10]
40 Ops.CONST dtypes.weakfloat [] 0.0
41 Ops.CAST dtypes.f32 [40] dtypes.f32
42 Ops.STORE dtypes.void [39, 41]
43 Ops.AFTER dtypes.i32 [2, 37]
44 Ops.AFTER dtypes.i32 [43, 37]
45 Ops.RANGE dtypes.i32 [44] (AxisType.WEAK, 101, 0)
46 Ops.AFTER dtypes.i32 [13, 37]
47 Ops.AFTER dtypes.i32 [46, 45]
48 Ops.RANGE dtypes.i32 [47] (AxisType.WEAK, 101, 1)
49 Ops.AFTER dtypes.f32 [8, 42, 45, 48]
50 Ops.INDEX dtypes.f32 [49, 10]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.AFTER dtypes.f32 [20, 35]
53 Ops.SHL dtypes.i32 [45, 17]
54 Ops.ADD dtypes.i32 [53, 48]
55 Ops.INDEX dtypes.f32 [52, 54]
56 Ops.LOAD dtypes.f32 [55]
57 Ops.ADD dtypes.f32 [51, 56]
58 Ops.STORE dtypes.void [50, 57]
59 Ops.END dtypes.void [58, 48]
60 Ops.END dtypes.void [59, 45]
61 Ops.AFTER dtypes.f32 [8, 60]
62 Ops.INDEX dtypes.f32 [61, 10]
63 Ops.LOAD dtypes.f32 [62]
64 Ops.STORE dtypes.void [6, 63]
65 Ops.END dtypes.void [64, 37]
66 Ops.SINK dtypes.void [65] KernelInfo(name="r_4_4_2", optimized=True)
67 Ops.IF dtypes.void [16]
68 Ops.ENDIF dtypes.void [67]
69 Ops.SINK dtypes.void [68] KernelInfo(name="r_4_4_2", estimates=Estimates(ops=384, lds=1408, mem=144), optimized=True)
70 Ops.AFTER dtypes.i32 [10, 67]
71 Ops.AFTER dtypes.f32 [8, 5, 70]
72 Ops.INDEX dtypes.f32 [71, 10]
73 Ops.AFTER dtypes.i32 [2, 70]
74 Ops.AFTER dtypes.i32 [73, 70]
75 Ops.AFTER dtypes.i32 [13, 70]
76 Ops.STORE dtypes.void [72, 41]
77 Ops.RANGE dtypes.i32 [74] (AxisType.WEAK, 101, 0)
78 Ops.AFTER dtypes.i32 [75, 77]
79 Ops.SHL dtypes.i32 [77, 17]
80 Ops.RANGE dtypes.i32 [78] (AxisType.WEAK, 101, 1)
81 Ops.AFTER dtypes.f32 [8, 76, 77, 80]
82 Ops.INDEX dtypes.f32 [81, 10]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.ADD dtypes.i32 [79, 80]
85 Ops.INDEX dtypes.f32 [52, 84]
86 Ops.LOAD dtypes.f32 [85]
87 Ops.ADD dtypes.f32 [83, 86]
88 Ops.STORE dtypes.void [82, 87]
89 Ops.END dtypes.void [88, 80]
90 Ops.END dtypes.void [89, 77]
91 Ops.AFTER dtypes.f32 [8, 90]
92 Ops.INDEX dtypes.f32 [91, 10]
93 Ops.LOAD dtypes.f32 [92]
94 Ops.STORE dtypes.void [6, 93]
95 Ops.LINEAR dtypes.void [0, 1, 24, 25, 7, 8, 19, 20, 2, 3, 5, 12, 13, 14, 17, 21, 22, 26, 27, 28, 29, 30, 31, 4, 6, 9, 10, 11, 15, 16, 23, 32, 33, 34, 35, 40, 41, 52, 9, 10, 67, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 68, 69]
96 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 8))) r_4_4_2(float* data0_4, float* data1_32) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[8];\n  int lidx0 = __ockl_get_local_id(0); /* 4 */\n  int gidx0 = __ockl_get_group_id(0); /* 4 */\n  int lidx1 = __ockl_get_local_id(1); /* 2 */\n  int alu0 = ((lidx0<<1)+lidx1);\n  float val0 = (*(data1_32+(alu0+(gidx0<<3))));\n  *(buf1+alu0) = (val0*((float)(lidx1)));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  if (((lidx0==0)&(lidx1==0))) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx101_0 = 0; Lidx101_0 < 4; Lidx101_0++) {\n      for (int Lidx101_1 = 0; Lidx101_1 < 2; Lidx101_1++) {\n        float val1 = (*(buf1+((Lidx101_0<<1)+Lidx101_1)));\n        *(buf0+0) = ((*(buf0+0))+val1);\n      }\n    }\n    *(data0_4+gidx0) = (*(buf0+0));\n  }\n}"
97 Ops.PROGRAM dtypes.void [69, 95, 96] ProgramInfo(global_size=(4, 1, 1), local_size=(4, 2, 1), params=(%1, %25), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
98 Ops.SINK dtypes.void [66, 97]

