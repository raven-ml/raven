# tolk D25 D89 D735 golden=9bb3862fc3663d9606fee4d3f273225c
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
95 Ops.STORE dtypes.void [4, 91]
96 Ops.SINK dtypes.void [95] KernelInfo(name="dot_product", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=512, lds=2176, mem=1028), optimized=True)
97 Ops.IF dtypes.void [92, 4]
98 Ops.ENDIF dtypes.void [97]
99 Ops.LINEAR dtypes.void [19, 20, 26, 0, 1, 5, 10, 16, 11, 17, 21, 22, 23, 24, 25, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 2, 3, 6, 7, 8, 18, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 9, 12, 13, 14, 15, 84, 85, 86, 87, 88, 89, 90, 91, 4, 92, 97, 95, 98, 96]
100 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) dot_product(float* data0_128, float* data1_128, float* data2_1) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int alu0 = (lidx0+112);\n  float val0 = (*(data0_128+alu0));\n  float val1 = (*(data1_128+alu0));\n  int alu1 = (lidx0+96);\n  float val2 = (*(data0_128+alu1));\n  float val3 = (*(data1_128+alu1));\n  int alu2 = (lidx0+80);\n  float val4 = (*(data0_128+alu2));\n  float val5 = (*(data1_128+alu2));\n  int alu3 = (lidx0+64);\n  float val6 = (*(data0_128+alu3));\n  float val7 = (*(data1_128+alu3));\n  int alu4 = (lidx0+48);\n  float val8 = (*(data0_128+alu4));\n  float val9 = (*(data1_128+alu4));\n  int alu5 = (lidx0+32);\n  float val10 = (*(data0_128+alu5));\n  float val11 = (*(data1_128+alu5));\n  int alu6 = (lidx0+16);\n  float val12 = (*(data0_128+alu6));\n  float val13 = (*(data1_128+alu6));\n  float val14 = (*(data0_128+lidx0));\n  float val15 = (*(data1_128+lidx0));\n  *(buf1+lidx0) = __builtin_fmaf(val0,val1,__builtin_fmaf(val2,val3,__builtin_fmaf(val4,val5,__builtin_fmaf(val6,val7,__builtin_fmaf(val8,val9,__builtin_fmaf(val10,val11,__builtin_fmaf(val12,val13,(val14*val15))))))));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n    float val16 = (*(buf1+Lidx101));\n    *(buf0+0) = ((*(buf0+0))+val16);\n  }\n  if ((lidx0==0)) {\n    *(data2_1+0) = (*(buf0+0));\n  }\n}"
101 Ops.PROGRAM dtypes.void [96, 99, 100] ProgramInfo(local_size=(16, 1, 1), params=(%20, %26, %1), globals=(0, 1, 2), outs=(2,), ins=(0, 1), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
102 Ops.SINK dtypes.void [94, 101]

