# tolk D25 D89 golden=481d996db0e31f497d360182e041ed48
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 256
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.SPECIAL dtypes.i32 [4] "lidx1"
10 Ops.ADD dtypes.i32 [8, 9]
11 Ops.SPECIAL dtypes.i32 [7] "gidx1"
12 Ops.CONST dtypes.weakint [] 7
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.SHL dtypes.i32 [11, 13]
15 Ops.SPECIAL dtypes.i32 [4] "lidx0"
16 Ops.SHL dtypes.i32 [15, 4]
17 Ops.ADD dtypes.i32 [14, 16]
18 Ops.ADD dtypes.i32 [10, 17]
19 Ops.INDEX dtypes.f32 [2, 18]
20 Ops.BUFFER dtypes.f32 [6] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
21 Ops.AFTER dtypes.f32 [20, 11, 15, 5, 9]
22 Ops.CONST dtypes.weakint [] 0
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.INDEX dtypes.f32 [21, 23]
25 Ops.CONST dtypes.weakfloat [] 0.0
26 Ops.CAST dtypes.f32 [25] dtypes.f32
27 Ops.STORE dtypes.void [24, 26]
28 Ops.CONST dtypes.weakint [] 1
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.INDEX dtypes.f32 [21, 29]
31 Ops.STORE dtypes.void [30, 26]
32 Ops.RANGE dtypes.i32 [4] (AxisType.WEAK, 0)
33 Ops.AFTER dtypes.f32 [20, 27, 31, 32]
34 Ops.INDEX dtypes.f32 [33, 23]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
37 Ops.SHL dtypes.i32 [32, 7]
38 Ops.ADD dtypes.i32 [17, 37]
39 Ops.SHRINK dtypes.f32 [36, 38, 4]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.CONST dtypes.weakint [] 3
42 Ops.CAST dtypes.i32 [41] dtypes.i32
43 Ops.INDEX dtypes.f32 [40, 42]
44 Ops.PARAM dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32)
45 Ops.CONST dtypes.weakint [] 6
46 Ops.CAST dtypes.i32 [45] dtypes.i32
47 Ops.SHL dtypes.i32 [32, 46]
48 Ops.ADD dtypes.i32 [10, 47]
49 Ops.CONST dtypes.weakint [] 48
50 Ops.CAST dtypes.i32 [49] dtypes.i32
51 Ops.ADD dtypes.i32 [48, 50]
52 Ops.INDEX dtypes.f32 [44, 51]
53 Ops.LOAD dtypes.f32 [52]
54 Ops.INDEX dtypes.f32 [40, 7]
55 Ops.CONST dtypes.weakint [] 32
56 Ops.CAST dtypes.i32 [55] dtypes.i32
57 Ops.ADD dtypes.i32 [48, 56]
58 Ops.INDEX dtypes.f32 [44, 57]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.INDEX dtypes.f32 [40, 29]
61 Ops.CONST dtypes.weakint [] 16
62 Ops.CAST dtypes.i32 [61] dtypes.i32
63 Ops.ADD dtypes.i32 [48, 62]
64 Ops.INDEX dtypes.f32 [44, 63]
65 Ops.LOAD dtypes.f32 [64]
66 Ops.INDEX dtypes.f32 [40, 23]
67 Ops.INDEX dtypes.f32 [44, 48]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.MUL dtypes.f32 [66, 68]
70 Ops.MULACC dtypes.f32 [60, 65, 69]
71 Ops.MULACC dtypes.f32 [54, 59, 70]
72 Ops.MULACC dtypes.f32 [43, 53, 71]
73 Ops.ADD dtypes.f32 [35, 72]
74 Ops.STORE dtypes.void [34, 73]
75 Ops.INDEX dtypes.f32 [33, 29]
76 Ops.LOAD dtypes.f32 [75]
77 Ops.CONST dtypes.weakint [] 64
78 Ops.CAST dtypes.i32 [77] dtypes.i32
79 Ops.ADD dtypes.i32 [38, 78]
80 Ops.SHRINK dtypes.f32 [36, 79, 4]
81 Ops.LOAD dtypes.f32 [80]
82 Ops.INDEX dtypes.f32 [81, 42]
83 Ops.INDEX dtypes.f32 [81, 7]
84 Ops.INDEX dtypes.f32 [81, 29]
85 Ops.INDEX dtypes.f32 [81, 23]
86 Ops.MUL dtypes.f32 [85, 68]
87 Ops.MULACC dtypes.f32 [84, 65, 86]
88 Ops.MULACC dtypes.f32 [83, 59, 87]
89 Ops.MULACC dtypes.f32 [82, 53, 88]
90 Ops.ADD dtypes.f32 [76, 89]
91 Ops.STORE dtypes.void [75, 90]
92 Ops.AFTER dtypes.void [0, 74, 91]
93 Ops.END dtypes.void [92, 32]
94 Ops.AFTER dtypes.f32 [20, 93]
95 Ops.INDEX dtypes.f32 [94, 23]
96 Ops.LOAD dtypes.f32 [95]
97 Ops.STORE dtypes.void [19, 96]
98 Ops.ADD dtypes.i32 [18, 78]
99 Ops.INDEX dtypes.f32 [2, 98]
100 Ops.INDEX dtypes.f32 [94, 29]
101 Ops.LOAD dtypes.f32 [100]
102 Ops.STORE dtypes.void [99, 101]
103 Ops.AFTER dtypes.void [0, 97, 102]
104 Ops.SINK dtypes.void [103] KernelInfo(name="r_2_4_4_4_2_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST))), optimized=True)
105 Ops.SINK dtypes.void [103] KernelInfo(name="r_2_4_4_4_2_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST))), estimates=Estimates(ops=8192, lds=25600, mem=3072), optimized=True)
106 Ops.LINEAR dtypes.void [1, 2, 36, 44, 6, 20, 0, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 28, 29, 30, 41, 42, 45, 46, 49, 50, 55, 56, 61, 62, 77, 78, 27, 31, 32, 33, 34, 35, 37, 38, 39, 40, 47, 48, 51, 52, 53, 57, 58, 59, 63, 64, 65, 67, 68, 75, 76, 79, 80, 81, 43, 54, 60, 66, 69, 70, 71, 72, 73, 82, 83, 84, 85, 86, 87, 88, 89, 90, 74, 91, 92, 93, 94, 95, 96, 100, 101, 18, 19, 98, 99, 97, 102, 103, 105]
107 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) r_2_4_4_4_2_4_4(float* data0_256, float* data1_256, float* data2_256) {\n  float buf0[2];\n  int gidx0 = __ockl_get_group_id(0); /* 4 */\n  int lidx1 = __ockl_get_local_id(1); /* 4 */\n  int alu0 = ((gidx0<<2)+lidx1);\n  int gidx1 = __ockl_get_group_id(1); /* 2 */\n  int lidx0 = __ockl_get_local_id(0); /* 4 */\n  int alu1 = ((gidx1<<7)+(lidx0<<4));\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int alu4 = (alu1+(Lidx0<<2));\n    float4 val0 = (*((float4*)((data1_256+alu4))));\n    int alu5 = (alu0+(Lidx0<<6));\n    float val1 = (*(data2_256+(alu5+48)));\n    float val2 = (*(data2_256+(alu5+32)));\n    float val3 = (*(data2_256+(alu5+16)));\n    float val4 = (*(data2_256+alu5));\n    float4 val5 = (*((float4*)((data1_256+(alu4+64)))));\n    *(buf0+0) = ((*(buf0+0))+__builtin_fmaf(val0.w,val1,__builtin_fmaf(val0.z,val2,__builtin_fmaf(val0.y,val3,(val0.x*val4)))));\n    *(buf0+1) = ((*(buf0+1))+__builtin_fmaf(val5.w,val1,__builtin_fmaf(val5.z,val2,__builtin_fmaf(val5.y,val3,(val5.x*val4)))));\n  }\n  int alu9 = (alu0+alu1);\n  *(data0_256+alu9) = (*(buf0+0));\n  *(data0_256+(alu9+64)) = (*(buf0+1));\n}"
108 Ops.PROGRAM dtypes.void [105, 106, 107] ProgramInfo(global_size=(4, 2, 1), local_size=(4, 4, 1), params=(%2, %36, %44), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
109 Ops.SINK dtypes.void [104, 108]

