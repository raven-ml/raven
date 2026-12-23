# tolk D88 D89 D563 golden=30083dea18e1988ead769214f09927bc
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
97 Ops.SINK dtypes.void [95] KernelInfo(name="r_8_8_128_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(128, AxisType.LOCAL))), estimates=Estimates(ops=2162688, lds=8585728, mem=66560), optimized=True)
98 Ops.LINEAR dtypes.void [1, 2, 32, 35, 36, 17, 18, 25, 26, 3, 4, 33, 34, 6, 7, 8, 9, 10, 11, 12, 13, 37, 38, 39, 40, 41, 42, 44, 45, 46, 0, 5, 14, 15, 16, 19, 20, 21, 22, 23, 24, 27, 28, 29, 30, 31, 43, 47, 48, 49, 50, 51, 52, 65, 86, 87, 53, 54, 55, 57, 59, 60, 56, 58, 61, 62, 63, 64, 66, 67, 68, 69, 73, 74, 70, 71, 75, 76, 72, 77, 78, 79, 80, 81, 82, 88, 89, 83, 84, 90, 91, 85, 92, 93, 94, 95, 97]
99 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float2 __attribute__((ext_vector_type(2)));\nstatic inline __attribute__((device)) float2 make_float2(float x, float y) { return { x, y }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 1024))) r_8_8_128_2(float* data0_128, float* data1_128, float* data2_16384) {\n  float buf0[2];\n  __attribute__((shared, aligned(16)))float buf1[2048];\n  int lidx1 = __ockl_get_local_id(1); /* 128 */\n  float val0 = (*(data1_128+lidx1));\n  int gidx0 = __ockl_get_group_id(0); /* 8 */\n  int lidx0 = __ockl_get_local_id(0); /* 8 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int alu1 = (alu0+(lidx1<<7));\n  float val1 = (*(data2_16384+alu1));\n  float val2 = (*(data2_16384+(alu1+8)));\n  int alu2 = ((lidx1==0)?1:0);\n  int alu3 = (lidx0<<8);\n  *((float2*)((buf1+(alu3+(lidx1<<1))))) = make_float2((val0*val1),(val0*val2));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  for (int Lidx105 = 0; Lidx105 < alu2; Lidx105++) {\n    *(buf0+0) = 0.0f;\n    *(buf0+1) = 0.0f;\n    for (int Lidx104 = 0; Lidx104 < 128; Lidx104++) {\n      float2 val3 = (*((float2*)((buf1+(alu3+(Lidx104<<1))))));\n      *(buf0+0) = ((*(buf0+0))+val3.x);\n      *(buf0+1) = ((*(buf0+1))+val3.y);\n    }\n    float val4 = (*(buf0+0));\n    float val5 = (*(buf0+1));\n    float alu11 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val4)?val4:0.0f);\n    float alu12 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val5)?val5:0.0f);\n    *(data0_128+alu0) = alu11;\n    *(data0_128+(alu0+8)) = alu12;\n  }\n}"
100 Ops.PROGRAM dtypes.void [97, 98, 99] ProgramInfo(global_size=(8, 1, 1), local_size=(8, 128, 1), params=(%2, %32, %36), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
101 Ops.SINK dtypes.void [96, 100]

