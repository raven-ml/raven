# tolk D25 D89 golden=f06b2001bb70451725e4a1d418d133a2
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=4, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.STACK dtypes.void []
7 Ops.INDEX dtypes.f32 [5, 3]
8 Ops.CONST dtypes.weakfloat [] 0.0
9 Ops.CAST dtypes.f32 [8] dtypes.f32
10 Ops.STORE dtypes.void [7, 9]
11 Ops.CONST dtypes.weakint [] 16
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.REG)
14 Ops.SPECIAL dtypes.i32 [12] "lidx0"
15 Ops.AFTER dtypes.f32 [13, 14]
16 Ops.INDEX dtypes.f32 [15, 3]
17 Ops.STORE dtypes.void [16, 9]
18 Ops.CONST dtypes.weakint [] 8
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.RANGE dtypes.i32 [19] (AxisType.WEAK, 0)
21 Ops.AFTER dtypes.f32 [13, 17, 20]
22 Ops.INDEX dtypes.f32 [21, 3]
23 Ops.LOAD dtypes.f32 [22]
24 Ops.CONST dtypes.weakint [] 128
25 Ops.PARAM dtypes.f32 [24] ParamArg(slot=0, dtype=dtypes.f32)
26 Ops.CONST dtypes.weakint [] 4
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.SHL dtypes.i32 [20, 27]
29 Ops.ADD dtypes.i32 [28, 14]
30 Ops.INDEX dtypes.f32 [25, 29]
31 Ops.LOAD dtypes.f32 [30]
32 Ops.ADD dtypes.f32 [23, 31]
33 Ops.STORE dtypes.void [22, 32]
34 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=6, dtype=dtypes.f32, addrspace=AddrSpace.REG)
35 Ops.AFTER dtypes.f32 [34, 14]
36 Ops.INDEX dtypes.f32 [35, 3]
37 Ops.STORE dtypes.void [36, 9]
38 Ops.AFTER dtypes.f32 [34, 37, 20]
39 Ops.INDEX dtypes.f32 [38, 3]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.MULACC dtypes.f32 [31, 31, 40]
42 Ops.STORE dtypes.void [39, 41]
43 Ops.AFTER dtypes.void [6, 33, 42]
44 Ops.END dtypes.void [43, 20]
45 Ops.AFTER dtypes.i32 [12, 44]
46 Ops.RANGE dtypes.i32 [45] (AxisType.WEAK, 101)
47 Ops.AFTER dtypes.f32 [5, 10, 46]
48 Ops.INDEX dtypes.f32 [47, 3]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.BUFFER dtypes.f32 [11] ParamArg(slot=8, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
51 Ops.INDEX dtypes.f32 [50, 14]
52 Ops.AFTER dtypes.f32 [13, 44]
53 Ops.INDEX dtypes.f32 [52, 3]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.STORE dtypes.void [51, 54]
56 Ops.BARRIER dtypes.void [55]
57 Ops.AFTER dtypes.f32 [50, 56]
58 Ops.INDEX dtypes.f32 [57, 46]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.ADD dtypes.f32 [49, 59]
61 Ops.STORE dtypes.void [48, 60]
62 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=9, dtype=dtypes.f32, addrspace=AddrSpace.REG)
63 Ops.INDEX dtypes.f32 [62, 3]
64 Ops.STORE dtypes.void [63, 9]
65 Ops.AFTER dtypes.f32 [62, 64, 46]
66 Ops.INDEX dtypes.f32 [65, 3]
67 Ops.LOAD dtypes.f32 [66]
68 Ops.BUFFER dtypes.f32 [11] ParamArg(slot=11, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
69 Ops.INDEX dtypes.f32 [68, 14]
70 Ops.AFTER dtypes.f32 [34, 44]
71 Ops.INDEX dtypes.f32 [70, 3]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.STORE dtypes.void [69, 72]
74 Ops.BARRIER dtypes.void [73]
75 Ops.AFTER dtypes.f32 [68, 74]
76 Ops.INDEX dtypes.f32 [75, 46]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.ADD dtypes.f32 [67, 77]
79 Ops.STORE dtypes.void [66, 78]
80 Ops.AFTER dtypes.void [6, 61, 79]
81 Ops.END dtypes.void [80, 46]
82 Ops.AFTER dtypes.f32 [5, 81]
83 Ops.INDEX dtypes.f32 [82, 3]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.CMPEQ dtypes.bool [14, 3]
86 Ops.STORE dtypes.void [4, 84, 85]
87 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
88 Ops.INDEX dtypes.f32 [87, 3]
89 Ops.AFTER dtypes.f32 [62, 81]
90 Ops.INDEX dtypes.f32 [89, 3]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.STORE dtypes.void [88, 91, 85]
93 Ops.SINK dtypes.void [86, 92] KernelInfo(name="parallel_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)),), optimized=True)
94 Ops.STORE dtypes.void [4, 84]
95 Ops.STORE dtypes.void [88, 91]
96 Ops.SINK dtypes.void [94, 95] KernelInfo(name="parallel_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)),), estimates=Estimates(ops=912, lds=2816, mem=520), optimized=True)
97 Ops.IF dtypes.void [85, 4]
98 Ops.ENDIF dtypes.void [97]
99 Ops.IF dtypes.void [85, 88]
100 Ops.ENDIF dtypes.void [99]
101 Ops.LINEAR dtypes.void [24, 25, 0, 1, 87, 5, 13, 34, 62, 11, 50, 68, 2, 3, 6, 8, 9, 12, 14, 15, 16, 18, 19, 26, 27, 35, 36, 17, 37, 20, 21, 22, 23, 28, 29, 30, 31, 38, 39, 40, 32, 41, 33, 42, 43, 44, 52, 53, 54, 70, 71, 72, 7, 45, 51, 55, 56, 57, 63, 69, 73, 74, 75, 10, 64, 46, 47, 48, 49, 58, 59, 65, 66, 67, 76, 77, 60, 78, 61, 79, 80, 81, 82, 83, 84, 89, 90, 91, 4, 85, 88, 97, 94, 98, 99, 95, 100, 96]
102 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) parallel_reduce(float* data0_128, float* data1_1, float* data2_1) {\n  float buf0[1];\n  float buf1[1];\n  float buf2[1];\n  float buf3[1];\n  __attribute__((shared, aligned(16)))float buf4[16];\n  __attribute__((shared, aligned(16)))float buf5[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  *(buf1+0) = 0.0f;\n  *(buf2+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 8; Lidx0++) {\n    float val0 = (*(data0_128+((Lidx0<<4)+lidx0)));\n    *(buf1+0) = ((*(buf1+0))+val0);\n    *(buf2+0) = __builtin_fmaf(val0,val0,(*(buf2+0)));\n  }\n  *(buf4+lidx0) = (*(buf1+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf5+lidx0) = (*(buf2+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  *(buf3+0) = 0.0f;\n  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n    float val1 = (*(buf4+Lidx101));\n    float val2 = (*(buf5+Lidx101));\n    *(buf0+0) = ((*(buf0+0))+val1);\n    *(buf3+0) = ((*(buf3+0))+val2);\n  }\n  bool alu14 = (lidx0==0);\n  if (alu14) {\n    *(data1_1+0) = (*(buf0+0));\n  }\n  if (alu14) {\n    *(data2_1+0) = (*(buf3+0));\n  }\n}"
103 Ops.PROGRAM dtypes.void [96, 101, 102] ProgramInfo(local_size=(16, 1, 1), params=(%25, %1, %87), globals=(0, 1, 2), outs=(1, 2), ins=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
104 Ops.SINK dtypes.void [93, 103]

