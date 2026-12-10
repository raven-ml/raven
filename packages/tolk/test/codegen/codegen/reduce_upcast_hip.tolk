# tolk D88 D89 D342 golden=ac5f7c0cdda8706b80518b1888af838e
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "lidx1"
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakfloat [] 0.0
6 Ops.CAST dtypes.f32 [5] dtypes.f32
7 Ops.CONST dtypes.weakint [] 1
8 Ops.ALLOC dtypes.f32 [7] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
9 Ops.AFTER dtypes.f32 [8, 3]
10 Ops.CONST dtypes.weakint [] 0
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.INDEX dtypes.f32 [9, 11]
13 Ops.STORE dtypes.void [12, 6]
14 Ops.CONST dtypes.weakint [] 2
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.RANGE dtypes.i32 [15] (AxisType.WEAK, 102)
17 Ops.AFTER dtypes.f32 [8, 13, 16]
18 Ops.INDEX dtypes.f32 [17, 11]
19 Ops.LOAD dtypes.f32 [18]
20 Ops.CONST dtypes.weakint [] 8
21 Ops.ALLOC dtypes.f32 [20] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
22 Ops.CAST dtypes.i32 [7] dtypes.i32
23 Ops.SHL dtypes.i32 [3, 22]
24 Ops.SPECIAL dtypes.i32 [15] "lidx0"
25 Ops.ADD dtypes.i32 [23, 24]
26 Ops.INDEX dtypes.f32 [21, 25]
27 Ops.CONST dtypes.weakint [] 3
28 Ops.PARAM dtypes.f32 [27] ParamArg(slot=1, dtype=dtypes.f32)
29 Ops.ADD dtypes.i32 [24, 3]
30 Ops.CONST dtypes.weakint [] -1
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.ADD dtypes.i32 [29, 31]
33 Ops.INDEX dtypes.f32 [28, 32]
34 Ops.CMPLT dtypes.bool [11, 29]
35 Ops.CMPLT dtypes.bool [29, 2]
36 Ops.AND dtypes.bool [34, 35]
37 Ops.LOAD dtypes.f32 [33, 6, 36]
38 Ops.PARAM dtypes.f32 [14] ParamArg(slot=2, dtype=dtypes.f32)
39 Ops.INDEX dtypes.f32 [38, 24]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.MUL dtypes.f32 [37, 40]
42 Ops.STORE dtypes.void [26, 41]
43 Ops.BARRIER dtypes.void [42]
44 Ops.AFTER dtypes.f32 [21, 43]
45 Ops.ADD dtypes.i32 [23, 16]
46 Ops.INDEX dtypes.f32 [44, 45]
47 Ops.LOAD dtypes.f32 [46]
48 Ops.ADD dtypes.f32 [19, 47]
49 Ops.STORE dtypes.void [18, 48]
50 Ops.END dtypes.void [49, 16]
51 Ops.AFTER dtypes.f32 [8, 50]
52 Ops.INDEX dtypes.f32 [51, 11]
53 Ops.LOAD dtypes.f32 [52]
54 Ops.CMPLT dtypes.bool [6, 53]
55 Ops.WHERE dtypes.f32 [54, 53, 6]
56 Ops.CMPEQ dtypes.bool [24, 11]
57 Ops.STORE dtypes.void [4, 55, 56]
58 Ops.SINK dtypes.void [57] KernelInfo(name="r_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
59 Ops.BUFFER dtypes.f32 [7] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
60 Ops.AFTER dtypes.f32 [59, 3]
61 Ops.INDEX dtypes.f32 [60, 11]
62 Ops.STORE dtypes.void [61, 6]
63 Ops.AFTER dtypes.f32 [59, 62, 16]
64 Ops.INDEX dtypes.f32 [63, 11]
65 Ops.LOAD dtypes.f32 [64]
66 Ops.BUFFER dtypes.f32 [20] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
67 Ops.INDEX dtypes.f32 [66, 25]
68 Ops.STORE dtypes.void [67, 41]
69 Ops.BARRIER dtypes.void [68]
70 Ops.AFTER dtypes.f32 [66, 69]
71 Ops.INDEX dtypes.f32 [70, 45]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.ADD dtypes.f32 [65, 72]
74 Ops.STORE dtypes.void [64, 73]
75 Ops.END dtypes.void [74, 16]
76 Ops.AFTER dtypes.f32 [59, 75]
77 Ops.INDEX dtypes.f32 [76, 11]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.CMPLT dtypes.bool [6, 78]
80 Ops.WHERE dtypes.f32 [79, 78, 6]
81 Ops.STORE dtypes.void [4, 80]
82 Ops.SINK dtypes.void [81] KernelInfo(name="r_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=72, lds=192, mem=36), optimized=True)
83 Ops.IF dtypes.void [56, 4]
84 Ops.ENDIF dtypes.void [83]
85 Ops.LINEAR dtypes.void [0, 1, 27, 28, 14, 38, 7, 59, 20, 66, 15, 24, 2, 3, 30, 31, 29, 32, 33, 5, 6, 10, 11, 34, 35, 36, 37, 39, 40, 60, 22, 23, 25, 67, 41, 68, 69, 70, 61, 62, 16, 63, 64, 65, 45, 71, 72, 73, 74, 75, 76, 77, 78, 4, 79, 56, 80, 83, 81, 84, 82]
86 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 8))) r_2_4(float* data0_4, float* data1_3, float* data2_2) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[8];\n  int lidx0 = __ockl_get_local_id(0); /* 2 */\n  int lidx1 = __ockl_get_local_id(1); /* 4 */\n  int alu0 = (lidx0+lidx1);\n  float val0 = (((0<alu0)&(alu0<4))?*(data1_3+(alu0+-1)):0.0f);\n  float val1 = (*(data2_2+lidx0));\n  int alu1 = (lidx1<<1);\n  *(buf1+(alu1+lidx0)) = (val0*val1);\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 2; Lidx102++) {\n    float val2 = (*(buf1+(alu1+Lidx102)));\n    *(buf0+0) = ((*(buf0+0))+val2);\n  }\n  float val3 = (*(buf0+0));\n  float alu7 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val3)?val3:0.0f);\n  if ((lidx0==0)) {\n    *(data0_4+lidx1) = alu7;\n  }\n}"
87 Ops.PROGRAM dtypes.void [82, 85, 86] ProgramInfo(local_size=(2, 4, 1), params=(%1, %28, %38), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
88 Ops.SINK dtypes.void [58, 87]

