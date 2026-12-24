# tolk D89 D563 D735 golden=d7c6ab99762a324c108ffff2c78eee2d
0 Ops.CONST dtypes.weakint [] 8
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CAST dtypes.i32 [0] dtypes.i32
7 Ops.RANGE dtypes.i32 [6] (AxisType.LOOP, 0)
8 Ops.INDEX dtypes.f32 [5, 7]
9 Ops.CONST dtypes.weakint [] 1
10 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
11 Ops.CONST dtypes.weakint [] 0
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.CMPEQ dtypes.bool [4, 12]
14 Ops.CAST dtypes.i32 [9] dtypes.i32
15 Ops.WHERE dtypes.i32 [13, 14, 12]
16 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
17 Ops.INDEX dtypes.f32 [16, 4]
18 Ops.CONST dtypes.weakint [] 256
19 Ops.PARAM dtypes.f32 [18] ParamArg(slot=0, dtype=dtypes.f32)
20 Ops.CONST dtypes.weakint [] 5
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.SHL dtypes.i32 [7, 21]
23 Ops.ADD dtypes.i32 [22, 4]
24 Ops.INDEX dtypes.f32 [19, 23]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.ADD dtypes.i32 [23, 3]
27 Ops.INDEX dtypes.f32 [19, 26]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.ADD dtypes.f32 [25, 28]
30 Ops.STORE dtypes.void [17, 29]
31 Ops.BARRIER dtypes.void [30]
32 Ops.AFTER dtypes.i32 [15, 7, 4, 31]
33 Ops.AFTER dtypes.i32 [32, 7]
34 Ops.RANGE dtypes.i32 [33] (AxisType.LOOP, 103)
35 Ops.AFTER dtypes.f32 [10, 7, 34]
36 Ops.INDEX dtypes.f32 [35, 12]
37 Ops.CONST dtypes.weakfloat [] 0.0
38 Ops.CAST dtypes.f32 [37] dtypes.f32
39 Ops.STORE dtypes.void [36, 38]
40 Ops.AFTER dtypes.i32 [3, 34]
41 Ops.AFTER dtypes.i32 [40, 34]
42 Ops.RANGE dtypes.i32 [41] (AxisType.WEAK, 102)
43 Ops.AFTER dtypes.f32 [10, 39, 42]
44 Ops.INDEX dtypes.f32 [43, 12]
45 Ops.LOAD dtypes.f32 [44]
46 Ops.AFTER dtypes.f32 [16, 31]
47 Ops.INDEX dtypes.f32 [46, 42]
48 Ops.LOAD dtypes.f32 [47]
49 Ops.ADD dtypes.f32 [45, 48]
50 Ops.STORE dtypes.void [44, 49]
51 Ops.END dtypes.void [50, 42]
52 Ops.AFTER dtypes.f32 [10, 51]
53 Ops.INDEX dtypes.f32 [52, 12]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.STORE dtypes.void [8, 54]
56 Ops.END dtypes.void [55, 34]
57 Ops.BARRIER dtypes.void [56]
58 Ops.END dtypes.void [57, 7]
59 Ops.SINK dtypes.void [58] KernelInfo(name="reduce_rows", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), optimized=True)
60 Ops.IF dtypes.void [13]
61 Ops.ENDIF dtypes.void [60]
62 Ops.BARRIER dtypes.void [61]
63 Ops.END dtypes.void [62, 7]
64 Ops.SINK dtypes.void [63] KernelInfo(name="reduce_rows", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=2192, lds=10240, mem=1056), optimized=True)
65 Ops.AFTER dtypes.i32 [12, 60]
66 Ops.AFTER dtypes.f32 [10, 7, 65]
67 Ops.INDEX dtypes.f32 [66, 12]
68 Ops.AFTER dtypes.i32 [3, 65]
69 Ops.AFTER dtypes.i32 [68, 65]
70 Ops.STORE dtypes.void [67, 38]
71 Ops.RANGE dtypes.i32 [69] (AxisType.WEAK, 102)
72 Ops.AFTER dtypes.f32 [10, 70, 71]
73 Ops.INDEX dtypes.f32 [72, 12]
74 Ops.LOAD dtypes.f32 [73]
75 Ops.INDEX dtypes.f32 [46, 71]
76 Ops.LOAD dtypes.f32 [75]
77 Ops.ADD dtypes.f32 [74, 76]
78 Ops.STORE dtypes.void [73, 77]
79 Ops.END dtypes.void [78, 71]
80 Ops.AFTER dtypes.f32 [10, 79]
81 Ops.INDEX dtypes.f32 [80, 12]
82 Ops.LOAD dtypes.f32 [81]
83 Ops.STORE dtypes.void [8, 82]
84 Ops.LINEAR dtypes.void [18, 19, 0, 1, 9, 10, 2, 16, 3, 4, 5, 6, 11, 12, 13, 17, 20, 21, 37, 38, 7, 22, 23, 24, 25, 26, 27, 28, 8, 29, 30, 31, 46, 11, 12, 60, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 61, 62, 63, 64]
85 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) reduce_rows(float* data0_256, float* data1_8) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  for (int Lidx0 = 0; Lidx0 < 8; Lidx0++) {\n    int alu0 = ((Lidx0<<5)+lidx0);\n    float val0 = (*(data0_256+alu0));\n    float val1 = (*(data0_256+(alu0+16)));\n    *(buf1+lidx0) = (val0+val1);\n    __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n    if ((lidx0==0)) {\n      *(buf0+0) = 0.0f;\n      for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n        float val2 = (*(buf1+Lidx102));\n        *(buf0+0) = ((*(buf0+0))+val2);\n      }\n      *(data1_8+Lidx0) = (*(buf0+0));\n    }\n    __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  }\n}"
86 Ops.PROGRAM dtypes.void [64, 84, 85] ProgramInfo(local_size=(16, 1, 1), params=(%19, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
87 Ops.SINK dtypes.void [59, 86]

