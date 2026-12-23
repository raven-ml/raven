# tolk D89 D735 golden=d7c6ab99762a324c108ffff2c78eee2d
0 Ops.CONST dtypes.weakint [] 8
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.RANGE dtypes.i32 [2] (AxisType.LOOP, 0)
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
7 Ops.AFTER dtypes.f32 [6, 3]
8 Ops.CONST dtypes.weakint [] 0
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.INDEX dtypes.f32 [7, 9]
11 Ops.CONST dtypes.weakfloat [] 0.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.STORE dtypes.void [10, 12]
14 Ops.CONST dtypes.weakint [] 16
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.AFTER dtypes.i32 [15, 3]
17 Ops.RANGE dtypes.i32 [16] (AxisType.WEAK, 102)
18 Ops.AFTER dtypes.f32 [6, 13, 17]
19 Ops.INDEX dtypes.f32 [18, 9]
20 Ops.LOAD dtypes.f32 [19]
21 Ops.BUFFER dtypes.f32 [14] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
22 Ops.SPECIAL dtypes.i32 [15] "lidx0"
23 Ops.INDEX dtypes.f32 [21, 22]
24 Ops.CONST dtypes.weakint [] 256
25 Ops.PARAM dtypes.f32 [24] ParamArg(slot=0, dtype=dtypes.f32)
26 Ops.CONST dtypes.weakint [] 5
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.SHL dtypes.i32 [3, 27]
29 Ops.ADD dtypes.i32 [28, 22]
30 Ops.INDEX dtypes.f32 [25, 29]
31 Ops.LOAD dtypes.f32 [30]
32 Ops.ADD dtypes.i32 [29, 15]
33 Ops.INDEX dtypes.f32 [25, 32]
34 Ops.LOAD dtypes.f32 [33]
35 Ops.ADD dtypes.f32 [31, 34]
36 Ops.STORE dtypes.void [23, 35]
37 Ops.BARRIER dtypes.void [36]
38 Ops.AFTER dtypes.f32 [21, 37]
39 Ops.INDEX dtypes.f32 [38, 17]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.ADD dtypes.f32 [20, 40]
42 Ops.STORE dtypes.void [19, 41]
43 Ops.END dtypes.void [42, 17]
44 Ops.AFTER dtypes.f32 [6, 43]
45 Ops.INDEX dtypes.f32 [44, 9]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.CMPEQ dtypes.bool [22, 9]
48 Ops.STORE dtypes.void [4, 46, 47]
49 Ops.BARRIER dtypes.void [48]
50 Ops.END dtypes.void [49, 3]
51 Ops.SINK dtypes.void [50] KernelInfo(name="reduce_rows", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), optimized=True)
52 Ops.STORE dtypes.void [4, 46]
53 Ops.BARRIER dtypes.void [52]
54 Ops.END dtypes.void [53, 3]
55 Ops.SINK dtypes.void [54] KernelInfo(name="reduce_rows", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=2192, lds=10240, mem=1056), optimized=True)
56 Ops.IF dtypes.void [47, 4]
57 Ops.ENDIF dtypes.void [56]
58 Ops.LINEAR dtypes.void [24, 25, 0, 1, 5, 6, 14, 21, 2, 8, 9, 11, 12, 15, 22, 23, 26, 27, 47, 3, 28, 29, 30, 31, 32, 33, 34, 7, 10, 16, 35, 36, 37, 38, 13, 17, 18, 19, 20, 39, 40, 41, 42, 43, 44, 45, 46, 4, 56, 52, 57, 53, 54, 55]
59 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) reduce_rows(float* data0_256, float* data1_8) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  for (int Lidx0 = 0; Lidx0 < 8; Lidx0++) {\n    int alu0 = ((Lidx0<<5)+lidx0);\n    float val0 = (*(data0_256+alu0));\n    float val1 = (*(data0_256+(alu0+16)));\n    *(buf1+lidx0) = (val0+val1);\n    __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n    *(buf0+0) = 0.0f;\n    for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n      float val2 = (*(buf1+Lidx102));\n      *(buf0+0) = ((*(buf0+0))+val2);\n    }\n    if ((lidx0==0)) {\n      *(data1_8+Lidx0) = (*(buf0+0));\n    }\n    __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  }\n}"
60 Ops.PROGRAM dtypes.void [55, 58, 59] ProgramInfo(local_size=(16, 1, 1), params=(%25, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
61 Ops.SINK dtypes.void [51, 60]

