# tolk D88 D89 D342 D563 golden=71c3a199991c6c101dd5457cbffaace1
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 2
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CAST dtypes.i32 [0] dtypes.i32
7 Ops.SPECIAL dtypes.i32 [6] "lidx1"
8 Ops.INDEX dtypes.f32 [5, 7]
9 Ops.CONST dtypes.weakfloat [] 0.0
10 Ops.CAST dtypes.f32 [9] dtypes.f32
11 Ops.CONST dtypes.weakint [] 1
12 Ops.BUFFER dtypes.f32 [11] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
13 Ops.CONST dtypes.weakint [] 0
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.CMPEQ dtypes.bool [4, 14]
16 Ops.CAST dtypes.i32 [11] dtypes.i32
17 Ops.WHERE dtypes.i32 [15, 16, 14]
18 Ops.CONST dtypes.weakint [] 8
19 Ops.BUFFER dtypes.f32 [18] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
20 Ops.SHL dtypes.i32 [7, 16]
21 Ops.ADD dtypes.i32 [20, 4]
22 Ops.INDEX dtypes.f32 [19, 21]
23 Ops.CONST dtypes.weakint [] 3
24 Ops.PARAM dtypes.f32 [23] ParamArg(slot=1, dtype=dtypes.f32)
25 Ops.ADD dtypes.i32 [4, 7]
26 Ops.CONST dtypes.weakint [] -1
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.ADD dtypes.i32 [25, 27]
29 Ops.INDEX dtypes.f32 [24, 28]
30 Ops.CMPLT dtypes.bool [14, 25]
31 Ops.CMPLT dtypes.bool [25, 6]
32 Ops.AND dtypes.bool [30, 31]
33 Ops.LOAD dtypes.f32 [29, 10, 32]
34 Ops.PARAM dtypes.f32 [2] ParamArg(slot=2, dtype=dtypes.f32)
35 Ops.INDEX dtypes.f32 [34, 4]
36 Ops.LOAD dtypes.f32 [35]
37 Ops.MUL dtypes.f32 [33, 36]
38 Ops.STORE dtypes.void [22, 37]
39 Ops.BARRIER dtypes.void [38]
40 Ops.AFTER dtypes.i32 [17, 7, 4, 39]
41 Ops.RANGE dtypes.i32 [40] (AxisType.LOOP, 103)
42 Ops.AFTER dtypes.f32 [12, 7, 41]
43 Ops.INDEX dtypes.f32 [42, 14]
44 Ops.STORE dtypes.void [43, 10]
45 Ops.AFTER dtypes.i32 [3, 41]
46 Ops.AFTER dtypes.i32 [45, 41]
47 Ops.RANGE dtypes.i32 [46] (AxisType.WEAK, 102)
48 Ops.AFTER dtypes.f32 [12, 44, 47]
49 Ops.INDEX dtypes.f32 [48, 14]
50 Ops.LOAD dtypes.f32 [49]
51 Ops.AFTER dtypes.f32 [19, 39]
52 Ops.ADD dtypes.i32 [20, 47]
53 Ops.INDEX dtypes.f32 [51, 52]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.ADD dtypes.f32 [50, 54]
56 Ops.STORE dtypes.void [49, 55]
57 Ops.END dtypes.void [56, 47]
58 Ops.AFTER dtypes.f32 [12, 57]
59 Ops.INDEX dtypes.f32 [58, 14]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.CMPLT dtypes.bool [10, 60]
62 Ops.WHERE dtypes.f32 [61, 60, 10]
63 Ops.STORE dtypes.void [8, 62]
64 Ops.END dtypes.void [63, 41]
65 Ops.SINK dtypes.void [64] KernelInfo(name="r_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
66 Ops.SINK dtypes.void [64] KernelInfo(name="r_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=80, lds=192, mem=36), optimized=True)
67 Ops.LINEAR dtypes.void [0, 1, 23, 24, 2, 34, 11, 12, 18, 19, 3, 4, 6, 7, 9, 10, 13, 14, 25, 26, 27, 28, 29, 30, 31, 32, 33, 35, 36, 5, 8, 15, 16, 17, 20, 21, 22, 37, 38, 39, 40, 51, 41, 42, 43, 45, 46, 44, 47, 48, 49, 50, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 66]
68 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 8))) r_2_4(float* data0_4, float* data1_3, float* data2_2) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[8];\n  int lidx0 = __ockl_get_local_id(0); /* 2 */\n  int lidx1 = __ockl_get_local_id(1); /* 4 */\n  int alu0 = (lidx0+lidx1);\n  float val0 = (((0<alu0)&(alu0<4))?*(data1_3+(alu0+-1)):0.0f);\n  float val1 = (*(data2_2+lidx0));\n  int alu1 = ((lidx0==0)?1:0);\n  int alu2 = (lidx1<<1);\n  *(buf1+(alu2+lidx0)) = (val0*val1);\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  for (int Lidx103 = 0; Lidx103 < alu1; Lidx103++) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx102 = 0; Lidx102 < 2; Lidx102++) {\n      float val2 = (*(buf1+(alu2+Lidx102)));\n      *(buf0+0) = ((*(buf0+0))+val2);\n    }\n    float val3 = (*(buf0+0));\n    float alu8 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val3)?val3:0.0f);\n    *(data0_4+lidx1) = alu8;\n  }\n}"
69 Ops.PROGRAM dtypes.void [66, 67, 68] ProgramInfo(local_size=(2, 4, 1), params=(%1, %24, %34), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
70 Ops.SINK dtypes.void [65, 69]

