# tolk D89 D563 D735 golden=fa6a74756aa82ec1e6a147988dc58dab
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CONST dtypes.weakint [] 0
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.INDEX dtypes.f32 [5, 7]
9 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
10 Ops.CMPEQ dtypes.bool [4, 7]
11 Ops.CAST dtypes.i32 [0] dtypes.i32
12 Ops.WHERE dtypes.i32 [10, 11, 7]
13 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
14 Ops.INDEX dtypes.f32 [13, 4]
15 Ops.CONST dtypes.weakint [] 64
16 Ops.PARAM dtypes.f32 [15] ParamArg(slot=0, dtype=dtypes.f32)
17 Ops.INDEX dtypes.f32 [16, 4]
18 Ops.LOAD dtypes.f32 [17]
19 Ops.ADD dtypes.i32 [4, 3]
20 Ops.INDEX dtypes.f32 [16, 19]
21 Ops.LOAD dtypes.f32 [20]
22 Ops.CMPLT dtypes.bool [18, 21]
23 Ops.WHERE dtypes.f32 [22, 21, 18]
24 Ops.CONST dtypes.weakint [] 32
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.ADD dtypes.i32 [4, 25]
27 Ops.INDEX dtypes.f32 [16, 26]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.CMPLT dtypes.bool [23, 28]
30 Ops.WHERE dtypes.f32 [29, 28, 23]
31 Ops.CONST dtypes.weakint [] 48
32 Ops.CAST dtypes.i32 [31] dtypes.i32
33 Ops.ADD dtypes.i32 [4, 32]
34 Ops.INDEX dtypes.f32 [16, 33]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.CMPLT dtypes.bool [30, 35]
37 Ops.WHERE dtypes.f32 [36, 35, 30]
38 Ops.STORE dtypes.void [14, 37]
39 Ops.BARRIER dtypes.void [38]
40 Ops.AFTER dtypes.i32 [12, 4, 39]
41 Ops.RANGE dtypes.i32 [40] (AxisType.LOOP, 102)
42 Ops.AFTER dtypes.f32 [9, 41]
43 Ops.INDEX dtypes.f32 [42, 7]
44 Ops.CONST dtypes.weakfloat [] -inf
45 Ops.CAST dtypes.f32 [44] dtypes.f32
46 Ops.STORE dtypes.void [43, 45]
47 Ops.AFTER dtypes.i32 [3, 41]
48 Ops.AFTER dtypes.i32 [47, 41]
49 Ops.RANGE dtypes.i32 [48] (AxisType.WEAK, 101)
50 Ops.AFTER dtypes.f32 [9, 46, 49]
51 Ops.INDEX dtypes.f32 [50, 7]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.AFTER dtypes.f32 [13, 39]
54 Ops.INDEX dtypes.f32 [53, 49]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.CMPLT dtypes.bool [52, 55]
57 Ops.WHERE dtypes.f32 [56, 55, 52]
58 Ops.STORE dtypes.void [51, 57]
59 Ops.END dtypes.void [58, 49]
60 Ops.AFTER dtypes.f32 [9, 59]
61 Ops.INDEX dtypes.f32 [60, 7]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.STORE dtypes.void [8, 62]
64 Ops.END dtypes.void [63, 41]
65 Ops.SINK dtypes.void [64] KernelInfo(name="max_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
66 Ops.SINK dtypes.void [64] KernelInfo(name="max_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=640, lds=1408, mem=260), optimized=True)
67 Ops.LINEAR dtypes.void [15, 16, 0, 1, 9, 2, 13, 3, 4, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 31, 32, 33, 34, 35, 5, 6, 7, 8, 10, 11, 12, 14, 22, 23, 29, 30, 36, 37, 38, 39, 40, 44, 45, 53, 41, 42, 43, 47, 48, 46, 49, 50, 51, 52, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 66]
68 Ops.SOURCE dtypes.void [] "#define INFINITY (__builtin_inff())\n#define NAN (__builtin_nanf(\"\"))\ntypedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) max_reduce(float* data0_64, float* data1_1) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  float val0 = (*(data0_64+lidx0));\n  float val1 = (*(data0_64+(lidx0+16)));\n  float val2 = (*(data0_64+(lidx0+32)));\n  float val3 = (*(data0_64+(lidx0+48)));\n  int alu0 = ((lidx0==0)?1:0);\n  float alu1 = ((val0<val1)?val1:val0);\n  float alu2 = ((alu1<val2)?val2:alu1);\n  float alu3 = ((alu2<val3)?val3:alu2);\n  *(buf1+lidx0) = alu3;\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  for (int Lidx102 = 0; Lidx102 < alu0; Lidx102++) {\n    *(buf0+0) = ((float)(-INFINITY));\n    for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n      float val4 = (*(buf0+0));\n      float val5 = (*(buf1+Lidx101));\n      float alu7 = ((val4<val5)?val5:val4);\n      *(buf0+0) = alu7;\n    }\n    *(data1_1+0) = (*(buf0+0));\n  }\n}"
69 Ops.PROGRAM dtypes.void [66, 67, 68] ProgramInfo(local_size=(16, 1, 1), params=(%16, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
70 Ops.SINK dtypes.void [65, 69]

