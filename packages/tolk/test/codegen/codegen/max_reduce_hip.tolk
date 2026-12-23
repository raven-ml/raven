# tolk D89 D735 golden=fa6a74756aa82ec1e6a147988dc58dab
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] -inf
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
19 Ops.CONST dtypes.weakint [] 64
20 Ops.PARAM dtypes.f32 [19] ParamArg(slot=0, dtype=dtypes.f32)
21 Ops.INDEX dtypes.f32 [20, 17]
22 Ops.LOAD dtypes.f32 [21]
23 Ops.ADD dtypes.i32 [17, 11]
24 Ops.INDEX dtypes.f32 [20, 23]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.CMPLT dtypes.bool [22, 25]
27 Ops.WHERE dtypes.f32 [26, 25, 22]
28 Ops.CONST dtypes.weakint [] 32
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.ADD dtypes.i32 [17, 29]
31 Ops.INDEX dtypes.f32 [20, 30]
32 Ops.LOAD dtypes.f32 [31]
33 Ops.CMPLT dtypes.bool [27, 32]
34 Ops.WHERE dtypes.f32 [33, 32, 27]
35 Ops.CONST dtypes.weakint [] 48
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.ADD dtypes.i32 [17, 36]
38 Ops.INDEX dtypes.f32 [20, 37]
39 Ops.LOAD dtypes.f32 [38]
40 Ops.CMPLT dtypes.bool [34, 39]
41 Ops.WHERE dtypes.f32 [40, 39, 34]
42 Ops.STORE dtypes.void [18, 41]
43 Ops.BARRIER dtypes.void [42]
44 Ops.AFTER dtypes.f32 [16, 43]
45 Ops.INDEX dtypes.f32 [44, 12]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.CMPLT dtypes.bool [15, 46]
48 Ops.WHERE dtypes.f32 [47, 46, 15]
49 Ops.STORE dtypes.void [14, 48]
50 Ops.END dtypes.void [49, 12]
51 Ops.AFTER dtypes.f32 [5, 50]
52 Ops.INDEX dtypes.f32 [51, 3]
53 Ops.LOAD dtypes.f32 [52]
54 Ops.CMPEQ dtypes.bool [17, 3]
55 Ops.STORE dtypes.void [4, 53, 54]
56 Ops.SINK dtypes.void [55] KernelInfo(name="max_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
57 Ops.STORE dtypes.void [4, 53]
58 Ops.SINK dtypes.void [57] KernelInfo(name="max_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=624, lds=1408, mem=260), optimized=True)
59 Ops.IF dtypes.void [54, 4]
60 Ops.ENDIF dtypes.void [59]
61 Ops.LINEAR dtypes.void [19, 20, 0, 1, 5, 10, 16, 11, 17, 21, 22, 23, 24, 25, 28, 29, 30, 31, 32, 35, 36, 37, 38, 39, 2, 3, 6, 7, 8, 18, 26, 27, 33, 34, 40, 41, 42, 43, 44, 9, 12, 13, 14, 15, 45, 46, 47, 48, 49, 50, 51, 52, 53, 4, 54, 59, 57, 60, 58]
62 Ops.SOURCE dtypes.void [] "#define INFINITY (__builtin_inff())\n#define NAN (__builtin_nanf(\"\"))\ntypedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) max_reduce(float* data0_64, float* data1_1) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  float val0 = (*(data0_64+lidx0));\n  float val1 = (*(data0_64+(lidx0+16)));\n  float val2 = (*(data0_64+(lidx0+32)));\n  float val3 = (*(data0_64+(lidx0+48)));\n  float alu0 = ((val0<val1)?val1:val0);\n  float alu1 = ((alu0<val2)?val2:alu0);\n  float alu2 = ((alu1<val3)?val3:alu1);\n  *(buf1+lidx0) = alu2;\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = ((float)(-INFINITY));\n  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n    float val4 = (*(buf0+0));\n    float val5 = (*(buf1+Lidx101));\n    float alu6 = ((val4<val5)?val5:val4);\n    *(buf0+0) = alu6;\n  }\n  if ((lidx0==0)) {\n    *(data1_1+0) = (*(buf0+0));\n  }\n}"
63 Ops.PROGRAM dtypes.void [58, 61, 62] ProgramInfo(local_size=(16, 1, 1), params=(%20, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
64 Ops.SINK dtypes.void [56, 63]

