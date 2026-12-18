# tolk D89 golden=fa6a74756aa82ec1e6a147988dc58dab
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] -inf
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.STORE dtypes.void [6, 8]
10 Ops.CONST dtypes.weakint [] 16
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
13 Ops.SPECIAL dtypes.i32 [11] "lidx0"
14 Ops.AFTER dtypes.f32 [12, 13]
15 Ops.INDEX dtypes.f32 [14, 3]
16 Ops.STORE dtypes.void [15, 8]
17 Ops.CONST dtypes.weakint [] 4
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.RANGE dtypes.i32 [18] (AxisType.WEAK, 0)
20 Ops.AFTER dtypes.f32 [12, 16, 19]
21 Ops.INDEX dtypes.f32 [20, 3]
22 Ops.LOAD dtypes.f32 [21]
23 Ops.CONST dtypes.weakint [] 64
24 Ops.PARAM dtypes.f32 [23] ParamArg(slot=0, dtype=dtypes.f32)
25 Ops.SHL dtypes.i32 [19, 18]
26 Ops.ADD dtypes.i32 [25, 13]
27 Ops.INDEX dtypes.f32 [24, 26]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.CMPLT dtypes.bool [22, 28]
30 Ops.WHERE dtypes.f32 [29, 28, 22]
31 Ops.STORE dtypes.void [21, 30]
32 Ops.END dtypes.void [31, 19]
33 Ops.AFTER dtypes.i32 [11, 32]
34 Ops.RANGE dtypes.i32 [33] (AxisType.WEAK, 101)
35 Ops.AFTER dtypes.f32 [5, 9, 34]
36 Ops.INDEX dtypes.f32 [35, 3]
37 Ops.LOAD dtypes.f32 [36]
38 Ops.BUFFER dtypes.f32 [10] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
39 Ops.INDEX dtypes.f32 [38, 13]
40 Ops.AFTER dtypes.f32 [12, 32]
41 Ops.INDEX dtypes.f32 [40, 3]
42 Ops.LOAD dtypes.f32 [41]
43 Ops.STORE dtypes.void [39, 42]
44 Ops.BARRIER dtypes.void [43]
45 Ops.AFTER dtypes.f32 [38, 44]
46 Ops.INDEX dtypes.f32 [45, 34]
47 Ops.LOAD dtypes.f32 [46]
48 Ops.CMPLT dtypes.bool [37, 47]
49 Ops.WHERE dtypes.f32 [48, 47, 37]
50 Ops.STORE dtypes.void [36, 49]
51 Ops.END dtypes.void [50, 34]
52 Ops.AFTER dtypes.f32 [5, 51]
53 Ops.INDEX dtypes.f32 [52, 3]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.CMPEQ dtypes.bool [13, 3]
56 Ops.STORE dtypes.void [4, 54, 55]
57 Ops.SINK dtypes.void [56] KernelInfo(name="max_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)),), optimized=True)
58 Ops.STORE dtypes.void [4, 54]
59 Ops.SINK dtypes.void [58] KernelInfo(name="max_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)),), estimates=Estimates(ops=656, lds=1408, mem=260), optimized=True)
60 Ops.IF dtypes.void [55, 4]
61 Ops.ENDIF dtypes.void [60]
62 Ops.LINEAR dtypes.void [23, 24, 0, 1, 5, 12, 10, 38, 2, 3, 7, 8, 11, 13, 14, 15, 17, 18, 16, 19, 20, 21, 22, 25, 26, 27, 28, 29, 30, 31, 32, 40, 41, 42, 6, 33, 39, 43, 44, 45, 9, 34, 35, 36, 37, 46, 47, 48, 49, 50, 51, 52, 53, 54, 4, 55, 60, 58, 61, 59]
63 Ops.SOURCE dtypes.void [] "#define INFINITY (__builtin_inff())\n#define NAN (__builtin_nanf(\"\"))\ntypedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) max_reduce(float* data0_64, float* data1_1) {\n  float buf0[1];\n  float buf1[1];\n  __attribute__((shared, aligned(16)))float buf2[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  *(buf1+0) = ((float)(-INFINITY));\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    float val0 = (*(buf1+0));\n    float val1 = (*(data0_64+((Lidx0<<4)+lidx0)));\n    float alu1 = ((val0<val1)?val1:val0);\n    *(buf1+0) = alu1;\n  }\n  *(buf2+lidx0) = (*(buf1+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = ((float)(-INFINITY));\n  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n    float val2 = (*(buf0+0));\n    float val3 = (*(buf2+Lidx101));\n    float alu7 = ((val2<val3)?val3:val2);\n    *(buf0+0) = alu7;\n  }\n  if ((lidx0==0)) {\n    *(data1_1+0) = (*(buf0+0));\n  }\n}"
64 Ops.PROGRAM dtypes.void [59, 62, 63] ProgramInfo(local_size=(16, 1, 1), params=(%24, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
65 Ops.SINK dtypes.void [57, 64]

