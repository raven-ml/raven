# tolk D25 D89 golden=9bb3862fc3663d9606fee4d3f273225c
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] 0.0
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.STORE dtypes.void [6, 8]
10 Ops.CONST dtypes.weakint [] 16
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
13 Ops.SPECIAL dtypes.i32 [11] "lidx0"
14 Ops.AFTER dtypes.f32 [12, 13]
15 Ops.INDEX dtypes.f32 [14, 3]
16 Ops.STORE dtypes.void [15, 8]
17 Ops.CONST dtypes.weakint [] 8
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.RANGE dtypes.i32 [18] (AxisType.WEAK, 0)
20 Ops.AFTER dtypes.f32 [12, 16, 19]
21 Ops.INDEX dtypes.f32 [20, 3]
22 Ops.CONST dtypes.weakint [] 128
23 Ops.PARAM dtypes.f32 [22] ParamArg(slot=0, dtype=dtypes.f32)
24 Ops.CONST dtypes.weakint [] 4
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.SHL dtypes.i32 [19, 25]
27 Ops.ADD dtypes.i32 [26, 13]
28 Ops.INDEX dtypes.f32 [23, 27]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.PARAM dtypes.f32 [22] ParamArg(slot=1, dtype=dtypes.f32)
31 Ops.INDEX dtypes.f32 [30, 27]
32 Ops.LOAD dtypes.f32 [31]
33 Ops.LOAD dtypes.f32 [21]
34 Ops.MULACC dtypes.f32 [29, 32, 33]
35 Ops.STORE dtypes.void [21, 34]
36 Ops.END dtypes.void [35, 19]
37 Ops.AFTER dtypes.i32 [11, 36]
38 Ops.RANGE dtypes.i32 [37] (AxisType.WEAK, 101)
39 Ops.AFTER dtypes.f32 [5, 9, 38]
40 Ops.INDEX dtypes.f32 [39, 3]
41 Ops.LOAD dtypes.f32 [40]
42 Ops.BUFFER dtypes.f32 [10] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
43 Ops.INDEX dtypes.f32 [42, 13]
44 Ops.AFTER dtypes.f32 [12, 36]
45 Ops.INDEX dtypes.f32 [44, 3]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.STORE dtypes.void [43, 46]
48 Ops.BARRIER dtypes.void [47]
49 Ops.AFTER dtypes.f32 [42, 48]
50 Ops.INDEX dtypes.f32 [49, 38]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.ADD dtypes.f32 [41, 51]
53 Ops.STORE dtypes.void [40, 52]
54 Ops.END dtypes.void [53, 38]
55 Ops.AFTER dtypes.f32 [5, 54]
56 Ops.INDEX dtypes.f32 [55, 3]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.CMPEQ dtypes.bool [13, 3]
59 Ops.STORE dtypes.void [4, 57, 58]
60 Ops.SINK dtypes.void [59] KernelInfo(name="dot_product", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)),), optimized=True)
61 Ops.STORE dtypes.void [4, 57]
62 Ops.SINK dtypes.void [61] KernelInfo(name="dot_product", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)),), estimates=Estimates(ops=528, lds=2176, mem=1028), optimized=True)
63 Ops.IF dtypes.void [58, 4]
64 Ops.ENDIF dtypes.void [63]
65 Ops.LINEAR dtypes.void [22, 23, 30, 0, 1, 5, 12, 10, 42, 2, 3, 7, 8, 11, 13, 14, 15, 17, 18, 24, 25, 16, 19, 26, 27, 28, 29, 31, 32, 20, 21, 33, 34, 35, 36, 44, 45, 46, 6, 37, 43, 47, 48, 49, 9, 38, 39, 40, 41, 50, 51, 52, 53, 54, 55, 56, 57, 4, 58, 63, 61, 64, 62]
66 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) dot_product(float* data0_128, float* data1_128, float* data2_1) {\n  float buf0[1];\n  float buf1[1];\n  __attribute__((shared, aligned(16)))float buf2[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 8; Lidx0++) {\n    int alu1 = ((Lidx0<<4)+lidx0);\n    float val0 = (*(data0_128+alu1));\n    float val1 = (*(data1_128+alu1));\n    *(buf1+0) = __builtin_fmaf(val0,val1,(*(buf1+0)));\n  }\n  *(buf2+lidx0) = (*(buf1+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n    float val2 = (*(buf2+Lidx101));\n    *(buf0+0) = ((*(buf0+0))+val2);\n  }\n  if ((lidx0==0)) {\n    *(data2_1+0) = (*(buf0+0));\n  }\n}"
67 Ops.PROGRAM dtypes.void [62, 65, 66] ProgramInfo(local_size=(16, 1, 1), params=(%23, %30, %1), globals=(0, 1, 2), outs=(2,), ins=(0, 1), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
68 Ops.SINK dtypes.void [60, 67]

