# tolk D89 D735 golden=f0edd09c6caed1169bc14e47d53e47a8
0 Ops.CONST dtypes.weakint [] 32
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 2
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx0"
5 Ops.CONST dtypes.weakint [] 4
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.SHL dtypes.i32 [4, 6]
8 Ops.CONST dtypes.weakint [] 16
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SPECIAL dtypes.i32 [9] "lidx0"
11 Ops.ADD dtypes.i32 [7, 10]
12 Ops.INDEX dtypes.f32 [1, 11]
13 Ops.CONST dtypes.weakint [] 1
14 Ops.BUFFER dtypes.f32 [13] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
15 Ops.AFTER dtypes.f32 [14, 4, 10]
16 Ops.CONST dtypes.weakint [] 0
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.INDEX dtypes.f32 [15, 17]
19 Ops.CONST dtypes.weakfloat [] -inf
20 Ops.CAST dtypes.f32 [19] dtypes.f32
21 Ops.STORE dtypes.void [18, 20]
22 Ops.RANGE dtypes.i32 [9] (AxisType.WEAK, 103)
23 Ops.AFTER dtypes.f32 [14, 21, 22]
24 Ops.INDEX dtypes.f32 [23, 17]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.CONST dtypes.weakint [] 256
27 Ops.BUFFER dtypes.f32 [26] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
28 Ops.SHL dtypes.i32 [10, 6]
29 Ops.SPECIAL dtypes.i32 [9] "lidx1"
30 Ops.ADD dtypes.i32 [28, 29]
31 Ops.INDEX dtypes.f32 [27, 30]
32 Ops.CONST dtypes.weakint [] 1024
33 Ops.PARAM dtypes.f32 [32] ParamArg(slot=1, dtype=dtypes.f32)
34 Ops.CONST dtypes.weakint [] 5
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.SHL dtypes.i32 [29, 35]
37 Ops.ADD dtypes.i32 [11, 36]
38 Ops.INDEX dtypes.f32 [33, 37]
39 Ops.LOAD dtypes.f32 [38]
40 Ops.CONST dtypes.weakint [] 512
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.ADD dtypes.i32 [37, 41]
43 Ops.INDEX dtypes.f32 [33, 42]
44 Ops.LOAD dtypes.f32 [43]
45 Ops.CMPLT dtypes.bool [39, 44]
46 Ops.WHERE dtypes.f32 [45, 44, 39]
47 Ops.STORE dtypes.void [31, 46]
48 Ops.BARRIER dtypes.void [47]
49 Ops.AFTER dtypes.f32 [27, 48]
50 Ops.ADD dtypes.i32 [28, 22]
51 Ops.INDEX dtypes.f32 [49, 50]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.CMPLT dtypes.bool [25, 52]
54 Ops.WHERE dtypes.f32 [53, 52, 25]
55 Ops.STORE dtypes.void [24, 54]
56 Ops.END dtypes.void [55, 22]
57 Ops.AFTER dtypes.f32 [14, 56]
58 Ops.INDEX dtypes.f32 [57, 17]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.CMPEQ dtypes.bool [29, 17]
61 Ops.STORE dtypes.void [12, 59, 60]
62 Ops.SINK dtypes.void [61] KernelInfo(name="r_2_16_16_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(0, AxisType.UPCAST))), optimized=True)
63 Ops.STORE dtypes.void [12, 59]
64 Ops.SINK dtypes.void [63] KernelInfo(name="r_2_16_16_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=17920, lds=40960, mem=4224), optimized=True)
65 Ops.IF dtypes.void [60, 12]
66 Ops.ENDIF dtypes.void [65]
67 Ops.LINEAR dtypes.void [0, 1, 32, 33, 13, 14, 26, 27, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 29, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 15, 16, 17, 18, 19, 20, 28, 30, 31, 45, 46, 47, 48, 49, 21, 22, 23, 24, 25, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 12, 60, 65, 63, 66, 64]
68 Ops.SOURCE dtypes.void [] "#define INFINITY (__builtin_inff())\n#define NAN (__builtin_nanf(\"\"))\ntypedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 256))) r_2_16_16_2(float* data0_32, float* data1_1024) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[256];\n  int gidx0 = __ockl_get_group_id(0); /* 2 */\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int lidx1 = __ockl_get_local_id(1); /* 16 */\n  int alu1 = (alu0+(lidx1<<5));\n  float val0 = (*(data1_1024+alu1));\n  float val1 = (*(data1_1024+(alu1+512)));\n  int alu2 = (lidx0<<4);\n  float alu3 = ((val0<val1)?val1:val0);\n  *(buf1+(alu2+lidx1)) = alu3;\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = ((float)(-INFINITY));\n  for (int Lidx103 = 0; Lidx103 < 16; Lidx103++) {\n    float val2 = (*(buf0+0));\n    float val3 = (*(buf1+(alu2+Lidx103)));\n    float alu7 = ((val2<val3)?val3:val2);\n    *(buf0+0) = alu7;\n  }\n  if ((lidx1==0)) {\n    *(data0_32+alu0) = (*(buf0+0));\n  }\n}"
69 Ops.PROGRAM dtypes.void [64, 67, 68] ProgramInfo(global_size=(2, 1, 1), local_size=(16, 16, 1), params=(%1, %33), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
70 Ops.SINK dtypes.void [62, 69]

