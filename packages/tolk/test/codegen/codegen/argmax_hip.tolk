# tolk D89 D342 golden=c439ff8c9c2cde98717d7aebb44b2ba9
0 Ops.CONST dtypes.weakint [] 32
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.i32 [1, 4]
6 Ops.CAST dtypes.i32 [0] dtypes.i32
7 Ops.SPECIAL dtypes.i32 [6] "gidx0"
8 Ops.INDEX dtypes.i32 [5, 7]
9 Ops.CAST dtypes.u32 [2] dtypes.u32
10 Ops.CONST dtypes.weakint [] 1
11 Ops.BUFFER dtypes.i32 [10] ParamArg(slot=1, dtype=dtypes.i32, addrspace=AddrSpace.REG)
12 Ops.CONST dtypes.weakint [] 0
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.CMPEQ dtypes.bool [4, 13]
15 Ops.CAST dtypes.i32 [10] dtypes.i32
16 Ops.WHERE dtypes.i32 [14, 15, 13]
17 Ops.BUFFER dtypes.i32 [2] ParamArg(slot=3, dtype=dtypes.i32, addrspace=AddrSpace.LOCAL)
18 Ops.INDEX dtypes.i32 [17, 4]
19 Ops.CONST dtypes.weakint [] 512
20 Ops.PARAM dtypes.f32 [19] ParamArg(slot=1, dtype=dtypes.f32)
21 Ops.CONST dtypes.weakint [] 4
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.SHL dtypes.i32 [7, 22]
24 Ops.ADD dtypes.i32 [23, 4]
25 Ops.INDEX dtypes.f32 [20, 24]
26 Ops.LOAD dtypes.f32 [25]
27 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
28 Ops.INDEX dtypes.f32 [27, 7]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.CMPEQ dtypes.bool [26, 29]
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.SUB dtypes.i32 [3, 4]
33 Ops.MUL dtypes.i32 [31, 32]
34 Ops.STORE dtypes.void [18, 33]
35 Ops.BARRIER dtypes.void [34]
36 Ops.AFTER dtypes.i32 [16, 7, 4, 35]
37 Ops.RANGE dtypes.i32 [36] (AxisType.LOOP, 103)
38 Ops.AFTER dtypes.i32 [11, 7, 37]
39 Ops.INDEX dtypes.i32 [38, 13]
40 Ops.CONST dtypes.weakint [] -2147483648
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.STORE dtypes.void [39, 41]
43 Ops.AFTER dtypes.i32 [3, 37]
44 Ops.AFTER dtypes.i32 [43, 37]
45 Ops.RANGE dtypes.i32 [44] (AxisType.WEAK, 102)
46 Ops.AFTER dtypes.i32 [11, 42, 45]
47 Ops.INDEX dtypes.i32 [46, 13]
48 Ops.LOAD dtypes.i32 [47]
49 Ops.AFTER dtypes.i32 [17, 35]
50 Ops.INDEX dtypes.i32 [49, 45]
51 Ops.LOAD dtypes.i32 [50]
52 Ops.CMPLT dtypes.bool [48, 51]
53 Ops.WHERE dtypes.i32 [52, 51, 48]
54 Ops.STORE dtypes.void [47, 53]
55 Ops.END dtypes.void [54, 45]
56 Ops.AFTER dtypes.i32 [11, 55]
57 Ops.INDEX dtypes.i32 [56, 13]
58 Ops.LOAD dtypes.i32 [57]
59 Ops.CAST dtypes.u32 [58] dtypes.u32
60 Ops.SUB dtypes.u32 [9, 59]
61 Ops.CAST dtypes.i32 [60] dtypes.i32
62 Ops.STORE dtypes.void [8, 61]
63 Ops.END dtypes.void [62, 37]
64 Ops.SINK dtypes.void [63] KernelInfo(name="r_32_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)),), optimized=True)
65 Ops.SINK dtypes.void [63] KernelInfo(name="r_32_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)),), estimates=Estimates(ops=19456, lds=40960, mem=2304), optimized=True)
66 Ops.LINEAR dtypes.void [0, 1, 19, 20, 27, 10, 11, 2, 17, 3, 4, 6, 7, 21, 22, 23, 24, 25, 26, 28, 29, 5, 8, 9, 12, 13, 14, 15, 16, 18, 30, 31, 32, 33, 34, 35, 36, 40, 41, 49, 37, 38, 39, 43, 44, 42, 45, 46, 47, 48, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 65]
67 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) r_32_16(int* data0_32, float* data1_512, float* data2_32) {\n  int buf0[1];\n  __attribute__((shared, aligned(16)))int buf1[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int gidx0 = __ockl_get_group_id(0); /* 32 */\n  float val0 = (*(data1_512+((gidx0<<4)+lidx0)));\n  float val1 = (*(data2_32+gidx0));\n  int alu0 = ((lidx0==0)?1:0);\n  *(buf1+lidx0) = (((int)((val0==val1)))*(16-lidx0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  for (int Lidx103 = 0; Lidx103 < alu0; Lidx103++) {\n    *(buf0+0) = -2147483648;\n    for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n      int val2 = (*(buf0+0));\n      int val3 = (*(buf1+Lidx102));\n      int alu4 = ((val2<val3)?val3:val2);\n      *(buf0+0) = alu4;\n    }\n    *(data0_32+gidx0) = ((int)((16u-((unsigned int)((*(buf0+0)))))));\n  }\n}"
68 Ops.PROGRAM dtypes.void [65, 66, 67] ProgramInfo(global_size=(32, 1, 1), local_size=(16, 1, 1), params=(%1, %20, %27), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
69 Ops.SINK dtypes.void [64, 68]

