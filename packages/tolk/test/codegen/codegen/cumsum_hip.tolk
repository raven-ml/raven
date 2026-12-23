# tolk D89 D735 golden=9038ec2bc36a170beaa4c3c81b29876d
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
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
16 Ops.RANGE dtypes.i32 [15] (AxisType.WEAK, 102)
17 Ops.AFTER dtypes.f32 [6, 13, 16]
18 Ops.INDEX dtypes.f32 [17, 9]
19 Ops.LOAD dtypes.f32 [18]
20 Ops.BUFFER dtypes.f32 [14] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
21 Ops.SPECIAL dtypes.i32 [15] "lidx0"
22 Ops.INDEX dtypes.f32 [20, 21]
23 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
24 Ops.ADD dtypes.i32 [3, 21]
25 Ops.CONST dtypes.weakint [] -63
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.ADD dtypes.i32 [24, 26]
28 Ops.INDEX dtypes.f32 [23, 27]
29 Ops.CONST dtypes.weakint [] 62
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.CMPLT dtypes.bool [30, 24]
32 Ops.LOAD dtypes.f32 [28, 12, 31]
33 Ops.CONST dtypes.weakint [] -47
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.ADD dtypes.i32 [24, 34]
36 Ops.INDEX dtypes.f32 [23, 35]
37 Ops.CONST dtypes.weakint [] 46
38 Ops.CAST dtypes.i32 [37] dtypes.i32
39 Ops.CMPLT dtypes.bool [38, 24]
40 Ops.LOAD dtypes.f32 [36, 12, 39]
41 Ops.ADD dtypes.f32 [32, 40]
42 Ops.CONST dtypes.weakint [] -31
43 Ops.CAST dtypes.i32 [42] dtypes.i32
44 Ops.ADD dtypes.i32 [24, 43]
45 Ops.INDEX dtypes.f32 [23, 44]
46 Ops.CONST dtypes.weakint [] 30
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.CMPLT dtypes.bool [47, 24]
49 Ops.LOAD dtypes.f32 [45, 12, 48]
50 Ops.ADD dtypes.f32 [41, 49]
51 Ops.CONST dtypes.weakint [] -15
52 Ops.CAST dtypes.i32 [51] dtypes.i32
53 Ops.ADD dtypes.i32 [24, 52]
54 Ops.INDEX dtypes.f32 [23, 53]
55 Ops.CONST dtypes.weakint [] 14
56 Ops.CAST dtypes.i32 [55] dtypes.i32
57 Ops.CMPLT dtypes.bool [56, 24]
58 Ops.LOAD dtypes.f32 [54, 12, 57]
59 Ops.ADD dtypes.f32 [50, 58]
60 Ops.STORE dtypes.void [22, 59]
61 Ops.BARRIER dtypes.void [60]
62 Ops.AFTER dtypes.f32 [20, 61]
63 Ops.INDEX dtypes.f32 [62, 16]
64 Ops.LOAD dtypes.f32 [63]
65 Ops.ADD dtypes.f32 [19, 64]
66 Ops.STORE dtypes.void [18, 65]
67 Ops.END dtypes.void [66, 16]
68 Ops.AFTER dtypes.f32 [6, 67]
69 Ops.INDEX dtypes.f32 [68, 9]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.CMPEQ dtypes.bool [21, 9]
72 Ops.STORE dtypes.void [4, 70, 71]
73 Ops.SINK dtypes.void [72] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), optimized=True)
74 Ops.STORE dtypes.void [4, 70]
75 Ops.SINK dtypes.void [74] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=24576, lds=90112, mem=512), optimized=True)
76 Ops.IF dtypes.void [71, 4]
77 Ops.ENDIF dtypes.void [76]
78 Ops.LINEAR dtypes.void [0, 1, 23, 5, 6, 14, 20, 2, 3, 11, 12, 15, 21, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 42, 43, 44, 45, 46, 47, 48, 49, 51, 52, 53, 54, 55, 56, 57, 58, 7, 8, 9, 10, 22, 41, 50, 59, 60, 61, 62, 13, 16, 17, 18, 19, 63, 64, 65, 66, 67, 68, 69, 70, 4, 71, 76, 74, 77, 75]
79 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) r_64_16_4(float* data0_64, float* data1_64) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[16];\n  int gidx0 = __ockl_get_group_id(0); /* 64 */\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int alu0 = (gidx0+lidx0);\n  float val0 = ((62<alu0)?*(data1_64+(alu0+-63)):0.0f);\n  float val1 = ((46<alu0)?*(data1_64+(alu0+-47)):0.0f);\n  float val2 = ((30<alu0)?*(data1_64+(alu0+-31)):0.0f);\n  float val3 = ((14<alu0)?*(data1_64+(alu0+-15)):0.0f);\n  *(buf1+lidx0) = (val0+val1+val2+val3);\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n    float val4 = (*(buf1+Lidx102));\n    *(buf0+0) = ((*(buf0+0))+val4);\n  }\n  if ((lidx0==0)) {\n    *(data0_64+gidx0) = (*(buf0+0));\n  }\n}"
80 Ops.PROGRAM dtypes.void [75, 78, 79] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %23), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
81 Ops.SINK dtypes.void [73, 80]

