# tolk D89 golden=f0edd09c6caed1169bc14e47d53e47a8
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
14 Ops.BUFFER dtypes.f32 [13] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
15 Ops.AFTER dtypes.f32 [14, 4, 10]
16 Ops.CONST dtypes.weakint [] 0
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.INDEX dtypes.f32 [15, 17]
19 Ops.CONST dtypes.weakfloat [] -inf
20 Ops.CAST dtypes.f32 [19] dtypes.f32
21 Ops.STORE dtypes.void [18, 20]
22 Ops.BUFFER dtypes.f32 [13] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
23 Ops.SPECIAL dtypes.i32 [9] "lidx1"
24 Ops.AFTER dtypes.f32 [22, 4, 10, 23]
25 Ops.INDEX dtypes.f32 [24, 17]
26 Ops.STORE dtypes.void [25, 20]
27 Ops.RANGE dtypes.i32 [3] (AxisType.WEAK, 0)
28 Ops.AFTER dtypes.f32 [22, 26, 27]
29 Ops.INDEX dtypes.f32 [28, 17]
30 Ops.LOAD dtypes.f32 [29]
31 Ops.CONST dtypes.weakint [] 1024
32 Ops.PARAM dtypes.f32 [31] ParamArg(slot=1, dtype=dtypes.f32)
33 Ops.CONST dtypes.weakint [] 5
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.SHL dtypes.i32 [23, 34]
36 Ops.CONST dtypes.weakint [] 9
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.SHL dtypes.i32 [27, 37]
39 Ops.ADD dtypes.i32 [35, 38]
40 Ops.ADD dtypes.i32 [11, 39]
41 Ops.INDEX dtypes.f32 [32, 40]
42 Ops.LOAD dtypes.f32 [41]
43 Ops.CMPLT dtypes.bool [30, 42]
44 Ops.WHERE dtypes.f32 [43, 42, 30]
45 Ops.STORE dtypes.void [29, 44]
46 Ops.END dtypes.void [45, 27]
47 Ops.AFTER dtypes.i32 [9, 46]
48 Ops.RANGE dtypes.i32 [47] (AxisType.WEAK, 103)
49 Ops.AFTER dtypes.f32 [14, 21, 48]
50 Ops.INDEX dtypes.f32 [49, 17]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.CONST dtypes.weakint [] 256
53 Ops.BUFFER dtypes.f32 [52] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
54 Ops.SHL dtypes.i32 [10, 6]
55 Ops.ADD dtypes.i32 [54, 23]
56 Ops.INDEX dtypes.f32 [53, 55]
57 Ops.AFTER dtypes.f32 [22, 46]
58 Ops.INDEX dtypes.f32 [57, 17]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.STORE dtypes.void [56, 59]
61 Ops.BARRIER dtypes.void [60]
62 Ops.AFTER dtypes.f32 [53, 61]
63 Ops.ADD dtypes.i32 [54, 48]
64 Ops.INDEX dtypes.f32 [62, 63]
65 Ops.LOAD dtypes.f32 [64]
66 Ops.CMPLT dtypes.bool [51, 65]
67 Ops.WHERE dtypes.f32 [66, 65, 51]
68 Ops.STORE dtypes.void [50, 67]
69 Ops.END dtypes.void [68, 48]
70 Ops.AFTER dtypes.f32 [14, 69]
71 Ops.INDEX dtypes.f32 [70, 17]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.CMPEQ dtypes.bool [23, 17]
74 Ops.STORE dtypes.void [12, 72, 73]
75 Ops.SINK dtypes.void [74] KernelInfo(name="r_2_16_16_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL))), optimized=True)
76 Ops.STORE dtypes.void [12, 72]
77 Ops.SINK dtypes.void [76] KernelInfo(name="r_2_16_16_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL))), estimates=Estimates(ops=18944, lds=40960, mem=4224), optimized=True)
78 Ops.IF dtypes.void [73, 12]
79 Ops.ENDIF dtypes.void [78]
80 Ops.LINEAR dtypes.void [0, 1, 31, 32, 13, 14, 22, 52, 53, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 19, 20, 23, 24, 25, 33, 34, 35, 36, 37, 26, 27, 28, 29, 30, 38, 39, 40, 41, 42, 43, 44, 45, 46, 57, 58, 59, 15, 18, 47, 54, 55, 56, 60, 61, 62, 21, 48, 49, 50, 51, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 12, 73, 78, 76, 79, 77]
81 Ops.SOURCE dtypes.void [] "#define INFINITY (__builtin_inff())\n#define NAN (__builtin_nanf(\"\"))\ntypedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 256))) r_2_16_16_2(float* data0_32, float* data1_1024) {\n  float buf0[1];\n  float buf1[1];\n  __attribute__((shared, aligned(16)))float buf2[256];\n  int gidx0 = __ockl_get_group_id(0); /* 2 */\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int lidx1 = __ockl_get_local_id(1); /* 16 */\n  *(buf1+0) = ((float)(-INFINITY));\n  for (int Lidx0 = 0; Lidx0 < 2; Lidx0++) {\n    float val0 = (*(buf1+0));\n    float val1 = (*(data1_1024+(alu0+((lidx1<<5)+(Lidx0<<9)))));\n    float alu2 = ((val0<val1)?val1:val0);\n    *(buf1+0) = alu2;\n  }\n  int alu5 = (lidx0<<4);\n  *(buf2+(alu5+lidx1)) = (*(buf1+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = ((float)(-INFINITY));\n  for (int Lidx103 = 0; Lidx103 < 16; Lidx103++) {\n    float val2 = (*(buf0+0));\n    float val3 = (*(buf2+(alu5+Lidx103)));\n    float alu9 = ((val2<val3)?val3:val2);\n    *(buf0+0) = alu9;\n  }\n  if ((lidx1==0)) {\n    *(data0_32+alu0) = (*(buf0+0));\n  }\n}"
82 Ops.PROGRAM dtypes.void [77, 80, 81] ProgramInfo(global_size=(2, 1, 1), local_size=(16, 16, 1), params=(%1, %32), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
83 Ops.SINK dtypes.void [75, 82]

