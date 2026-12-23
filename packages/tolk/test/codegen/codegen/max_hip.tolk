# tolk D89 D563 D735 golden=f0edd09c6caed1169bc14e47d53e47a8
0 Ops.CONST dtypes.weakint [] 32
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx1"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SPECIAL dtypes.i32 [7] "gidx0"
9 Ops.CONST dtypes.weakint [] 4
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHL dtypes.i32 [8, 10]
12 Ops.SPECIAL dtypes.i32 [3] "lidx0"
13 Ops.ADD dtypes.i32 [11, 12]
14 Ops.INDEX dtypes.f32 [5, 13]
15 Ops.CONST dtypes.weakint [] 1
16 Ops.BUFFER dtypes.f32 [15] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
17 Ops.CONST dtypes.weakint [] 0
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.CMPEQ dtypes.bool [4, 18]
20 Ops.CAST dtypes.i32 [15] dtypes.i32
21 Ops.WHERE dtypes.i32 [19, 20, 18]
22 Ops.CONST dtypes.weakint [] 256
23 Ops.BUFFER dtypes.f32 [22] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
24 Ops.SHL dtypes.i32 [12, 10]
25 Ops.ADD dtypes.i32 [24, 4]
26 Ops.INDEX dtypes.f32 [23, 25]
27 Ops.CONST dtypes.weakint [] 1024
28 Ops.PARAM dtypes.f32 [27] ParamArg(slot=1, dtype=dtypes.f32)
29 Ops.CONST dtypes.weakint [] 5
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.SHL dtypes.i32 [4, 30]
32 Ops.ADD dtypes.i32 [13, 31]
33 Ops.INDEX dtypes.f32 [28, 32]
34 Ops.LOAD dtypes.f32 [33]
35 Ops.CONST dtypes.weakint [] 512
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.ADD dtypes.i32 [32, 36]
38 Ops.INDEX dtypes.f32 [28, 37]
39 Ops.LOAD dtypes.f32 [38]
40 Ops.CMPLT dtypes.bool [34, 39]
41 Ops.WHERE dtypes.f32 [40, 39, 34]
42 Ops.STORE dtypes.void [26, 41]
43 Ops.BARRIER dtypes.void [42]
44 Ops.AFTER dtypes.i32 [21, 8, 12, 4, 43]
45 Ops.RANGE dtypes.i32 [44] (AxisType.LOOP, 104)
46 Ops.AFTER dtypes.f32 [16, 8, 12, 45]
47 Ops.INDEX dtypes.f32 [46, 18]
48 Ops.CONST dtypes.weakfloat [] -inf
49 Ops.CAST dtypes.f32 [48] dtypes.f32
50 Ops.STORE dtypes.void [47, 49]
51 Ops.AFTER dtypes.i32 [3, 45]
52 Ops.AFTER dtypes.i32 [51, 45]
53 Ops.RANGE dtypes.i32 [52] (AxisType.WEAK, 103)
54 Ops.AFTER dtypes.f32 [16, 50, 53]
55 Ops.INDEX dtypes.f32 [54, 18]
56 Ops.LOAD dtypes.f32 [55]
57 Ops.AFTER dtypes.f32 [23, 43]
58 Ops.ADD dtypes.i32 [24, 53]
59 Ops.INDEX dtypes.f32 [57, 58]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.CMPLT dtypes.bool [56, 60]
62 Ops.WHERE dtypes.f32 [61, 60, 56]
63 Ops.STORE dtypes.void [55, 62]
64 Ops.END dtypes.void [63, 53]
65 Ops.AFTER dtypes.f32 [16, 64]
66 Ops.INDEX dtypes.f32 [65, 18]
67 Ops.LOAD dtypes.f32 [66]
68 Ops.STORE dtypes.void [14, 67]
69 Ops.END dtypes.void [68, 45]
70 Ops.SINK dtypes.void [69] KernelInfo(name="r_2_16_16_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(0, AxisType.UPCAST))), optimized=True)
71 Ops.IF dtypes.void [19]
72 Ops.ENDIF dtypes.void [71]
73 Ops.SINK dtypes.void [72] KernelInfo(name="r_2_16_16_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=17920, lds=40960, mem=4224), optimized=True)
74 Ops.AFTER dtypes.i32 [18, 71]
75 Ops.AFTER dtypes.f32 [16, 8, 12, 74]
76 Ops.INDEX dtypes.f32 [75, 18]
77 Ops.AFTER dtypes.i32 [3, 74]
78 Ops.AFTER dtypes.i32 [77, 74]
79 Ops.STORE dtypes.void [76, 49]
80 Ops.RANGE dtypes.i32 [78] (AxisType.WEAK, 103)
81 Ops.AFTER dtypes.f32 [16, 79, 80]
82 Ops.INDEX dtypes.f32 [81, 18]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.ADD dtypes.i32 [24, 80]
85 Ops.INDEX dtypes.f32 [57, 84]
86 Ops.LOAD dtypes.f32 [85]
87 Ops.CMPLT dtypes.bool [83, 86]
88 Ops.WHERE dtypes.f32 [87, 86, 83]
89 Ops.STORE dtypes.void [82, 88]
90 Ops.END dtypes.void [89, 80]
91 Ops.AFTER dtypes.f32 [16, 90]
92 Ops.INDEX dtypes.f32 [91, 18]
93 Ops.LOAD dtypes.f32 [92]
94 Ops.STORE dtypes.void [14, 93]
95 Ops.LINEAR dtypes.void [0, 1, 27, 28, 15, 16, 22, 23, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 5, 14, 17, 18, 19, 24, 25, 26, 40, 41, 42, 43, 48, 49, 57, 17, 18, 71, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 72, 73]
96 Ops.SOURCE dtypes.void [] "#define INFINITY (__builtin_inff())\n#define NAN (__builtin_nanf(\"\"))\ntypedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 256))) r_2_16_16_2(float* data0_32, float* data1_1024) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[256];\n  int lidx1 = __ockl_get_local_id(1); /* 16 */\n  int gidx0 = __ockl_get_group_id(0); /* 2 */\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int alu1 = (alu0+(lidx1<<5));\n  float val0 = (*(data1_1024+alu1));\n  float val1 = (*(data1_1024+(alu1+512)));\n  int alu2 = (lidx0<<4);\n  float alu3 = ((val0<val1)?val1:val0);\n  *(buf1+(alu2+lidx1)) = alu3;\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  if ((lidx1==0)) {\n    *(buf0+0) = ((float)(-INFINITY));\n    for (int Lidx103 = 0; Lidx103 < 16; Lidx103++) {\n      float val2 = (*(buf0+0));\n      float val3 = (*(buf1+(alu2+Lidx103)));\n      float alu8 = ((val2<val3)?val3:val2);\n      *(buf0+0) = alu8;\n    }\n    *(data0_32+alu0) = (*(buf0+0));\n  }\n}"
97 Ops.PROGRAM dtypes.void [73, 95, 96] ProgramInfo(global_size=(2, 1, 1), local_size=(16, 16, 1), params=(%1, %28), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
98 Ops.SINK dtypes.void [70, 97]

