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
66 Ops.IF dtypes.void [10]
67 Ops.ENDIF dtypes.void [66]
68 Ops.SINK dtypes.void [67] KernelInfo(name="max_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=624, lds=1408, mem=260), optimized=True)
69 Ops.AFTER dtypes.i32 [7, 66]
70 Ops.AFTER dtypes.f32 [9, 69]
71 Ops.INDEX dtypes.f32 [70, 7]
72 Ops.AFTER dtypes.i32 [3, 69]
73 Ops.AFTER dtypes.i32 [72, 69]
74 Ops.STORE dtypes.void [71, 45]
75 Ops.RANGE dtypes.i32 [73] (AxisType.WEAK, 101)
76 Ops.AFTER dtypes.f32 [9, 74, 75]
77 Ops.INDEX dtypes.f32 [76, 7]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.INDEX dtypes.f32 [53, 75]
80 Ops.LOAD dtypes.f32 [79]
81 Ops.CMPLT dtypes.bool [78, 80]
82 Ops.WHERE dtypes.f32 [81, 80, 78]
83 Ops.STORE dtypes.void [77, 82]
84 Ops.END dtypes.void [83, 75]
85 Ops.AFTER dtypes.f32 [9, 84]
86 Ops.INDEX dtypes.f32 [85, 7]
87 Ops.LOAD dtypes.f32 [86]
88 Ops.STORE dtypes.void [8, 87]
89 Ops.LINEAR dtypes.void [15, 16, 0, 1, 9, 2, 13, 3, 4, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 31, 32, 33, 34, 35, 5, 6, 7, 8, 10, 14, 22, 23, 29, 30, 36, 37, 38, 39, 44, 45, 53, 6, 7, 66, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 67, 68]
90 Ops.SOURCE dtypes.void [] "#define INFINITY (__builtin_inff())\n#define NAN (__builtin_nanf(\"\"))\ntypedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) max_reduce(float* data0_64, float* data1_1) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  float val0 = (*(data0_64+lidx0));\n  float val1 = (*(data0_64+(lidx0+16)));\n  float val2 = (*(data0_64+(lidx0+32)));\n  float val3 = (*(data0_64+(lidx0+48)));\n  float alu0 = ((val0<val1)?val1:val0);\n  float alu1 = ((alu0<val2)?val2:alu0);\n  float alu2 = ((alu1<val3)?val3:alu1);\n  *(buf1+lidx0) = alu2;\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  if ((lidx0==0)) {\n    *(buf0+0) = ((float)(-INFINITY));\n    for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n      float val4 = (*(buf0+0));\n      float val5 = (*(buf1+Lidx101));\n      float alu7 = ((val4<val5)?val5:val4);\n      *(buf0+0) = alu7;\n    }\n    *(data1_1+0) = (*(buf0+0));\n  }\n}"
91 Ops.PROGRAM dtypes.void [68, 89, 90] ProgramInfo(local_size=(16, 1, 1), params=(%16, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
92 Ops.SINK dtypes.void [65, 91]

