# tolk D89 D563 D735 golden=9038ec2bc36a170beaa4c3c81b29876d
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CAST dtypes.i32 [0] dtypes.i32
7 Ops.SPECIAL dtypes.i32 [6] "gidx0"
8 Ops.INDEX dtypes.f32 [5, 7]
9 Ops.CONST dtypes.weakint [] 1
10 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
11 Ops.CONST dtypes.weakint [] 0
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.CMPEQ dtypes.bool [4, 12]
14 Ops.CAST dtypes.i32 [9] dtypes.i32
15 Ops.WHERE dtypes.i32 [13, 14, 12]
16 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
17 Ops.INDEX dtypes.f32 [16, 4]
18 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
19 Ops.ADD dtypes.i32 [7, 4]
20 Ops.CONST dtypes.weakint [] -63
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.ADD dtypes.i32 [19, 21]
23 Ops.INDEX dtypes.f32 [18, 22]
24 Ops.CONST dtypes.weakfloat [] 0.0
25 Ops.CAST dtypes.f32 [24] dtypes.f32
26 Ops.CONST dtypes.weakint [] 62
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.CMPLT dtypes.bool [27, 19]
29 Ops.LOAD dtypes.f32 [23, 25, 28]
30 Ops.CONST dtypes.weakint [] -47
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.ADD dtypes.i32 [19, 31]
33 Ops.INDEX dtypes.f32 [18, 32]
34 Ops.CONST dtypes.weakint [] 46
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.CMPLT dtypes.bool [35, 19]
37 Ops.LOAD dtypes.f32 [33, 25, 36]
38 Ops.ADD dtypes.f32 [29, 37]
39 Ops.CONST dtypes.weakint [] -31
40 Ops.CAST dtypes.i32 [39] dtypes.i32
41 Ops.ADD dtypes.i32 [19, 40]
42 Ops.INDEX dtypes.f32 [18, 41]
43 Ops.CONST dtypes.weakint [] 30
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.CMPLT dtypes.bool [44, 19]
46 Ops.LOAD dtypes.f32 [42, 25, 45]
47 Ops.ADD dtypes.f32 [38, 46]
48 Ops.CONST dtypes.weakint [] -15
49 Ops.CAST dtypes.i32 [48] dtypes.i32
50 Ops.ADD dtypes.i32 [19, 49]
51 Ops.INDEX dtypes.f32 [18, 50]
52 Ops.CONST dtypes.weakint [] 14
53 Ops.CAST dtypes.i32 [52] dtypes.i32
54 Ops.CMPLT dtypes.bool [53, 19]
55 Ops.LOAD dtypes.f32 [51, 25, 54]
56 Ops.ADD dtypes.f32 [47, 55]
57 Ops.STORE dtypes.void [17, 56]
58 Ops.BARRIER dtypes.void [57]
59 Ops.AFTER dtypes.i32 [15, 7, 4, 58]
60 Ops.RANGE dtypes.i32 [59] (AxisType.LOOP, 103)
61 Ops.AFTER dtypes.f32 [10, 7, 60]
62 Ops.INDEX dtypes.f32 [61, 12]
63 Ops.STORE dtypes.void [62, 25]
64 Ops.AFTER dtypes.i32 [3, 60]
65 Ops.AFTER dtypes.i32 [64, 60]
66 Ops.RANGE dtypes.i32 [65] (AxisType.WEAK, 102)
67 Ops.AFTER dtypes.f32 [10, 63, 66]
68 Ops.INDEX dtypes.f32 [67, 12]
69 Ops.LOAD dtypes.f32 [68]
70 Ops.AFTER dtypes.f32 [16, 58]
71 Ops.INDEX dtypes.f32 [70, 66]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.ADD dtypes.f32 [69, 72]
74 Ops.STORE dtypes.void [68, 73]
75 Ops.END dtypes.void [74, 66]
76 Ops.AFTER dtypes.f32 [10, 75]
77 Ops.INDEX dtypes.f32 [76, 12]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.STORE dtypes.void [8, 78]
80 Ops.END dtypes.void [79, 60]
81 Ops.SINK dtypes.void [80] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), optimized=True)
82 Ops.IF dtypes.void [13]
83 Ops.ENDIF dtypes.void [82]
84 Ops.SINK dtypes.void [83] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=24576, lds=90112, mem=512), optimized=True)
85 Ops.AFTER dtypes.i32 [12, 82]
86 Ops.AFTER dtypes.f32 [10, 7, 85]
87 Ops.INDEX dtypes.f32 [86, 12]
88 Ops.AFTER dtypes.i32 [3, 85]
89 Ops.AFTER dtypes.i32 [88, 85]
90 Ops.STORE dtypes.void [87, 25]
91 Ops.RANGE dtypes.i32 [89] (AxisType.WEAK, 102)
92 Ops.AFTER dtypes.f32 [10, 90, 91]
93 Ops.INDEX dtypes.f32 [92, 12]
94 Ops.LOAD dtypes.f32 [93]
95 Ops.INDEX dtypes.f32 [70, 91]
96 Ops.LOAD dtypes.f32 [95]
97 Ops.ADD dtypes.f32 [94, 96]
98 Ops.STORE dtypes.void [93, 97]
99 Ops.END dtypes.void [98, 91]
100 Ops.AFTER dtypes.f32 [10, 99]
101 Ops.INDEX dtypes.f32 [100, 12]
102 Ops.LOAD dtypes.f32 [101]
103 Ops.STORE dtypes.void [8, 102]
104 Ops.LINEAR dtypes.void [0, 1, 18, 9, 10, 2, 16, 3, 4, 6, 7, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 39, 40, 41, 42, 43, 44, 45, 46, 48, 49, 50, 51, 52, 53, 54, 55, 5, 8, 11, 12, 13, 17, 38, 47, 56, 57, 58, 70, 11, 12, 82, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 83, 84]
105 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) r_64_16_4(float* data0_64, float* data1_64) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int gidx0 = __ockl_get_group_id(0); /* 64 */\n  int alu0 = (gidx0+lidx0);\n  float val0 = ((62<alu0)?*(data1_64+(alu0+-63)):0.0f);\n  float val1 = ((46<alu0)?*(data1_64+(alu0+-47)):0.0f);\n  float val2 = ((30<alu0)?*(data1_64+(alu0+-31)):0.0f);\n  float val3 = ((14<alu0)?*(data1_64+(alu0+-15)):0.0f);\n  *(buf1+lidx0) = (val0+val1+val2+val3);\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  if ((lidx0==0)) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n      float val4 = (*(buf1+Lidx102));\n      *(buf0+0) = ((*(buf0+0))+val4);\n    }\n    *(data0_64+gidx0) = (*(buf0+0));\n  }\n}"
106 Ops.PROGRAM dtypes.void [84, 104, 105] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %18), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
107 Ops.SINK dtypes.void [81, 106]

