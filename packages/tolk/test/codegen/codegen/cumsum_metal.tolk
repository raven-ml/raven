# tolk D89 golden=c7ccad0d541b605a3f358fab2a9b1cbf
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
7 Ops.AFTER dtypes.f32 [6, 3]
8 Ops.CONST dtypes.weakint [] 0
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.INDEX dtypes.f32 [7, 9]
11 Ops.CONST dtypes.weakfloat [] 0.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.STORE dtypes.void [10, 12]
14 Ops.CONST dtypes.weakint [] 16
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
17 Ops.SPECIAL dtypes.i32 [15] "lidx0"
18 Ops.AFTER dtypes.f32 [16, 17, 3]
19 Ops.INDEX dtypes.f32 [18, 9]
20 Ops.STORE dtypes.void [19, 12]
21 Ops.CONST dtypes.weakint [] 4
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.RANGE dtypes.i32 [22] (AxisType.WEAK, 0)
24 Ops.AFTER dtypes.f32 [16, 20, 23]
25 Ops.INDEX dtypes.f32 [24, 9]
26 Ops.LOAD dtypes.f32 [25]
27 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
28 Ops.SHL dtypes.i32 [23, 22]
29 Ops.ADD dtypes.i32 [28, 17]
30 Ops.ADD dtypes.i32 [29, 3]
31 Ops.CONST dtypes.weakint [] -63
32 Ops.CAST dtypes.i32 [31] dtypes.i32
33 Ops.ADD dtypes.i32 [30, 32]
34 Ops.INDEX dtypes.f32 [27, 33]
35 Ops.CONST dtypes.weakint [] 62
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.CMPLT dtypes.bool [36, 30]
38 Ops.LOAD dtypes.f32 [34, 12, 37]
39 Ops.ADD dtypes.f32 [26, 38]
40 Ops.STORE dtypes.void [25, 39]
41 Ops.END dtypes.void [40, 23]
42 Ops.AFTER dtypes.i32 [15, 41]
43 Ops.RANGE dtypes.i32 [42] (AxisType.WEAK, 102)
44 Ops.AFTER dtypes.f32 [6, 13, 43]
45 Ops.INDEX dtypes.f32 [44, 9]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.BUFFER dtypes.f32 [14] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
48 Ops.INDEX dtypes.f32 [47, 17]
49 Ops.AFTER dtypes.f32 [16, 41]
50 Ops.INDEX dtypes.f32 [49, 9]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.STORE dtypes.void [48, 51]
53 Ops.BARRIER dtypes.void [52]
54 Ops.AFTER dtypes.f32 [47, 53]
55 Ops.INDEX dtypes.f32 [54, 43]
56 Ops.LOAD dtypes.f32 [55]
57 Ops.ADD dtypes.f32 [46, 56]
58 Ops.STORE dtypes.void [45, 57]
59 Ops.END dtypes.void [58, 43]
60 Ops.AFTER dtypes.f32 [6, 59]
61 Ops.INDEX dtypes.f32 [60, 9]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.CMPEQ dtypes.bool [17, 9]
64 Ops.STORE dtypes.void [4, 62, 63]
65 Ops.SINK dtypes.void [64] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)),), optimized=True)
66 Ops.PARAM dtypes.u8 [14] ParamArg(slot=0, dtype=dtypes.u8, name="args")
67 Ops.BITCAST dtypes.u64 [66] dtypes.u64
68 Ops.INDEX dtypes.u64 [67, 9]
69 Ops.LOAD dtypes.u64 [68]
70 Ops.REFPARAM dtypes.f32 [0, 69] ParamArg(slot=0, dtype=dtypes.f32)
71 Ops.INDEX dtypes.f32 [70, 3]
72 Ops.CAST dtypes.i32 [5] dtypes.i32
73 Ops.INDEX dtypes.u64 [67, 72]
74 Ops.LOAD dtypes.u64 [73]
75 Ops.REFPARAM dtypes.f32 [0, 74] ParamArg(slot=1, dtype=dtypes.f32)
76 Ops.INDEX dtypes.f32 [75, 33]
77 Ops.LOAD dtypes.f32 [76, 12, 37]
78 Ops.ADD dtypes.f32 [26, 77]
79 Ops.STORE dtypes.void [25, 78]
80 Ops.END dtypes.void [79, 23]
81 Ops.AFTER dtypes.i32 [15, 80]
82 Ops.RANGE dtypes.i32 [81] (AxisType.WEAK, 102)
83 Ops.AFTER dtypes.f32 [6, 13, 82]
84 Ops.INDEX dtypes.f32 [83, 9]
85 Ops.LOAD dtypes.f32 [84]
86 Ops.AFTER dtypes.f32 [16, 80]
87 Ops.INDEX dtypes.f32 [86, 9]
88 Ops.LOAD dtypes.f32 [87]
89 Ops.STORE dtypes.void [48, 88]
90 Ops.BARRIER dtypes.void [89]
91 Ops.AFTER dtypes.f32 [47, 90]
92 Ops.INDEX dtypes.f32 [91, 82]
93 Ops.LOAD dtypes.f32 [92]
94 Ops.ADD dtypes.f32 [85, 93]
95 Ops.STORE dtypes.void [84, 94]
96 Ops.END dtypes.void [95, 82]
97 Ops.AFTER dtypes.f32 [6, 96]
98 Ops.INDEX dtypes.f32 [97, 9]
99 Ops.LOAD dtypes.f32 [98]
100 Ops.STORE dtypes.void [71, 99]
101 Ops.SINK dtypes.void [100] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)),), estimates=Estimates(ops=25600, lds=90112, mem=512), optimized=True)
102 Ops.IF dtypes.void [63, 71]
103 Ops.ENDIF dtypes.void [102]
104 Ops.LINEAR dtypes.void [14, 66, 5, 6, 16, 47, 67, 72, 73, 74, 0, 8, 9, 2, 3, 11, 12, 15, 17, 18, 19, 21, 22, 75, 31, 32, 35, 36, 20, 23, 24, 25, 26, 28, 29, 30, 33, 76, 37, 77, 78, 79, 80, 86, 87, 88, 7, 10, 81, 48, 89, 90, 91, 13, 82, 83, 84, 85, 92, 93, 94, 95, 96, 68, 69, 97, 98, 99, 70, 71, 63, 102, 100, 103, 101]
105 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_64_16_4(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  threadgroup __attribute__((aligned(16))) float buf2[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  int gidx0 = gid.x; /* 64 */\n  int lidx0 = lid.x; /* 16 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int alu1 = ((Lidx0<<4)+lidx0+gidx0);\n    float val1 = ((62<alu1)?*(((device float*)(val0))+(alu1+-63)):0.0f);\n    *(buf1+0) = ((*(buf1+0))+val1);\n  }\n  *(buf2+lidx0) = (*(buf1+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n    float val2 = (*(buf2+Lidx102));\n    *(buf0+0) = ((*(buf0+0))+val2);\n  }\n  unsigned long val3 = (*(((device unsigned long*)(args_16))+0));\n  if ((lidx0==0)) {\n    *(((device float*)(val3))+gidx0) = (*(buf0+0));\n  }\n}"
106 Ops.PROGRAM dtypes.void [101, 104, 105] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %27), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
107 Ops.SINK dtypes.void [65, 106]

