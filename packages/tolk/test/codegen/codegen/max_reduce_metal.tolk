# tolk D89 golden=6952c924a341efca7eee6f1444d1c6b0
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
58 Ops.PARAM dtypes.u8 [10] ParamArg(slot=0, dtype=dtypes.u8, name="args")
59 Ops.BITCAST dtypes.u64 [58] dtypes.u64
60 Ops.CAST dtypes.i32 [0] dtypes.i32
61 Ops.INDEX dtypes.u64 [59, 60]
62 Ops.LOAD dtypes.u64 [61]
63 Ops.REFPARAM dtypes.f32 [0, 62] ParamArg(slot=1, dtype=dtypes.f32)
64 Ops.INDEX dtypes.f32 [63, 3]
65 Ops.INDEX dtypes.u64 [59, 3]
66 Ops.LOAD dtypes.u64 [65]
67 Ops.REFPARAM dtypes.f32 [23, 66] ParamArg(slot=0, dtype=dtypes.f32)
68 Ops.INDEX dtypes.f32 [67, 26]
69 Ops.LOAD dtypes.f32 [68]
70 Ops.CMPLT dtypes.bool [22, 69]
71 Ops.WHERE dtypes.f32 [70, 69, 22]
72 Ops.STORE dtypes.void [21, 71]
73 Ops.END dtypes.void [72, 19]
74 Ops.AFTER dtypes.i32 [11, 73]
75 Ops.RANGE dtypes.i32 [74] (AxisType.WEAK, 101)
76 Ops.AFTER dtypes.f32 [5, 9, 75]
77 Ops.INDEX dtypes.f32 [76, 3]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.AFTER dtypes.f32 [12, 73]
80 Ops.INDEX dtypes.f32 [79, 3]
81 Ops.LOAD dtypes.f32 [80]
82 Ops.STORE dtypes.void [39, 81]
83 Ops.BARRIER dtypes.void [82]
84 Ops.AFTER dtypes.f32 [38, 83]
85 Ops.INDEX dtypes.f32 [84, 75]
86 Ops.LOAD dtypes.f32 [85]
87 Ops.CMPLT dtypes.bool [78, 86]
88 Ops.WHERE dtypes.f32 [87, 86, 78]
89 Ops.STORE dtypes.void [77, 88]
90 Ops.END dtypes.void [89, 75]
91 Ops.AFTER dtypes.f32 [5, 90]
92 Ops.INDEX dtypes.f32 [91, 3]
93 Ops.LOAD dtypes.f32 [92]
94 Ops.STORE dtypes.void [64, 93]
95 Ops.SINK dtypes.void [94] KernelInfo(name="max_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)),), estimates=Estimates(ops=656, lds=1408, mem=260), optimized=True)
96 Ops.IF dtypes.void [55, 64]
97 Ops.ENDIF dtypes.void [96]
98 Ops.LINEAR dtypes.void [10, 58, 0, 5, 12, 38, 59, 2, 3, 65, 66, 7, 8, 11, 13, 14, 15, 17, 18, 23, 67, 16, 19, 20, 21, 22, 25, 26, 68, 69, 70, 71, 72, 73, 79, 80, 81, 6, 74, 39, 82, 83, 84, 9, 75, 76, 77, 78, 85, 86, 87, 88, 89, 90, 60, 61, 62, 91, 92, 93, 63, 64, 55, 96, 94, 97, 95]
99 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void max_reduce(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  threadgroup __attribute__((aligned(16))) float buf2[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  int lidx0 = lid.x; /* 16 */\n  *(buf1+0) = ((float)(-INFINITY));\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    float val1 = (*(buf1+0));\n    float val2 = (*(((device float*)(val0))+((Lidx0<<4)+lidx0)));\n    float alu1 = ((val1<val2)?val2:val1);\n    *(buf1+0) = alu1;\n  }\n  *(buf2+lidx0) = (*(buf1+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = ((float)(-INFINITY));\n  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n    float val3 = (*(buf0+0));\n    float val4 = (*(buf2+Lidx101));\n    float alu7 = ((val3<val4)?val4:val3);\n    *(buf0+0) = alu7;\n  }\n  unsigned long val5 = (*(((device unsigned long*)(args_16))+1));\n  if ((lidx0==0)) {\n    *(((device float*)(val5))+0) = (*(buf0+0));\n  }\n}"
100 Ops.PROGRAM dtypes.void [95, 98, 99] ProgramInfo(local_size=(16, 1, 1), params=(%24, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
101 Ops.SINK dtypes.void [57, 100]

