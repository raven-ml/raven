# tolk D563 golden=10ddc7ab12984afd4fee62605140f8f4
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 8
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
18 Ops.CONST dtypes.weakint [] 32
19 Ops.PARAM dtypes.f32 [18] ParamArg(slot=1, dtype=dtypes.f32)
20 Ops.CONST dtypes.weakint [] 3
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.SHL dtypes.i32 [7, 21]
23 Ops.ADD dtypes.i32 [22, 4]
24 Ops.INDEX dtypes.f32 [19, 23]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.STORE dtypes.void [17, 25]
27 Ops.BARRIER dtypes.void [26]
28 Ops.AFTER dtypes.i32 [15, 7, 4, 27]
29 Ops.RANGE dtypes.i32 [28] (AxisType.LOOP, 102)
30 Ops.AFTER dtypes.f32 [10, 7, 29]
31 Ops.INDEX dtypes.f32 [30, 12]
32 Ops.CONST dtypes.weakfloat [] 0.0
33 Ops.CAST dtypes.f32 [32] dtypes.f32
34 Ops.STORE dtypes.void [31, 33]
35 Ops.AFTER dtypes.i32 [3, 29]
36 Ops.AFTER dtypes.i32 [35, 29]
37 Ops.RANGE dtypes.i32 [36] (AxisType.WEAK, 101)
38 Ops.AFTER dtypes.f32 [10, 34, 37]
39 Ops.INDEX dtypes.f32 [38, 12]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.AFTER dtypes.f32 [16, 27]
42 Ops.INDEX dtypes.f32 [41, 37]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.ADD dtypes.f32 [40, 43]
45 Ops.STORE dtypes.void [39, 44]
46 Ops.END dtypes.void [45, 37]
47 Ops.AFTER dtypes.f32 [10, 46]
48 Ops.INDEX dtypes.f32 [47, 12]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.STORE dtypes.void [8, 49]
51 Ops.END dtypes.void [50, 29]
52 Ops.SINK dtypes.void [51] KernelInfo(name="r_4_8", optimized=True)
53 Ops.CONST dtypes.weakint [] 16
54 Ops.PARAM dtypes.u8 [53] ParamArg(slot=0, dtype=dtypes.u8, name="args")
55 Ops.BITCAST dtypes.u64 [54] dtypes.u64
56 Ops.INDEX dtypes.u64 [55, 12]
57 Ops.LOAD dtypes.u64 [56]
58 Ops.REFPARAM dtypes.f32 [0, 57] ParamArg(slot=0, dtype=dtypes.f32)
59 Ops.AFTER dtypes.f32 [58, 4]
60 Ops.INDEX dtypes.f32 [59, 7]
61 Ops.INDEX dtypes.u64 [55, 14]
62 Ops.LOAD dtypes.u64 [61]
63 Ops.REFPARAM dtypes.f32 [18, 62] ParamArg(slot=1, dtype=dtypes.f32)
64 Ops.INDEX dtypes.f32 [63, 23]
65 Ops.LOAD dtypes.f32 [64]
66 Ops.STORE dtypes.void [17, 65]
67 Ops.BARRIER dtypes.void [66]
68 Ops.AFTER dtypes.i32 [15, 7, 4, 67]
69 Ops.RANGE dtypes.i32 [68] (AxisType.LOOP, 102)
70 Ops.AFTER dtypes.f32 [10, 7, 69]
71 Ops.INDEX dtypes.f32 [70, 12]
72 Ops.STORE dtypes.void [71, 33]
73 Ops.AFTER dtypes.i32 [3, 69]
74 Ops.AFTER dtypes.i32 [73, 69]
75 Ops.RANGE dtypes.i32 [74] (AxisType.WEAK, 101)
76 Ops.AFTER dtypes.f32 [10, 72, 75]
77 Ops.INDEX dtypes.f32 [76, 12]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.AFTER dtypes.f32 [16, 67]
80 Ops.INDEX dtypes.f32 [79, 75]
81 Ops.LOAD dtypes.f32 [80]
82 Ops.ADD dtypes.f32 [78, 81]
83 Ops.STORE dtypes.void [77, 82]
84 Ops.END dtypes.void [83, 75]
85 Ops.AFTER dtypes.f32 [10, 84]
86 Ops.INDEX dtypes.f32 [85, 12]
87 Ops.LOAD dtypes.f32 [86]
88 Ops.STORE dtypes.void [60, 87]
89 Ops.END dtypes.void [88, 69]
90 Ops.SINK dtypes.void [89] KernelInfo(name="r_4_8", estimates=Estimates(ops=320, lds=1408, mem=144), optimized=True)
91 Ops.LINEAR dtypes.void [53, 54, 9, 10, 2, 16, 55, 11, 12, 56, 57, 14, 61, 62, 0, 3, 4, 6, 7, 18, 63, 20, 21, 22, 23, 64, 65, 58, 59, 60, 13, 15, 17, 66, 67, 68, 32, 33, 79, 69, 70, 71, 73, 74, 72, 75, 76, 77, 78, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90]
92 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_4_8(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[8];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+1));\n  int lidx0 = lid.x; /* 8 */\n  int gidx0 = gid.x; /* 4 */\n  float val2 = (*(((device float*)(val1))+((gidx0<<3)+lidx0)));\n  int alu0 = ((lidx0==0)?1:0);\n  *(buf1+lidx0) = val2;\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  for (int Lidx102 = 0; Lidx102 < alu0; Lidx102++) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx101 = 0; Lidx101 < 8; Lidx101++) {\n      float val3 = (*(buf1+Lidx101));\n      *(buf0+0) = ((*(buf0+0))+val3);\n    }\n    *(((device float*)(val0))+gidx0) = (*(buf0+0));\n  }\n}"
93 Ops.PROGRAM dtypes.void [90, 91, 92] ProgramInfo(global_size=(4, 1, 1), local_size=(8, 1, 1), params=(%1, %19), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
94 Ops.SINK dtypes.void [52, 93]

