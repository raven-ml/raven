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
53 Ops.IF dtypes.void [13]
54 Ops.ENDIF dtypes.void [53]
55 Ops.SINK dtypes.void [54] KernelInfo(name="r_4_8", estimates=Estimates(ops=288, lds=1408, mem=144), optimized=True)
56 Ops.CONST dtypes.weakint [] 16
57 Ops.PARAM dtypes.u8 [56] ParamArg(slot=0, dtype=dtypes.u8, name="args")
58 Ops.BITCAST dtypes.u64 [57] dtypes.u64
59 Ops.INDEX dtypes.u64 [58, 12]
60 Ops.LOAD dtypes.u64 [59]
61 Ops.INDEX dtypes.u64 [58, 14]
62 Ops.LOAD dtypes.u64 [61]
63 Ops.REFPARAM dtypes.f32 [18, 62] ParamArg(slot=1, dtype=dtypes.f32)
64 Ops.INDEX dtypes.f32 [63, 23]
65 Ops.LOAD dtypes.f32 [64]
66 Ops.REFPARAM dtypes.f32 [0, 60] ParamArg(slot=0, dtype=dtypes.f32)
67 Ops.AFTER dtypes.f32 [66, 4]
68 Ops.INDEX dtypes.f32 [67, 7]
69 Ops.STORE dtypes.void [17, 65]
70 Ops.BARRIER dtypes.void [69]
71 Ops.AFTER dtypes.f32 [16, 70]
72 Ops.AFTER dtypes.i32 [12, 53]
73 Ops.AFTER dtypes.f32 [10, 7, 72]
74 Ops.INDEX dtypes.f32 [73, 12]
75 Ops.AFTER dtypes.i32 [3, 72]
76 Ops.AFTER dtypes.i32 [75, 72]
77 Ops.STORE dtypes.void [74, 33]
78 Ops.RANGE dtypes.i32 [76] (AxisType.WEAK, 101)
79 Ops.AFTER dtypes.f32 [10, 77, 78]
80 Ops.INDEX dtypes.f32 [79, 12]
81 Ops.LOAD dtypes.f32 [80]
82 Ops.INDEX dtypes.f32 [71, 78]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.ADD dtypes.f32 [81, 83]
85 Ops.STORE dtypes.void [80, 84]
86 Ops.END dtypes.void [85, 78]
87 Ops.AFTER dtypes.f32 [10, 86]
88 Ops.INDEX dtypes.f32 [87, 12]
89 Ops.LOAD dtypes.f32 [88]
90 Ops.STORE dtypes.void [68, 89]
91 Ops.LINEAR dtypes.void [56, 57, 9, 10, 2, 16, 58, 11, 12, 59, 60, 14, 61, 62, 0, 3, 4, 6, 7, 18, 63, 20, 21, 22, 23, 64, 65, 66, 67, 68, 13, 17, 69, 70, 32, 33, 71, 11, 12, 53, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 54, 55]
92 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_4_8(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[8];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+1));\n  int lidx0 = lid.x; /* 8 */\n  int gidx0 = gid.x; /* 4 */\n  float val2 = (*(((device float*)(val1))+((gidx0<<3)+lidx0)));\n  *(buf1+lidx0) = val2;\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if ((lidx0==0)) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx101 = 0; Lidx101 < 8; Lidx101++) {\n      float val3 = (*(buf1+Lidx101));\n      *(buf0+0) = ((*(buf0+0))+val3);\n    }\n    *(((device float*)(val0))+gidx0) = (*(buf0+0));\n  }\n}"
93 Ops.PROGRAM dtypes.void [55, 91, 92] ProgramInfo(global_size=(4, 1, 1), local_size=(8, 1, 1), params=(%1, %19), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
94 Ops.SINK dtypes.void [52, 93]

