# tolk D563 golden=03970df8400a1a4f9905d8fa2db47911
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "lidx0"
4 Ops.AFTER dtypes.f32 [1, 3]
5 Ops.SPECIAL dtypes.i32 [2] "gidx0"
6 Ops.INDEX dtypes.f32 [4, 5]
7 Ops.CONST dtypes.weakint [] 1
8 Ops.BUFFER dtypes.f32 [7] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
9 Ops.CONST dtypes.weakint [] 0
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.CMPEQ dtypes.bool [3, 10]
12 Ops.CONST dtypes.weakint [] 2
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.SPECIAL dtypes.i32 [13] "lidx1"
15 Ops.CMPEQ dtypes.bool [14, 10]
16 Ops.AND dtypes.bool [11, 15]
17 Ops.CAST dtypes.i32 [7] dtypes.i32
18 Ops.WHERE dtypes.i32 [16, 17, 10]
19 Ops.CONST dtypes.weakint [] 8
20 Ops.BUFFER dtypes.f32 [19] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
21 Ops.SHL dtypes.i32 [3, 17]
22 Ops.ADD dtypes.i32 [21, 14]
23 Ops.INDEX dtypes.f32 [20, 22]
24 Ops.CONST dtypes.weakint [] 32
25 Ops.PARAM dtypes.f32 [24] ParamArg(slot=1, dtype=dtypes.f32)
26 Ops.CONST dtypes.weakint [] 3
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.SHL dtypes.i32 [5, 27]
29 Ops.ADD dtypes.i32 [22, 28]
30 Ops.INDEX dtypes.f32 [25, 29]
31 Ops.LOAD dtypes.f32 [30]
32 Ops.CAST dtypes.f32 [14] dtypes.f32
33 Ops.MUL dtypes.f32 [31, 32]
34 Ops.STORE dtypes.void [23, 33]
35 Ops.BARRIER dtypes.void [34]
36 Ops.AFTER dtypes.i32 [18, 5, 3, 14, 35]
37 Ops.RANGE dtypes.i32 [36] (AxisType.LOOP, 102)
38 Ops.AFTER dtypes.f32 [8, 5, 37]
39 Ops.INDEX dtypes.f32 [38, 10]
40 Ops.CONST dtypes.weakfloat [] 0.0
41 Ops.CAST dtypes.f32 [40] dtypes.f32
42 Ops.STORE dtypes.void [39, 41]
43 Ops.AFTER dtypes.i32 [2, 37]
44 Ops.AFTER dtypes.i32 [43, 37]
45 Ops.RANGE dtypes.i32 [44] (AxisType.WEAK, 101, 0)
46 Ops.AFTER dtypes.i32 [13, 37]
47 Ops.AFTER dtypes.i32 [46, 45]
48 Ops.RANGE dtypes.i32 [47] (AxisType.WEAK, 101, 1)
49 Ops.AFTER dtypes.f32 [8, 42, 45, 48]
50 Ops.INDEX dtypes.f32 [49, 10]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.AFTER dtypes.f32 [20, 35]
53 Ops.SHL dtypes.i32 [45, 17]
54 Ops.ADD dtypes.i32 [53, 48]
55 Ops.INDEX dtypes.f32 [52, 54]
56 Ops.LOAD dtypes.f32 [55]
57 Ops.ADD dtypes.f32 [51, 56]
58 Ops.STORE dtypes.void [50, 57]
59 Ops.END dtypes.void [58, 48]
60 Ops.END dtypes.void [59, 45]
61 Ops.AFTER dtypes.f32 [8, 60]
62 Ops.INDEX dtypes.f32 [61, 10]
63 Ops.LOAD dtypes.f32 [62]
64 Ops.STORE dtypes.void [6, 63]
65 Ops.END dtypes.void [64, 37]
66 Ops.SINK dtypes.void [65] KernelInfo(name="r_4_4_2", optimized=True)
67 Ops.IF dtypes.void [16]
68 Ops.ENDIF dtypes.void [67]
69 Ops.SINK dtypes.void [68] KernelInfo(name="r_4_4_2", estimates=Estimates(ops=384, lds=1408, mem=144), optimized=True)
70 Ops.CONST dtypes.weakint [] 16
71 Ops.PARAM dtypes.u8 [70] ParamArg(slot=0, dtype=dtypes.u8, name="args")
72 Ops.BITCAST dtypes.u64 [71] dtypes.u64
73 Ops.INDEX dtypes.u64 [72, 10]
74 Ops.LOAD dtypes.u64 [73]
75 Ops.INDEX dtypes.u64 [72, 17]
76 Ops.LOAD dtypes.u64 [75]
77 Ops.REFPARAM dtypes.f32 [24, 76] ParamArg(slot=1, dtype=dtypes.f32)
78 Ops.INDEX dtypes.f32 [77, 29]
79 Ops.LOAD dtypes.f32 [78]
80 Ops.REFPARAM dtypes.f32 [0, 74] ParamArg(slot=0, dtype=dtypes.f32)
81 Ops.AFTER dtypes.f32 [80, 3]
82 Ops.INDEX dtypes.f32 [81, 5]
83 Ops.MUL dtypes.f32 [79, 32]
84 Ops.STORE dtypes.void [23, 83]
85 Ops.BARRIER dtypes.void [84]
86 Ops.AFTER dtypes.f32 [20, 85]
87 Ops.AFTER dtypes.i32 [10, 67]
88 Ops.AFTER dtypes.f32 [8, 5, 87]
89 Ops.INDEX dtypes.f32 [88, 10]
90 Ops.AFTER dtypes.i32 [2, 87]
91 Ops.AFTER dtypes.i32 [90, 87]
92 Ops.AFTER dtypes.i32 [13, 87]
93 Ops.STORE dtypes.void [89, 41]
94 Ops.RANGE dtypes.i32 [91] (AxisType.WEAK, 101, 0)
95 Ops.AFTER dtypes.i32 [92, 94]
96 Ops.SHL dtypes.i32 [94, 17]
97 Ops.RANGE dtypes.i32 [95] (AxisType.WEAK, 101, 1)
98 Ops.AFTER dtypes.f32 [8, 93, 94, 97]
99 Ops.INDEX dtypes.f32 [98, 10]
100 Ops.LOAD dtypes.f32 [99]
101 Ops.ADD dtypes.i32 [96, 97]
102 Ops.INDEX dtypes.f32 [86, 101]
103 Ops.LOAD dtypes.f32 [102]
104 Ops.ADD dtypes.f32 [100, 103]
105 Ops.STORE dtypes.void [99, 104]
106 Ops.END dtypes.void [105, 97]
107 Ops.END dtypes.void [106, 94]
108 Ops.AFTER dtypes.f32 [8, 107]
109 Ops.INDEX dtypes.f32 [108, 10]
110 Ops.LOAD dtypes.f32 [109]
111 Ops.STORE dtypes.void [82, 110]
112 Ops.LINEAR dtypes.void [70, 71, 7, 8, 19, 20, 72, 9, 10, 73, 74, 17, 75, 76, 0, 2, 3, 5, 12, 13, 14, 21, 22, 24, 77, 26, 27, 28, 29, 78, 79, 80, 81, 82, 11, 15, 16, 23, 32, 83, 84, 85, 40, 41, 86, 9, 10, 67, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 68, 69]
113 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_4_4_2(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[8];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+1));\n  int lidx0 = lid.x; /* 4 */\n  int gidx0 = gid.x; /* 4 */\n  int lidx1 = lid.y; /* 2 */\n  int alu0 = ((lidx0<<1)+lidx1);\n  float val2 = (*(((device float*)(val1))+(alu0+(gidx0<<3))));\n  *(buf1+alu0) = (val2*((float)(lidx1)));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if (((lidx0==0)&(lidx1==0))) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx101_0 = 0; Lidx101_0 < 4; Lidx101_0++) {\n      for (int Lidx101_1 = 0; Lidx101_1 < 2; Lidx101_1++) {\n        float val3 = (*(buf1+((Lidx101_0<<1)+Lidx101_1)));\n        *(buf0+0) = ((*(buf0+0))+val3);\n      }\n    }\n    *(((device float*)(val0))+gidx0) = (*(buf0+0));\n  }\n}"
114 Ops.PROGRAM dtypes.void [69, 112, 113] ProgramInfo(global_size=(4, 1, 1), local_size=(4, 2, 1), params=(%1, %25), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
115 Ops.SINK dtypes.void [66, 114]

