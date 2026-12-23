# tolk D563 golden=f31459811937a3fe36d97a4f8351c7dd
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
10 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
11 Ops.CONST dtypes.weakint [] 0
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.CMPEQ dtypes.bool [4, 12]
14 Ops.CAST dtypes.i32 [9] dtypes.i32
15 Ops.WHERE dtypes.i32 [13, 14, 12]
16 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
17 Ops.INDEX dtypes.f32 [16, 4]
18 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
19 Ops.AFTER dtypes.f32 [18, 4, 7]
20 Ops.INDEX dtypes.f32 [19, 12]
21 Ops.CONST dtypes.weakfloat [] 0.0
22 Ops.CAST dtypes.f32 [21] dtypes.f32
23 Ops.STORE dtypes.void [20, 22]
24 Ops.CONST dtypes.weakint [] 4
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.RANGE dtypes.i32 [25] (AxisType.WEAK, 0)
27 Ops.AFTER dtypes.f32 [18, 23, 26]
28 Ops.INDEX dtypes.f32 [27, 12]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.CONST dtypes.weakint [] 4096
31 Ops.PARAM dtypes.f32 [30] ParamArg(slot=1, dtype=dtypes.f32)
32 Ops.CONST dtypes.weakint [] 2
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.SHL dtypes.i32 [4, 33]
35 Ops.ADD dtypes.i32 [34, 26]
36 Ops.CONST dtypes.weakint [] 6
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.SHL dtypes.i32 [7, 37]
39 Ops.ADD dtypes.i32 [35, 38]
40 Ops.INDEX dtypes.f32 [31, 39]
41 Ops.LOAD dtypes.f32 [40]
42 Ops.ADD dtypes.f32 [29, 41]
43 Ops.STORE dtypes.void [28, 42]
44 Ops.END dtypes.void [43, 26]
45 Ops.AFTER dtypes.f32 [18, 44]
46 Ops.INDEX dtypes.f32 [45, 12]
47 Ops.LOAD dtypes.f32 [46]
48 Ops.STORE dtypes.void [17, 47]
49 Ops.BARRIER dtypes.void [48]
50 Ops.AFTER dtypes.i32 [15, 7, 4, 49]
51 Ops.AFTER dtypes.i32 [50, 44]
52 Ops.RANGE dtypes.i32 [51] (AxisType.LOOP, 103)
53 Ops.AFTER dtypes.f32 [10, 7, 52]
54 Ops.INDEX dtypes.f32 [53, 12]
55 Ops.STORE dtypes.void [54, 22]
56 Ops.AFTER dtypes.i32 [3, 52]
57 Ops.AFTER dtypes.i32 [56, 52]
58 Ops.RANGE dtypes.i32 [57] (AxisType.WEAK, 102)
59 Ops.AFTER dtypes.f32 [10, 55, 58]
60 Ops.INDEX dtypes.f32 [59, 12]
61 Ops.LOAD dtypes.f32 [60]
62 Ops.AFTER dtypes.f32 [16, 49]
63 Ops.INDEX dtypes.f32 [62, 58]
64 Ops.LOAD dtypes.f32 [63]
65 Ops.ADD dtypes.f32 [61, 64]
66 Ops.STORE dtypes.void [60, 65]
67 Ops.END dtypes.void [66, 58]
68 Ops.AFTER dtypes.f32 [10, 67]
69 Ops.INDEX dtypes.f32 [68, 12]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.STORE dtypes.void [8, 70]
72 Ops.END dtypes.void [71, 52]
73 Ops.SINK dtypes.void [72] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL, True)),), optimized=True)
74 Ops.IF dtypes.void [13]
75 Ops.ENDIF dtypes.void [74]
76 Ops.SINK dtypes.void [75] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL, True)),), estimates=Estimates(ops=21504, lds=90112, mem=16640), optimized=True)
77 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
78 Ops.BITCAST dtypes.u64 [77] dtypes.u64
79 Ops.INDEX dtypes.u64 [78, 14]
80 Ops.LOAD dtypes.u64 [79]
81 Ops.REFPARAM dtypes.f32 [30, 80] ParamArg(slot=1, dtype=dtypes.f32)
82 Ops.INDEX dtypes.f32 [81, 39]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.ADD dtypes.f32 [29, 83]
85 Ops.STORE dtypes.void [28, 84]
86 Ops.END dtypes.void [85, 26]
87 Ops.INDEX dtypes.u64 [78, 12]
88 Ops.LOAD dtypes.u64 [87]
89 Ops.AFTER dtypes.f32 [18, 86]
90 Ops.INDEX dtypes.f32 [89, 12]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.REFPARAM dtypes.f32 [0, 88] ParamArg(slot=0, dtype=dtypes.f32)
93 Ops.AFTER dtypes.f32 [92, 4]
94 Ops.INDEX dtypes.f32 [93, 7]
95 Ops.STORE dtypes.void [17, 91]
96 Ops.BARRIER dtypes.void [95]
97 Ops.AFTER dtypes.f32 [16, 96]
98 Ops.AFTER dtypes.i32 [12, 74]
99 Ops.AFTER dtypes.f32 [10, 7, 98]
100 Ops.INDEX dtypes.f32 [99, 12]
101 Ops.AFTER dtypes.i32 [3, 98]
102 Ops.AFTER dtypes.i32 [101, 98]
103 Ops.STORE dtypes.void [100, 22]
104 Ops.RANGE dtypes.i32 [102] (AxisType.WEAK, 102)
105 Ops.AFTER dtypes.f32 [10, 103, 104]
106 Ops.INDEX dtypes.f32 [105, 12]
107 Ops.LOAD dtypes.f32 [106]
108 Ops.INDEX dtypes.f32 [97, 104]
109 Ops.LOAD dtypes.f32 [108]
110 Ops.ADD dtypes.f32 [107, 109]
111 Ops.STORE dtypes.void [106, 110]
112 Ops.END dtypes.void [111, 104]
113 Ops.AFTER dtypes.f32 [10, 112]
114 Ops.INDEX dtypes.f32 [113, 12]
115 Ops.LOAD dtypes.f32 [114]
116 Ops.STORE dtypes.void [94, 115]
117 Ops.LINEAR dtypes.void [2, 77, 9, 10, 18, 16, 78, 14, 79, 80, 0, 11, 12, 3, 4, 6, 7, 19, 20, 21, 22, 24, 25, 30, 81, 32, 33, 34, 36, 37, 38, 23, 26, 27, 28, 29, 35, 39, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 13, 17, 95, 96, 97, 11, 12, 74, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 75, 76]
118 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_64_16_4(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  threadgroup __attribute__((aligned(16))) float buf2[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  int lidx0 = lid.x; /* 16 */\n  int gidx0 = gid.x; /* 64 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    float val1 = (*(((device float*)(val0))+((lidx0<<2)+Lidx0+(gidx0<<6))));\n    *(buf1+0) = ((*(buf1+0))+val1);\n  }\n  unsigned long val2 = (*(((device unsigned long*)(args_16))+0));\n  *(buf2+lidx0) = (*(buf1+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if ((lidx0==0)) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n      float val3 = (*(buf2+Lidx102));\n      *(buf0+0) = ((*(buf0+0))+val3);\n    }\n    *(((device float*)(val2))+gidx0) = (*(buf0+0));\n  }\n}"
119 Ops.PROGRAM dtypes.void [76, 117, 118] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %31), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
120 Ops.SINK dtypes.void [73, 119]

