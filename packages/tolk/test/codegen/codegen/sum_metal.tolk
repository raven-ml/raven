# tolk D89 D563 D735 golden=f31459811937a3fe36d97a4f8351c7dd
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
18 Ops.CONST dtypes.weakint [] 4096
19 Ops.PARAM dtypes.f32 [18] ParamArg(slot=1, dtype=dtypes.f32)
20 Ops.CONST dtypes.weakint [] 6
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.SHL dtypes.i32 [7, 21]
23 Ops.ADD dtypes.i32 [22, 4]
24 Ops.INDEX dtypes.f32 [19, 23]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.ADD dtypes.i32 [23, 3]
27 Ops.INDEX dtypes.f32 [19, 26]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.ADD dtypes.f32 [25, 28]
30 Ops.CONST dtypes.weakint [] 32
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.ADD dtypes.i32 [23, 31]
33 Ops.INDEX dtypes.f32 [19, 32]
34 Ops.LOAD dtypes.f32 [33]
35 Ops.ADD dtypes.f32 [29, 34]
36 Ops.CONST dtypes.weakint [] 48
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.ADD dtypes.i32 [23, 37]
39 Ops.INDEX dtypes.f32 [19, 38]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.ADD dtypes.f32 [35, 40]
42 Ops.STORE dtypes.void [17, 41]
43 Ops.BARRIER dtypes.void [42]
44 Ops.AFTER dtypes.i32 [15, 7, 4, 43]
45 Ops.RANGE dtypes.i32 [44] (AxisType.LOOP, 103)
46 Ops.AFTER dtypes.f32 [10, 7, 45]
47 Ops.INDEX dtypes.f32 [46, 12]
48 Ops.CONST dtypes.weakfloat [] 0.0
49 Ops.CAST dtypes.f32 [48] dtypes.f32
50 Ops.STORE dtypes.void [47, 49]
51 Ops.AFTER dtypes.i32 [3, 45]
52 Ops.AFTER dtypes.i32 [51, 45]
53 Ops.RANGE dtypes.i32 [52] (AxisType.WEAK, 102)
54 Ops.AFTER dtypes.f32 [10, 50, 53]
55 Ops.INDEX dtypes.f32 [54, 12]
56 Ops.LOAD dtypes.f32 [55]
57 Ops.AFTER dtypes.f32 [16, 43]
58 Ops.INDEX dtypes.f32 [57, 53]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.ADD dtypes.f32 [56, 59]
61 Ops.STORE dtypes.void [55, 60]
62 Ops.END dtypes.void [61, 53]
63 Ops.AFTER dtypes.f32 [10, 62]
64 Ops.INDEX dtypes.f32 [63, 12]
65 Ops.LOAD dtypes.f32 [64]
66 Ops.STORE dtypes.void [8, 65]
67 Ops.END dtypes.void [66, 45]
68 Ops.SINK dtypes.void [67] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), optimized=True)
69 Ops.IF dtypes.void [13]
70 Ops.ENDIF dtypes.void [69]
71 Ops.SINK dtypes.void [70] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=20480, lds=90112, mem=16640), optimized=True)
72 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
73 Ops.BITCAST dtypes.u64 [72] dtypes.u64
74 Ops.INDEX dtypes.u64 [73, 12]
75 Ops.LOAD dtypes.u64 [74]
76 Ops.INDEX dtypes.u64 [73, 14]
77 Ops.LOAD dtypes.u64 [76]
78 Ops.REFPARAM dtypes.f32 [18, 77] ParamArg(slot=1, dtype=dtypes.f32)
79 Ops.INDEX dtypes.f32 [78, 23]
80 Ops.LOAD dtypes.f32 [79]
81 Ops.INDEX dtypes.f32 [78, 26]
82 Ops.LOAD dtypes.f32 [81]
83 Ops.INDEX dtypes.f32 [78, 32]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.INDEX dtypes.f32 [78, 38]
86 Ops.LOAD dtypes.f32 [85]
87 Ops.REFPARAM dtypes.f32 [0, 75] ParamArg(slot=0, dtype=dtypes.f32)
88 Ops.AFTER dtypes.f32 [87, 4]
89 Ops.INDEX dtypes.f32 [88, 7]
90 Ops.ADD dtypes.f32 [80, 82]
91 Ops.ADD dtypes.f32 [90, 84]
92 Ops.ADD dtypes.f32 [91, 86]
93 Ops.STORE dtypes.void [17, 92]
94 Ops.BARRIER dtypes.void [93]
95 Ops.AFTER dtypes.f32 [16, 94]
96 Ops.AFTER dtypes.i32 [12, 69]
97 Ops.AFTER dtypes.f32 [10, 7, 96]
98 Ops.INDEX dtypes.f32 [97, 12]
99 Ops.AFTER dtypes.i32 [3, 96]
100 Ops.AFTER dtypes.i32 [99, 96]
101 Ops.STORE dtypes.void [98, 49]
102 Ops.RANGE dtypes.i32 [100] (AxisType.WEAK, 102)
103 Ops.AFTER dtypes.f32 [10, 101, 102]
104 Ops.INDEX dtypes.f32 [103, 12]
105 Ops.LOAD dtypes.f32 [104]
106 Ops.INDEX dtypes.f32 [95, 102]
107 Ops.LOAD dtypes.f32 [106]
108 Ops.ADD dtypes.f32 [105, 107]
109 Ops.STORE dtypes.void [104, 108]
110 Ops.END dtypes.void [109, 102]
111 Ops.AFTER dtypes.f32 [10, 110]
112 Ops.INDEX dtypes.f32 [111, 12]
113 Ops.LOAD dtypes.f32 [112]
114 Ops.STORE dtypes.void [89, 113]
115 Ops.LINEAR dtypes.void [2, 72, 9, 10, 16, 73, 11, 12, 74, 75, 14, 76, 77, 0, 3, 4, 6, 7, 18, 78, 20, 21, 22, 23, 79, 80, 26, 81, 82, 30, 31, 32, 83, 84, 36, 37, 38, 85, 86, 87, 88, 89, 13, 17, 90, 91, 92, 93, 94, 48, 49, 95, 11, 12, 69, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 70, 71]
116 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_64_16_4(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+1));\n  int lidx0 = lid.x; /* 16 */\n  int gidx0 = gid.x; /* 64 */\n  int alu0 = ((gidx0<<6)+lidx0);\n  float val2 = (*(((device float*)(val1))+alu0));\n  float val3 = (*(((device float*)(val1))+(alu0+16)));\n  float val4 = (*(((device float*)(val1))+(alu0+32)));\n  float val5 = (*(((device float*)(val1))+(alu0+48)));\n  *(buf1+lidx0) = (val2+val3+val4+val5);\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if ((lidx0==0)) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n      float val6 = (*(buf1+Lidx102));\n      *(buf0+0) = ((*(buf0+0))+val6);\n    }\n    *(((device float*)(val0))+gidx0) = (*(buf0+0));\n  }\n}"
117 Ops.PROGRAM dtypes.void [71, 115, 116] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %19), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
118 Ops.SINK dtypes.void [68, 117]

