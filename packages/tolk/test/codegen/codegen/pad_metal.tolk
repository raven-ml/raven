# tolk D486 D501 golden=714ceeae29a1dfadbebfc7fb5660c52e
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 288
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 5
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 6
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 4
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SPECIAL dtypes.i32 [10] "lidx1"
12 Ops.SHL dtypes.i32 [11, 10]
13 Ops.ADD dtypes.i32 [8, 12]
14 Ops.SPECIAL dtypes.i32 [10] "lidx0"
15 Ops.CONST dtypes.weakint [] 2
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.SHL dtypes.i32 [14, 16]
18 Ops.ADD dtypes.i32 [13, 17]
19 Ops.SHRINK dtypes.f32 [2, 18, 10]
20 Ops.CONST dtypes.weakint [] 225
21 Ops.PARAM dtypes.f32 [20] ParamArg(slot=1, dtype=dtypes.f32)
22 Ops.CONST dtypes.weakint [] 60
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.MUL dtypes.i32 [5, 23]
25 Ops.CONST dtypes.weakint [] 15
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.MUL dtypes.i32 [11, 26]
28 Ops.ADD dtypes.i32 [24, 27]
29 Ops.ADD dtypes.i32 [28, 17]
30 Ops.CONST dtypes.weakint [] -15
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.ADD dtypes.i32 [29, 31]
33 Ops.INDEX dtypes.f32 [21, 32]
34 Ops.CONST dtypes.weakfloat [] 0.0
35 Ops.CAST dtypes.f32 [34] dtypes.f32
36 Ops.CMPLT dtypes.bool [5, 10]
37 Ops.CONST dtypes.weakint [] 0
38 Ops.CAST dtypes.i32 [37] dtypes.i32
39 Ops.ADD dtypes.i32 [5, 11]
40 Ops.CMPLT dtypes.bool [38, 39]
41 Ops.AND dtypes.bool [36, 40]
42 Ops.LOAD dtypes.f32 [33, 35, 41]
43 Ops.CONST dtypes.weakfloat [] 2.0
44 Ops.CAST dtypes.f32 [43] dtypes.f32
45 Ops.MUL dtypes.f32 [42, 44]
46 Ops.CONST dtypes.weakint [] -14
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.ADD dtypes.i32 [29, 47]
49 Ops.INDEX dtypes.f32 [21, 48]
50 Ops.LOAD dtypes.f32 [49, 35, 41]
51 Ops.MUL dtypes.f32 [50, 44]
52 Ops.CONST dtypes.weakint [] -13
53 Ops.CAST dtypes.i32 [52] dtypes.i32
54 Ops.ADD dtypes.i32 [29, 53]
55 Ops.INDEX dtypes.f32 [21, 54]
56 Ops.LOAD dtypes.f32 [55, 35, 41]
57 Ops.MUL dtypes.f32 [56, 44]
58 Ops.CONST dtypes.weakint [] -12
59 Ops.CAST dtypes.i32 [58] dtypes.i32
60 Ops.ADD dtypes.i32 [29, 59]
61 Ops.INDEX dtypes.f32 [21, 60]
62 Ops.CONST dtypes.weakint [] 3
63 Ops.CAST dtypes.i32 [62] dtypes.i32
64 Ops.CMPLT dtypes.bool [14, 63]
65 Ops.AND dtypes.bool [41, 64]
66 Ops.LOAD dtypes.f32 [61, 35, 65]
67 Ops.MUL dtypes.f32 [66, 44]
68 Ops.STACK dtypes.f32 [45, 51, 57, 67]
69 Ops.SHL dtypes.i32 [5, 16]
70 Ops.ADD dtypes.i32 [69, 11]
71 Ops.CONST dtypes.weakint [] 18
72 Ops.CAST dtypes.i32 [71] dtypes.i32
73 Ops.CMPLT dtypes.bool [70, 72]
74 Ops.STORE dtypes.void [19, 68, 73]
75 Ops.AFTER dtypes.void [0, 74]
76 Ops.SINK dtypes.void [75] KernelInfo(name="E_5_4_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.PADTO, axis=0, arg=4), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
77 Ops.CONST dtypes.weakint [] 16
78 Ops.PARAM dtypes.u8 [77] ParamArg(slot=0, dtype=dtypes.u8, name="args")
79 Ops.BITCAST dtypes.u64 [78] dtypes.u64
80 Ops.INDEX dtypes.u64 [79, 38]
81 Ops.LOAD dtypes.u64 [80]
82 Ops.REFPARAM dtypes.f32 [1, 81] ParamArg(slot=0, dtype=dtypes.f32)
83 Ops.SHRINK dtypes.f32 [82, 18, 10]
84 Ops.CONST dtypes.weakint [] 1
85 Ops.CAST dtypes.i32 [84] dtypes.i32
86 Ops.INDEX dtypes.u64 [79, 85]
87 Ops.LOAD dtypes.u64 [86]
88 Ops.REFPARAM dtypes.f32 [20, 87] ParamArg(slot=1, dtype=dtypes.f32)
89 Ops.INDEX dtypes.f32 [88, 32]
90 Ops.LOAD dtypes.f32 [89, 35, 41]
91 Ops.MUL dtypes.f32 [90, 44]
92 Ops.INDEX dtypes.f32 [88, 48]
93 Ops.LOAD dtypes.f32 [92, 35, 41]
94 Ops.MUL dtypes.f32 [93, 44]
95 Ops.INDEX dtypes.f32 [88, 54]
96 Ops.LOAD dtypes.f32 [95, 35, 41]
97 Ops.MUL dtypes.f32 [96, 44]
98 Ops.INDEX dtypes.f32 [88, 60]
99 Ops.LOAD dtypes.f32 [98, 35, 65]
100 Ops.MUL dtypes.f32 [99, 44]
101 Ops.STACK dtypes.f32 [91, 94, 97, 100]
102 Ops.STORE dtypes.void [83, 101]
103 Ops.AFTER dtypes.void [0, 102]
104 Ops.SINK dtypes.void [103] KernelInfo(name="E_5_4_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.PADTO, axis=0, arg=4), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=1040, lds=2560, mem=2052), optimized=True)
105 Ops.IF dtypes.void [73, 83]
106 Ops.ENDIF dtypes.void [105]
107 Ops.LINEAR dtypes.void [77, 78, 79, 37, 38, 80, 81, 84, 85, 86, 87, 3, 4, 5, 9, 10, 11, 14, 15, 16, 17, 20, 88, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 89, 34, 35, 36, 39, 40, 41, 90, 46, 47, 48, 92, 93, 52, 53, 54, 95, 96, 58, 59, 60, 98, 62, 63, 64, 65, 99, 0, 1, 82, 6, 7, 8, 12, 13, 18, 83, 43, 44, 91, 94, 97, 100, 101, 69, 70, 71, 72, 73, 105, 102, 106, 103, 104]
108 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_5_4_4_4(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+1));\n  int gidx0 = gid.x; /* 5 */\n  int lidx1 = lid.y; /* 4 */\n  int lidx0 = lid.x; /* 4 */\n  int alu0 = (lidx0<<2);\n  int alu1 = ((gidx0*60)+(lidx1*15)+alu0);\n  bool alu2 = ((gidx0<4)&(0<(gidx0+lidx1)));\n  float val2 = (alu2?*(((device float*)(val1))+(alu1+-15)):0.0f);\n  float val3 = (alu2?*(((device float*)(val1))+(alu1+-14)):0.0f);\n  float val4 = (alu2?*(((device float*)(val1))+(alu1+-13)):0.0f);\n  float val5 = ((alu2&(lidx0<3))?*(((device float*)(val1))+(alu1+-12)):0.0f);\n  if ((((gidx0<<2)+lidx1)<18)) {\n    *((device float4*)((((device float*)(val0))+((gidx0<<6)+(lidx1<<4)+alu0)))) = float4((val2*2.0f),(val3*2.0f),(val4*2.0f),(val5*2.0f));\n  }\n}"
109 Ops.PROGRAM dtypes.void [104, 107, 108] ProgramInfo(global_size=(5, 1, 1), local_size=(4, 4, 1), params=(%2, %21), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
110 Ops.SINK dtypes.void [76, 109]

