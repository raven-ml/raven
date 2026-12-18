# tolk D486 golden=8e59cc64ef128724155fc3416f5f077f
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 1024
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 2
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 6
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 16
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SPECIAL dtypes.i32 [10] "lidx0"
12 Ops.SHL dtypes.i32 [11, 4]
13 Ops.ADD dtypes.i32 [8, 12]
14 Ops.CONST dtypes.weakint [] 8
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.SPECIAL dtypes.i32 [15] "lidx1"
17 Ops.CONST dtypes.weakint [] 7
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.SHL dtypes.i32 [16, 18]
20 Ops.ADD dtypes.i32 [13, 19]
21 Ops.CONST dtypes.weakint [] 4
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.SHRINK dtypes.f32 [2, 20, 22]
24 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
25 Ops.SHRINK dtypes.f32 [24, 20, 22]
26 Ops.LOAD dtypes.f32 [25]
27 Ops.CONST dtypes.weakint [] 0
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.INDEX dtypes.f32 [26, 28]
30 Ops.PARAM dtypes.f32 [14] ParamArg(slot=2, dtype=dtypes.f32)
31 Ops.INDEX dtypes.f32 [30, 16]
32 Ops.LOAD dtypes.f32 [31]
33 Ops.ADD dtypes.f32 [29, 32]
34 Ops.PARAM dtypes.f32 [14] ParamArg(slot=3, dtype=dtypes.f32)
35 Ops.INDEX dtypes.f32 [34, 16]
36 Ops.LOAD dtypes.f32 [35]
37 Ops.MUL dtypes.f32 [33, 36]
38 Ops.CONST dtypes.weakint [] 1
39 Ops.CAST dtypes.i32 [38] dtypes.i32
40 Ops.INDEX dtypes.f32 [26, 39]
41 Ops.ADD dtypes.f32 [40, 32]
42 Ops.MUL dtypes.f32 [41, 36]
43 Ops.INDEX dtypes.f32 [26, 4]
44 Ops.ADD dtypes.f32 [43, 32]
45 Ops.MUL dtypes.f32 [44, 36]
46 Ops.CONST dtypes.weakint [] 3
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.INDEX dtypes.f32 [26, 47]
49 Ops.ADD dtypes.f32 [48, 32]
50 Ops.MUL dtypes.f32 [49, 36]
51 Ops.STACK dtypes.f32 [37, 42, 45, 50]
52 Ops.STORE dtypes.void [23, 51]
53 Ops.AFTER dtypes.void [0, 52]
54 Ops.SINK dtypes.void [53] KernelInfo(name="E_2_16_8_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), optimized=True)
55 Ops.CONST dtypes.weakint [] 32
56 Ops.PARAM dtypes.u8 [55] ParamArg(slot=0, dtype=dtypes.u8, name="args")
57 Ops.BITCAST dtypes.u64 [56] dtypes.u64
58 Ops.INDEX dtypes.u64 [57, 28]
59 Ops.LOAD dtypes.u64 [58]
60 Ops.REFPARAM dtypes.f32 [1, 59] ParamArg(slot=0, dtype=dtypes.f32)
61 Ops.SHRINK dtypes.f32 [60, 20, 22]
62 Ops.INDEX dtypes.u64 [57, 39]
63 Ops.LOAD dtypes.u64 [62]
64 Ops.REFPARAM dtypes.f32 [1, 63] ParamArg(slot=1, dtype=dtypes.f32)
65 Ops.SHRINK dtypes.f32 [64, 20, 22]
66 Ops.LOAD dtypes.f32 [65]
67 Ops.INDEX dtypes.f32 [66, 28]
68 Ops.INDEX dtypes.u64 [57, 4]
69 Ops.LOAD dtypes.u64 [68]
70 Ops.REFPARAM dtypes.f32 [14, 69] ParamArg(slot=2, dtype=dtypes.f32)
71 Ops.INDEX dtypes.f32 [70, 16]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.ADD dtypes.f32 [67, 72]
74 Ops.INDEX dtypes.u64 [57, 47]
75 Ops.LOAD dtypes.u64 [74]
76 Ops.REFPARAM dtypes.f32 [14, 75] ParamArg(slot=3, dtype=dtypes.f32)
77 Ops.INDEX dtypes.f32 [76, 16]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.MUL dtypes.f32 [73, 78]
80 Ops.INDEX dtypes.f32 [66, 39]
81 Ops.ADD dtypes.f32 [80, 72]
82 Ops.MUL dtypes.f32 [81, 78]
83 Ops.INDEX dtypes.f32 [66, 4]
84 Ops.ADD dtypes.f32 [83, 72]
85 Ops.MUL dtypes.f32 [84, 78]
86 Ops.INDEX dtypes.f32 [66, 47]
87 Ops.ADD dtypes.f32 [86, 72]
88 Ops.MUL dtypes.f32 [87, 78]
89 Ops.STACK dtypes.f32 [79, 82, 85, 88]
90 Ops.STORE dtypes.void [61, 89]
91 Ops.AFTER dtypes.void [0, 90]
92 Ops.SINK dtypes.void [91] KernelInfo(name="E_2_16_8_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), estimates=Estimates(ops=2048, lds=10240, mem=8256), optimized=True)
93 Ops.LINEAR dtypes.void [55, 56, 57, 27, 28, 58, 59, 38, 39, 62, 63, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 64, 65, 66, 68, 69, 70, 71, 72, 46, 47, 74, 75, 76, 77, 78, 0, 60, 61, 67, 73, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92]
94 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_2_16_8_4(device unsigned char* args_32, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_32))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_32))+1));\n  int gidx0 = gid.x; /* 2 */\n  int lidx0 = lid.x; /* 16 */\n  int lidx1 = lid.y; /* 8 */\n  int alu0 = ((gidx0<<6)+(lidx0<<2)+(lidx1<<7));\n  float4 val2 = (*((device float4*)((((device float*)(val1))+alu0))));\n  unsigned long val3 = (*(((device unsigned long*)(args_32))+2));\n  float val4 = (*(((device float*)(val3))+lidx1));\n  unsigned long val5 = (*(((device unsigned long*)(args_32))+3));\n  float val6 = (*(((device float*)(val5))+lidx1));\n  *((device float4*)((((device float*)(val0))+alu0))) = float4(((val2.x+val4)*val6),((val2.y+val4)*val6),((val2.z+val4)*val6),((val2.w+val4)*val6));\n}"
95 Ops.PROGRAM dtypes.void [92, 93, 94] ProgramInfo(global_size=(2, 1, 1), local_size=(16, 8, 1), params=(%2, %24, %30, %34), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
96 Ops.SINK dtypes.void [54, 95]

