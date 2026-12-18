# tolk D89 D342 golden=0f3b6ae13067b10acf742e9e038ebf80
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 16
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 8
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.INDEX dtypes.f32 [2, 5]
7 Ops.CONST dtypes.weakint [] 256
8 Ops.PARAM dtypes.f32 [7] ParamArg(slot=2, dtype=dtypes.f32)
9 Ops.CONST dtypes.weakint [] 2
10 Ops.PARAM dtypes.i32 [9] ParamArg(slot=1, dtype=dtypes.i32)
11 Ops.CONST dtypes.weakint [] 0
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.CAST dtypes.i32 [9] dtypes.i32
14 Ops.SHRINK dtypes.i32 [10, 12, 13]
15 Ops.LOAD dtypes.i32 [14]
16 Ops.INDEX dtypes.i32 [15, 12]
17 Ops.CAST dtypes.u32 [16] dtypes.u32
18 Ops.CONST dtypes.weakint [] 3
19 Ops.CAST dtypes.u32 [18] dtypes.u32
20 Ops.SHL dtypes.u32 [17, 19]
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.CAST dtypes.u32 [21] dtypes.u32
23 Ops.CAST dtypes.u32 [5] dtypes.u32
24 Ops.ADD dtypes.u32 [22, 23]
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.INDEX dtypes.f32 [8, 25]
27 Ops.CONST dtypes.weakfloat [] 0.0
28 Ops.CAST dtypes.f32 [27] dtypes.f32
29 Ops.CONST dtypes.weakint [] -1
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.CMPLT dtypes.bool [30, 16]
32 Ops.CONST dtypes.weakint [] 32
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.CMPLT dtypes.bool [16, 33]
35 Ops.AND dtypes.bool [31, 34]
36 Ops.LOAD dtypes.f32 [26, 28, 35]
37 Ops.STORE dtypes.void [6, 36]
38 Ops.ADD dtypes.i32 [5, 4]
39 Ops.INDEX dtypes.f32 [2, 38]
40 Ops.CONST dtypes.weakint [] 1
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.INDEX dtypes.i32 [15, 41]
43 Ops.CAST dtypes.u32 [42] dtypes.u32
44 Ops.SHL dtypes.u32 [43, 19]
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.CAST dtypes.u32 [45] dtypes.u32
47 Ops.ADD dtypes.u32 [46, 23]
48 Ops.CAST dtypes.i32 [47] dtypes.i32
49 Ops.INDEX dtypes.f32 [8, 48]
50 Ops.CMPLT dtypes.bool [30, 42]
51 Ops.CMPLT dtypes.bool [42, 33]
52 Ops.AND dtypes.bool [50, 51]
53 Ops.LOAD dtypes.f32 [49, 28, 52]
54 Ops.STORE dtypes.void [39, 53]
55 Ops.AFTER dtypes.void [0, 37, 54]
56 Ops.SINK dtypes.void [55] KernelInfo(name="E_8_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), optimized=True)
57 Ops.CONST dtypes.weakint [] 24
58 Ops.PARAM dtypes.u8 [57] ParamArg(slot=0, dtype=dtypes.u8, name="args")
59 Ops.BITCAST dtypes.u64 [58] dtypes.u64
60 Ops.INDEX dtypes.u64 [59, 12]
61 Ops.LOAD dtypes.u64 [60]
62 Ops.REFPARAM dtypes.f32 [1, 61] ParamArg(slot=0, dtype=dtypes.f32)
63 Ops.INDEX dtypes.f32 [62, 5]
64 Ops.INDEX dtypes.u64 [59, 13]
65 Ops.LOAD dtypes.u64 [64]
66 Ops.REFPARAM dtypes.f32 [7, 65] ParamArg(slot=2, dtype=dtypes.f32)
67 Ops.INDEX dtypes.u64 [59, 41]
68 Ops.LOAD dtypes.u64 [67]
69 Ops.REFPARAM dtypes.i32 [9, 68] ParamArg(slot=1, dtype=dtypes.i32)
70 Ops.SHRINK dtypes.i32 [69, 12, 13]
71 Ops.LOAD dtypes.i32 [70]
72 Ops.INDEX dtypes.i32 [71, 12]
73 Ops.CAST dtypes.u32 [72] dtypes.u32
74 Ops.SHL dtypes.u32 [73, 19]
75 Ops.CAST dtypes.i32 [74] dtypes.i32
76 Ops.CAST dtypes.u32 [75] dtypes.u32
77 Ops.ADD dtypes.u32 [76, 23]
78 Ops.CAST dtypes.i32 [77] dtypes.i32
79 Ops.INDEX dtypes.f32 [66, 78]
80 Ops.CMPLT dtypes.bool [30, 72]
81 Ops.CMPLT dtypes.bool [72, 33]
82 Ops.AND dtypes.bool [80, 81]
83 Ops.LOAD dtypes.f32 [79, 28, 82]
84 Ops.STORE dtypes.void [63, 83]
85 Ops.INDEX dtypes.f32 [62, 38]
86 Ops.INDEX dtypes.i32 [71, 41]
87 Ops.CAST dtypes.u32 [86] dtypes.u32
88 Ops.SHL dtypes.u32 [87, 19]
89 Ops.CAST dtypes.i32 [88] dtypes.i32
90 Ops.CAST dtypes.u32 [89] dtypes.u32
91 Ops.ADD dtypes.u32 [90, 23]
92 Ops.CAST dtypes.i32 [91] dtypes.i32
93 Ops.INDEX dtypes.f32 [66, 92]
94 Ops.CMPLT dtypes.bool [30, 86]
95 Ops.CMPLT dtypes.bool [86, 33]
96 Ops.AND dtypes.bool [94, 95]
97 Ops.LOAD dtypes.f32 [93, 28, 96]
98 Ops.STORE dtypes.void [85, 97]
99 Ops.AFTER dtypes.void [0, 84, 98]
100 Ops.SINK dtypes.void [99] KernelInfo(name="E_8_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), estimates=Estimates(ops=48, lds=136, mem=136), optimized=True)
101 Ops.LINEAR dtypes.void [57, 58, 59, 11, 12, 60, 61, 9, 13, 64, 65, 40, 41, 67, 68, 69, 70, 71, 3, 4, 5, 7, 66, 72, 73, 18, 19, 74, 75, 76, 23, 77, 78, 79, 27, 28, 29, 30, 80, 32, 33, 81, 82, 83, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 0, 1, 62, 63, 38, 85, 84, 98, 99, 100]
102 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_8_2(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  unsigned long val2 = (*(((device unsigned long*)(args_24))+1));\n  int2 val3 = (*((device int2*)((((device int*)(val2))+0))));\n  int lidx0 = lid.x; /* 8 */\n  uint cast0 = ((uint)(lidx0));\n  float val4 = (((-1<val3.x)&(val3.x<32))?*(((device float*)(val1))+((int)((((uint)(((int)((((uint)(val3.x))<<3u)))))+cast0)))):0.0f);\n  float val5 = (((-1<val3.y)&(val3.y<32))?*(((device float*)(val1))+((int)((((uint)(((int)((((uint)(val3.y))<<3u)))))+cast0)))):0.0f);\n  *(((device float*)(val0))+lidx0) = val4;\n  *(((device float*)(val0))+(lidx0+8)) = val5;\n}"
103 Ops.PROGRAM dtypes.void [100, 101, 102] ProgramInfo(local_size=(8, 1, 1), params=(%2, %10, %8), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
104 Ops.SINK dtypes.void [56, 103]

