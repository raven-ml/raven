# tolk D27 golden=79cf69269088148193db77809d9e23c3
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 8
2 Ops.PARAM dtypes.fp8e4m3fnuz [1] ParamArg(slot=0, dtype=dtypes.fp8e4m3fnuz)
3 Ops.CONST dtypes.weakint [] 2
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.RANGE dtypes.i32 [4] (AxisType.WEAK, 0)
6 Ops.SHL dtypes.i32 [5, 3]
7 Ops.CONST dtypes.weakint [] 4
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.SHRINK dtypes.fp8e4m3fnuz [2, 6, 8]
10 Ops.PARAM dtypes.u8 [1] ParamArg(slot=1, dtype=dtypes.u8)
11 Ops.INDEX dtypes.u8 [10, 6]
12 Ops.LOAD dtypes.u8 [11]
13 Ops.CONST dtypes.weakint [] 0
14 Ops.CMPEQ dtypes.bool [12, 13]
15 Ops.PARAM dtypes.fp8e4m3fnuz [1] ParamArg(slot=3, dtype=dtypes.fp8e4m3fnuz)
16 Ops.SHRINK dtypes.fp8e4m3fnuz [15, 6, 8]
17 Ops.LOAD dtypes.fp8e4m3fnuz [16]
18 Ops.CAST dtypes.i32 [13] dtypes.i32
19 Ops.INDEX dtypes.fp8e4m3fnuz [17, 18]
20 Ops.PARAM dtypes.fp8e4m3fnuz [1] ParamArg(slot=2, dtype=dtypes.fp8e4m3fnuz)
21 Ops.SHRINK dtypes.fp8e4m3fnuz [20, 6, 8]
22 Ops.LOAD dtypes.fp8e4m3fnuz [21]
23 Ops.INDEX dtypes.fp8e4m3fnuz [22, 18]
24 Ops.WHERE dtypes.fp8e4m3fnuz [14, 19, 23]
25 Ops.CONST dtypes.weakint [] 1
26 Ops.ADD dtypes.i32 [6, 25]
27 Ops.INDEX dtypes.u8 [10, 26]
28 Ops.LOAD dtypes.u8 [27]
29 Ops.CMPEQ dtypes.bool [28, 13]
30 Ops.CAST dtypes.i32 [25] dtypes.i32
31 Ops.INDEX dtypes.fp8e4m3fnuz [17, 30]
32 Ops.INDEX dtypes.fp8e4m3fnuz [22, 30]
33 Ops.WHERE dtypes.fp8e4m3fnuz [29, 31, 32]
34 Ops.ADD dtypes.i32 [6, 3]
35 Ops.INDEX dtypes.u8 [10, 34]
36 Ops.LOAD dtypes.u8 [35]
37 Ops.CMPEQ dtypes.bool [36, 13]
38 Ops.INDEX dtypes.fp8e4m3fnuz [17, 4]
39 Ops.INDEX dtypes.fp8e4m3fnuz [22, 4]
40 Ops.WHERE dtypes.fp8e4m3fnuz [37, 38, 39]
41 Ops.CONST dtypes.weakint [] 3
42 Ops.ADD dtypes.i32 [6, 41]
43 Ops.INDEX dtypes.u8 [10, 42]
44 Ops.LOAD dtypes.u8 [43]
45 Ops.CMPEQ dtypes.bool [44, 13]
46 Ops.CAST dtypes.i32 [41] dtypes.i32
47 Ops.INDEX dtypes.fp8e4m3fnuz [17, 46]
48 Ops.INDEX dtypes.fp8e4m3fnuz [22, 46]
49 Ops.WHERE dtypes.fp8e4m3fnuz [45, 47, 48]
50 Ops.STACK dtypes.fp8e4m3fnuz [24, 33, 40, 49]
51 Ops.STORE dtypes.void [9, 50]
52 Ops.AFTER dtypes.void [0, 51]
53 Ops.END dtypes.void [52, 5]
54 Ops.SINK dtypes.void [53] KernelInfo(name="E_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),), optimized=True)
55 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8)
56 Ops.SHRINK dtypes.u8 [55, 6, 8]
57 Ops.PARAM dtypes.u8 [1] ParamArg(slot=3, dtype=dtypes.u8)
58 Ops.SHRINK dtypes.u8 [57, 6, 8]
59 Ops.LOAD dtypes.u8 [58]
60 Ops.INDEX dtypes.u8 [59, 18]
61 Ops.PARAM dtypes.u8 [1] ParamArg(slot=2, dtype=dtypes.u8)
62 Ops.SHRINK dtypes.u8 [61, 6, 8]
63 Ops.LOAD dtypes.u8 [62]
64 Ops.INDEX dtypes.u8 [63, 18]
65 Ops.WHERE dtypes.u8 [14, 60, 64]
66 Ops.INDEX dtypes.u8 [59, 30]
67 Ops.INDEX dtypes.u8 [63, 30]
68 Ops.WHERE dtypes.u8 [29, 66, 67]
69 Ops.INDEX dtypes.u8 [59, 4]
70 Ops.INDEX dtypes.u8 [63, 4]
71 Ops.WHERE dtypes.u8 [37, 69, 70]
72 Ops.INDEX dtypes.u8 [59, 46]
73 Ops.INDEX dtypes.u8 [63, 46]
74 Ops.WHERE dtypes.u8 [45, 72, 73]
75 Ops.STACK dtypes.u8 [65, 68, 71, 74]
76 Ops.STORE dtypes.void [56, 75]
77 Ops.AFTER dtypes.void [0, 76]
78 Ops.END dtypes.void [77, 5]
79 Ops.SINK dtypes.void [78] KernelInfo(name="E_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)),), optimized=True)
80 Ops.SINK dtypes.void [54, 79]

