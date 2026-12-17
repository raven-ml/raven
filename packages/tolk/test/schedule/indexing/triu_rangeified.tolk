# tolk D77 golden=4f611320e07b8b49b7e7a879e7a19ef5
0 Ops.CONST dtypes.weakint [] 36
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.CONST dtypes.weakint [] 6
3 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 0)
4 Ops.MUL dtypes.weakint [3, 2]
5 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 1)
6 Ops.ADD dtypes.weakint [4, 5]
7 Ops.INDEX dtypes.f32 [1, 6]
8 Ops.CONST dtypes.bool [] True
9 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 4)
10 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 5)
11 Ops.ADD dtypes.weakint [9, 10]
12 Ops.CONST dtypes.weakint [] 5
13 Ops.CMPLT dtypes.bool [11, 12]
14 Ops.CONST dtypes.bool [] False
15 Ops.CMPEQ dtypes.bool [13, 14]
16 Ops.AND dtypes.bool [8, 15]
17 Ops.CONST dtypes.weakint [] 1
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.CONST dtypes.weakint [] 0
20 Ops.WHERE dtypes.i32 [16, 18, 19]
21 Ops.REDUCE dtypes.i32 [20, 10] (Ops.ADD, 0)
22 Ops.STAGE dtypes.i32 [21, 9] StageOpts(device="CPU", removable=True, broadcast=True)
23 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 3)
24 Ops.INDEX dtypes.i32 [22, 23]
25 Ops.CONST dtypes.weakint [] -1
26 Ops.ADD dtypes.i32 [24, 25]
27 Ops.STAGE dtypes.i32 [26, 23] StageOpts(device="CPU", removable=True, broadcast=True)
28 Ops.INDEX dtypes.i32 [27, 5]
29 Ops.INDEX dtypes.i32 [27, 3]
30 Ops.ADD dtypes.i32 [29, 17]
31 Ops.CMPLT dtypes.bool [28, 30]
32 Ops.CMPEQ dtypes.bool [31, 14]
33 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
34 Ops.INDEX dtypes.f32 [33, 6]
35 Ops.CONST dtypes.weakfloat [] 0.0
36 Ops.CAST dtypes.f32 [35] dtypes.f32
37 Ops.WHERE dtypes.f32 [32, 34, 36]
38 Ops.STORE dtypes.void [7, 37]
39 Ops.END dtypes.void [38, 3, 5]
40 Ops.AFTER dtypes.f32 [1, 39]
41 Ops.SINK dtypes.void [40]

