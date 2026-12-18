# tolk D77 golden=ea6e27d95a0a5d4d07123766a7430ef4
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.CONST dtypes.weakint [] 2
3 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 0)
4 Ops.CONST dtypes.weakint [] 8
5 Ops.MUL dtypes.weakint [3, 4]
6 Ops.RANGE dtypes.weakint [4] (AxisType.WEAK, 1)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.INDEX dtypes.f32 [1, 7]
9 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
10 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 4)
11 Ops.MUL dtypes.weakint [10, 4]
12 Ops.RANGE dtypes.weakint [4] (AxisType.WEAK, 5)
13 Ops.ADD dtypes.weakint [11, 12]
14 Ops.INDEX dtypes.f32 [9, 13]
15 Ops.STAGE dtypes.f32 [14, 10, 12] StageOpts(device="CPU", removable=True)
16 Ops.INDEX dtypes.f32 [15, 3, 6]
17 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 2)
18 Ops.RANGE dtypes.weakint [4] (AxisType.WEAK, 3)
19 Ops.INDEX dtypes.f32 [15, 17, 18]
20 Ops.MUL dtypes.f32 [19, 19]
21 Ops.REDUCE dtypes.f32 [20, 18] (Ops.ADD, 0)
22 Ops.CONST dtypes.weakfloat [] 8.0
23 Ops.RECIP dtypes.weakfloat [22]
24 Ops.MUL dtypes.f32 [21, 23]
25 Ops.CONST dtypes.weakfloat [] 1e-05
26 Ops.ADD dtypes.f32 [24, 25]
27 Ops.SQRT dtypes.f32 [26]
28 Ops.CONST dtypes.weakint [] 0
29 Ops.STAGE dtypes.f32 [27, 17, 28] StageOpts(device="CPU", removable=True, broadcast=True)
30 Ops.INDEX dtypes.f32 [29, 3, 28]
31 Ops.RECIP dtypes.f32 [30]
32 Ops.MUL dtypes.f32 [16, 31]
33 Ops.PARAM dtypes.f32 [4] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
34 Ops.INDEX dtypes.f32 [33, 6]
35 Ops.MUL dtypes.f32 [32, 34]
36 Ops.STORE dtypes.void [8, 35]
37 Ops.END dtypes.void [36, 3, 6]
38 Ops.AFTER dtypes.f32 [1, 37]
39 Ops.SINK dtypes.void [38]

