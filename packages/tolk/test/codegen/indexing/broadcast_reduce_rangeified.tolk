# tolk D77 golden=fd53010f421f48c936c711b965034bf7
0 Ops.CONST dtypes.weakint [] 32
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.CONST dtypes.weakint [] 4
3 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 0)
4 Ops.CONST dtypes.weakint [] 8
5 Ops.MUL dtypes.weakint [3, 4]
6 Ops.RANGE dtypes.weakint [4] (AxisType.WEAK, 1)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.INDEX dtypes.f32 [1, 7]
9 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
10 Ops.INDEX dtypes.f32 [9, 7]
11 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
12 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 2)
13 Ops.MUL dtypes.weakint [12, 4]
14 Ops.RANGE dtypes.weakint [4] (AxisType.WEAK, 3)
15 Ops.ADD dtypes.weakint [13, 14]
16 Ops.INDEX dtypes.f32 [11, 15]
17 Ops.REDUCE dtypes.f32 [16, 14] (Ops.MAX, 0)
18 Ops.STAGE dtypes.f32 [17, 12] StageOpts(device="CPU", removable=True, broadcast=True)
19 Ops.INDEX dtypes.f32 [18, 3]
20 Ops.CONST dtypes.weakfloat [] -1.0
21 Ops.MUL dtypes.f32 [19, 20]
22 Ops.ADD dtypes.f32 [10, 21]
23 Ops.STORE dtypes.void [8, 22]
24 Ops.END dtypes.void [23, 3, 6]
25 Ops.AFTER dtypes.f32 [1, 24]
26 Ops.SINK dtypes.void [25]

