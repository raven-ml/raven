# tolk D77 D137 golden=c8c9b76cd102fe48650d3bcf1c89ea3d
0 Ops.CONST dtypes.weakint [] 2
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 2)
3 Ops.INDEX dtypes.f32 [1, 2]
4 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
5 Ops.INDEX dtypes.f32 [4, 2]
6 Ops.CONST dtypes.weakfloat [] 1.0
7 Ops.ADD dtypes.f32 [5, 6]
8 Ops.STORE dtypes.void [3, 7]
9 Ops.END dtypes.void [8, 2]
10 Ops.AFTER dtypes.f32 [1, 9]
11 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
12 Ops.INDEX dtypes.f32 [4, 11]
13 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 1)
14 Ops.INDEX dtypes.f32 [10, 13]
15 Ops.REDUCE dtypes.f32 [14, 13] (Ops.ADD, 0)
16 Ops.STAGE dtypes.f32 [15] StageOpts(device="CPU", removable=True, broadcast=True)
17 Ops.INDEX dtypes.f32 [16]
18 Ops.STORE dtypes.void [12, 17]
19 Ops.END dtypes.void [18, 11]
20 Ops.AFTER dtypes.f32 [4, 19]
21 Ops.SINK dtypes.void [10, 20]

