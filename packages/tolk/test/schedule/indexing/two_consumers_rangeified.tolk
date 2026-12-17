# tolk D137 golden=bd60010d13292831c023ecdb562f7d1c
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
3 Ops.INDEX dtypes.f32 [1, 2]
4 Ops.CONST dtypes.weakint [] 16
5 Ops.PARAM dtypes.f32 [4] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
6 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 2)
7 Ops.MUL dtypes.weakint [6, 0]
8 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 3)
9 Ops.ADD dtypes.weakint [7, 8]
10 Ops.INDEX dtypes.f32 [5, 9]
11 Ops.CONST dtypes.weakfloat [] 1.4426950408889634
12 Ops.MUL dtypes.f32 [10, 11]
13 Ops.EXP2 dtypes.f32 [12]
14 Ops.STAGE dtypes.f32 [13, 6, 8] StageOpts(device="CPU", removable=True)
15 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 1)
16 Ops.INDEX dtypes.f32 [14, 15, 2]
17 Ops.REDUCE dtypes.f32 [16, 15] (Ops.ADD, 0)
18 Ops.INDEX dtypes.f32 [14, 2, 15]
19 Ops.REDUCE dtypes.f32 [18, 15] (Ops.ADD, 0)
20 Ops.ADD dtypes.f32 [17, 19]
21 Ops.STORE dtypes.void [3, 20]
22 Ops.END dtypes.void [21, 2]
23 Ops.AFTER dtypes.f32 [1, 22]
24 Ops.SINK dtypes.void [23]

