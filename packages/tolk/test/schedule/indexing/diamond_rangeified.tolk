# tolk D77 D137 golden=692b6ea66c899dfcd09720979884c1fd
0 Ops.CONST dtypes.weakint [] 8
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
3 Ops.INDEX dtypes.f32 [1, 2]
4 Ops.CONST dtypes.weakint [] 64
5 Ops.PARAM dtypes.f32 [4] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
6 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 8)
7 Ops.MUL dtypes.weakint [6, 0]
8 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 9)
9 Ops.ADD dtypes.weakint [7, 8]
10 Ops.INDEX dtypes.f32 [5, 9]
11 Ops.CONST dtypes.weakfloat [] 1.4426950408889634
12 Ops.MUL dtypes.f32 [10, 11]
13 Ops.EXP2 dtypes.f32 [12]
14 Ops.STAGE dtypes.f32 [13, 6, 8] StageOpts(device="CPU", removable=True, broadcast=True)
15 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 5)
16 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 4)
17 Ops.INDEX dtypes.f32 [14, 15, 16]
18 Ops.REDUCE dtypes.f32 [17, 15] (Ops.ADD, 0)
19 Ops.STAGE dtypes.f32 [18, 16] StageOpts(device="CPU", removable=True, broadcast=True)
20 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 3)
21 Ops.INDEX dtypes.f32 [19, 20]
22 Ops.INDEX dtypes.f32 [14, 2, 20]
23 Ops.MUL dtypes.f32 [21, 22]
24 Ops.REDUCE dtypes.f32 [23, 20] (Ops.ADD, 0)
25 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 1)
26 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 2)
27 Ops.INDEX dtypes.f32 [14, 25, 26]
28 Ops.REDUCE dtypes.f32 [27, 25, 26] (Ops.MAX, 0)
29 Ops.STAGE dtypes.f32 [28] StageOpts(device="CPU", removable=True, broadcast=True)
30 Ops.INDEX dtypes.f32 [29]
31 Ops.ADD dtypes.f32 [24, 30]
32 Ops.STORE dtypes.void [3, 31]
33 Ops.END dtypes.void [32, 2]
34 Ops.AFTER dtypes.f32 [1, 33]
35 Ops.SINK dtypes.void [34]

