# tolk D77 golden=ed889394f4d9c1a2ad2b60c04aaf6b4d
0 Ops.CONST dtypes.weakint [] 256
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.CONST dtypes.weakint [] 16
3 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 0)
4 Ops.MUL dtypes.weakint [3, 2]
5 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 1)
6 Ops.ADD dtypes.weakint [4, 5]
7 Ops.INDEX dtypes.f32 [1, 6]
8 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
9 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 3)
10 Ops.MUL dtypes.weakint [9, 2]
11 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 5)
12 Ops.ADD dtypes.weakint [10, 11]
13 Ops.INDEX dtypes.f32 [8, 12]
14 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
15 Ops.MUL dtypes.weakint [11, 2]
16 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 4)
17 Ops.ADD dtypes.weakint [15, 16]
18 Ops.INDEX dtypes.f32 [14, 17]
19 Ops.MUL dtypes.f32 [13, 18]
20 Ops.REDUCE dtypes.f32 [19, 11] (Ops.ADD, 0)
21 Ops.STAGE dtypes.f32 [20, 9, 16] StageOpts(device="CPU", removable=True, broadcast=True)
22 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 2)
23 Ops.INDEX dtypes.f32 [21, 3, 22]
24 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
25 Ops.MUL dtypes.weakint [22, 2]
26 Ops.ADD dtypes.weakint [25, 5]
27 Ops.INDEX dtypes.f32 [24, 26]
28 Ops.MUL dtypes.f32 [23, 27]
29 Ops.REDUCE dtypes.f32 [28, 22] (Ops.ADD, 0)
30 Ops.STORE dtypes.void [7, 29]
31 Ops.END dtypes.void [30, 3, 5]
32 Ops.AFTER dtypes.f32 [1, 31]
33 Ops.SINK dtypes.void [32]

