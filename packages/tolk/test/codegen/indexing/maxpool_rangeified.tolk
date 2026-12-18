# tolk D77 golden=7547c7042e800cb43748503bc08f0d3d
0 Ops.CONST dtypes.weakint [] 32
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.CONST dtypes.weakint [] 4
3 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 1)
4 Ops.MUL dtypes.weakint [3, 2]
5 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 2)
6 Ops.ADD dtypes.weakint [4, 5]
7 Ops.CONST dtypes.weakint [] 2
8 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 0)
9 Ops.CONST dtypes.weakint [] 16
10 Ops.MUL dtypes.weakint [8, 9]
11 Ops.ADD dtypes.weakint [6, 10]
12 Ops.INDEX dtypes.f32 [1, 11]
13 Ops.CONST dtypes.bool [] True
14 Ops.CONST dtypes.weakint [] 128
15 Ops.PARAM dtypes.f32 [14] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
16 Ops.CONST dtypes.weakint [] 8
17 Ops.RANGE dtypes.weakint [16] (AxisType.WEAK, 6)
18 Ops.MUL dtypes.weakint [17, 16]
19 Ops.RANGE dtypes.weakint [16] (AxisType.WEAK, 7)
20 Ops.ADD dtypes.weakint [18, 19]
21 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 5)
22 Ops.CONST dtypes.weakint [] 64
23 Ops.MUL dtypes.weakint [21, 22]
24 Ops.ADD dtypes.weakint [20, 23]
25 Ops.INDEX dtypes.f32 [15, 24]
26 Ops.CONST dtypes.weakfloat [] -inf
27 Ops.WHERE dtypes.f32 [13, 25, 26]
28 Ops.CONST dtypes.weakint [] 0
29 Ops.STAGE dtypes.f32 [27, 28, 21, 17, 19] StageOpts(device="CPU", removable=True, broadcast=True)
30 Ops.MUL dtypes.weakint [3, 7]
31 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 3)
32 Ops.ADD dtypes.weakint [30, 31]
33 Ops.MUL dtypes.weakint [5, 7]
34 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 4)
35 Ops.ADD dtypes.weakint [33, 34]
36 Ops.INDEX dtypes.f32 [29, 28, 8, 32, 35]
37 Ops.REDUCE dtypes.f32 [36, 31, 34] (Ops.MAX, 0)
38 Ops.STORE dtypes.void [12, 37]
39 Ops.END dtypes.void [38, 8, 3, 5]
40 Ops.AFTER dtypes.f32 [1, 39]
41 Ops.SINK dtypes.void [40]

