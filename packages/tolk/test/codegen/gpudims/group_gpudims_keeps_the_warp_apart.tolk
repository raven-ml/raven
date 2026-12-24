# tolk D744 golden=2958ac47e8aadc7d72dd4c08d48c5fe0
0 Ops.CONST dtypes.weakint [] 4096
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 4
3 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 4)
4 Ops.CONST dtypes.weakint [] 32
5 Ops.MUL dtypes.weakint [3, 4]
6 Ops.RANGE dtypes.weakint [4] (AxisType.WARP, 0)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.CONST dtypes.weakint [] 2
9 Ops.MUL dtypes.weakint [7, 8]
10 Ops.RANGE dtypes.weakint [8] (AxisType.LOCAL, 1)
11 Ops.ADD dtypes.weakint [9, 10]
12 Ops.MUL dtypes.weakint [11, 8]
13 Ops.RANGE dtypes.weakint [8] (AxisType.LOCAL, 2)
14 Ops.ADD dtypes.weakint [12, 13]
15 Ops.MUL dtypes.weakint [14, 8]
16 Ops.RANGE dtypes.weakint [8] (AxisType.LOCAL, 3)
17 Ops.ADD dtypes.weakint [15, 16]
18 Ops.INDEX dtypes.f32 [1, 17]
19 Ops.CONST dtypes.weakfloat [] 1.0
20 Ops.CAST dtypes.f32 [19] dtypes.f32
21 Ops.STORE dtypes.void [18, 20]
22 Ops.END dtypes.void [21, 6, 10, 13, 16, 3]
23 Ops.SINK dtypes.void [22] KernelInfo()
24 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 0)
25 Ops.MUL dtypes.weakint [24, 4]
26 Ops.RANGE dtypes.weakint [4] (AxisType.LOCAL, 0)
27 Ops.ADD dtypes.weakint [25, 26]
28 Ops.MUL dtypes.weakint [27, 8]
29 Ops.RANGE dtypes.weakint [2] (AxisType.LOCAL, 1)
30 Ops.DIV dtypes.weakint [29, 8]
31 Ops.ADD dtypes.weakint [28, 30]
32 Ops.MUL dtypes.weakint [31, 8]
33 Ops.MOD dtypes.weakint [29, 8]
34 Ops.ADD dtypes.weakint [32, 33]
35 Ops.MUL dtypes.weakint [34, 8]
36 Ops.ADD dtypes.weakint [35, 13]
37 Ops.INDEX dtypes.f32 [1, 36]
38 Ops.STORE dtypes.void [37, 20]
39 Ops.END dtypes.void [38, 26, 29, 13, 24]
40 Ops.SINK dtypes.void [39] KernelInfo()
41 Ops.SINK dtypes.void [23, 40]

