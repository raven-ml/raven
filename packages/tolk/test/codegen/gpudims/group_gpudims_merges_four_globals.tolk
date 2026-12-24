# tolk D744 golden=4ef48f773290360c660850ff4458efcc
0 Ops.CONST dtypes.weakint [] 120
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 2
3 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 0)
4 Ops.CONST dtypes.weakint [] 3
5 Ops.MUL dtypes.weakint [3, 4]
6 Ops.RANGE dtypes.weakint [4] (AxisType.GLOBAL, 1)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.CONST dtypes.weakint [] 4
9 Ops.MUL dtypes.weakint [7, 8]
10 Ops.RANGE dtypes.weakint [8] (AxisType.GLOBAL, 2)
11 Ops.ADD dtypes.weakint [9, 10]
12 Ops.CONST dtypes.weakint [] 5
13 Ops.MUL dtypes.weakint [11, 12]
14 Ops.RANGE dtypes.weakint [12] (AxisType.GLOBAL, 3)
15 Ops.ADD dtypes.weakint [13, 14]
16 Ops.INDEX dtypes.f32 [1, 15]
17 Ops.CONST dtypes.weakfloat [] 1.0
18 Ops.CAST dtypes.f32 [17] dtypes.f32
19 Ops.STORE dtypes.void [16, 18]
20 Ops.END dtypes.void [19, 3, 6, 10, 14]
21 Ops.SINK dtypes.void [20] KernelInfo()
22 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 2)
23 Ops.MUL dtypes.weakint [22, 4]
24 Ops.ADD dtypes.weakint [23, 6]
25 Ops.MUL dtypes.weakint [24, 8]
26 Ops.CONST dtypes.weakint [] 20
27 Ops.RANGE dtypes.weakint [26] (AxisType.GLOBAL, 0)
28 Ops.MOD dtypes.weakint [27, 8]
29 Ops.ADD dtypes.weakint [25, 28]
30 Ops.MUL dtypes.weakint [29, 12]
31 Ops.DIV dtypes.weakint [27, 8]
32 Ops.ADD dtypes.weakint [30, 31]
33 Ops.INDEX dtypes.f32 [1, 32]
34 Ops.STORE dtypes.void [33, 18]
35 Ops.END dtypes.void [34, 22, 6, 27]
36 Ops.SINK dtypes.void [35] KernelInfo()
37 Ops.SINK dtypes.void [21, 36]

