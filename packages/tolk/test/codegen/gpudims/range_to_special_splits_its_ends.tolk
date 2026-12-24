# tolk D744 golden=4e46f0aa0b6b4aae5222d7de9f8f1ea7
0 Ops.CONST dtypes.weakint [] 4096
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 256
3 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 0)
4 Ops.CONST dtypes.weakint [] 4
5 Ops.MUL dtypes.weakint [3, 4]
6 Ops.RANGE dtypes.weakint [4] (AxisType.GLOBAL, 1)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.INDEX dtypes.f32 [1, 7]
9 Ops.CONST dtypes.weakfloat [] 1.0
10 Ops.CAST dtypes.f32 [9] dtypes.f32
11 Ops.STORE dtypes.void [8, 10]
12 Ops.END dtypes.void [11, 3, 6]
13 Ops.SINK dtypes.void [12] KernelInfo()
14 Ops.SPECIAL dtypes.weakint [2] "gidx0"
15 Ops.MUL dtypes.weakint [14, 4]
16 Ops.SPECIAL dtypes.weakint [4] "gidx1"
17 Ops.ADD dtypes.weakint [15, 16]
18 Ops.INDEX dtypes.f32 [1, 17]
19 Ops.STORE dtypes.void [18, 10]
20 Ops.SINK dtypes.void [19] KernelInfo()
21 Ops.SINK dtypes.void [13, 20]

