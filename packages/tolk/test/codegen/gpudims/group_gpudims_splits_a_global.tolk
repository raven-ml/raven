# tolk D744 golden=0b578226b48bb20a2c4e13e3b82a56f1
0 Ops.CONST dtypes.weakint [] 4096
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 1024
3 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 0)
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakfloat [] 1.0
6 Ops.CAST dtypes.f32 [5] dtypes.f32
7 Ops.STORE dtypes.void [4, 6]
8 Ops.END dtypes.void [7, 3]
9 Ops.SINK dtypes.void [8] KernelInfo()
10 Ops.CONST dtypes.weakint [] 256
11 Ops.RANGE dtypes.weakint [10] (AxisType.GLOBAL, 0)
12 Ops.CONST dtypes.weakint [] 4
13 Ops.MUL dtypes.weakint [11, 12]
14 Ops.RANGE dtypes.weakint [12] (AxisType.GLOBAL, 1)
15 Ops.ADD dtypes.weakint [13, 14]
16 Ops.INDEX dtypes.f32 [1, 15]
17 Ops.STORE dtypes.void [16, 6]
18 Ops.END dtypes.void [17, 11, 14]
19 Ops.SINK dtypes.void [18] KernelInfo()
20 Ops.SINK dtypes.void [9, 19]

