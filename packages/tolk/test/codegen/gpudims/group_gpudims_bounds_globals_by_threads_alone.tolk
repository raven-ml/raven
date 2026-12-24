# tolk D521 D744 golden=a2cee4782d4297c1bb9ba6aae11cb795
0 Ops.CONST dtypes.weakint [] 512
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 256
3 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 0)
4 Ops.RANGE dtypes.weakint [2] (AxisType.LOCAL, 1)
5 Ops.ADD dtypes.weakint [3, 4]
6 Ops.INDEX dtypes.f32 [1, 5]
7 Ops.CONST dtypes.weakfloat [] 1.0
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.STORE dtypes.void [6, 8]
10 Ops.END dtypes.void [9, 3, 4]
11 Ops.SINK dtypes.void [10] KernelInfo()
12 Ops.CONST dtypes.weakint [] 64
13 Ops.RANGE dtypes.weakint [12] (AxisType.GLOBAL, 1)
14 Ops.CONST dtypes.weakint [] 4
15 Ops.MUL dtypes.weakint [13, 14]
16 Ops.RANGE dtypes.weakint [14] (AxisType.GLOBAL, 2)
17 Ops.ADD dtypes.weakint [15, 16]
18 Ops.CONST dtypes.weakint [] 128
19 Ops.RANGE dtypes.weakint [18] (AxisType.LOCAL, 0)
20 Ops.CONST dtypes.weakint [] 2
21 Ops.MUL dtypes.weakint [19, 20]
22 Ops.RANGE dtypes.weakint [20] (AxisType.LOCAL, 1)
23 Ops.ADD dtypes.weakint [21, 22]
24 Ops.ADD dtypes.weakint [17, 23]
25 Ops.INDEX dtypes.f32 [1, 24]
26 Ops.STORE dtypes.void [25, 8]
27 Ops.END dtypes.void [26, 13, 16, 19, 22]
28 Ops.SINK dtypes.void [27] KernelInfo()
29 Ops.SINK dtypes.void [11, 28]

