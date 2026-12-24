# tolk D521 D744 golden=c2659defdb6989d2888a3e37674344fa
0 Ops.CONST dtypes.weakint [] 512
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 256
3 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 0)
4 Ops.RANGE dtypes.weakint [2] (AxisType.LOCAL, 1)
5 Ops.ADD dtypes.weakint [3, 4]
6 Ops.INDEX dtypes.f32 [1, 5]
7 Ops.CONST dtypes.weakfloat [] 1.0
8 Ops.STORE dtypes.void [6, 7]
9 Ops.END dtypes.void [8, 3, 4]
10 Ops.SINK dtypes.void [9] KernelInfo()
11 Ops.CONST dtypes.weakint [] 64
12 Ops.RANGE dtypes.weakint [11] (AxisType.GLOBAL, 1)
13 Ops.CONST dtypes.weakint [] 4
14 Ops.MUL dtypes.weakint [12, 13]
15 Ops.RANGE dtypes.weakint [13] (AxisType.GLOBAL, 2)
16 Ops.ADD dtypes.weakint [14, 15]
17 Ops.CONST dtypes.weakint [] 128
18 Ops.RANGE dtypes.weakint [17] (AxisType.LOCAL, 0)
19 Ops.CONST dtypes.weakint [] 2
20 Ops.MUL dtypes.weakint [18, 19]
21 Ops.RANGE dtypes.weakint [19] (AxisType.LOCAL, 1)
22 Ops.ADD dtypes.weakint [20, 21]
23 Ops.ADD dtypes.weakint [16, 22]
24 Ops.INDEX dtypes.f32 [1, 23]
25 Ops.STORE dtypes.void [24, 7]
26 Ops.END dtypes.void [25, 12, 15, 18, 21]
27 Ops.SINK dtypes.void [26] KernelInfo()
28 Ops.SINK dtypes.void [10, 27]

