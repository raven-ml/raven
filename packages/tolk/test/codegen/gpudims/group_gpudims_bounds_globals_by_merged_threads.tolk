# tolk D521 D744 golden=e5e7c4516e8ca941c36946aa1a5b8d32
0 Ops.CONST dtypes.weakint [] 65536
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 256
3 Ops.RANGE dtypes.weakint [2] (AxisType.GLOBAL, 0)
4 Ops.CONST dtypes.weakint [] 4
5 Ops.MUL dtypes.weakint [3, 4]
6 Ops.RANGE dtypes.weakint [4] (AxisType.LOCAL, 1)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.MUL dtypes.weakint [7, 4]
9 Ops.RANGE dtypes.weakint [4] (AxisType.LOCAL, 2)
10 Ops.ADD dtypes.weakint [8, 9]
11 Ops.MUL dtypes.weakint [10, 4]
12 Ops.RANGE dtypes.weakint [4] (AxisType.LOCAL, 3)
13 Ops.ADD dtypes.weakint [11, 12]
14 Ops.MUL dtypes.weakint [13, 4]
15 Ops.RANGE dtypes.weakint [4] (AxisType.LOCAL, 4)
16 Ops.ADD dtypes.weakint [14, 15]
17 Ops.INDEX dtypes.f32 [1, 16]
18 Ops.CONST dtypes.weakfloat [] 1.0
19 Ops.CAST dtypes.f32 [18] dtypes.f32
20 Ops.STORE dtypes.void [17, 19]
21 Ops.END dtypes.void [20, 3, 6, 9, 12, 15]
22 Ops.SINK dtypes.void [21] KernelInfo()
23 Ops.CONST dtypes.weakint [] 64
24 Ops.RANGE dtypes.weakint [23] (AxisType.GLOBAL, 0)
25 Ops.MUL dtypes.weakint [24, 4]
26 Ops.RANGE dtypes.weakint [4] (AxisType.GLOBAL, 1)
27 Ops.ADD dtypes.weakint [25, 26]
28 Ops.MUL dtypes.weakint [27, 4]
29 Ops.CONST dtypes.weakint [] 16
30 Ops.RANGE dtypes.weakint [29] (AxisType.LOCAL, 0)
31 Ops.DIV dtypes.weakint [30, 4]
32 Ops.ADD dtypes.weakint [28, 31]
33 Ops.MUL dtypes.weakint [32, 4]
34 Ops.MOD dtypes.weakint [30, 4]
35 Ops.ADD dtypes.weakint [33, 34]
36 Ops.MUL dtypes.weakint [35, 4]
37 Ops.ADD dtypes.weakint [36, 6]
38 Ops.MUL dtypes.weakint [37, 4]
39 Ops.ADD dtypes.weakint [38, 9]
40 Ops.INDEX dtypes.f32 [1, 39]
41 Ops.STORE dtypes.void [40, 19]
42 Ops.END dtypes.void [41, 24, 26, 30, 6, 9]
43 Ops.SINK dtypes.void [42] KernelInfo()
44 Ops.SINK dtypes.void [22, 43]

