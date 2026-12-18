# tolk D525 golden=2b6e29ba817a218c45ce8a1c41af4795
0 Ops.CONST dtypes.weakint [] 64
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 1)
5 Ops.CONST dtypes.weakint [] 16
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 2)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [2, 8]
10 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 0)
11 Ops.ADD dtypes.weakint [10, 7]
12 Ops.CONST dtypes.weakint [] 15
13 Ops.CMPLT dtypes.bool [11, 12]
14 Ops.CONST dtypes.weakfloat [] 0.0
15 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
16 Ops.CONST dtypes.bool [] False
17 Ops.CMPEQ dtypes.bool [13, 16]
18 Ops.ADD dtypes.weakint [11, 6]
19 Ops.CONST dtypes.weakint [] -15
20 Ops.ADD dtypes.weakint [18, 19]
21 Ops.CONST dtypes.bool [] Invalid
22 Ops.WHERE dtypes.weakint [17, 20, 21]
23 Ops.INDEX dtypes.f32 [15, 22]
24 Ops.CONST dtypes.weakfloat [] 2.0
25 Ops.MUL dtypes.f32 [23, 24]
26 Ops.WHERE dtypes.f32 [13, 14, 25]
27 Ops.REDUCE dtypes.f32 [26, 10] (Ops.ADD, 0)
28 Ops.STORE dtypes.void [9, 27]
29 Ops.END dtypes.void [28, 4, 7]
30 Ops.SINK dtypes.void [29] KernelInfo()
31 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
32 Ops.CALL dtypes.void [30, 1, 31] CallInfo()
33 Ops.AFTER dtypes.f32 [1, 32]
34 Ops.SINK dtypes.void [33]

