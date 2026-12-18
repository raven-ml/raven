# tolk D137 golden=f9fccb4eb35cbbc404ddbc9e0a52fac8
0 Ops.CONST dtypes.weakint [] 4
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 1)
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.CONST dtypes.weakint [] 128
6 Ops.PARAM dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32)
7 Ops.CONST dtypes.weakint [] 32
8 Ops.MUL dtypes.weakint [3, 7]
9 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 0)
10 Ops.ADD dtypes.weakint [8, 9]
11 Ops.INDEX dtypes.f32 [6, 10]
12 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
13 Ops.INDEX dtypes.f32 [12, 3]
14 Ops.MUL dtypes.f32 [11, 13]
15 Ops.REDUCE dtypes.f32 [14, 9] (Ops.ADD, 0)
16 Ops.PARAM dtypes.f32 [5] ParamArg(slot=3, dtype=dtypes.f32)
17 Ops.INDEX dtypes.f32 [16, 10]
18 Ops.MUL dtypes.f32 [17, 13]
19 Ops.REDUCE dtypes.f32 [18, 9] (Ops.ADD, 0)
20 Ops.ADD dtypes.f32 [15, 19]
21 Ops.STORE dtypes.void [4, 20]
22 Ops.END dtypes.void [21, 3]
23 Ops.SINK dtypes.void [22] KernelInfo()
24 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
25 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=8, dtype=dtypes.f32, device="CPU")
26 Ops.REDUCE dtypes.f32 [11, 9] (Ops.ADD, 0)
27 Ops.STORE dtypes.void [4, 26]
28 Ops.END dtypes.void [27, 3]
29 Ops.SINK dtypes.void [28] KernelInfo()
30 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
31 Ops.CALL dtypes.void [29, 25, 30] CallInfo()
32 Ops.AFTER dtypes.f32 [25, 31]
33 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
34 Ops.CALL dtypes.void [23, 1, 24, 32, 33] CallInfo()
35 Ops.AFTER dtypes.f32 [1, 34]
36 Ops.SINK dtypes.void [35]

