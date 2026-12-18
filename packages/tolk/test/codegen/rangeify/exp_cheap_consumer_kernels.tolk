# tolk D77 golden=17d5f706d1e67ca33a9916b0640c57c4
0 Ops.CONST dtypes.weakint [] 4
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 1)
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.CONST dtypes.weakint [] 8
6 Ops.PARAM dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32)
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 0)
8 Ops.INDEX dtypes.f32 [6, 7]
9 Ops.CONST dtypes.weakint [] 32
10 Ops.PARAM dtypes.f32 [9] ParamArg(slot=2, dtype=dtypes.f32)
11 Ops.MUL dtypes.weakint [7, 0]
12 Ops.ADD dtypes.weakint [11, 3]
13 Ops.INDEX dtypes.f32 [10, 12]
14 Ops.MUL dtypes.f32 [8, 13]
15 Ops.REDUCE dtypes.f32 [14, 7] (Ops.ADD, 0)
16 Ops.CONST dtypes.weakfloat [] 1.0
17 Ops.ADD dtypes.f32 [8, 16]
18 Ops.PARAM dtypes.f32 [9] ParamArg(slot=3, dtype=dtypes.f32)
19 Ops.INDEX dtypes.f32 [18, 12]
20 Ops.MUL dtypes.f32 [17, 19]
21 Ops.REDUCE dtypes.f32 [20, 7] (Ops.ADD, 0)
22 Ops.ADD dtypes.f32 [15, 21]
23 Ops.STORE dtypes.void [4, 22]
24 Ops.END dtypes.void [23, 3]
25 Ops.SINK dtypes.void [24] KernelInfo()
26 Ops.ALLOC dtypes.f32 [5] ParamArg(slot=60, dtype=dtypes.f32, device="CPU")
27 Ops.PARAM dtypes.f32 [5] ParamArg(slot=0, dtype=dtypes.f32)
28 Ops.INDEX dtypes.f32 [27, 7]
29 Ops.CONST dtypes.weakfloat [] 1.4426950408889634
30 Ops.MUL dtypes.f32 [8, 29]
31 Ops.EXP2 dtypes.f32 [30]
32 Ops.STORE dtypes.void [28, 31]
33 Ops.END dtypes.void [32, 7]
34 Ops.SINK dtypes.void [33] KernelInfo()
35 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
36 Ops.CALL dtypes.void [34, 26, 35] CallInfo()
37 Ops.AFTER dtypes.f32 [26, 36]
38 Ops.EXTERN dtypes.f32 [9] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
39 Ops.EXTERN dtypes.f32 [9] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
40 Ops.CALL dtypes.void [25, 1, 37, 38, 39] CallInfo()
41 Ops.AFTER dtypes.f32 [1, 40]
42 Ops.SINK dtypes.void [41]

