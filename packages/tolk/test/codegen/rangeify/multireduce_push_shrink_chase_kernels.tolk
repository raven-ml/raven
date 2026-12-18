# tolk D137 golden=28e3b6ec08d912977d03c022c3b441fe
0 Ops.CONST dtypes.weakint [] 4
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 1)
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.CONST dtypes.weakint [] 256
6 Ops.PARAM dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32)
7 Ops.CONST dtypes.weakint [] 16
8 Ops.MUL dtypes.weakint [3, 7]
9 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 0)
10 Ops.ADD dtypes.weakint [8, 9]
11 Ops.INDEX dtypes.f32 [6, 10]
12 Ops.REDUCE dtypes.f32 [11, 9] (Ops.ADD, 0)
13 Ops.PARAM dtypes.f32 [7] ParamArg(slot=2, dtype=dtypes.f32)
14 Ops.INDEX dtypes.f32 [13, 3]
15 Ops.ADD dtypes.f32 [12, 14]
16 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
17 Ops.INDEX dtypes.f32 [16, 3]
18 Ops.MUL dtypes.f32 [15, 17]
19 Ops.PARAM dtypes.f32 [5] ParamArg(slot=4, dtype=dtypes.f32)
20 Ops.INDEX dtypes.f32 [19, 10]
21 Ops.REDUCE dtypes.f32 [20, 9] (Ops.ADD, 0)
22 Ops.ADD dtypes.f32 [18, 21]
23 Ops.STORE dtypes.void [4, 22]
24 Ops.END dtypes.void [23, 3]
25 Ops.SINK dtypes.void [24] KernelInfo()
26 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
27 Ops.EXTERN dtypes.f32 [7] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
28 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
29 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
30 Ops.CALL dtypes.void [25, 1, 26, 27, 28, 29] CallInfo()
31 Ops.AFTER dtypes.f32 [1, 30]
32 Ops.SINK dtypes.void [31]

