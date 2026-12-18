# tolk D77 golden=ff9315e4e9d5a0f811008203164f52a9
0 Ops.CONST dtypes.weakint [] 16
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 0)
5 Ops.MUL dtypes.weakint [4, 3]
6 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 1)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.INDEX dtypes.f32 [2, 7]
9 Ops.PARAM dtypes.f32 [3] ParamArg(slot=1, dtype=dtypes.f32)
10 Ops.INDEX dtypes.f32 [9, 4]
11 Ops.INDEX dtypes.f32 [9, 6]
12 Ops.ADD dtypes.f32 [10, 11]
13 Ops.STORE dtypes.void [8, 12]
14 Ops.END dtypes.void [13, 4, 6]
15 Ops.SINK dtypes.void [14] KernelInfo()
16 Ops.ALLOC dtypes.f32 [3] ParamArg(slot=79, dtype=dtypes.f32, device="CPU")
17 Ops.PARAM dtypes.f32 [3] ParamArg(slot=0, dtype=dtypes.f32)
18 Ops.INDEX dtypes.f32 [17, 4]
19 Ops.EXP2 dtypes.f32 [10]
20 Ops.STORE dtypes.void [18, 19]
21 Ops.END dtypes.void [20, 4]
22 Ops.SINK dtypes.void [21] KernelInfo()
23 Ops.EXTERN dtypes.f32 [3] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
24 Ops.CALL dtypes.void [22, 16, 23] CallInfo()
25 Ops.AFTER dtypes.f32 [16, 24]
26 Ops.CALL dtypes.void [15, 1, 25] CallInfo()
27 Ops.AFTER dtypes.f32 [1, 26]
28 Ops.SINK dtypes.void [27]

