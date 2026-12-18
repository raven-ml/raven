# tolk D160
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.STORE dtypes.void [4, 6]
8 Ops.END dtypes.void [7, 3]
9 Ops.SINK dtypes.void [8] KernelInfo()
10 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
11 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 1)
12 Ops.INDEX dtypes.f32 [2, 11]
13 Ops.CONST dtypes.weakint [] 256
14 Ops.PARAM dtypes.f32 [13] ParamArg(slot=1, dtype=dtypes.f32)
15 Ops.MUL dtypes.weakint [11, 0]
16 Ops.ADD dtypes.weakint [15, 3]
17 Ops.INDEX dtypes.f32 [14, 16]
18 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
19 Ops.INDEX dtypes.f32 [18, 3]
20 Ops.CONST dtypes.weakfloat [] -1.0
21 Ops.MUL dtypes.f32 [19, 20]
22 Ops.ADD dtypes.f32 [17, 21]
23 Ops.REDUCE dtypes.f32 [22, 3] (Ops.ADD, 0)
24 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
25 Ops.INDEX dtypes.f32 [24, 11]
26 Ops.MUL dtypes.f32 [23, 25]
27 Ops.STORE dtypes.void [12, 26]
28 Ops.END dtypes.void [27, 11]
29 Ops.SINK dtypes.void [28] KernelInfo()
30 Ops.PARAM dtypes.f32 [13] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
31 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
32 Ops.CALL dtypes.void [29, 10, 30, 31, 1] CallInfo()
33 Ops.AFTER dtypes.f32 [10, 32]
34 Ops.CALL dtypes.void [9, 1, 33] CallInfo()
35 Ops.AFTER dtypes.f32 [1, 34]
36 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
37 Ops.PARAM dtypes.f32 [13] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
38 Ops.CALL dtypes.void [29, 36, 37, 1, 31] CallInfo()
39 Ops.AFTER dtypes.f32 [36, 38]
40 Ops.CALL dtypes.void [9, 31, 39] CallInfo()
41 Ops.AFTER dtypes.f32 [31, 40]
42 Ops.SINK dtypes.void [35, 41]

