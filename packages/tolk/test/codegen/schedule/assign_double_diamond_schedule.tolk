# tolk D160
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 1)
3 Ops.INDEX dtypes.f32 [1, 2]
4 Ops.CONST dtypes.weakint [] 256
5 Ops.PARAM dtypes.f32 [4] ParamArg(slot=1, dtype=dtypes.f32)
6 Ops.MUL dtypes.weakint [2, 0]
7 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [5, 8]
10 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
11 Ops.INDEX dtypes.f32 [10, 7]
12 Ops.CONST dtypes.weakfloat [] -1.0
13 Ops.MUL dtypes.f32 [11, 12]
14 Ops.ADD dtypes.f32 [9, 13]
15 Ops.REDUCE dtypes.f32 [14, 7] (Ops.ADD, 0)
16 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
17 Ops.INDEX dtypes.f32 [16, 2]
18 Ops.MUL dtypes.f32 [15, 17]
19 Ops.STORE dtypes.void [3, 18]
20 Ops.END dtypes.void [19, 2]
21 Ops.SINK dtypes.void [20] KernelInfo()
22 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
23 Ops.PARAM dtypes.f32 [4] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
24 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
25 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
26 Ops.CALL dtypes.void [21, 22, 23, 24, 25] CallInfo()
27 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
28 Ops.PARAM dtypes.f32 [4] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
29 Ops.CALL dtypes.void [21, 27, 28, 25, 24] CallInfo()
30 Ops.INDEX dtypes.f32 [1, 7]
31 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
32 Ops.INDEX dtypes.f32 [31, 7]
33 Ops.STORE dtypes.void [30, 32]
34 Ops.END dtypes.void [33, 7]
35 Ops.SINK dtypes.void [34] KernelInfo()
36 Ops.CALL dtypes.void [35, 25, 22] CallInfo()
37 Ops.CALL dtypes.void [35, 24, 27] CallInfo()
38 Ops.LINEAR dtypes.void [26, 29, 36, 37]

