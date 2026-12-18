# tolk D77 golden=125f0b96b0b42dd38b01451dea67311e
0 Ops.CONST dtypes.weakint [] 12
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 1)
5 Ops.CONST dtypes.weakint [] 3
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 2)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [2, 8]
10 Ops.CONST dtypes.weakint [] 8
11 Ops.PARAM dtypes.f32 [10] ParamArg(slot=1, dtype=dtypes.f32)
12 Ops.RANGE dtypes.weakint [10] (AxisType.WEAK, 0)
13 Ops.INDEX dtypes.f32 [11, 12]
14 Ops.CONST dtypes.weakint [] 24
15 Ops.PARAM dtypes.f32 [14] ParamArg(slot=2, dtype=dtypes.f32)
16 Ops.MUL dtypes.weakint [12, 5]
17 Ops.ADD dtypes.weakint [16, 7]
18 Ops.INDEX dtypes.f32 [15, 17]
19 Ops.MUL dtypes.f32 [13, 18]
20 Ops.REDUCE dtypes.f32 [19, 12] (Ops.ADD, 0)
21 Ops.STORE dtypes.void [9, 20]
22 Ops.END dtypes.void [21, 4, 7]
23 Ops.SINK dtypes.void [22] KernelInfo()
24 Ops.ALLOC dtypes.f32 [10] ParamArg(slot=58, dtype=dtypes.f32, device="CPU")
25 Ops.PARAM dtypes.f32 [10] ParamArg(slot=0, dtype=dtypes.f32)
26 Ops.INDEX dtypes.f32 [25, 12]
27 Ops.CONST dtypes.weakfloat [] 1.4426950408889634
28 Ops.MUL dtypes.f32 [13, 27]
29 Ops.EXP2 dtypes.f32 [28]
30 Ops.STORE dtypes.void [26, 29]
31 Ops.END dtypes.void [30, 12]
32 Ops.SINK dtypes.void [31] KernelInfo()
33 Ops.EXTERN dtypes.f32 [10] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
34 Ops.CALL dtypes.void [32, 24, 33] CallInfo()
35 Ops.AFTER dtypes.f32 [24, 34]
36 Ops.EXTERN dtypes.f32 [14] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
37 Ops.CALL dtypes.void [23, 1, 35, 36] CallInfo()
38 Ops.AFTER dtypes.f32 [1, 37]
39 Ops.SINK dtypes.void [38]

