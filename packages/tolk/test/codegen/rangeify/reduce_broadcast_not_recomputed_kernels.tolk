# tolk D24 golden=654fe55287e145a52473b972401dbe3c
0 Ops.CONST dtypes.weakint [] 512
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 32
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 0)
5 Ops.CONST dtypes.weakint [] 16
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 1)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [2, 8]
10 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
11 Ops.INDEX dtypes.f32 [10, 8]
12 Ops.PARAM dtypes.f32 [5] ParamArg(slot=2, dtype=dtypes.f32)
13 Ops.INDEX dtypes.f32 [12, 7]
14 Ops.ADD dtypes.f32 [11, 13]
15 Ops.STORE dtypes.void [9, 14]
16 Ops.END dtypes.void [15, 4, 7]
17 Ops.SINK dtypes.void [16] KernelInfo()
18 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
19 Ops.ALLOC dtypes.f32 [5] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
20 Ops.PARAM dtypes.f32 [5] ParamArg(slot=0, dtype=dtypes.f32)
21 Ops.INDEX dtypes.f32 [20, 7]
22 Ops.REDUCE dtypes.f32 [11, 4] (Ops.ADD, 0)
23 Ops.CONST dtypes.weakfloat [] 0.03125
24 Ops.MUL dtypes.f32 [22, 23]
25 Ops.CONST dtypes.weakfloat [] -1.0
26 Ops.MUL dtypes.f32 [24, 25]
27 Ops.STORE dtypes.void [21, 26]
28 Ops.END dtypes.void [27, 7]
29 Ops.SINK dtypes.void [28] KernelInfo()
30 Ops.CALL dtypes.void [29, 19, 18] CallInfo()
31 Ops.AFTER dtypes.f32 [19, 30]
32 Ops.CALL dtypes.void [17, 1, 18, 31] CallInfo()
33 Ops.AFTER dtypes.f32 [1, 32]
34 Ops.SINK dtypes.void [33]

