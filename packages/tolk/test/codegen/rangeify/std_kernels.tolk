# tolk D24 golden=e9830cc4216e40bb90a582e4aa998c22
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
14 Ops.ADD dtypes.f32 [11, 13]
15 Ops.MUL dtypes.f32 [14, 14]
16 Ops.REDUCE dtypes.f32 [15, 9] (Ops.ADD, 0)
17 Ops.CONST dtypes.weakfloat [] 0.03225806451612903
18 Ops.MUL dtypes.f32 [16, 17]
19 Ops.SQRT dtypes.f32 [18]
20 Ops.STORE dtypes.void [4, 19]
21 Ops.END dtypes.void [20, 3]
22 Ops.SINK dtypes.void [21] KernelInfo()
23 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
24 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
25 Ops.REDUCE dtypes.f32 [11, 9] (Ops.ADD, 0)
26 Ops.CONST dtypes.weakfloat [] 0.03125
27 Ops.MUL dtypes.f32 [25, 26]
28 Ops.CONST dtypes.weakfloat [] -1.0
29 Ops.MUL dtypes.f32 [27, 28]
30 Ops.STORE dtypes.void [4, 29]
31 Ops.END dtypes.void [30, 3]
32 Ops.SINK dtypes.void [31] KernelInfo()
33 Ops.CALL dtypes.void [32, 24, 23] CallInfo()
34 Ops.AFTER dtypes.f32 [24, 33]
35 Ops.CALL dtypes.void [22, 1, 23, 34] CallInfo()
36 Ops.AFTER dtypes.f32 [1, 35]
37 Ops.SINK dtypes.void [36]

