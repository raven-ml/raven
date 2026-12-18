# tolk D137 D512 golden=e70e727c083e097cafe5d7bd400ce734
0 Ops.CONST dtypes.weakint [] 1
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 0
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] 2.0
8 Ops.ADD dtypes.f32 [6, 7]
9 Ops.STORE dtypes.void [4, 8]
10 Ops.SINK dtypes.void [9] KernelInfo()
11 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=146, dtype=dtypes.f32, device="CPU")
12 Ops.CONST dtypes.weakint [] 16
13 Ops.PARAM dtypes.f32 [12] ParamArg(slot=1, dtype=dtypes.f32)
14 Ops.CONST dtypes.weakint [] 4
15 Ops.RANGE dtypes.weakint [14] (AxisType.WEAK, 0)
16 Ops.MUL dtypes.weakint [15, 14]
17 Ops.RANGE dtypes.weakint [14] (AxisType.WEAK, 1)
18 Ops.ADD dtypes.weakint [16, 17]
19 Ops.INDEX dtypes.f32 [13, 18]
20 Ops.REDUCE dtypes.f32 [19, 15, 17] (Ops.ADD, 0)
21 Ops.PARAM dtypes.f32 [12] ParamArg(slot=2, dtype=dtypes.f32)
22 Ops.INDEX dtypes.f32 [21, 18]
23 Ops.REDUCE dtypes.f32 [22, 15, 17] (Ops.ADD, 0)
24 Ops.ADD dtypes.f32 [20, 23]
25 Ops.STORE dtypes.void [4, 24]
26 Ops.SINK dtypes.void [25] KernelInfo()
27 Ops.EXTERN dtypes.f32 [12] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
28 Ops.EXTERN dtypes.f32 [12] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
29 Ops.CALL dtypes.void [26, 11, 27, 28] CallInfo()
30 Ops.AFTER dtypes.f32 [11, 29]
31 Ops.CALL dtypes.void [10, 1, 30] CallInfo()
32 Ops.AFTER dtypes.f32 [1, 31]
33 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
34 Ops.CONST dtypes.weakfloat [] 4.0
35 Ops.ADD dtypes.f32 [6, 34]
36 Ops.STORE dtypes.void [4, 35]
37 Ops.SINK dtypes.void [36] KernelInfo()
38 Ops.CALL dtypes.void [37, 33, 30] CallInfo()
39 Ops.AFTER dtypes.f32 [33, 38]
40 Ops.SINK dtypes.void [32, 39]

