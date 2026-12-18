# tolk D163 golden=e0dcc79a3a84ac0926728ca01498d6f4
0 Ops.CONST dtypes.weakint [] 2
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] 1.0
8 Ops.ADD dtypes.f32 [6, 7]
9 Ops.STORE dtypes.void [4, 8]
10 Ops.END dtypes.void [9, 3]
11 Ops.SINK dtypes.void [10] KernelInfo()
12 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
13 Ops.CALL dtypes.void [11, 1, 12] CallInfo()
14 Ops.AFTER dtypes.f32 [1, 13]
15 Ops.CONST dtypes.weakint [] 1
16 Ops.PARAM dtypes.f32 [15] ParamArg(slot=1, dtype=dtypes.f32)
17 Ops.CONST dtypes.weakint [] 0
18 Ops.INDEX dtypes.f32 [16, 17]
19 Ops.STORE dtypes.void [4, 18]
20 Ops.END dtypes.void [19, 3]
21 Ops.SINK dtypes.void [20] KernelInfo()
22 Ops.ALLOC dtypes.f32 [15] ParamArg(slot=284, dtype=dtypes.f32, device="CPU")
23 Ops.PARAM dtypes.f32 [15] ParamArg(slot=0, dtype=dtypes.f32)
24 Ops.INDEX dtypes.f32 [23, 17]
25 Ops.REDUCE dtypes.f32 [6, 3] (Ops.ADD, 0)
26 Ops.STORE dtypes.void [24, 25]
27 Ops.SINK dtypes.void [26] KernelInfo()
28 Ops.CALL dtypes.void [27, 22, 14] CallInfo()
29 Ops.AFTER dtypes.f32 [22, 28]
30 Ops.CALL dtypes.void [21, 12, 29] CallInfo()
31 Ops.AFTER dtypes.f32 [12, 30]
32 Ops.SINK dtypes.void [14, 31]

