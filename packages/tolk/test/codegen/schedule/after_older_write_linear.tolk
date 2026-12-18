# tolk D24 golden=e95a38510b951c49f828b9fb203ec5e3
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.INDEX dtypes.f32 [1, 2]
4 Ops.CONST dtypes.weakfloat [] 1.0
5 Ops.CAST dtypes.f32 [4] dtypes.f32
6 Ops.STORE dtypes.void [3, 5]
7 Ops.SINK dtypes.void [6] KernelInfo()
8 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
9 Ops.CALL dtypes.void [7, 8] CallInfo()
10 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
11 Ops.INDEX dtypes.f32 [10, 2]
12 Ops.ADD dtypes.f32 [11, 4]
13 Ops.STORE dtypes.void [3, 12]
14 Ops.SINK dtypes.void [13] KernelInfo()
15 Ops.CONST dtypes.weakint [] 256
16 Ops.ALLOC dtypes.i8 [15] ParamArg(slot=8, dtype=dtypes.i8, device="CPU")
17 Ops.CONST dtypes.weakint [] 4
18 Ops.SHRINK dtypes.i8 [16, 2, 17]
19 Ops.BITCAST dtypes.f32 [18] dtypes.f32
20 Ops.CALL dtypes.void [14, 19, 8] CallInfo()
21 Ops.STORE dtypes.void [3, 11]
22 Ops.SINK dtypes.void [21] KernelInfo()
23 Ops.CALL dtypes.void [22, 8, 19] CallInfo()
24 Ops.CONST dtypes.weakfloat [] 0.0
25 Ops.ADD dtypes.f32 [11, 24]
26 Ops.STORE dtypes.void [3, 25]
27 Ops.SINK dtypes.void [26] KernelInfo()
28 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
29 Ops.CALL dtypes.void [27, 28, 8] CallInfo()
30 Ops.LINEAR dtypes.void [9, 20, 23, 29]

