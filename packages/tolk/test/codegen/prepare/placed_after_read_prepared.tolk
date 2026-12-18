# tolk D526 golden=71d7dc39e6b702f432a8395d90cab073
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
3 Ops.EXP2 dtypes.f32 [2]
4 Ops.STORE dtypes.void [1, 3]
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
7 Ops.CONST dtypes.weakfloat [] 1.0
8 Ops.ADD dtypes.f32 [5, 7]
9 Ops.STORE dtypes.void [6, 8]
10 Ops.AFTER dtypes.f32 [6, 9]
11 Ops.SINK dtypes.void [5, 10]

