# tolk D60
0 Ops.CONST dtypes.weakint [] 8
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
2 Ops.CONST dtypes.weakint [] 2
3 Ops.CONST dtypes.weakint [] 4
4 Ops.STACK dtypes.weakint [2, 3]
5 Ops.RESHAPE dtypes.f32 [1, 4]
6 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
7 Ops.RESHAPE dtypes.f32 [6, 4]
8 Ops.CONST dtypes.weakfloat [] 2.0
9 Ops.MUL dtypes.f32 [7, 8]
10 Ops.CONST dtypes.weakfloat [] 1.0
11 Ops.ADD dtypes.f32 [9, 10]
12 Ops.STORE dtypes.void [5, 11]
13 Ops.AFTER dtypes.f32 [1, 12]
14 Ops.SINK dtypes.void [13]

