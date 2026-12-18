# tolk D500 golden=375cb1cbac2dc36157cb99b9159841cb
0 Ops.CONST dtypes.weakint [] 1
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.STACK dtypes.void []
3 Ops.RESHAPE dtypes.f32 [1, 2]
4 Ops.CONST dtypes.weakint [] 65537
5 Ops.EXTERN dtypes.f32 [4] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
6 Ops.CONST dtypes.weakint [] 0
7 Ops.CONST dtypes.weakint [] 65792
8 Ops.PAD dtypes.f32 [5, 6, 7]
9 Ops.CONST dtypes.weakint [] 256
10 Ops.CONST dtypes.weakint [] 257
11 Ops.STACK dtypes.weakint [9, 10]
12 Ops.RESHAPE dtypes.f32 [8, 11]
13 Ops.STACK dtypes.weakint [0, 6]
14 Ops.PERMUTE dtypes.f32 [12, 13]
15 Ops.REDUCE dtypes.f32 [14] (Ops.ADD, 1)
16 Ops.STAGE dtypes.f32 [15] StageOpts(device="CPU")
17 Ops.REDUCE dtypes.f32 [16] (Ops.ADD, 1)
18 Ops.STORE dtypes.void [3, 17]
19 Ops.AFTER dtypes.f32 [1, 18]
20 Ops.SINK dtypes.void [19]

