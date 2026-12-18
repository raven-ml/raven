# tolk D160
0 Ops.CONST dtypes.weakint [] 16
1 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
2 Ops.CONST dtypes.weakint [] 256
3 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=5, dtype=dtypes.f32, device="CPU")
4 Ops.STACK dtypes.weakint [0, 0]
5 Ops.RESHAPE dtypes.f32 [3, 4]
6 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=6, dtype=dtypes.f32, device="CPU")
7 Ops.CONST dtypes.weakfloat [] -1.0
8 Ops.MUL dtypes.f32 [6, 7]
9 Ops.ADD dtypes.f32 [5, 8]
10 Ops.CONST dtypes.weakint [] 1
11 Ops.CONST dtypes.weakint [] 0
12 Ops.STACK dtypes.weakint [10, 11]
13 Ops.PERMUTE dtypes.f32 [9, 12]
14 Ops.REDUCE dtypes.f32 [13] (Ops.ADD, 1)
15 Ops.MUL dtypes.f32 [14, 1]
16 Ops.STORE dtypes.void [1, 15]
17 Ops.AFTER dtypes.f32 [1, 16]
18 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=7, dtype=dtypes.f32, device="CPU")
19 Ops.RESHAPE dtypes.f32 [18, 4]
20 Ops.MUL dtypes.f32 [1, 7]
21 Ops.ADD dtypes.f32 [19, 20]
22 Ops.PERMUTE dtypes.f32 [21, 12]
23 Ops.REDUCE dtypes.f32 [22] (Ops.ADD, 1)
24 Ops.MUL dtypes.f32 [23, 6]
25 Ops.STORE dtypes.void [6, 24]
26 Ops.AFTER dtypes.f32 [6, 25]
27 Ops.SINK dtypes.void [17, 26]

