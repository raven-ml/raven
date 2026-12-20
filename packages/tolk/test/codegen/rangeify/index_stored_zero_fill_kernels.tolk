# tolk D73 D574
0 Ops.CONST dtypes.weakint [] 12
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 3
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 1)
5 Ops.CONST dtypes.weakint [] 4
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 2)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [2, 8]
10 Ops.CONST dtypes.weakint [] 32
11 Ops.PARAM dtypes.f32 [10] ParamArg(slot=1, dtype=dtypes.f32)
12 Ops.CONST dtypes.weakint [] 15
13 Ops.PARAM dtypes.i32 [12] ParamArg(slot=2, dtype=dtypes.i32)
14 Ops.CONST dtypes.weakint [] 5
15 Ops.MUL dtypes.weakint [4, 14]
16 Ops.RANGE dtypes.weakint [14] (AxisType.WEAK, 0)
17 Ops.ADD dtypes.weakint [15, 16]
18 Ops.INDEX dtypes.i32 [13, 17]
19 Ops.REDUCE dtypes.i32 [18, 16] (Ops.MAX, 0)
20 Ops.CONST dtypes.weakint [] 0
21 Ops.MAX dtypes.i32 [19, 20]
22 Ops.CONST dtypes.weakint [] -1
23 Ops.XOR dtypes.i32 [21, 22]
24 Ops.CONST dtypes.weakint [] -8
25 Ops.MAX dtypes.i32 [23, 24]
26 Ops.XOR dtypes.i32 [25, 22]
27 Ops.CAST dtypes.weakint [26] dtypes.weakint
28 Ops.MUL dtypes.weakint [27, 5]
29 Ops.ADD dtypes.weakint [28, 7]
30 Ops.INDEX dtypes.f32 [11, 29]
31 Ops.STORE dtypes.void [9, 30]
32 Ops.END dtypes.void [31, 4, 7]
33 Ops.SINK dtypes.void [32] KernelInfo()
34 Ops.EXTERN dtypes.f32 [10] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
35 Ops.EXTERN dtypes.i32 [12] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
36 Ops.CALL dtypes.void [33, 1, 34, 35] CallInfo()
37 Ops.AFTER dtypes.f32 [1, 36]
38 Ops.SINK dtypes.void [37]

