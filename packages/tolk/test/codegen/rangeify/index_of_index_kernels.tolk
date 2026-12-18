# tolk D73
0 Ops.CONST dtypes.weakint [] 12
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 3
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 0)
5 Ops.CONST dtypes.weakint [] 4
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 1)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [2, 8]
10 Ops.CONST dtypes.weakint [] 32
11 Ops.PARAM dtypes.f32 [10] ParamArg(slot=1, dtype=dtypes.f32)
12 Ops.CONST dtypes.weakint [] 6
13 Ops.PARAM dtypes.i32 [12] ParamArg(slot=2, dtype=dtypes.i32)
14 Ops.PARAM dtypes.i32 [3] ParamArg(slot=3, dtype=dtypes.i32)
15 Ops.INDEX dtypes.i32 [14, 4]
16 Ops.CONST dtypes.weakint [] 0
17 Ops.MAX dtypes.i32 [15, 16]
18 Ops.CONST dtypes.weakint [] -1
19 Ops.XOR dtypes.i32 [17, 18]
20 Ops.CONST dtypes.weakint [] -6
21 Ops.MAX dtypes.i32 [19, 20]
22 Ops.XOR dtypes.i32 [21, 18]
23 Ops.CAST dtypes.weakint [22] dtypes.weakint
24 Ops.INDEX dtypes.i32 [13, 23]
25 Ops.MAX dtypes.i32 [24, 16]
26 Ops.XOR dtypes.i32 [25, 18]
27 Ops.CONST dtypes.weakint [] -8
28 Ops.MAX dtypes.i32 [26, 27]
29 Ops.XOR dtypes.i32 [28, 18]
30 Ops.CAST dtypes.weakint [29] dtypes.weakint
31 Ops.MUL dtypes.weakint [30, 5]
32 Ops.ADD dtypes.weakint [31, 7]
33 Ops.INDEX dtypes.f32 [11, 32]
34 Ops.STORE dtypes.void [9, 33]
35 Ops.END dtypes.void [34, 4, 7]
36 Ops.SINK dtypes.void [35] KernelInfo()
37 Ops.EXTERN dtypes.f32 [10] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
38 Ops.EXTERN dtypes.i32 [12] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
39 Ops.EXTERN dtypes.i32 [3] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
40 Ops.CALL dtypes.void [36, 1, 37, 38, 39] CallInfo()
41 Ops.AFTER dtypes.f32 [1, 40]
42 Ops.SINK dtypes.void [41]

