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
10 Ops.PARAM dtypes.f32 [3] ParamArg(slot=1, dtype=dtypes.f32)
11 Ops.INDEX dtypes.f32 [10, 4]
12 Ops.CONST dtypes.weakint [] 32
13 Ops.PARAM dtypes.f32 [12] ParamArg(slot=2, dtype=dtypes.f32)
14 Ops.PARAM dtypes.i32 [3] ParamArg(slot=3, dtype=dtypes.i32)
15 Ops.INDEX dtypes.i32 [14, 4]
16 Ops.CONST dtypes.weakint [] 0
17 Ops.MAX dtypes.i32 [15, 16]
18 Ops.CONST dtypes.weakint [] -1
19 Ops.XOR dtypes.i32 [17, 18]
20 Ops.CONST dtypes.weakint [] -8
21 Ops.MAX dtypes.i32 [19, 20]
22 Ops.XOR dtypes.i32 [21, 18]
23 Ops.CAST dtypes.weakint [22] dtypes.weakint
24 Ops.MUL dtypes.weakint [23, 5]
25 Ops.ADD dtypes.weakint [24, 7]
26 Ops.INDEX dtypes.f32 [13, 25]
27 Ops.MUL dtypes.f32 [11, 26]
28 Ops.STORE dtypes.void [9, 27]
29 Ops.END dtypes.void [28, 4, 7]
30 Ops.SINK dtypes.void [29] KernelInfo()
31 Ops.ALLOC dtypes.f32 [3] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
32 Ops.PARAM dtypes.f32 [3] ParamArg(slot=0, dtype=dtypes.f32)
33 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 1)
34 Ops.INDEX dtypes.f32 [32, 33]
35 Ops.PARAM dtypes.f32 [12] ParamArg(slot=1, dtype=dtypes.f32)
36 Ops.PARAM dtypes.i32 [3] ParamArg(slot=2, dtype=dtypes.i32)
37 Ops.INDEX dtypes.i32 [36, 33]
38 Ops.MAX dtypes.i32 [37, 16]
39 Ops.XOR dtypes.i32 [38, 18]
40 Ops.MAX dtypes.i32 [39, 20]
41 Ops.XOR dtypes.i32 [40, 18]
42 Ops.CAST dtypes.weakint [41] dtypes.weakint
43 Ops.MUL dtypes.weakint [42, 5]
44 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 0)
45 Ops.ADD dtypes.weakint [43, 44]
46 Ops.INDEX dtypes.f32 [35, 45]
47 Ops.REDUCE dtypes.f32 [46, 44] (Ops.ADD, 0)
48 Ops.STORE dtypes.void [34, 47]
49 Ops.END dtypes.void [48, 33]
50 Ops.SINK dtypes.void [49] KernelInfo()
51 Ops.EXTERN dtypes.f32 [12] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
52 Ops.EXTERN dtypes.i32 [3] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
53 Ops.CALL dtypes.void [50, 31, 51, 52] CallInfo()
54 Ops.AFTER dtypes.f32 [31, 53]
55 Ops.CALL dtypes.void [30, 1, 54, 51, 52] CallInfo()
56 Ops.AFTER dtypes.f32 [1, 55]
57 Ops.SINK dtypes.void [56]

