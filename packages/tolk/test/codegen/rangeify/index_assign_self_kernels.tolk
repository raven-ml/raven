# tolk D73
0 Ops.CONST dtypes.weakint [] 32
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 8
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 0)
5 Ops.CONST dtypes.weakint [] 4
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 1)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [2, 8]
10 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
11 Ops.INDEX dtypes.f32 [10, 8]
12 Ops.STORE dtypes.void [9, 11]
13 Ops.END dtypes.void [12, 4, 7]
14 Ops.SINK dtypes.void [13] KernelInfo()
15 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
16 Ops.CONST dtypes.weakint [] 6
17 Ops.CMPLT dtypes.bool [4, 16]
18 Ops.PARAM dtypes.i32 [16] ParamArg(slot=2, dtype=dtypes.i32)
19 Ops.CONST dtypes.bool [] Invalid
20 Ops.WHERE dtypes.weakint [17, 4, 19]
21 Ops.INDEX dtypes.i32 [18, 20]
22 Ops.CONST dtypes.weakint [] 0
23 Ops.MAX dtypes.i32 [21, 22]
24 Ops.CONST dtypes.weakint [] -1
25 Ops.XOR dtypes.i32 [23, 24]
26 Ops.CONST dtypes.weakint [] -8
27 Ops.MAX dtypes.i32 [25, 26]
28 Ops.XOR dtypes.i32 [27, 24]
29 Ops.CAST dtypes.weakint [28] dtypes.weakint
30 Ops.CONST dtypes.bool [] False
31 Ops.CMPEQ dtypes.bool [17, 30]
32 Ops.CONST dtypes.weakint [] -6
33 Ops.ADD dtypes.weakint [4, 32]
34 Ops.WHERE dtypes.weakint [31, 33, 19]
35 Ops.INDEX dtypes.i32 [18, 34]
36 Ops.MAX dtypes.i32 [35, 22]
37 Ops.XOR dtypes.i32 [36, 24]
38 Ops.MAX dtypes.i32 [37, 26]
39 Ops.XOR dtypes.i32 [38, 24]
40 Ops.CAST dtypes.weakint [39] dtypes.weakint
41 Ops.WHERE dtypes.weakint [17, 29, 40]
42 Ops.MUL dtypes.weakint [41, 5]
43 Ops.ADD dtypes.weakint [42, 7]
44 Ops.INDEX dtypes.f32 [10, 43]
45 Ops.STORE dtypes.void [9, 44]
46 Ops.END dtypes.void [45, 4, 7]
47 Ops.SINK dtypes.void [46] KernelInfo()
48 Ops.EXTERN dtypes.i32 [16] ParamArg(slot=2, dtype=dtypes.i32, device="CPU")
49 Ops.CALL dtypes.void [47, 15, 1, 48] CallInfo()
50 Ops.AFTER dtypes.f32 [15, 49]
51 Ops.CALL dtypes.void [14, 1, 50] CallInfo()
52 Ops.AFTER dtypes.f32 [1, 51]
53 Ops.SINK dtypes.void [52]

