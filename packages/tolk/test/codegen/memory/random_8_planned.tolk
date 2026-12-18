# tolk D41 D477 golden=12ed7e4916f7d7d652af1d990a933468
0 Ops.CONST dtypes.weakint [] 257
1 Ops.ALLOC dtypes.i8 [0] ParamArg(slot=0, dtype=dtypes.i8, device="CPU")
2 Ops.CONST dtypes.weakint [] 4096
3 Ops.ALLOC dtypes.f32 [2] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
4 Ops.CONST dtypes.weakint [] 255
5 Ops.ALLOC dtypes.f32 [4] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
6 Ops.CONST dtypes.weakint [] 1048576
7 Ops.ALLOC dtypes.i8 [6] ParamArg(slot=3, dtype=dtypes.i8, device="CPU")
8 Ops.SINK dtypes.void [1, 3, 5, 7]
9 Ops.CONST dtypes.weakint [] 5934848
10 Ops.ALLOC dtypes.i8 [9] ParamArg(slot=10, dtype=dtypes.i8, device="CPU")
11 Ops.CONST dtypes.weakint [] 5933824
12 Ops.SHRINK dtypes.i8 [10, 11, 0]
13 Ops.CONST dtypes.weakint [] 4876032
14 Ops.CONST dtypes.weakint [] 16384
15 Ops.SHRINK dtypes.i8 [10, 13, 14]
16 Ops.BITCAST dtypes.f32 [15] dtypes.f32
17 Ops.CONST dtypes.weakint [] 5932800
18 Ops.CONST dtypes.weakint [] 1020
19 Ops.SHRINK dtypes.i8 [10, 17, 18]
20 Ops.BITCAST dtypes.f32 [19] dtypes.f32
21 Ops.CONST dtypes.weakint [] 3827456
22 Ops.SHRINK dtypes.i8 [10, 21, 6]
23 Ops.CALL dtypes.void [8, 12, 16, 20, 22] CallInfo()
24 Ops.ALLOC dtypes.i8 [0] ParamArg(slot=4, dtype=dtypes.i8, device="CPU")
25 Ops.SINK dtypes.void [3, 24]
26 Ops.CONST dtypes.weakint [] 5934336
27 Ops.SHRINK dtypes.i8 [10, 26, 0]
28 Ops.CALL dtypes.void [25, 16, 27] CallInfo()
29 Ops.CONST dtypes.weakint [] 1000
30 Ops.ALLOC dtypes.f32 [29] ParamArg(slot=5, dtype=dtypes.f32, device="CPU")
31 Ops.SINK dtypes.void [30, 5]
32 Ops.CONST dtypes.weakint [] 5924608
33 Ops.CONST dtypes.weakint [] 4000
34 Ops.SHRINK dtypes.i8 [10, 32, 33]
35 Ops.BITCAST dtypes.f32 [34] dtypes.f32
36 Ops.CALL dtypes.void [31, 35, 20] CallInfo()
37 Ops.ALLOC dtypes.f32 [29] ParamArg(slot=6, dtype=dtypes.f32, device="CPU")
38 Ops.SINK dtypes.void [7, 37, 30, 3]
39 Ops.CONST dtypes.weakint [] 5928704
40 Ops.SHRINK dtypes.i8 [10, 39, 33]
41 Ops.BITCAST dtypes.f32 [40] dtypes.f32
42 Ops.CALL dtypes.void [38, 22, 41, 35, 16] CallInfo()
43 Ops.PARAM dtypes.f32 [29] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
44 Ops.PARAM dtypes.i8 [29] ParamArg(slot=1, dtype=dtypes.i8, device="CPU")
45 Ops.STORE dtypes.void [43, 44]
46 Ops.CONST dtypes.weakint [] 0
47 Ops.CONST dtypes.weakint [] 3827413
48 Ops.SHRINK dtypes.i8 [10, 46, 47]
49 Ops.SHRINK dtypes.i8 [48, 46, 29]
50 Ops.CALL dtypes.void [45, 35, 49] CallInfo()
51 Ops.BUFFER dtypes.i8 [4] ParamArg(slot=8, dtype=dtypes.i8, device="CPU")
52 Ops.SINK dtypes.void [3, 5, 51, 7]
53 Ops.CALL dtypes.void [52, 16, 20, 51, 22] CallInfo()
54 Ops.ALLOC dtypes.i8 [47] ParamArg(slot=7, dtype=dtypes.i8, device="CPU")
55 Ops.ALLOC dtypes.i8 [6] ParamArg(slot=9, dtype=dtypes.i8, device="CPU")
56 Ops.SINK dtypes.void [7, 30, 54, 55]
57 Ops.SHRINK dtypes.i8 [10, 13, 6]
58 Ops.CALL dtypes.void [56, 22, 35, 48, 57] CallInfo()
59 Ops.SINK dtypes.void [54, 37, 30]
60 Ops.CALL dtypes.void [59, 48, 41, 35] CallInfo()
61 Ops.SINK dtypes.void [54, 5, 55, 37]
62 Ops.CALL dtypes.void [61, 48, 20, 57, 41] CallInfo()
63 Ops.SINK dtypes.void [7]
64 Ops.CALL dtypes.void [63, 22] CallInfo()
65 Ops.SINK dtypes.void [37, 1]
66 Ops.CALL dtypes.void [65, 41, 12] CallInfo()
67 Ops.SINK dtypes.void [24]
68 Ops.CALL dtypes.void [67, 27] CallInfo()
69 Ops.LINEAR dtypes.void [23, 28, 36, 42, 50, 53, 58, 60, 62, 64, 66, 68, 64]

