# tolk D41 D477 golden=f1f6608ebe444a045b3c07899a80a938
0 Ops.CONST dtypes.weakint [] 1048576
1 Ops.ALLOC dtypes.i8 [0] ParamArg(slot=0, dtype=dtypes.i8, device="CPU")
2 Ops.CONST dtypes.weakint [] 1
3 Ops.ALLOC dtypes.i8 [2] ParamArg(slot=1, dtype=dtypes.i8, device="CPU")
4 Ops.SINK dtypes.void [1, 3]
5 Ops.CONST dtypes.weakint [] 6735104
6 Ops.ALLOC dtypes.i8 [5] ParamArg(slot=10, dtype=dtypes.i8, device="CPU")
7 Ops.CONST dtypes.weakint [] 5677312
8 Ops.SHRINK dtypes.i8 [6, 7, 0]
9 Ops.CONST dtypes.weakint [] 6734080
10 Ops.SHRINK dtypes.i8 [6, 9, 2]
11 Ops.CALL dtypes.void [4, 8, 10] CallInfo()
12 Ops.CONST dtypes.weakint [] 16
13 Ops.ALLOC dtypes.f32 [12] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
14 Ops.SINK dtypes.void [13]
15 Ops.CONST dtypes.weakint [] 6734336
16 Ops.CONST dtypes.weakint [] 64
17 Ops.SHRINK dtypes.i8 [6, 15, 16]
18 Ops.BITCAST dtypes.f32 [17] dtypes.f32
19 Ops.CALL dtypes.void [14, 18] CallInfo()
20 Ops.SINK dtypes.void [3]
21 Ops.CALL dtypes.void [20, 10] CallInfo()
22 Ops.ALLOC dtypes.i8 [2] ParamArg(slot=3, dtype=dtypes.i8, device="CPU")
23 Ops.CONST dtypes.weakint [] 370694
24 Ops.ALLOC dtypes.f32 [23] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
25 Ops.SINK dtypes.void [22, 24, 13]
26 Ops.CONST dtypes.weakint [] 6734592
27 Ops.SHRINK dtypes.i8 [6, 26, 2]
28 Ops.CONST dtypes.weakint [] 4194304
29 Ops.CONST dtypes.weakint [] 1482776
30 Ops.SHRINK dtypes.i8 [6, 28, 29]
31 Ops.BITCAST dtypes.f32 [30] dtypes.f32
32 Ops.CALL dtypes.void [25, 27, 31, 18] CallInfo()
33 Ops.SINK dtypes.void [22, 13, 3, 24]
34 Ops.CALL dtypes.void [33, 27, 18, 10, 31] CallInfo()
35 Ops.PARAM dtypes.f32 [12] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
36 Ops.PARAM dtypes.i8 [12] ParamArg(slot=1, dtype=dtypes.i8, device="CPU")
37 Ops.STORE dtypes.void [35, 36]
38 Ops.CONST dtypes.weakint [] 0
39 Ops.SHRINK dtypes.f32 [31, 38, 12]
40 Ops.BUFFER dtypes.i8 [12] ParamArg(slot=5, dtype=dtypes.i8, device="CPU")
41 Ops.CALL dtypes.void [37, 39, 40] CallInfo()
42 Ops.ALLOC dtypes.f32 [2] ParamArg(slot=6, dtype=dtypes.f32, device="CPU")
43 Ops.CONST dtypes.weakint [] 4096
44 Ops.ALLOC dtypes.i8 [43] ParamArg(slot=7, dtype=dtypes.i8, device="CPU")
45 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=8, dtype=dtypes.f32, device="CPU")
46 Ops.SINK dtypes.void [42, 44, 40, 45]
47 Ops.CONST dtypes.weakint [] 6734848
48 Ops.CONST dtypes.weakint [] 4
49 Ops.SHRINK dtypes.i8 [6, 47, 48]
50 Ops.BITCAST dtypes.f32 [49] dtypes.f32
51 Ops.CONST dtypes.weakint [] 6725888
52 Ops.SHRINK dtypes.i8 [6, 51, 43]
53 Ops.SHRINK dtypes.i8 [6, 38, 28]
54 Ops.BITCAST dtypes.f32 [53] dtypes.f32
55 Ops.CALL dtypes.void [46, 50, 52, 40, 54] CallInfo()
56 Ops.ALLOC dtypes.i8 [43] ParamArg(slot=9, dtype=dtypes.i8, device="CPU")
57 Ops.SINK dtypes.void [56]
58 Ops.CONST dtypes.weakint [] 6729984
59 Ops.SHRINK dtypes.i8 [6, 58, 43]
60 Ops.CALL dtypes.void [57, 59] CallInfo()
61 Ops.SINK dtypes.void [13, 45, 22, 24]
62 Ops.CALL dtypes.void [61, 18, 54, 27, 31] CallInfo()
63 Ops.SINK dtypes.void [40, 1, 44, 42]
64 Ops.CALL dtypes.void [63, 40, 8, 52, 50] CallInfo()
65 Ops.PARAM dtypes.i8 [2] ParamArg(slot=0, dtype=dtypes.i8, device="CPU")
66 Ops.PARAM dtypes.f32 [2] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
67 Ops.STORE dtypes.void [65, 66]
68 Ops.SHRINK dtypes.f32 [31, 38, 2]
69 Ops.CALL dtypes.void [67, 10, 68] CallInfo()
70 Ops.SINK dtypes.void [45, 56, 13]
71 Ops.CALL dtypes.void [70, 54, 59, 18] CallInfo()
72 Ops.SINK dtypes.void [13, 1, 45, 56]
73 Ops.CALL dtypes.void [72, 18, 8, 54, 59] CallInfo()
74 Ops.SINK dtypes.void [1, 42]
75 Ops.CALL dtypes.void [74, 8, 50] CallInfo()
76 Ops.SINK dtypes.void [13, 40, 1]
77 Ops.CALL dtypes.void [76, 18, 40, 8] CallInfo()
78 Ops.SINK dtypes.void [24]
79 Ops.CALL dtypes.void [78, 31] CallInfo()
80 Ops.SINK dtypes.void [56, 44, 22]
81 Ops.CALL dtypes.void [80, 59, 52, 27] CallInfo()
82 Ops.SINK dtypes.void [3, 44, 1, 45]
83 Ops.CALL dtypes.void [82, 10, 52, 8, 54] CallInfo()
84 Ops.SINK dtypes.void [45]
85 Ops.CALL dtypes.void [84, 54] CallInfo()
86 Ops.LINEAR dtypes.void [11, 19, 21, 32, 34, 41, 55, 60, 60, 62, 64, 69, 71, 73, 75, 77, 79, 81, 83, 85]

