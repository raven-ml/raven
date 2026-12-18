# tolk D512 golden=e444549d55b564d50d953b2682a4075e
0 Ops.CONST dtypes.weakint [] 64
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.PARAM dtypes.bool [5] ParamArg(slot=1, dtype=dtypes.bool)
7 Ops.CONST dtypes.weakint [] 0
8 Ops.INDEX dtypes.bool [6, 7]
9 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
10 Ops.INDEX dtypes.f32 [9, 3]
11 Ops.CONST dtypes.weakfloat [] 2.0
12 Ops.MUL dtypes.f32 [10, 11]
13 Ops.WHERE dtypes.f32 [8, 12, 10]
14 Ops.STORE dtypes.void [4, 13]
15 Ops.END dtypes.void [14, 3]
16 Ops.SINK dtypes.void [15] KernelInfo()
17 Ops.ALLOC dtypes.bool [5] ParamArg(slot=81, dtype=dtypes.bool, device="CPU")
18 Ops.PARAM dtypes.bool [5] ParamArg(slot=0, dtype=dtypes.bool)
19 Ops.INDEX dtypes.bool [18, 7]
20 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
21 Ops.INDEX dtypes.f32 [20, 3]
22 Ops.CMPEQ dtypes.bool [21, 21]
23 Ops.REDUCE dtypes.bool [22, 3] (Ops.MUL, 0)
24 Ops.CONST dtypes.weakint [] 1024
25 Ops.PARAM dtypes.f32 [24] ParamArg(slot=2, dtype=dtypes.f32)
26 Ops.CONST dtypes.weakint [] 32
27 Ops.RANGE dtypes.weakint [26] (AxisType.WEAK, 1)
28 Ops.MUL dtypes.weakint [27, 26]
29 Ops.RANGE dtypes.weakint [26] (AxisType.WEAK, 2)
30 Ops.ADD dtypes.weakint [28, 29]
31 Ops.INDEX dtypes.f32 [25, 30]
32 Ops.CMPEQ dtypes.bool [31, 31]
33 Ops.REDUCE dtypes.bool [32, 27, 29] (Ops.MUL, 0)
34 Ops.AND dtypes.bool [23, 33]
35 Ops.CONST dtypes.weakint [] 48
36 Ops.PARAM dtypes.f32 [35] ParamArg(slot=3, dtype=dtypes.f32)
37 Ops.RANGE dtypes.weakint [35] (AxisType.WEAK, 3)
38 Ops.INDEX dtypes.f32 [36, 37]
39 Ops.CMPEQ dtypes.bool [38, 38]
40 Ops.REDUCE dtypes.bool [39, 37] (Ops.MUL, 0)
41 Ops.AND dtypes.bool [34, 40]
42 Ops.STORE dtypes.void [19, 41]
43 Ops.SINK dtypes.void [42] KernelInfo()
44 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
45 Ops.EXTERN dtypes.f32 [24] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
46 Ops.EXTERN dtypes.f32 [35] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
47 Ops.CALL dtypes.void [43, 17, 44, 45, 46] CallInfo()
48 Ops.AFTER dtypes.bool [17, 47]
49 Ops.CALL dtypes.void [16, 1, 48, 44] CallInfo()
50 Ops.AFTER dtypes.f32 [1, 49]
51 Ops.EXTERN dtypes.f32 [24] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
52 Ops.PARAM dtypes.f32 [24] ParamArg(slot=0, dtype=dtypes.f32)
53 Ops.RANGE dtypes.weakint [26] (AxisType.WEAK, 0)
54 Ops.MUL dtypes.weakint [53, 26]
55 Ops.ADD dtypes.weakint [54, 27]
56 Ops.INDEX dtypes.f32 [52, 55]
57 Ops.INDEX dtypes.f32 [25, 55]
58 Ops.MUL dtypes.f32 [57, 11]
59 Ops.WHERE dtypes.f32 [8, 58, 57]
60 Ops.STORE dtypes.void [56, 59]
61 Ops.END dtypes.void [60, 53, 27]
62 Ops.SINK dtypes.void [61] KernelInfo()
63 Ops.CALL dtypes.void [62, 51, 48, 45] CallInfo()
64 Ops.AFTER dtypes.f32 [51, 63]
65 Ops.EXTERN dtypes.f32 [35] ParamArg(slot=5, dtype=dtypes.f32, device="CPU")
66 Ops.PARAM dtypes.f32 [35] ParamArg(slot=0, dtype=dtypes.f32)
67 Ops.RANGE dtypes.weakint [35] (AxisType.WEAK, 0)
68 Ops.INDEX dtypes.f32 [66, 67]
69 Ops.PARAM dtypes.f32 [35] ParamArg(slot=2, dtype=dtypes.f32)
70 Ops.INDEX dtypes.f32 [69, 67]
71 Ops.MUL dtypes.f32 [70, 11]
72 Ops.WHERE dtypes.f32 [8, 71, 70]
73 Ops.STORE dtypes.void [68, 72]
74 Ops.END dtypes.void [73, 67]
75 Ops.SINK dtypes.void [74] KernelInfo()
76 Ops.CALL dtypes.void [75, 65, 48, 46] CallInfo()
77 Ops.AFTER dtypes.f32 [65, 76]
78 Ops.SINK dtypes.void [50, 64, 77]

