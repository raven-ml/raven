# tolk D163 golden=fc0940cf5b404eb69c0e14d263c244a2
0 Ops.CONST dtypes.weakint [] 64
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 1)
5 Ops.CONST dtypes.weakint [] 16
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 2)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [2, 8]
10 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 0)
11 Ops.ADD dtypes.weakint [10, 7]
12 Ops.CONST dtypes.weakint [] 15
13 Ops.CMPLT dtypes.bool [11, 12]
14 Ops.CONST dtypes.weakfloat [] 0.0
15 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
16 Ops.CONST dtypes.bool [] False
17 Ops.CMPEQ dtypes.bool [13, 16]
18 Ops.ADD dtypes.weakint [11, 6]
19 Ops.CONST dtypes.weakint [] -15
20 Ops.ADD dtypes.weakint [18, 19]
21 Ops.CONST dtypes.bool [] Invalid
22 Ops.WHERE dtypes.weakint [17, 20, 21]
23 Ops.INDEX dtypes.f32 [15, 22]
24 Ops.WHERE dtypes.f32 [13, 14, 23]
25 Ops.REDUCE dtypes.f32 [24, 10] (Ops.ADD, 0)
26 Ops.CONST dtypes.weakint [] -1
27 Ops.MUL dtypes.weakint [11, 26]
28 Ops.ADD dtypes.weakint [27, 6]
29 Ops.CONST dtypes.weakint [] 30
30 Ops.ADD dtypes.weakint [28, 29]
31 Ops.WHERE dtypes.weakint [17, 30, 21]
32 Ops.INDEX dtypes.f32 [15, 31]
33 Ops.WHERE dtypes.f32 [17, 32, 14]
34 Ops.WHERE dtypes.f32 [13, 14, 33]
35 Ops.REDUCE dtypes.f32 [34, 10] (Ops.ADD, 0)
36 Ops.ADD dtypes.f32 [25, 35]
37 Ops.STORE dtypes.void [9, 36]
38 Ops.END dtypes.void [37, 4, 7]
39 Ops.SINK dtypes.void [38] KernelInfo()
40 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=211, dtype=dtypes.f32, device="CPU")
41 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 0)
42 Ops.MUL dtypes.weakint [41, 5]
43 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 1)
44 Ops.ADD dtypes.weakint [42, 43]
45 Ops.INDEX dtypes.f32 [2, 44]
46 Ops.INDEX dtypes.f32 [15, 44]
47 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
48 Ops.INDEX dtypes.f32 [47, 44]
49 Ops.MUL dtypes.f32 [46, 48]
50 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
51 Ops.INDEX dtypes.f32 [50, 44]
52 Ops.ADD dtypes.f32 [49, 51]
53 Ops.MUL dtypes.f32 [52, 48]
54 Ops.ADD dtypes.f32 [53, 51]
55 Ops.MUL dtypes.f32 [54, 48]
56 Ops.ADD dtypes.f32 [55, 51]
57 Ops.MUL dtypes.f32 [56, 48]
58 Ops.ADD dtypes.f32 [57, 51]
59 Ops.MUL dtypes.f32 [58, 48]
60 Ops.ADD dtypes.f32 [59, 51]
61 Ops.MUL dtypes.f32 [60, 48]
62 Ops.ADD dtypes.f32 [61, 51]
63 Ops.MUL dtypes.f32 [62, 48]
64 Ops.ADD dtypes.f32 [63, 51]
65 Ops.MUL dtypes.f32 [64, 48]
66 Ops.ADD dtypes.f32 [65, 51]
67 Ops.MUL dtypes.f32 [66, 48]
68 Ops.ADD dtypes.f32 [67, 51]
69 Ops.MUL dtypes.f32 [68, 48]
70 Ops.ADD dtypes.f32 [69, 51]
71 Ops.MUL dtypes.f32 [70, 48]
72 Ops.ADD dtypes.f32 [71, 51]
73 Ops.MUL dtypes.f32 [72, 48]
74 Ops.ADD dtypes.f32 [73, 51]
75 Ops.MUL dtypes.f32 [74, 48]
76 Ops.ADD dtypes.f32 [75, 51]
77 Ops.MUL dtypes.f32 [76, 48]
78 Ops.ADD dtypes.f32 [77, 51]
79 Ops.MUL dtypes.f32 [78, 48]
80 Ops.ADD dtypes.f32 [79, 51]
81 Ops.MUL dtypes.f32 [80, 48]
82 Ops.ADD dtypes.f32 [81, 51]
83 Ops.STORE dtypes.void [45, 82]
84 Ops.END dtypes.void [83, 41, 43]
85 Ops.SINK dtypes.void [84] KernelInfo()
86 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
87 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
88 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
89 Ops.CALL dtypes.void [85, 40, 86, 87, 88] CallInfo()
90 Ops.AFTER dtypes.f32 [40, 89]
91 Ops.CALL dtypes.void [39, 1, 90] CallInfo()
92 Ops.AFTER dtypes.f32 [1, 91]
93 Ops.SINK dtypes.void [92]

