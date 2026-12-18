# tolk D163 D525 golden=fc0940cf5b404eb69c0e14d263c244a2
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
33 Ops.WHERE dtypes.f32 [13, 14, 32]
34 Ops.REDUCE dtypes.f32 [33, 10] (Ops.ADD, 0)
35 Ops.ADD dtypes.f32 [25, 34]
36 Ops.STORE dtypes.void [9, 35]
37 Ops.END dtypes.void [36, 4, 7]
38 Ops.SINK dtypes.void [37] KernelInfo()
39 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=211, dtype=dtypes.f32, device="CPU")
40 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 0)
41 Ops.MUL dtypes.weakint [40, 5]
42 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 1)
43 Ops.ADD dtypes.weakint [41, 42]
44 Ops.INDEX dtypes.f32 [2, 43]
45 Ops.INDEX dtypes.f32 [15, 43]
46 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
47 Ops.INDEX dtypes.f32 [46, 43]
48 Ops.MUL dtypes.f32 [45, 47]
49 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
50 Ops.INDEX dtypes.f32 [49, 43]
51 Ops.ADD dtypes.f32 [48, 50]
52 Ops.MUL dtypes.f32 [51, 47]
53 Ops.ADD dtypes.f32 [52, 50]
54 Ops.MUL dtypes.f32 [53, 47]
55 Ops.ADD dtypes.f32 [54, 50]
56 Ops.MUL dtypes.f32 [55, 47]
57 Ops.ADD dtypes.f32 [56, 50]
58 Ops.MUL dtypes.f32 [57, 47]
59 Ops.ADD dtypes.f32 [58, 50]
60 Ops.MUL dtypes.f32 [59, 47]
61 Ops.ADD dtypes.f32 [60, 50]
62 Ops.MUL dtypes.f32 [61, 47]
63 Ops.ADD dtypes.f32 [62, 50]
64 Ops.MUL dtypes.f32 [63, 47]
65 Ops.ADD dtypes.f32 [64, 50]
66 Ops.MUL dtypes.f32 [65, 47]
67 Ops.ADD dtypes.f32 [66, 50]
68 Ops.MUL dtypes.f32 [67, 47]
69 Ops.ADD dtypes.f32 [68, 50]
70 Ops.MUL dtypes.f32 [69, 47]
71 Ops.ADD dtypes.f32 [70, 50]
72 Ops.MUL dtypes.f32 [71, 47]
73 Ops.ADD dtypes.f32 [72, 50]
74 Ops.MUL dtypes.f32 [73, 47]
75 Ops.ADD dtypes.f32 [74, 50]
76 Ops.MUL dtypes.f32 [75, 47]
77 Ops.ADD dtypes.f32 [76, 50]
78 Ops.MUL dtypes.f32 [77, 47]
79 Ops.ADD dtypes.f32 [78, 50]
80 Ops.MUL dtypes.f32 [79, 47]
81 Ops.ADD dtypes.f32 [80, 50]
82 Ops.STORE dtypes.void [44, 81]
83 Ops.END dtypes.void [82, 40, 42]
84 Ops.SINK dtypes.void [83] KernelInfo()
85 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
86 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
87 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
88 Ops.CALL dtypes.void [84, 39, 85, 86, 87] CallInfo()
89 Ops.AFTER dtypes.f32 [39, 88]
90 Ops.CALL dtypes.void [38, 1, 89] CallInfo()
91 Ops.AFTER dtypes.f32 [1, 90]
92 Ops.SINK dtypes.void [91]

