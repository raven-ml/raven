# tolk D77 golden=95eec155bba830cf42286bc2a7306b59
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.CONST dtypes.weakint [] 8
3 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 0)
4 Ops.MUL dtypes.weakint [3, 2]
5 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 1)
6 Ops.ADD dtypes.weakint [4, 5]
7 Ops.INDEX dtypes.f32 [1, 6]
8 Ops.CONST dtypes.bool [] True
9 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 8)
10 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 9)
11 Ops.ADD dtypes.weakint [9, 10]
12 Ops.CONST dtypes.weakint [] 7
13 Ops.CMPLT dtypes.bool [11, 12]
14 Ops.CONST dtypes.bool [] False
15 Ops.CMPEQ dtypes.bool [13, 14]
16 Ops.AND dtypes.bool [8, 15]
17 Ops.CONST dtypes.weakint [] 1
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.CONST dtypes.weakint [] 0
20 Ops.WHERE dtypes.i32 [16, 18, 19]
21 Ops.REDUCE dtypes.i32 [20, 10] (Ops.ADD, 0)
22 Ops.CONST dtypes.weakint [] -1
23 Ops.ADD dtypes.i32 [21, 22]
24 Ops.STAGE dtypes.i32 [23, 9] StageOpts(device="CPU", removable=True)
25 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 7)
26 Ops.INDEX dtypes.i32 [24, 25]
27 Ops.STAGE dtypes.i32 [26, 25, 19] StageOpts(device="CPU", removable=True)
28 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 6)
29 Ops.INDEX dtypes.i32 [27, 28, 19]
30 Ops.CONST dtypes.weakint [] 2
31 Ops.CMPLT dtypes.bool [29, 30]
32 Ops.CMPEQ dtypes.bool [31, 14]
33 Ops.CONST dtypes.weakint [] 4
34 Ops.CMPLT dtypes.bool [29, 33]
35 Ops.AND dtypes.bool [32, 34]
36 Ops.STAGE dtypes.bool [35, 28, 19] StageOpts(device="CPU", removable=True, broadcast=True)
37 Ops.INDEX dtypes.bool [36, 3, 19]
38 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 5)
39 Ops.INDEX dtypes.i32 [27, 38, 19]
40 Ops.MUL dtypes.weakint [30, 22]
41 Ops.ADD dtypes.i32 [39, 40]
42 Ops.MOD dtypes.i32 [41, 17]
43 Ops.CMPEQ dtypes.bool [42, 19]
44 Ops.STAGE dtypes.bool [43, 38, 19] StageOpts(device="CPU", removable=True, broadcast=True)
45 Ops.INDEX dtypes.bool [44, 3, 19]
46 Ops.AND dtypes.bool [37, 45]
47 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 4)
48 Ops.INDEX dtypes.i32 [24, 47]
49 Ops.STAGE dtypes.i32 [48, 19, 47] StageOpts(device="CPU", removable=True)
50 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 3)
51 Ops.INDEX dtypes.i32 [49, 19, 50]
52 Ops.CMPLT dtypes.bool [51, 19]
53 Ops.CMPEQ dtypes.bool [52, 14]
54 Ops.CMPLT dtypes.bool [51, 2]
55 Ops.AND dtypes.bool [53, 54]
56 Ops.STAGE dtypes.bool [55, 19, 50] StageOpts(device="CPU", removable=True, broadcast=True)
57 Ops.INDEX dtypes.bool [56, 19, 5]
58 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 2)
59 Ops.INDEX dtypes.i32 [49, 19, 58]
60 Ops.MUL dtypes.weakint [19, 22]
61 Ops.ADD dtypes.i32 [59, 60]
62 Ops.MOD dtypes.i32 [61, 17]
63 Ops.CMPEQ dtypes.bool [62, 19]
64 Ops.STAGE dtypes.bool [63, 19, 58] StageOpts(device="CPU", removable=True, broadcast=True)
65 Ops.INDEX dtypes.bool [64, 19, 5]
66 Ops.AND dtypes.bool [57, 65]
67 Ops.AND dtypes.bool [46, 66]
68 Ops.CMPLT dtypes.bool [3, 30]
69 Ops.CMPEQ dtypes.bool [68, 14]
70 Ops.CMPLT dtypes.bool [3, 33]
71 Ops.AND dtypes.bool [69, 70]
72 Ops.AND dtypes.bool [8, 71]
73 Ops.AND dtypes.bool [72, 8]
74 Ops.CONST dtypes.weakfloat [] 1.0
75 Ops.CAST dtypes.f32 [74] dtypes.f32
76 Ops.CONST dtypes.weakfloat [] 0.0
77 Ops.WHERE dtypes.f32 [73, 75, 76]
78 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
79 Ops.INDEX dtypes.f32 [78, 6]
80 Ops.WHERE dtypes.f32 [67, 77, 79]
81 Ops.STORE dtypes.void [7, 80]
82 Ops.END dtypes.void [81, 3, 5]
83 Ops.AFTER dtypes.f32 [1, 82]
84 Ops.SINK dtypes.void [83]

