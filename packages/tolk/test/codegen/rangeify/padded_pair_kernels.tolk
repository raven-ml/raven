# tolk D525 golden=6467b00a56bb2dc17fd27b9f60ef5586
0 Ops.CONST dtypes.weakint [] 1024
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.CONST dtypes.weakint [] 4
6 Ops.CMPLT dtypes.bool [3, 5]
7 Ops.PARAM dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32)
8 Ops.CONST dtypes.bool [] Invalid
9 Ops.WHERE dtypes.weakint [6, 3, 8]
10 Ops.INDEX dtypes.f32 [7, 9]
11 Ops.PARAM dtypes.f32 [5] ParamArg(slot=2, dtype=dtypes.f32)
12 Ops.INDEX dtypes.f32 [11, 9]
13 Ops.MUL dtypes.f32 [10, 12]
14 Ops.PARAM dtypes.f32 [5] ParamArg(slot=3, dtype=dtypes.f32)
15 Ops.INDEX dtypes.f32 [14, 9]
16 Ops.ADD dtypes.f32 [13, 15]
17 Ops.MUL dtypes.f32 [16, 12]
18 Ops.ADD dtypes.f32 [17, 15]
19 Ops.MUL dtypes.f32 [18, 12]
20 Ops.ADD dtypes.f32 [19, 15]
21 Ops.MUL dtypes.f32 [20, 12]
22 Ops.ADD dtypes.f32 [21, 15]
23 Ops.MUL dtypes.f32 [22, 12]
24 Ops.ADD dtypes.f32 [23, 15]
25 Ops.MUL dtypes.f32 [24, 12]
26 Ops.ADD dtypes.f32 [25, 15]
27 Ops.MUL dtypes.f32 [26, 12]
28 Ops.ADD dtypes.f32 [27, 15]
29 Ops.MUL dtypes.f32 [28, 12]
30 Ops.ADD dtypes.f32 [29, 15]
31 Ops.MUL dtypes.f32 [30, 12]
32 Ops.ADD dtypes.f32 [31, 15]
33 Ops.MUL dtypes.f32 [32, 12]
34 Ops.ADD dtypes.f32 [33, 15]
35 Ops.MUL dtypes.f32 [34, 12]
36 Ops.ADD dtypes.f32 [35, 15]
37 Ops.MUL dtypes.f32 [36, 12]
38 Ops.ADD dtypes.f32 [37, 15]
39 Ops.MUL dtypes.f32 [38, 12]
40 Ops.ADD dtypes.f32 [39, 15]
41 Ops.MUL dtypes.f32 [40, 12]
42 Ops.ADD dtypes.f32 [41, 15]
43 Ops.MUL dtypes.f32 [42, 12]
44 Ops.ADD dtypes.f32 [43, 15]
45 Ops.MUL dtypes.f32 [44, 12]
46 Ops.ADD dtypes.f32 [45, 15]
47 Ops.CONST dtypes.weakfloat [] 0.0
48 Ops.WHERE dtypes.f32 [6, 46, 47]
49 Ops.CONST dtypes.weakint [] 1020
50 Ops.CMPLT dtypes.bool [3, 49]
51 Ops.CONST dtypes.bool [] False
52 Ops.CMPEQ dtypes.bool [50, 51]
53 Ops.CONST dtypes.weakint [] -1020
54 Ops.ADD dtypes.weakint [3, 53]
55 Ops.WHERE dtypes.weakint [52, 54, 8]
56 Ops.INDEX dtypes.f32 [7, 55]
57 Ops.INDEX dtypes.f32 [11, 55]
58 Ops.MUL dtypes.f32 [56, 57]
59 Ops.INDEX dtypes.f32 [14, 55]
60 Ops.ADD dtypes.f32 [58, 59]
61 Ops.MUL dtypes.f32 [60, 57]
62 Ops.ADD dtypes.f32 [61, 59]
63 Ops.MUL dtypes.f32 [62, 57]
64 Ops.ADD dtypes.f32 [63, 59]
65 Ops.MUL dtypes.f32 [64, 57]
66 Ops.ADD dtypes.f32 [65, 59]
67 Ops.MUL dtypes.f32 [66, 57]
68 Ops.ADD dtypes.f32 [67, 59]
69 Ops.MUL dtypes.f32 [68, 57]
70 Ops.ADD dtypes.f32 [69, 59]
71 Ops.MUL dtypes.f32 [70, 57]
72 Ops.ADD dtypes.f32 [71, 59]
73 Ops.MUL dtypes.f32 [72, 57]
74 Ops.ADD dtypes.f32 [73, 59]
75 Ops.MUL dtypes.f32 [74, 57]
76 Ops.ADD dtypes.f32 [75, 59]
77 Ops.MUL dtypes.f32 [76, 57]
78 Ops.ADD dtypes.f32 [77, 59]
79 Ops.MUL dtypes.f32 [78, 57]
80 Ops.ADD dtypes.f32 [79, 59]
81 Ops.MUL dtypes.f32 [80, 57]
82 Ops.ADD dtypes.f32 [81, 59]
83 Ops.MUL dtypes.f32 [82, 57]
84 Ops.ADD dtypes.f32 [83, 59]
85 Ops.MUL dtypes.f32 [84, 57]
86 Ops.ADD dtypes.f32 [85, 59]
87 Ops.MUL dtypes.f32 [86, 57]
88 Ops.ADD dtypes.f32 [87, 59]
89 Ops.MUL dtypes.f32 [88, 57]
90 Ops.ADD dtypes.f32 [89, 59]
91 Ops.WHERE dtypes.f32 [50, 47, 90]
92 Ops.ADD dtypes.f32 [48, 91]
93 Ops.STORE dtypes.void [4, 92]
94 Ops.END dtypes.void [93, 3]
95 Ops.SINK dtypes.void [94] KernelInfo()
96 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
97 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
98 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
99 Ops.CALL dtypes.void [95, 1, 96, 97, 98] CallInfo()
100 Ops.AFTER dtypes.f32 [1, 99]
101 Ops.SINK dtypes.void [100]

