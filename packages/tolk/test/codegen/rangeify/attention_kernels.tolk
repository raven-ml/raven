# tolk D77 golden=a8990298f8359debc117e9ae61e4e526
0 Ops.CONST dtypes.weakint [] 128
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 8
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 3)
5 Ops.CONST dtypes.weakint [] 4
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 4)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.CONST dtypes.weakint [] 2
10 Ops.RANGE dtypes.weakint [9] (AxisType.WEAK, 2)
11 Ops.CONST dtypes.weakint [] 32
12 Ops.MUL dtypes.weakint [10, 11]
13 Ops.ADD dtypes.weakint [8, 12]
14 Ops.RANGE dtypes.weakint [9] (AxisType.WEAK, 1)
15 Ops.CONST dtypes.weakint [] 64
16 Ops.MUL dtypes.weakint [14, 15]
17 Ops.ADD dtypes.weakint [13, 16]
18 Ops.INDEX dtypes.f32 [2, 17]
19 Ops.CONST dtypes.weakint [] 256
20 Ops.PARAM dtypes.f32 [19] ParamArg(slot=1, dtype=dtypes.f32)
21 Ops.MUL dtypes.weakint [4, 3]
22 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 0)
23 Ops.ADD dtypes.weakint [21, 22]
24 Ops.MUL dtypes.weakint [10, 15]
25 Ops.ADD dtypes.weakint [23, 24]
26 Ops.MUL dtypes.weakint [14, 0]
27 Ops.ADD dtypes.weakint [25, 26]
28 Ops.INDEX dtypes.f32 [20, 27]
29 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
30 Ops.MUL dtypes.weakint [22, 5]
31 Ops.ADD dtypes.weakint [30, 7]
32 Ops.ADD dtypes.weakint [31, 12]
33 Ops.ADD dtypes.weakint [32, 16]
34 Ops.INDEX dtypes.f32 [29, 33]
35 Ops.MUL dtypes.f32 [28, 34]
36 Ops.REDUCE dtypes.f32 [35, 22] (Ops.ADD, 0)
37 Ops.STORE dtypes.void [18, 36]
38 Ops.END dtypes.void [37, 14, 10, 4, 7]
39 Ops.SINK dtypes.void [38] KernelInfo()
40 Ops.ALLOC dtypes.f32 [19] ParamArg(slot=18, dtype=dtypes.f32, device="CPU")
41 Ops.PARAM dtypes.f32 [19] ParamArg(slot=0, dtype=dtypes.f32)
42 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 2)
43 Ops.MUL dtypes.weakint [42, 3]
44 Ops.ADD dtypes.weakint [43, 4]
45 Ops.ADD dtypes.weakint [44, 16]
46 Ops.RANGE dtypes.weakint [9] (AxisType.WEAK, 0)
47 Ops.MUL dtypes.weakint [46, 0]
48 Ops.ADD dtypes.weakint [45, 47]
49 Ops.INDEX dtypes.f32 [41, 48]
50 Ops.INDEX dtypes.f32 [20, 48]
51 Ops.PARAM dtypes.f32 [11] ParamArg(slot=2, dtype=dtypes.f32)
52 Ops.MUL dtypes.weakint [14, 3]
53 Ops.ADD dtypes.weakint [52, 42]
54 Ops.CONST dtypes.weakint [] 16
55 Ops.MUL dtypes.weakint [46, 54]
56 Ops.ADD dtypes.weakint [53, 55]
57 Ops.INDEX dtypes.f32 [51, 56]
58 Ops.ADD dtypes.f32 [50, 57]
59 Ops.CONST dtypes.weakfloat [] 1.4426950408889634
60 Ops.MUL dtypes.f32 [58, 59]
61 Ops.EXP2 dtypes.f32 [60]
62 Ops.PARAM dtypes.f32 [11] ParamArg(slot=3, dtype=dtypes.f32)
63 Ops.INDEX dtypes.f32 [62, 56]
64 Ops.MUL dtypes.f32 [61, 63]
65 Ops.STORE dtypes.void [49, 64]
66 Ops.END dtypes.void [65, 46, 14, 42, 4]
67 Ops.SINK dtypes.void [66] KernelInfo()
68 Ops.ALLOC dtypes.f32 [19] ParamArg(slot=19, dtype=dtypes.f32, device="CPU")
69 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 4)
70 Ops.ADD dtypes.weakint [21, 69]
71 Ops.ADD dtypes.weakint [70, 24]
72 Ops.ADD dtypes.weakint [71, 26]
73 Ops.INDEX dtypes.f32 [41, 72]
74 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
75 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 0)
76 Ops.ADD dtypes.weakint [6, 75]
77 Ops.ADD dtypes.weakint [76, 12]
78 Ops.ADD dtypes.weakint [77, 16]
79 Ops.INDEX dtypes.f32 [74, 78]
80 Ops.MUL dtypes.weakint [69, 5]
81 Ops.ADD dtypes.weakint [80, 75]
82 Ops.ADD dtypes.weakint [81, 12]
83 Ops.ADD dtypes.weakint [82, 16]
84 Ops.INDEX dtypes.f32 [29, 83]
85 Ops.MUL dtypes.f32 [79, 84]
86 Ops.REDUCE dtypes.f32 [85, 75] (Ops.ADD, 0)
87 Ops.CONST dtypes.weakfloat [] 0.5
88 Ops.MUL dtypes.f32 [86, 87]
89 Ops.STORE dtypes.void [73, 88]
90 Ops.END dtypes.void [89, 14, 10, 4, 69]
91 Ops.SINK dtypes.void [90] KernelInfo()
92 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
93 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
94 Ops.CALL dtypes.void [91, 68, 92, 93] CallInfo()
95 Ops.AFTER dtypes.f32 [68, 94]
96 Ops.ALLOC dtypes.f32 [11] ParamArg(slot=20, dtype=dtypes.f32, device="CPU")
97 Ops.PARAM dtypes.f32 [11] ParamArg(slot=0, dtype=dtypes.f32)
98 Ops.MUL dtypes.weakint [10, 3]
99 Ops.ADD dtypes.weakint [98, 4]
100 Ops.MUL dtypes.weakint [14, 54]
101 Ops.ADD dtypes.weakint [99, 100]
102 Ops.INDEX dtypes.f32 [97, 101]
103 Ops.REDUCE dtypes.f32 [28, 22] (Ops.MAX, 0)
104 Ops.CONST dtypes.weakfloat [] -1.0
105 Ops.MUL dtypes.f32 [103, 104]
106 Ops.STORE dtypes.void [102, 105]
107 Ops.END dtypes.void [106, 14, 10, 4]
108 Ops.SINK dtypes.void [107] KernelInfo()
109 Ops.CALL dtypes.void [108, 96, 95] CallInfo()
110 Ops.AFTER dtypes.f32 [96, 109]
111 Ops.ALLOC dtypes.f32 [11] ParamArg(slot=21, dtype=dtypes.f32, device="CPU")
112 Ops.INDEX dtypes.f32 [51, 101]
113 Ops.ADD dtypes.f32 [28, 112]
114 Ops.MUL dtypes.f32 [113, 59]
115 Ops.EXP2 dtypes.f32 [114]
116 Ops.REDUCE dtypes.f32 [115, 22] (Ops.ADD, 0)
117 Ops.RECIP dtypes.f32 [116]
118 Ops.STORE dtypes.void [102, 117]
119 Ops.END dtypes.void [118, 14, 10, 4]
120 Ops.SINK dtypes.void [119] KernelInfo()
121 Ops.CALL dtypes.void [120, 111, 95, 110] CallInfo()
122 Ops.AFTER dtypes.f32 [111, 121]
123 Ops.CALL dtypes.void [67, 40, 95, 110, 122] CallInfo()
124 Ops.AFTER dtypes.f32 [40, 123]
125 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
126 Ops.CALL dtypes.void [39, 1, 124, 125] CallInfo()
127 Ops.AFTER dtypes.f32 [1, 126]
128 Ops.SINK dtypes.void [127]

