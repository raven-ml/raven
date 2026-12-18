# tolk D163 golden=4532b4a4b27bddbdc6628236518228dc
0 Ops.CONST dtypes.weakint [] 1200
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 1)
5 Ops.CONST dtypes.weakint [] 300
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 2)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [2, 8]
10 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 0)
11 Ops.ADD dtypes.weakint [10, 7]
12 Ops.CONST dtypes.weakint [] 299
13 Ops.CMPLT dtypes.bool [11, 12]
14 Ops.CONST dtypes.weakfloat [] 0.0
15 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
16 Ops.CONST dtypes.bool [] False
17 Ops.CMPEQ dtypes.bool [13, 16]
18 Ops.ADD dtypes.weakint [11, 6]
19 Ops.CONST dtypes.weakint [] -299
20 Ops.ADD dtypes.weakint [18, 19]
21 Ops.CONST dtypes.bool [] Invalid
22 Ops.WHERE dtypes.weakint [17, 20, 21]
23 Ops.INDEX dtypes.f32 [15, 22]
24 Ops.WHERE dtypes.f32 [13, 14, 23]
25 Ops.REDUCE dtypes.f32 [24, 10] (Ops.ADD, 0)
26 Ops.STORE dtypes.void [9, 25]
27 Ops.END dtypes.void [26, 4, 7]
28 Ops.SINK dtypes.void [27] KernelInfo()
29 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=209, dtype=dtypes.f32, device="CPU")
30 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 0)
31 Ops.MUL dtypes.weakint [30, 5]
32 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 1)
33 Ops.ADD dtypes.weakint [31, 32]
34 Ops.INDEX dtypes.f32 [2, 33]
35 Ops.INDEX dtypes.f32 [15, 33]
36 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
37 Ops.INDEX dtypes.f32 [36, 33]
38 Ops.MUL dtypes.f32 [35, 37]
39 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
40 Ops.INDEX dtypes.f32 [39, 33]
41 Ops.ADD dtypes.f32 [38, 40]
42 Ops.MUL dtypes.f32 [41, 37]
43 Ops.ADD dtypes.f32 [42, 40]
44 Ops.MUL dtypes.f32 [43, 37]
45 Ops.ADD dtypes.f32 [44, 40]
46 Ops.MUL dtypes.f32 [45, 37]
47 Ops.ADD dtypes.f32 [46, 40]
48 Ops.MUL dtypes.f32 [47, 37]
49 Ops.ADD dtypes.f32 [48, 40]
50 Ops.MUL dtypes.f32 [49, 37]
51 Ops.ADD dtypes.f32 [50, 40]
52 Ops.MUL dtypes.f32 [51, 37]
53 Ops.ADD dtypes.f32 [52, 40]
54 Ops.MUL dtypes.f32 [53, 37]
55 Ops.ADD dtypes.f32 [54, 40]
56 Ops.MUL dtypes.f32 [55, 37]
57 Ops.ADD dtypes.f32 [56, 40]
58 Ops.MUL dtypes.f32 [57, 37]
59 Ops.ADD dtypes.f32 [58, 40]
60 Ops.MUL dtypes.f32 [59, 37]
61 Ops.ADD dtypes.f32 [60, 40]
62 Ops.MUL dtypes.f32 [61, 37]
63 Ops.ADD dtypes.f32 [62, 40]
64 Ops.MUL dtypes.f32 [63, 37]
65 Ops.ADD dtypes.f32 [64, 40]
66 Ops.MUL dtypes.f32 [65, 37]
67 Ops.ADD dtypes.f32 [66, 40]
68 Ops.MUL dtypes.f32 [67, 37]
69 Ops.ADD dtypes.f32 [68, 40]
70 Ops.MUL dtypes.f32 [69, 37]
71 Ops.ADD dtypes.f32 [70, 40]
72 Ops.STORE dtypes.void [34, 71]
73 Ops.END dtypes.void [72, 30, 32]
74 Ops.SINK dtypes.void [73] KernelInfo()
75 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
76 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
77 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
78 Ops.CALL dtypes.void [74, 29, 75, 76, 77] CallInfo()
79 Ops.AFTER dtypes.f32 [29, 78]
80 Ops.CALL dtypes.void [28, 1, 79] CallInfo()
81 Ops.AFTER dtypes.f32 [1, 80]
82 Ops.SINK dtypes.void [81]

