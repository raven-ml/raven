# tolk D24 D525 golden=79f3bd0bf811b5b88798b58180a6a190
0 Ops.CONST dtypes.weakint [] 144
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 6
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 4)
5 Ops.MUL dtypes.weakint [4, 3]
6 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 5)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.CONST dtypes.weakint [] 4
9 Ops.RANGE dtypes.weakint [8] (AxisType.WEAK, 3)
10 Ops.CONST dtypes.weakint [] 36
11 Ops.MUL dtypes.weakint [9, 10]
12 Ops.ADD dtypes.weakint [7, 11]
13 Ops.INDEX dtypes.f32 [2, 12]
14 Ops.CONST dtypes.weakfloat [] 0.0
15 Ops.CONST dtypes.weakint [] 128
16 Ops.PARAM dtypes.f32 [15] ParamArg(slot=1, dtype=dtypes.f32)
17 Ops.CONST dtypes.weakint [] 3
18 Ops.RANGE dtypes.weakint [17] (AxisType.WEAK, 2)
19 Ops.ADD dtypes.weakint [6, 18]
20 Ops.RANGE dtypes.weakint [17] (AxisType.WEAK, 1)
21 Ops.ADD dtypes.weakint [4, 20]
22 Ops.CONST dtypes.weakint [] 8
23 Ops.MUL dtypes.weakint [21, 22]
24 Ops.ADD dtypes.weakint [19, 23]
25 Ops.CONST dtypes.weakint [] 2
26 Ops.RANGE dtypes.weakint [25] (AxisType.WEAK, 0)
27 Ops.CONST dtypes.weakint [] 64
28 Ops.MUL dtypes.weakint [26, 27]
29 Ops.ADD dtypes.weakint [24, 28]
30 Ops.INDEX dtypes.f32 [16, 29]
31 Ops.CONST dtypes.weakint [] 72
32 Ops.PARAM dtypes.f32 [31] ParamArg(slot=2, dtype=dtypes.f32)
33 Ops.MUL dtypes.weakint [20, 17]
34 Ops.ADD dtypes.weakint [33, 18]
35 Ops.CONST dtypes.weakint [] 9
36 Ops.MUL dtypes.weakint [26, 35]
37 Ops.ADD dtypes.weakint [34, 36]
38 Ops.CONST dtypes.weakint [] 18
39 Ops.MUL dtypes.weakint [9, 38]
40 Ops.ADD dtypes.weakint [37, 39]
41 Ops.INDEX dtypes.f32 [32, 40]
42 Ops.MUL dtypes.f32 [30, 41]
43 Ops.REDUCE dtypes.f32 [42, 26, 20, 18] (Ops.ADD, 0)
44 Ops.PARAM dtypes.f32 [8] ParamArg(slot=3, dtype=dtypes.f32)
45 Ops.INDEX dtypes.f32 [44, 9]
46 Ops.CONST dtypes.weakfloat [] -1.0
47 Ops.MUL dtypes.f32 [45, 46]
48 Ops.ADD dtypes.f32 [43, 47]
49 Ops.PARAM dtypes.f32 [8] ParamArg(slot=4, dtype=dtypes.f32)
50 Ops.INDEX dtypes.f32 [49, 9]
51 Ops.SQRT dtypes.f32 [50]
52 Ops.RECIP dtypes.f32 [51]
53 Ops.MUL dtypes.f32 [48, 52]
54 Ops.CMPLT dtypes.bool [14, 53]
55 Ops.WHERE dtypes.f32 [54, 53, 14]
56 Ops.STORE dtypes.void [13, 55]
57 Ops.END dtypes.void [56, 9, 4, 6]
58 Ops.SINK dtypes.void [57] KernelInfo()
59 Ops.EXTERN dtypes.f32 [15] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
60 Ops.EXTERN dtypes.f32 [31] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
61 Ops.EXTERN dtypes.f32 [8] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
62 Ops.EXTERN dtypes.f32 [8] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
63 Ops.CALL dtypes.void [58, 1, 59, 60, 61, 62] CallInfo()
64 Ops.AFTER dtypes.f32 [1, 63]
65 Ops.SINK dtypes.void [64]

