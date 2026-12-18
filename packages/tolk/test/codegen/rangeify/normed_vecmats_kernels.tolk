# tolk D24 D77 golden=05cb83a329532026eb385b3473422115
0 Ops.CONST dtypes.weakint [] 48
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 1)
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.CONST dtypes.weakint [] 32
6 Ops.CMPLT dtypes.bool [3, 5]
7 Ops.CONST dtypes.weakint [] 64
8 Ops.PARAM dtypes.f32 [7] ParamArg(slot=1, dtype=dtypes.f32)
9 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 0)
10 Ops.INDEX dtypes.f32 [8, 9]
11 Ops.CONST dtypes.weakint [] 2048
12 Ops.PARAM dtypes.f32 [11] ParamArg(slot=2, dtype=dtypes.f32)
13 Ops.MUL dtypes.weakint [9, 5]
14 Ops.ADD dtypes.weakint [13, 3]
15 Ops.CONST dtypes.bool [] Invalid
16 Ops.WHERE dtypes.weakint [6, 14, 15]
17 Ops.INDEX dtypes.f32 [12, 16]
18 Ops.MUL dtypes.f32 [10, 17]
19 Ops.REDUCE dtypes.f32 [18, 9] (Ops.ADD, 0)
20 Ops.CONST dtypes.weakfloat [] 0.0
21 Ops.WHERE dtypes.f32 [6, 19, 20]
22 Ops.CONST dtypes.weakint [] 1024
23 Ops.PARAM dtypes.f32 [22] ParamArg(slot=3, dtype=dtypes.f32)
24 Ops.CONST dtypes.bool [] False
25 Ops.CMPEQ dtypes.bool [6, 24]
26 Ops.CONST dtypes.weakint [] 16
27 Ops.MUL dtypes.weakint [9, 26]
28 Ops.ADD dtypes.weakint [27, 3]
29 Ops.CONST dtypes.weakint [] -32
30 Ops.ADD dtypes.weakint [28, 29]
31 Ops.WHERE dtypes.weakint [25, 30, 15]
32 Ops.INDEX dtypes.f32 [23, 31]
33 Ops.MUL dtypes.f32 [10, 32]
34 Ops.REDUCE dtypes.f32 [33, 9] (Ops.ADD, 0)
35 Ops.WHERE dtypes.f32 [6, 20, 34]
36 Ops.ADD dtypes.f32 [21, 35]
37 Ops.STORE dtypes.void [4, 36]
38 Ops.END dtypes.void [37, 3]
39 Ops.SINK dtypes.void [38] KernelInfo()
40 Ops.ALLOC dtypes.f32 [7] ParamArg(slot=66, dtype=dtypes.f32, device="CPU")
41 Ops.PARAM dtypes.f32 [7] ParamArg(slot=0, dtype=dtypes.f32)
42 Ops.INDEX dtypes.f32 [41, 9]
43 Ops.CONST dtypes.weakint [] 1
44 Ops.PARAM dtypes.f32 [43] ParamArg(slot=2, dtype=dtypes.f32)
45 Ops.CONST dtypes.weakint [] 0
46 Ops.INDEX dtypes.f32 [44, 45]
47 Ops.RECIP dtypes.f32 [46]
48 Ops.MUL dtypes.f32 [10, 47]
49 Ops.PARAM dtypes.f32 [7] ParamArg(slot=3, dtype=dtypes.f32)
50 Ops.INDEX dtypes.f32 [49, 9]
51 Ops.MUL dtypes.f32 [48, 50]
52 Ops.STORE dtypes.void [42, 51]
53 Ops.END dtypes.void [52, 9]
54 Ops.SINK dtypes.void [53] KernelInfo()
55 Ops.EXTERN dtypes.f32 [7] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
56 Ops.EXTERN dtypes.f32 [43] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
57 Ops.EXTERN dtypes.f32 [7] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
58 Ops.CALL dtypes.void [54, 40, 55, 56, 57] CallInfo()
59 Ops.AFTER dtypes.f32 [40, 58]
60 Ops.EXTERN dtypes.f32 [11] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
61 Ops.EXTERN dtypes.f32 [22] ParamArg(slot=5, dtype=dtypes.f32, device="CPU")
62 Ops.CALL dtypes.void [39, 1, 59, 60, 61] CallInfo()
63 Ops.AFTER dtypes.f32 [1, 62]
64 Ops.SINK dtypes.void [63]

