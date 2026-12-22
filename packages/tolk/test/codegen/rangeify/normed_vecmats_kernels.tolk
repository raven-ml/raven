# tolk D24 D77 D722 golden=05cb83a329532026eb385b3473422115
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
22 Ops.CONST dtypes.weakint [] 16
23 Ops.PARAM dtypes.f32 [22] ParamArg(slot=3, dtype=dtypes.f32)
24 Ops.CONST dtypes.bool [] False
25 Ops.CMPEQ dtypes.bool [6, 24]
26 Ops.CONST dtypes.weakint [] -32
27 Ops.ADD dtypes.weakint [3, 26]
28 Ops.WHERE dtypes.weakint [25, 27, 15]
29 Ops.INDEX dtypes.f32 [23, 28]
30 Ops.WHERE dtypes.f32 [6, 20, 29]
31 Ops.ADD dtypes.f32 [21, 30]
32 Ops.STORE dtypes.void [4, 31]
33 Ops.END dtypes.void [32, 3]
34 Ops.SINK dtypes.void [33] KernelInfo()
35 Ops.ALLOC dtypes.f32 [7] ParamArg(slot=33, dtype=dtypes.f32, device="CPU")
36 Ops.PARAM dtypes.f32 [7] ParamArg(slot=0, dtype=dtypes.f32)
37 Ops.INDEX dtypes.f32 [36, 9]
38 Ops.CONST dtypes.weakint [] 1
39 Ops.PARAM dtypes.f32 [38] ParamArg(slot=2, dtype=dtypes.f32)
40 Ops.CONST dtypes.weakint [] 0
41 Ops.INDEX dtypes.f32 [39, 40]
42 Ops.RECIP dtypes.f32 [41]
43 Ops.MUL dtypes.f32 [10, 42]
44 Ops.PARAM dtypes.f32 [7] ParamArg(slot=3, dtype=dtypes.f32)
45 Ops.INDEX dtypes.f32 [44, 9]
46 Ops.MUL dtypes.f32 [43, 45]
47 Ops.STORE dtypes.void [37, 46]
48 Ops.END dtypes.void [47, 9]
49 Ops.SINK dtypes.void [48] KernelInfo()
50 Ops.EXTERN dtypes.f32 [7] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
51 Ops.EXTERN dtypes.f32 [38] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
52 Ops.EXTERN dtypes.f32 [7] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
53 Ops.CALL dtypes.void [49, 35, 50, 51, 52] CallInfo()
54 Ops.AFTER dtypes.f32 [35, 53]
55 Ops.EXTERN dtypes.f32 [11] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
56 Ops.ALLOC dtypes.f32 [22] ParamArg(slot=34, dtype=dtypes.f32, device="CPU")
57 Ops.PARAM dtypes.f32 [22] ParamArg(slot=0, dtype=dtypes.f32)
58 Ops.RANGE dtypes.weakint [22] (AxisType.WEAK, 1)
59 Ops.INDEX dtypes.f32 [57, 58]
60 Ops.CONST dtypes.weakint [] 1024
61 Ops.PARAM dtypes.f32 [60] ParamArg(slot=2, dtype=dtypes.f32)
62 Ops.MUL dtypes.weakint [9, 22]
63 Ops.ADD dtypes.weakint [62, 58]
64 Ops.INDEX dtypes.f32 [61, 63]
65 Ops.MUL dtypes.f32 [10, 64]
66 Ops.REDUCE dtypes.f32 [65, 9] (Ops.ADD, 0)
67 Ops.STORE dtypes.void [59, 66]
68 Ops.END dtypes.void [67, 58]
69 Ops.SINK dtypes.void [68] KernelInfo()
70 Ops.EXTERN dtypes.f32 [60] ParamArg(slot=5, dtype=dtypes.f32, device="CPU")
71 Ops.CALL dtypes.void [69, 56, 54, 70] CallInfo()
72 Ops.AFTER dtypes.f32 [56, 71]
73 Ops.CALL dtypes.void [34, 1, 54, 55, 72] CallInfo()
74 Ops.AFTER dtypes.f32 [1, 73]
75 Ops.SINK dtypes.void [74]

