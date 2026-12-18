# tolk D525 golden=de6758f3235a0e893de88299f3921a9a
0 Ops.CONST dtypes.weakint [] 1024
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 0)
5 Ops.CONST dtypes.weakint [] 256
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 1)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [2, 8]
10 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
11 Ops.INDEX dtypes.f32 [10, 8]
12 Ops.CONST dtypes.weakint [] 1
13 Ops.CMPLT dtypes.bool [4, 12]
14 Ops.CONST dtypes.weakfloat [] 0.0
15 Ops.CONST dtypes.weakint [] 3
16 Ops.PARAM dtypes.f32 [15] ParamArg(slot=2, dtype=dtypes.f32)
17 Ops.CONST dtypes.bool [] False
18 Ops.CMPEQ dtypes.bool [13, 17]
19 Ops.CONST dtypes.weakint [] -1
20 Ops.ADD dtypes.weakint [4, 19]
21 Ops.CONST dtypes.bool [] Invalid
22 Ops.WHERE dtypes.weakint [18, 20, 21]
23 Ops.INDEX dtypes.f32 [16, 22]
24 Ops.WHERE dtypes.f32 [13, 14, 23]
25 Ops.ADD dtypes.f32 [11, 24]
26 Ops.STORE dtypes.void [9, 25]
27 Ops.END dtypes.void [26, 4, 7]
28 Ops.SINK dtypes.void [27] KernelInfo()
29 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
30 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 1)
31 Ops.MUL dtypes.weakint [30, 5]
32 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 2)
33 Ops.ADD dtypes.weakint [31, 32]
34 Ops.INDEX dtypes.f32 [2, 33]
35 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 0)
36 Ops.ADD dtypes.weakint [35, 32]
37 Ops.CONST dtypes.weakint [] 255
38 Ops.CMPLT dtypes.bool [36, 37]
39 Ops.CMPEQ dtypes.bool [38, 17]
40 Ops.ADD dtypes.weakint [36, 31]
41 Ops.CONST dtypes.weakint [] -255
42 Ops.ADD dtypes.weakint [40, 41]
43 Ops.WHERE dtypes.weakint [39, 42, 21]
44 Ops.INDEX dtypes.f32 [10, 43]
45 Ops.WHERE dtypes.f32 [38, 14, 44]
46 Ops.REDUCE dtypes.f32 [45, 35] (Ops.ADD, 0)
47 Ops.STORE dtypes.void [34, 46]
48 Ops.END dtypes.void [47, 30, 32]
49 Ops.SINK dtypes.void [48] KernelInfo()
50 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
51 Ops.CALL dtypes.void [49, 29, 50] CallInfo()
52 Ops.AFTER dtypes.f32 [29, 51]
53 Ops.ALLOC dtypes.f32 [15] ParamArg(slot=5, dtype=dtypes.f32, device="CPU")
54 Ops.PARAM dtypes.f32 [15] ParamArg(slot=0, dtype=dtypes.f32)
55 Ops.RANGE dtypes.weakint [15] (AxisType.WEAK, 1)
56 Ops.INDEX dtypes.f32 [54, 55]
57 Ops.ADD dtypes.weakint [4, 55]
58 Ops.CMPLT dtypes.bool [57, 15]
59 Ops.CMPEQ dtypes.bool [58, 17]
60 Ops.MUL dtypes.weakint [57, 5]
61 Ops.CONST dtypes.weakint [] -513
62 Ops.ADD dtypes.weakint [60, 61]
63 Ops.WHERE dtypes.weakint [59, 62, 21]
64 Ops.INDEX dtypes.f32 [10, 63]
65 Ops.WHERE dtypes.f32 [58, 14, 64]
66 Ops.REDUCE dtypes.f32 [65, 4] (Ops.ADD, 0)
67 Ops.STORE dtypes.void [56, 66]
68 Ops.END dtypes.void [67, 55]
69 Ops.SINK dtypes.void [68] KernelInfo()
70 Ops.CALL dtypes.void [69, 53, 52] CallInfo()
71 Ops.AFTER dtypes.f32 [53, 70]
72 Ops.CALL dtypes.void [28, 1, 52, 71] CallInfo()
73 Ops.AFTER dtypes.f32 [1, 72]
74 Ops.SINK dtypes.void [73]

