# tolk D24 golden=1592171333cfa90305fa26a209a9c44a
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 1)
3 Ops.INDEX dtypes.f32 [1, 2]
4 Ops.CONST dtypes.weakint [] 32
5 Ops.PARAM dtypes.f32 [4] ParamArg(slot=1, dtype=dtypes.f32)
6 Ops.CONST dtypes.weakint [] 8
7 Ops.MUL dtypes.weakint [2, 6]
8 Ops.RANGE dtypes.weakint [6] (AxisType.WEAK, 0)
9 Ops.ADD dtypes.weakint [7, 8]
10 Ops.INDEX dtypes.f32 [5, 9]
11 Ops.REDUCE dtypes.f32 [10, 8] (Ops.ADD, 0)
12 Ops.CONST dtypes.weakfloat [] 0.125
13 Ops.MUL dtypes.f32 [11, 12]
14 Ops.CONST dtypes.weakfloat [] -1.0
15 Ops.MUL dtypes.f32 [13, 14]
16 Ops.STORE dtypes.void [3, 15]
17 Ops.END dtypes.void [16, 2]
18 Ops.SINK dtypes.void [17] KernelInfo()
19 Ops.CONST dtypes.weakint [] 512
20 Ops.ALLOC dtypes.i8 [19] ParamArg(slot=11, dtype=dtypes.i8, device="CPU")
21 Ops.CONST dtypes.weakint [] 0
22 Ops.CONST dtypes.weakint [] 16
23 Ops.SHRINK dtypes.i8 [20, 21, 22]
24 Ops.BITCAST dtypes.f32 [23] dtypes.f32
25 Ops.EXTERN dtypes.f32 [4] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
26 Ops.CALL dtypes.void [18, 24, 25] CallInfo()
27 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
28 Ops.INDEX dtypes.f32 [27, 2]
29 Ops.ADD dtypes.f32 [10, 28]
30 Ops.MUL dtypes.f32 [29, 29]
31 Ops.REDUCE dtypes.f32 [30, 8] (Ops.ADD, 0)
32 Ops.MUL dtypes.f32 [31, 12]
33 Ops.CONST dtypes.weakfloat [] 1e-05
34 Ops.ADD dtypes.f32 [32, 33]
35 Ops.SQRT dtypes.f32 [34]
36 Ops.RECIP dtypes.f32 [35]
37 Ops.STORE dtypes.void [3, 36]
38 Ops.END dtypes.void [37, 2]
39 Ops.SINK dtypes.void [38] KernelInfo()
40 Ops.CONST dtypes.weakint [] 256
41 Ops.SHRINK dtypes.i8 [20, 40, 22]
42 Ops.BITCAST dtypes.f32 [41] dtypes.f32
43 Ops.CALL dtypes.void [39, 42, 25, 24] CallInfo()
44 Ops.PARAM dtypes.f32 [4] ParamArg(slot=0, dtype=dtypes.f32)
45 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
46 Ops.MUL dtypes.weakint [45, 6]
47 Ops.RANGE dtypes.weakint [6] (AxisType.WEAK, 1)
48 Ops.ADD dtypes.weakint [46, 47]
49 Ops.INDEX dtypes.f32 [44, 48]
50 Ops.INDEX dtypes.f32 [5, 48]
51 Ops.INDEX dtypes.f32 [27, 45]
52 Ops.ADD dtypes.f32 [50, 51]
53 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
54 Ops.INDEX dtypes.f32 [53, 45]
55 Ops.MUL dtypes.f32 [52, 54]
56 Ops.STORE dtypes.void [49, 55]
57 Ops.END dtypes.void [56, 45, 47]
58 Ops.SINK dtypes.void [57] KernelInfo()
59 Ops.EXTERN dtypes.f32 [4] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
60 Ops.CALL dtypes.void [58, 59, 25, 24, 42] CallInfo()
61 Ops.LINEAR dtypes.void [26, 43, 60]

