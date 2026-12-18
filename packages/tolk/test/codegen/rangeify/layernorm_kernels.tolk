# tolk D24 golden=28344eac6df042dcf2d6995bd6d1e71a
0 Ops.CONST dtypes.weakint [] 32
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 0)
5 Ops.CONST dtypes.weakint [] 8
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 1)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [2, 8]
10 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
11 Ops.INDEX dtypes.f32 [10, 8]
12 Ops.PARAM dtypes.f32 [3] ParamArg(slot=2, dtype=dtypes.f32)
13 Ops.INDEX dtypes.f32 [12, 4]
14 Ops.ADD dtypes.f32 [11, 13]
15 Ops.PARAM dtypes.f32 [3] ParamArg(slot=3, dtype=dtypes.f32)
16 Ops.INDEX dtypes.f32 [15, 4]
17 Ops.MUL dtypes.f32 [14, 16]
18 Ops.STORE dtypes.void [9, 17]
19 Ops.END dtypes.void [18, 4, 7]
20 Ops.SINK dtypes.void [19] KernelInfo()
21 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
22 Ops.ALLOC dtypes.f32 [3] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
23 Ops.PARAM dtypes.f32 [3] ParamArg(slot=0, dtype=dtypes.f32)
24 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 1)
25 Ops.INDEX dtypes.f32 [23, 24]
26 Ops.MUL dtypes.weakint [24, 5]
27 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 0)
28 Ops.ADD dtypes.weakint [26, 27]
29 Ops.INDEX dtypes.f32 [10, 28]
30 Ops.REDUCE dtypes.f32 [29, 27] (Ops.ADD, 0)
31 Ops.CONST dtypes.weakfloat [] 0.125
32 Ops.MUL dtypes.f32 [30, 31]
33 Ops.CONST dtypes.weakfloat [] -1.0
34 Ops.MUL dtypes.f32 [32, 33]
35 Ops.STORE dtypes.void [25, 34]
36 Ops.END dtypes.void [35, 24]
37 Ops.SINK dtypes.void [36] KernelInfo()
38 Ops.CALL dtypes.void [37, 22, 21] CallInfo()
39 Ops.AFTER dtypes.f32 [22, 38]
40 Ops.ALLOC dtypes.f32 [3] ParamArg(slot=5, dtype=dtypes.f32, device="CPU")
41 Ops.INDEX dtypes.f32 [12, 24]
42 Ops.ADD dtypes.f32 [29, 41]
43 Ops.MUL dtypes.f32 [42, 42]
44 Ops.REDUCE dtypes.f32 [43, 27] (Ops.ADD, 0)
45 Ops.MUL dtypes.f32 [44, 31]
46 Ops.CONST dtypes.weakfloat [] 1e-05
47 Ops.ADD dtypes.f32 [45, 46]
48 Ops.SQRT dtypes.f32 [47]
49 Ops.RECIP dtypes.f32 [48]
50 Ops.STORE dtypes.void [25, 49]
51 Ops.END dtypes.void [50, 24]
52 Ops.SINK dtypes.void [51] KernelInfo()
53 Ops.CALL dtypes.void [52, 40, 21, 39] CallInfo()
54 Ops.AFTER dtypes.f32 [40, 53]
55 Ops.CALL dtypes.void [20, 1, 21, 39, 54] CallInfo()
56 Ops.AFTER dtypes.f32 [1, 55]
57 Ops.SINK dtypes.void [56]

