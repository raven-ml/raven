# tolk D163 golden=1decc712819f327d0a2da7b6c8bfb7b5
0 Ops.CONST dtypes.weakint [] 8
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 1)
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
6 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
7 Ops.INDEX dtypes.f32 [5, 6]
8 Ops.CONST dtypes.weakint [] 64
9 Ops.PARAM dtypes.f32 [8] ParamArg(slot=2, dtype=dtypes.f32)
10 Ops.MUL dtypes.weakint [3, 0]
11 Ops.ADD dtypes.weakint [10, 6]
12 Ops.INDEX dtypes.f32 [9, 11]
13 Ops.CONST dtypes.weakfloat [] 1.4426950408889634
14 Ops.MUL dtypes.f32 [12, 13]
15 Ops.EXP2 dtypes.f32 [14]
16 Ops.MUL dtypes.f32 [7, 15]
17 Ops.REDUCE dtypes.f32 [16, 6] (Ops.ADD, 0)
18 Ops.CONST dtypes.weakint [] 1
19 Ops.PARAM dtypes.f32 [18] ParamArg(slot=3, dtype=dtypes.f32)
20 Ops.CONST dtypes.weakint [] 0
21 Ops.INDEX dtypes.f32 [19, 20]
22 Ops.ADD dtypes.f32 [17, 21]
23 Ops.STORE dtypes.void [4, 22]
24 Ops.END dtypes.void [23, 3]
25 Ops.SINK dtypes.void [24] KernelInfo()
26 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=241, dtype=dtypes.f32, device="CPU")
27 Ops.PARAM dtypes.f32 [8] ParamArg(slot=1, dtype=dtypes.f32)
28 Ops.MUL dtypes.weakint [6, 0]
29 Ops.ADD dtypes.weakint [28, 3]
30 Ops.INDEX dtypes.f32 [27, 29]
31 Ops.MUL dtypes.f32 [30, 13]
32 Ops.EXP2 dtypes.f32 [31]
33 Ops.REDUCE dtypes.f32 [32, 6] (Ops.ADD, 0)
34 Ops.STORE dtypes.void [4, 33]
35 Ops.END dtypes.void [34, 3]
36 Ops.SINK dtypes.void [35] KernelInfo()
37 Ops.EXTERN dtypes.f32 [8] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
38 Ops.CALL dtypes.void [36, 26, 37] CallInfo()
39 Ops.AFTER dtypes.f32 [26, 38]
40 Ops.ALLOC dtypes.f32 [18] ParamArg(slot=242, dtype=dtypes.f32, device="CPU")
41 Ops.PARAM dtypes.f32 [18] ParamArg(slot=0, dtype=dtypes.f32)
42 Ops.INDEX dtypes.f32 [41, 20]
43 Ops.REDUCE dtypes.f32 [32, 6, 3] (Ops.MAX, 0)
44 Ops.STORE dtypes.void [42, 43]
45 Ops.SINK dtypes.void [44] KernelInfo()
46 Ops.CALL dtypes.void [45, 40, 37] CallInfo()
47 Ops.AFTER dtypes.f32 [40, 46]
48 Ops.CALL dtypes.void [25, 1, 39, 37, 47] CallInfo()
49 Ops.AFTER dtypes.f32 [1, 48]
50 Ops.SINK dtypes.void [49]

