# tolk D24 golden=4d577ec57673da4b3cbd03fddc20d537
0 Ops.CONST dtypes.weakint [] 24
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 3
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 1)
5 Ops.CONST dtypes.weakint [] 4
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 2)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.CONST dtypes.weakint [] 2
10 Ops.RANGE dtypes.weakint [9] (AxisType.WEAK, 0)
11 Ops.CONST dtypes.weakint [] 12
12 Ops.MUL dtypes.weakint [10, 11]
13 Ops.ADD dtypes.weakint [8, 12]
14 Ops.INDEX dtypes.f32 [2, 13]
15 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
16 Ops.INDEX dtypes.f32 [15, 13]
17 Ops.PARAM dtypes.f32 [3] ParamArg(slot=2, dtype=dtypes.f32)
18 Ops.INDEX dtypes.f32 [17, 4]
19 Ops.ADD dtypes.f32 [16, 18]
20 Ops.STORE dtypes.void [14, 19]
21 Ops.END dtypes.void [20, 10, 4, 7]
22 Ops.SINK dtypes.void [21] KernelInfo()
23 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
24 Ops.ALLOC dtypes.f32 [3] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
25 Ops.PARAM dtypes.f32 [3] ParamArg(slot=0, dtype=dtypes.f32)
26 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 2)
27 Ops.INDEX dtypes.f32 [25, 26]
28 Ops.MUL dtypes.weakint [26, 5]
29 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 1)
30 Ops.ADD dtypes.weakint [28, 29]
31 Ops.ADD dtypes.weakint [30, 12]
32 Ops.INDEX dtypes.f32 [15, 31]
33 Ops.REDUCE dtypes.f32 [32, 10, 29] (Ops.ADD, 0)
34 Ops.CONST dtypes.weakfloat [] 0.125
35 Ops.MUL dtypes.f32 [33, 34]
36 Ops.CONST dtypes.weakfloat [] -1.0
37 Ops.MUL dtypes.f32 [35, 36]
38 Ops.STORE dtypes.void [27, 37]
39 Ops.END dtypes.void [38, 26]
40 Ops.SINK dtypes.void [39] KernelInfo()
41 Ops.CALL dtypes.void [40, 24, 23] CallInfo()
42 Ops.AFTER dtypes.f32 [24, 41]
43 Ops.CALL dtypes.void [22, 1, 23, 42] CallInfo()
44 Ops.AFTER dtypes.f32 [1, 43]
45 Ops.SINK dtypes.void [44]

