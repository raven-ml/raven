# tolk D137 golden=f1188f5eb1fce5186cf0f273f21c001f
0 Ops.CONST dtypes.weakint [] 16
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.STACK dtypes.void []
3 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
4 Ops.CONST dtypes.weakint [] 4
5 Ops.RANGE dtypes.weakint [4] (AxisType.WEAK, 0)
6 Ops.MUL dtypes.weakint [5, 4]
7 Ops.RANGE dtypes.weakint [4] (AxisType.WEAK, 1)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [3, 8]
10 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
11 Ops.INDEX dtypes.f32 [10, 8]
12 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
13 Ops.INDEX dtypes.f32 [12, 8]
14 Ops.MUL dtypes.f32 [11, 13]
15 Ops.STORE dtypes.void [9, 14]
16 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
17 Ops.INDEX dtypes.f32 [16, 8]
18 Ops.MUL dtypes.f32 [14, 14]
19 Ops.PARAM dtypes.f32 [0] ParamArg(slot=4, dtype=dtypes.f32)
20 Ops.INDEX dtypes.f32 [19, 8]
21 Ops.ADD dtypes.f32 [18, 20]
22 Ops.STORE dtypes.void [17, 21]
23 Ops.AFTER dtypes.void [2, 15, 22]
24 Ops.END dtypes.void [23, 5, 7]
25 Ops.SINK dtypes.void [24] KernelInfo()
26 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
27 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
28 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
29 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
30 Ops.CONST dtypes.weakfloat [] -1.0
31 Ops.MUL dtypes.f32 [13, 30]
32 Ops.ADD dtypes.f32 [11, 31]
33 Ops.STORE dtypes.void [9, 32]
34 Ops.END dtypes.void [33, 5, 7]
35 Ops.SINK dtypes.void [34] KernelInfo()
36 Ops.CALL dtypes.void [35, 29, 26, 27] CallInfo()
37 Ops.AFTER dtypes.f32 [29, 36]
38 Ops.CALL dtypes.void [25, 1, 26, 27, 28, 37] CallInfo()
39 Ops.AFTER dtypes.f32 [1, 38]
40 Ops.AFTER dtypes.f32 [28, 38]
41 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=5, dtype=dtypes.f32, device="CPU")
42 Ops.MUL dtypes.f32 [32, 32]
43 Ops.ADD dtypes.f32 [42, 17]
44 Ops.STORE dtypes.void [9, 43]
45 Ops.END dtypes.void [44, 5, 7]
46 Ops.SINK dtypes.void [45] KernelInfo()
47 Ops.CALL dtypes.void [46, 41, 26, 27, 39] CallInfo()
48 Ops.AFTER dtypes.f32 [41, 47]
49 Ops.SINK dtypes.void [39, 37, 40, 48]

