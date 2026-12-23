# tolk D93 golden=3159435108e18c86c0d70ee80a3d88a4
0 Ops.CONST dtypes.weakint [] 1
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 0
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.CONST dtypes.weakint [] 4
6 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 0)
7 Ops.CONST dtypes.weakint [] 3
8 Ops.CMPLT dtypes.bool [6, 7]
9 Ops.CONST dtypes.weakint [] 5
10 Ops.RANGE dtypes.weakint [9] (AxisType.WEAK, 1)
11 Ops.CMPLT dtypes.bool [10, 5]
12 Ops.AND dtypes.bool [8, 11]
13 Ops.CONST dtypes.weakint [] 6
14 Ops.RANGE dtypes.weakint [13] (AxisType.WEAK, 2)
15 Ops.CMPLT dtypes.bool [14, 9]
16 Ops.AND dtypes.bool [12, 15]
17 Ops.CONST dtypes.weakint [] 60
18 Ops.PARAM dtypes.f32 [17] ParamArg(slot=1, dtype=dtypes.f32)
19 Ops.AND dtypes.bool [15, 11]
20 Ops.AND dtypes.bool [19, 8]
21 Ops.MUL dtypes.weakint [10, 9]
22 Ops.ADD dtypes.weakint [21, 14]
23 Ops.CONST dtypes.weakint [] 20
24 Ops.MUL dtypes.weakint [6, 23]
25 Ops.ADD dtypes.weakint [22, 24]
26 Ops.CONST dtypes.bool [] Invalid
27 Ops.WHERE dtypes.weakint [20, 25, 26]
28 Ops.INDEX dtypes.f32 [18, 27]
29 Ops.PARAM dtypes.f32 [17] ParamArg(slot=2, dtype=dtypes.f32)
30 Ops.INDEX dtypes.f32 [29, 27]
31 Ops.ADD dtypes.f32 [28, 30]
32 Ops.CONST dtypes.weakfloat [] 1.0
33 Ops.WHERE dtypes.f32 [16, 31, 32]
34 Ops.REDUCE dtypes.f32 [33, 6, 10, 14] (Ops.ADD, 0)
35 Ops.STORE dtypes.void [4, 34]
36 Ops.SINK dtypes.void [35] KernelInfo()
37 Ops.EXTERN dtypes.f32 [17] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
38 Ops.EXTERN dtypes.f32 [17] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
39 Ops.CALL dtypes.void [36, 1, 37, 38] CallInfo()
40 Ops.AFTER dtypes.f32 [1, 39]
41 Ops.SINK dtypes.void [40]

