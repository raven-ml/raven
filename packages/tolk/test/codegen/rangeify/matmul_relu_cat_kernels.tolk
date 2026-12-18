# tolk D24 golden=4d820f358cbe7a3e3122690a8fbaeb5c
0 Ops.CONST dtypes.weakint [] 51712
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 101
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 1)
5 Ops.CONST dtypes.weakint [] 512
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 2)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [2, 8]
10 Ops.CONST dtypes.weakint [] 100
11 Ops.CMPLT dtypes.bool [4, 10]
12 Ops.CONST dtypes.weakint [] 51200
13 Ops.PARAM dtypes.f32 [12] ParamArg(slot=1, dtype=dtypes.f32)
14 Ops.CONST dtypes.bool [] Invalid
15 Ops.WHERE dtypes.weakint [11, 8, 14]
16 Ops.INDEX dtypes.f32 [13, 15]
17 Ops.CONST dtypes.weakfloat [] 0.0
18 Ops.WHERE dtypes.f32 [11, 16, 17]
19 Ops.PARAM dtypes.f32 [5] ParamArg(slot=2, dtype=dtypes.f32)
20 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 0)
21 Ops.INDEX dtypes.f32 [19, 20]
22 Ops.CONST dtypes.weakint [] 262144
23 Ops.PARAM dtypes.f32 [22] ParamArg(slot=3, dtype=dtypes.f32)
24 Ops.MUL dtypes.weakint [20, 5]
25 Ops.ADD dtypes.weakint [24, 7]
26 Ops.INDEX dtypes.f32 [23, 25]
27 Ops.MUL dtypes.f32 [21, 26]
28 Ops.REDUCE dtypes.f32 [27, 20] (Ops.ADD, 0)
29 Ops.CMPLT dtypes.bool [17, 28]
30 Ops.WHERE dtypes.f32 [29, 28, 17]
31 Ops.WHERE dtypes.f32 [11, 17, 30]
32 Ops.ADD dtypes.f32 [18, 31]
33 Ops.STORE dtypes.void [9, 32]
34 Ops.END dtypes.void [33, 4, 7]
35 Ops.SINK dtypes.void [34] KernelInfo()
36 Ops.EXTERN dtypes.f32 [12] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
37 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
38 Ops.EXTERN dtypes.f32 [22] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
39 Ops.CALL dtypes.void [35, 1, 36, 37, 38] CallInfo()
40 Ops.AFTER dtypes.f32 [1, 39]
41 Ops.SINK dtypes.void [40]

