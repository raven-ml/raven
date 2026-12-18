# tolk D24 golden=acb1d244b65e65cb3ed67e8298903803
0 Ops.CONST dtypes.weakint [] 20
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 5
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 0)
5 Ops.CONST dtypes.weakint [] 4
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 1)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [2, 8]
10 Ops.CONST dtypes.weakint [] 2
11 Ops.CMPLT dtypes.bool [4, 10]
12 Ops.CONST dtypes.weakint [] 8
13 Ops.PARAM dtypes.f32 [12] ParamArg(slot=1, dtype=dtypes.f32)
14 Ops.CONST dtypes.bool [] Invalid
15 Ops.WHERE dtypes.weakint [11, 8, 14]
16 Ops.INDEX dtypes.f32 [13, 15]
17 Ops.CONST dtypes.weakfloat [] 0.0
18 Ops.WHERE dtypes.f32 [11, 16, 17]
19 Ops.CONST dtypes.weakint [] 12
20 Ops.PARAM dtypes.f32 [19] ParamArg(slot=2, dtype=dtypes.f32)
21 Ops.CONST dtypes.bool [] False
22 Ops.CMPEQ dtypes.bool [11, 21]
23 Ops.CONST dtypes.weakint [] -8
24 Ops.ADD dtypes.weakint [8, 23]
25 Ops.WHERE dtypes.weakint [22, 24, 14]
26 Ops.INDEX dtypes.f32 [20, 25]
27 Ops.WHERE dtypes.f32 [11, 17, 26]
28 Ops.ADD dtypes.f32 [18, 27]
29 Ops.STORE dtypes.void [9, 28]
30 Ops.END dtypes.void [29, 4, 7]
31 Ops.SINK dtypes.void [30] KernelInfo()
32 Ops.EXTERN dtypes.f32 [12] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
33 Ops.EXTERN dtypes.f32 [19] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
34 Ops.CALL dtypes.void [31, 1, 32, 33] CallInfo()
35 Ops.AFTER dtypes.f32 [1, 34]
36 Ops.SINK dtypes.void [35]

