# tolk D24 golden=f2a8f4f6ec41bce42ab5e35f10a4adf6
0 Ops.CONST dtypes.weakint [] 32
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 2)
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.CONST dtypes.weakfloat [] 0.0
6 Ops.CONST dtypes.weakint [] 32768
7 Ops.PARAM dtypes.f32 [6] ParamArg(slot=1, dtype=dtypes.f32)
8 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 1)
9 Ops.MUL dtypes.weakint [8, 0]
10 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
11 Ops.ADD dtypes.weakint [9, 10]
12 Ops.CONST dtypes.weakint [] 1024
13 Ops.MUL dtypes.weakint [3, 12]
14 Ops.ADD dtypes.weakint [11, 13]
15 Ops.INDEX dtypes.f32 [7, 14]
16 Ops.REDUCE dtypes.f32 [15, 10] (Ops.ADD, 0)
17 Ops.CMPLT dtypes.bool [5, 16]
18 Ops.WHERE dtypes.f32 [17, 16, 5]
19 Ops.REDUCE dtypes.f32 [18, 8] (Ops.ADD, 0)
20 Ops.STORE dtypes.void [4, 19]
21 Ops.END dtypes.void [20, 3]
22 Ops.SINK dtypes.void [21] KernelInfo()
23 Ops.EXTERN dtypes.f32 [6] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
24 Ops.CALL dtypes.void [22, 1, 23] CallInfo()
25 Ops.AFTER dtypes.f32 [1, 24]
26 Ops.SINK dtypes.void [25]

