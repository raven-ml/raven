# tolk D182 golden=2d7b18674520300f909e3126f8093fb3
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 2
3 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 0)
4 Ops.CONST dtypes.weakint [] 8
5 Ops.MUL dtypes.weakint [3, 4]
6 Ops.RANGE dtypes.weakint [4] (AxisType.WEAK, 1)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.INDEX dtypes.f32 [1, 7]
9 Ops.CONST dtypes.weakfloat [] 1.0
10 Ops.CAST dtypes.f32 [9] dtypes.f32
11 Ops.STORE dtypes.void [8, 10]
12 Ops.END dtypes.void [11, 3, 6]
13 Ops.SINK dtypes.void [12] KernelInfo()
14 Ops.CONST dtypes.weakint [] 64
15 Ops.EXTERN dtypes.f32 [14] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
16 Ops.SHRINK dtypes.f32 [15, 0, 0]
17 Ops.CALL dtypes.void [13, 16] CallInfo()
18 Ops.LINEAR dtypes.void [17]

