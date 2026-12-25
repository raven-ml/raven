# tolk D41 golden=af73c0025d7d5a66ef43e603d5f8f93c
0 Ops.PROGRAM dtypes.void [] ProgramInfo(globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64-v3"))
1 Ops.CONST dtypes.weakint [] 512
2 Ops.ALLOC dtypes.i8 [1] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU:1")
3 Ops.CONST dtypes.weakint [] 0
4 Ops.CONST dtypes.weakint [] 64
5 Ops.SHRINK dtypes.i8 [2, 3, 4]
6 Ops.BITCAST dtypes.f32 [5] dtypes.f32
7 Ops.CONST dtypes.weakint [] 16
8 Ops.EXTERN dtypes.f32 [7] ParamArg(slot=2, dtype=dtypes.f32, device="CPU:1")
9 Ops.CALL dtypes.void [0, 6, 8] CallInfo()
10 Ops.PARAM dtypes.f32 [7] ParamArg(slot=0, dtype=dtypes.f32)
11 Ops.PARAM dtypes.f32 [7] ParamArg(slot=1, dtype=dtypes.f32)
12 Ops.STORE dtypes.void [10, 11]
13 Ops.CONST dtypes.weakint [] 256
14 Ops.SHRINK dtypes.i8 [2, 13, 4]
15 Ops.BITCAST dtypes.f32 [14] dtypes.f32
16 Ops.PARAM dtypes.f32 [7] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
17 Ops.CALL dtypes.void [12, 15, 16] CallInfo()
18 Ops.PROGRAM dtypes.void [] ProgramInfo(globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", arch="x86_64,x86-64-v3"))
19 Ops.EXTERN dtypes.f32 [7] ParamArg(slot=1, dtype=dtypes.f32, device="CPU:1")
20 Ops.CALL dtypes.void [18, 19, 6, 15] CallInfo()
21 Ops.LINEAR dtypes.void [9, 17, 20]

