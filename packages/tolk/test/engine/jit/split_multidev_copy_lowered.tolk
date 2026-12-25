# tolk D41 golden=1f23ee831689a142de033c548893b046
0 Ops.PROGRAM dtypes.void [] ProgramInfo(globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64-v3"))
1 Ops.CONST dtypes.weakint [] 512
2 Ops.ALLOC dtypes.i8 [1] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU:1")
3 Ops.CONST dtypes.weakint [] 0
4 Ops.CONST dtypes.weakint [] 64
5 Ops.SHRINK dtypes.i8 [2, 3, 4]
6 Ops.BITCAST dtypes.f32 [5] dtypes.f32
7 Ops.CONST dtypes.weakint [] 16
8 Ops.PARAM dtypes.f32 [7] ParamArg(slot=0, dtype=dtypes.f32, device="CPU:1")
9 Ops.CALL dtypes.void [0, 6, 8] CallInfo()
10 Ops.CONST dtypes.weakint [] 256
11 Ops.SHRINK dtypes.i8 [2, 10, 4]
12 Ops.BITCAST dtypes.f32 [11] dtypes.f32
13 Ops.CALL dtypes.void [0, 12, 6] CallInfo()
14 Ops.PARAM dtypes.f32 [7] ParamArg(slot=0, dtype=dtypes.f32)
15 Ops.PARAM dtypes.f32 [7] ParamArg(slot=1, dtype=dtypes.f32)
16 Ops.STORE dtypes.void [14, 15]
17 Ops.ALLOC dtypes.i8 [10] ParamArg(slot=-2, dtype=dtypes.i8, device="CPU")
18 Ops.SHRINK dtypes.i8 [17, 3, 4]
19 Ops.BITCAST dtypes.f32 [18] dtypes.f32
20 Ops.CALL dtypes.void [16, 19, 12] CallInfo()
21 Ops.EXTERN dtypes.f32 [7] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
22 Ops.CALL dtypes.void [0, 21, 19] CallInfo()
23 Ops.LINEAR dtypes.void [9, 13, 20, 22]

