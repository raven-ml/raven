# tolk D41 golden=9d40ce2922749ba526356d9f59936126
0 Ops.PROGRAM dtypes.void [] ProgramInfo(globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", arch="x86_64,x86-64-v3"))
1 Ops.CONST dtypes.weakint [] 256
2 Ops.ALLOC dtypes.i8 [1] ParamArg(slot=-1, dtype=dtypes.i8, device="CPU:1")
3 Ops.CONST dtypes.weakint [] 0
4 Ops.CONST dtypes.weakint [] 64
5 Ops.SHRINK dtypes.i8 [2, 3, 4]
6 Ops.BITCAST dtypes.f32 [5] dtypes.f32
7 Ops.CONST dtypes.weakint [] 16
8 Ops.PARAM dtypes.f32 [7] ParamArg(slot=0, dtype=dtypes.f32, device="CPU:1")
9 Ops.CALL dtypes.void [0, 6, 8] CallInfo()
10 Ops.EXTERN dtypes.f32 [7] ParamArg(slot=2, dtype=dtypes.f32, device="CPU:1")
11 Ops.CALL dtypes.void [0, 10, 6] CallInfo()
12 Ops.ALLOC dtypes.i8 [1] ParamArg(slot=-2, dtype=dtypes.i8, device="CPU:2")
13 Ops.SHRINK dtypes.i8 [12, 3, 4]
14 Ops.BITCAST dtypes.f32 [13] dtypes.f32
15 Ops.PARAM dtypes.f32 [7] ParamArg(slot=1, dtype=dtypes.f32, device="CPU:2")
16 Ops.CALL dtypes.void [0, 14, 15] CallInfo()
17 Ops.PARAM dtypes.f32 [7] ParamArg(slot=0, dtype=dtypes.f32)
18 Ops.PARAM dtypes.f32 [7] ParamArg(slot=1, dtype=dtypes.f32)
19 Ops.STORE dtypes.void [17, 18]
20 Ops.CALL dtypes.void [19, 6, 14] CallInfo()
21 Ops.EXTERN dtypes.f32 [7] ParamArg(slot=3, dtype=dtypes.f32, device="CPU:2")
22 Ops.CALL dtypes.void [0, 21, 14] CallInfo()
23 Ops.EXTERN dtypes.f32 [7] ParamArg(slot=4, dtype=dtypes.f32, device="CPU:1")
24 Ops.CALL dtypes.void [0, 23, 6] CallInfo()
25 Ops.LINEAR dtypes.void [9, 11, 16, 20, 22, 24]

