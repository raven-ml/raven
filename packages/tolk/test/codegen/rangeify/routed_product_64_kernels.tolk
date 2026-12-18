# tolk D163 golden=bcc1dc565428c2de783584b57eed870a
0 Ops.CONST dtypes.weakint [] 256
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 128
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 2)
5 Ops.CONST dtypes.weakint [] 2
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 3)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [2, 8]
10 Ops.PARAM dtypes.i32 [3] ParamArg(slot=1, dtype=dtypes.i32)
11 Ops.INDEX dtypes.i32 [10, 4]
12 Ops.CONST dtypes.weakint [] 0
13 Ops.CMPLT dtypes.bool [11, 12]
14 Ops.ADD dtypes.i32 [11, 5]
15 Ops.WHERE dtypes.i32 [13, 14, 11]
16 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 0)
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.CMPEQ dtypes.bool [15, 17]
19 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
20 Ops.CONST dtypes.weakint [] 64
21 Ops.MUL dtypes.weakint [7, 20]
22 Ops.RANGE dtypes.weakint [20] (AxisType.WEAK, 1)
23 Ops.ADD dtypes.weakint [21, 22]
24 Ops.MUL dtypes.weakint [16, 3]
25 Ops.ADD dtypes.weakint [23, 24]
26 Ops.INDEX dtypes.f32 [19, 25]
27 Ops.CONST dtypes.weakfloat [] 0.0
28 Ops.WHERE dtypes.f32 [18, 26, 27]
29 Ops.REDUCE dtypes.f32 [28, 16] (Ops.ADD, 0)
30 Ops.CONST dtypes.weakint [] 8192
31 Ops.PARAM dtypes.f32 [30] ParamArg(slot=3, dtype=dtypes.f32)
32 Ops.MUL dtypes.weakint [4, 20]
33 Ops.ADD dtypes.weakint [32, 22]
34 Ops.INDEX dtypes.f32 [31, 33]
35 Ops.MUL dtypes.f32 [29, 34]
36 Ops.REDUCE dtypes.f32 [35, 22] (Ops.ADD, 0)
37 Ops.STORE dtypes.void [9, 36]
38 Ops.END dtypes.void [37, 4, 7]
39 Ops.SINK dtypes.void [38] KernelInfo()
40 Ops.EXTERN dtypes.i32 [3] ParamArg(slot=1, dtype=dtypes.i32, device="CPU")
41 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=223, dtype=dtypes.f32, device="CPU")
42 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 1)
43 Ops.MUL dtypes.weakint [42, 20]
44 Ops.RANGE dtypes.weakint [20] (AxisType.WEAK, 2)
45 Ops.ADD dtypes.weakint [43, 44]
46 Ops.ADD dtypes.weakint [45, 24]
47 Ops.INDEX dtypes.f32 [2, 46]
48 Ops.PARAM dtypes.u8 [0] ParamArg(slot=1, dtype=dtypes.u8)
49 Ops.INDEX dtypes.u8 [48, 46]
50 Ops.CAST dtypes.f32 [49] dtypes.f32
51 Ops.CONST dtypes.weakfloat [] -8.0
52 Ops.ADD dtypes.f32 [50, 51]
53 Ops.CONST dtypes.weakint [] 4
54 Ops.PARAM dtypes.f32 [53] ParamArg(slot=2, dtype=dtypes.f32)
55 Ops.MUL dtypes.weakint [16, 5]
56 Ops.ADD dtypes.weakint [55, 42]
57 Ops.INDEX dtypes.f32 [54, 56]
58 Ops.MUL dtypes.f32 [52, 57]
59 Ops.STORE dtypes.void [47, 58]
60 Ops.END dtypes.void [59, 16, 42, 44]
61 Ops.SINK dtypes.void [60] KernelInfo()
62 Ops.EXTERN dtypes.u8 [0] ParamArg(slot=2, dtype=dtypes.u8, device="CPU")
63 Ops.EXTERN dtypes.f32 [53] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
64 Ops.CALL dtypes.void [61, 41, 62, 63] CallInfo()
65 Ops.AFTER dtypes.f32 [41, 64]
66 Ops.EXTERN dtypes.f32 [30] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
67 Ops.CALL dtypes.void [39, 1, 40, 65, 66] CallInfo()
68 Ops.AFTER dtypes.f32 [1, 67]
69 Ops.SINK dtypes.void [68]

