# tolk D749 golden=e71804876907970c2734cc36827ec98a
0 Ops.CONST dtypes.weakint [] 10
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.STACK dtypes.void []
4 Ops.PARAM dtypes.weakint [3] ParamArg(slot=1, dtype=dtypes.weakint, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
5 Ops.RANGE dtypes.weakint [4] (AxisType.WEAK, 0)
6 Ops.INDEX dtypes.f32 [2, 5]
7 Ops.PARAM dtypes.weakint [3] ParamArg(slot=2, dtype=dtypes.weakint, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
8 Ops.CONST dtypes.weakint [] 2
9 Ops.ADD dtypes.weakint [7, 8]
10 Ops.CONST dtypes.weakint [] 1
11 Ops.ADD dtypes.weakint [7, 10]
12 Ops.ADD dtypes.weakint [5, 8]
13 Ops.MUL dtypes.weakint [11, 12]
14 Ops.ADD dtypes.weakint [7, 13]
15 Ops.ADD dtypes.weakint [14, 10]
16 Ops.MOD dtypes.weakint [15, 9]
17 Ops.MUL dtypes.weakint [9, 16]
18 Ops.DIV dtypes.weakint [15, 9]
19 Ops.ADD dtypes.weakint [17, 18]
20 Ops.CMPLT dtypes.bool [19, 11]
21 Ops.CONST dtypes.bool [] False
22 Ops.CMPEQ dtypes.bool [20, 21]
23 Ops.MUL dtypes.weakint [11, 9]
24 Ops.ADD dtypes.weakint [7, 23]
25 Ops.ADD dtypes.weakint [24, 10]
26 Ops.CMPLT dtypes.bool [19, 25]
27 Ops.AND dtypes.bool [22, 26]
28 Ops.CMPEQ dtypes.bool [27, 21]
29 Ops.CONST dtypes.weakint [] -1
30 Ops.MUL dtypes.weakint [7, 29]
31 Ops.ADD dtypes.weakint [19, 30]
32 Ops.ADD dtypes.weakint [31, 29]
33 Ops.MOD dtypes.weakint [32, 11]
34 Ops.CMPLT dtypes.bool [33, 10]
35 Ops.CMPEQ dtypes.bool [34, 21]
36 Ops.OR dtypes.bool [35, 27]
37 Ops.AND dtypes.bool [27, 36]
38 Ops.OR dtypes.bool [28, 37]
39 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
40 Ops.INDEX dtypes.f32 [39, 5]
41 Ops.DIV dtypes.weakint [32, 11]
42 Ops.CONST dtypes.weakint [] 0
43 Ops.CMPLT dtypes.bool [41, 42]
44 Ops.CMPEQ dtypes.bool [43, 21]
45 Ops.CMPLT dtypes.bool [41, 7]
46 Ops.AND dtypes.bool [44, 45]
47 Ops.AND dtypes.bool [34, 46]
48 Ops.AND dtypes.bool [27, 47]
49 Ops.AND dtypes.bool [27, 46]
50 Ops.CONST dtypes.bool [] Invalid
51 Ops.WHERE dtypes.weakint [49, 41, 50]
52 Ops.INDEX dtypes.f32 [39, 51]
53 Ops.CONST dtypes.weakfloat [] 0.0
54 Ops.WHERE dtypes.f32 [48, 52, 53]
55 Ops.ADD dtypes.f32 [40, 54]
56 Ops.WHERE dtypes.f32 [38, 55, 50]
57 Ops.STORE dtypes.void [6, 56]
58 Ops.END dtypes.void [57, 5]
59 Ops.SINK dtypes.void [58] KernelInfo()
60 Ops.EXTERN dtypes.weakint [3] ParamArg(slot=1, dtype=dtypes.weakint, vmin_vmax=(1, 10), addrspace=AddrSpace.ALU)
61 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
62 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
63 Ops.INDEX dtypes.f32 [62, 5]
64 Ops.CONST dtypes.weakfloat [] 1.0
65 Ops.ADD dtypes.f32 [63, 64]
66 Ops.STORE dtypes.void [6, 65]
67 Ops.END dtypes.void [66, 5]
68 Ops.SINK dtypes.void [67] KernelInfo()
69 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
70 Ops.CALL dtypes.void [68, 61, 60, 69] CallInfo()
71 Ops.AFTER dtypes.f32 [61, 70]
72 Ops.CALL dtypes.void [59, 1, 60, 60, 71] CallInfo()
73 Ops.AFTER dtypes.f32 [1, 72]
74 Ops.SINK dtypes.void [73]

