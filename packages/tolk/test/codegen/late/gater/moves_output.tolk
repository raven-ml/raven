# tolk D650 golden=428f00a39ec599c1c5cff25b68000c7e
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.STACK dtypes.void []
3 Ops.PARAM dtypes.weakint [2] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(0, 7), name="j", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.weakint [2] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(0, 63), name="i", addrspace=AddrSpace.ALU)
5 Ops.INDEX dtypes.f32 [1, 3, 4]
6 Ops.CONST dtypes.weakfloat [] 0.0
7 Ops.CAST dtypes.f32 [6] dtypes.f32
8 Ops.PARAM dtypes.bool [2] ParamArg(slot=-1, dtype=dtypes.bool, vmin_vmax=(False, True), name="g", addrspace=AddrSpace.ALU)
9 Ops.LOAD dtypes.f32 [5, 7, 8]
10 Ops.CONST dtypes.weakfloat [] 1.0
11 Ops.CAST dtypes.f32 [10] dtypes.f32
12 Ops.STORE dtypes.void [5, 11, 8]
13 Ops.PARAM dtypes.bool [2] ParamArg(slot=-1, dtype=dtypes.bool, vmin_vmax=(False, True), name="h", addrspace=AddrSpace.ALU)
14 Ops.CONST dtypes.bool [] Invalid
15 Ops.WHERE dtypes.weakint [13, 4, 14]
16 Ops.INDEX dtypes.f32 [1, 3, 15]
17 Ops.LOAD dtypes.f32 [16, 7, 8]
18 Ops.WHERE dtypes.weakint [8, 4, 14]
19 Ops.INDEX dtypes.f32 [1, 3, 18]
20 Ops.LOAD dtypes.f32 [19]
21 Ops.INDEX dtypes.f32 [1, 3, 4, 3]
22 Ops.LOAD dtypes.f32 [21, 7, 8]
23 Ops.INDEX dtypes.f32 [1, 4]
24 Ops.LOAD dtypes.f32 [23, 7, 8]
25 Ops.PARAM dtypes.f32 [2] ParamArg(slot=-1, dtype=dtypes.f32, vmin_vmax=(-1.0, 1.0), name="x", addrspace=AddrSpace.ALU)
26 Ops.STORE dtypes.void [23, 25, 8]
27 Ops.CONST dtypes.weakint [] 4
28 Ops.SHRINK dtypes.f32 [1, 4, 27]
29 Ops.STACK dtypes.f32 [7, 7, 7, 7]
30 Ops.LOAD dtypes.f32 [28, 29, 8]
31 Ops.EXPAND dtypes.f32 [25, 27]
32 Ops.STORE dtypes.void [28, 31, 8]
33 Ops.CONST dtypes.weakint [] 32
34 Ops.CMPLT dtypes.bool [4, 33]
35 Ops.LOAD dtypes.f32 [23, 7, 34]
36 Ops.INDEX dtypes.f32 [1, 3]
37 Ops.STORE dtypes.void [36, 11]
38 Ops.AFTER dtypes.weakint [4, 37]
39 Ops.INDEX dtypes.f32 [1, 38]
40 Ops.LOAD dtypes.f32 [39, 7, 8]
41 Ops.AND dtypes.bool [13, 8]
42 Ops.LOAD dtypes.f32 [23, 7, 41]
43 Ops.LOAD dtypes.f32 [39, 7, 41]
44 Ops.CONST dtypes.weakint [] 2
45 Ops.MUL dtypes.weakint [4, 44]
46 Ops.CONST dtypes.weakint [] 1
47 Ops.ADD dtypes.weakint [45, 46]
48 Ops.INDEX dtypes.f32 [1, 47]
49 Ops.LOAD dtypes.f32 [48, 7, 8]
50 Ops.PARAM dtypes.f16 [0] ParamArg(slot=1, dtype=dtypes.f16)
51 Ops.INDEX dtypes.f16 [50, 4]
52 Ops.CAST dtypes.f16 [6] dtypes.f16
53 Ops.LOAD dtypes.f16 [51, 52, 8]
54 Ops.INDEX dtypes.f32 [1, 18]
55 Ops.LOAD dtypes.f32 [54, 7, 8]
56 Ops.LOAD dtypes.f32 [23]
57 Ops.WHERE dtypes.f32 [8, 25, 14]
58 Ops.STORE dtypes.void [23, 57]
59 Ops.WHERE dtypes.f32 [8, 24, 14]
60 Ops.CONST dtypes.weakfloat [] 2.5
61 Ops.CAST dtypes.f32 [60] dtypes.f32
62 Ops.LOAD dtypes.f32 [23, 61, 8]
63 Ops.LOAD dtypes.f32 [23, 25, 8]
64 Ops.CAST dtypes.f64 [24] dtypes.f64
65 Ops.CAST dtypes.f64 [25] dtypes.f64
66 Ops.WHERE dtypes.f64 [8, 64, 65]
67 Ops.PARAM dtypes.f64 [2] ParamArg(slot=-1, dtype=dtypes.f64, vmin_vmax=(-1.0, 1.0), name="y", addrspace=AddrSpace.ALU)
68 Ops.CAST dtypes.f32 [67] dtypes.f32
69 Ops.LOAD dtypes.f32 [23, 68, 8]
70 Ops.CAST dtypes.f64 [69] dtypes.f64
71 Ops.WHERE dtypes.f64 [8, 64, 67]
72 Ops.CONST dtypes.weakfloat [] -0.5
73 Ops.CAST dtypes.f64 [72] dtypes.f64
74 Ops.WHERE dtypes.f64 [8, 64, 73]
75 Ops.WHERE dtypes.f64 [8, 64, 72]
76 Ops.CAST dtypes.f32 [53] dtypes.f32
77 Ops.WHERE dtypes.f32 [8, 76, 25]
78 Ops.CONST dtypes.bool [] False
79 Ops.CMPEQ dtypes.bool [8, 78]
80 Ops.LOAD dtypes.f32 [23, 7, 79]
81 Ops.WHERE dtypes.f32 [8, 25, 80]
82 Ops.WHERE dtypes.f32 [79, 80, 14]
83 Ops.WHERE dtypes.f32 [13, 24, 25]
84 Ops.WHERE dtypes.f32 [8, 56, 25]
85 Ops.CMPEQ dtypes.bool [13, 78]
86 Ops.LOAD dtypes.f32 [23, 7, 85]
87 Ops.WHERE dtypes.f32 [8, 25, 86]
88 Ops.SINK dtypes.void [9, 12, 17, 20, 22, 24, 26, 30, 32, 35, 40, 42, 43, 49, 53, 55, 56, 58, 59, 62, 62, 63, 66, 69, 70, 71, 74, 75, 77, 81, 82, 83, 84, 87, 63, 81]

