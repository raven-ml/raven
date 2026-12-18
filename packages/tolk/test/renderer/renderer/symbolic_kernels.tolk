# tolk D80 golden=8f3528afa1633ac87d4cf934a2bcc185
0 Ops.CONST dtypes.weakint [] 256
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
3 Ops.STACK dtypes.void []
4 Ops.PARAM dtypes.i32 [3] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 256), name="block_lo", addrspace=AddrSpace.ALU)
5 Ops.PARAM dtypes.i32 [3] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 256), name="block_hi", addrspace=AddrSpace.ALU)
6 Ops.SUB dtypes.i32 [5, 4]
7 Ops.CONST dtypes.weakfloat [] 1.0
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.RANGE dtypes.i32 [6] (AxisType.WEAK, 0)
10 Ops.ADD dtypes.i32 [4, 9]
11 Ops.INDEX dtypes.f32 [2, 10]
12 Ops.LOAD dtypes.f32 [11]
13 Ops.INDEX dtypes.f32 [1, 10]
14 Ops.ADD dtypes.f32 [12, 8]
15 Ops.STORE dtypes.void [13, 14]
16 Ops.END dtypes.void [15, 9]
17 Ops.PARAM dtypes.i32 [3] ParamArg(slot=1, dtype=dtypes.i32, vmin_vmax=(1, 64), addrspace=AddrSpace.ALU)
18 Ops.CONST dtypes.weakint [] 2
19 Ops.SHL dtypes.i32 [17, 18]
20 Ops.SINK dtypes.void [16] KernelInfo(name="E_(p1*4)", optimized=True, split=(%19, 3, 4))
21 Ops.LINEAR dtypes.void [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20]
22 Ops.CONST dtypes.weakint [] 4
23 Ops.PARAM dtypes.f32 [22] ParamArg(slot=0, dtype=dtypes.f32)
24 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
25 Ops.PARAM dtypes.i32 [3] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(1, 64), addrspace=AddrSpace.ALU)
26 Ops.PARAM dtypes.i32 [3] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_lo", addrspace=AddrSpace.ALU)
27 Ops.PARAM dtypes.i32 [3] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_hi", addrspace=AddrSpace.ALU)
28 Ops.CONST dtypes.weakint [] 1
29 Ops.BUFFER dtypes.f32 [28] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
30 Ops.SUB dtypes.i32 [27, 26]
31 Ops.CONST dtypes.weakint [] 0
32 Ops.CAST dtypes.i32 [31] dtypes.i32
33 Ops.CONST dtypes.weakfloat [] 0.0
34 Ops.CAST dtypes.f32 [33] dtypes.f32
35 Ops.CAST dtypes.i32 [18] dtypes.i32
36 Ops.RANGE dtypes.i32 [30] (AxisType.WEAK, 1)
37 Ops.ADD dtypes.i32 [26, 36]
38 Ops.AFTER dtypes.f32 [29, 37]
39 Ops.INDEX dtypes.f32 [38, 32]
40 Ops.AFTER dtypes.i32 [25, 36]
41 Ops.STORE dtypes.void [39, 34]
42 Ops.RANGE dtypes.i32 [40] (AxisType.WEAK, 0)
43 Ops.AFTER dtypes.f32 [29, 41, 42]
44 Ops.INDEX dtypes.f32 [43, 32]
45 Ops.LOAD dtypes.f32 [44]
46 Ops.SHL dtypes.i32 [42, 35]
47 Ops.ADD dtypes.i32 [46, 37]
48 Ops.INDEX dtypes.f32 [24, 47]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.ADD dtypes.f32 [45, 49]
51 Ops.STORE dtypes.void [44, 50]
52 Ops.END dtypes.void [51, 42]
53 Ops.AFTER dtypes.f32 [29, 52]
54 Ops.INDEX dtypes.f32 [53, 32]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.INDEX dtypes.f32 [23, 37]
57 Ops.STORE dtypes.void [56, 55]
58 Ops.END dtypes.void [57, 36]
59 Ops.SINK dtypes.void [58] KernelInfo(name="r_4_p2", optimized=True, split=(4, 3, 4))
60 Ops.LINEAR dtypes.void [22, 23, 0, 24, 3, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 18, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59]
61 Ops.CONST dtypes.weakint [] 16384
62 Ops.PARAM dtypes.f32 [61] ParamArg(slot=1, dtype=dtypes.f32)
63 Ops.BUFFER dtypes.f32 [22] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
64 Ops.SPECIAL dtypes.i32 [35] "gidx0"
65 Ops.CONST dtypes.weakint [] 7
66 Ops.CAST dtypes.i32 [65] dtypes.i32
67 Ops.SHL dtypes.i32 [64, 66]
68 Ops.CONST dtypes.weakint [] 32
69 Ops.CAST dtypes.i32 [68] dtypes.i32
70 Ops.SPECIAL dtypes.i32 [69] "lidx0"
71 Ops.SHL dtypes.i32 [70, 35]
72 Ops.ADD dtypes.i32 [67, 71]
73 Ops.CAST dtypes.i32 [22] dtypes.i32
74 Ops.AFTER dtypes.f32 [63, 64, 70]
75 Ops.INDEX dtypes.f32 [74, 32]
76 Ops.CAST dtypes.i32 [28] dtypes.i32
77 Ops.INDEX dtypes.f32 [74, 76]
78 Ops.INDEX dtypes.f32 [74, 35]
79 Ops.CONST dtypes.weakint [] 3
80 Ops.CAST dtypes.i32 [79] dtypes.i32
81 Ops.INDEX dtypes.f32 [74, 80]
82 Ops.CONST dtypes.weakint [] 8
83 Ops.CAST dtypes.i32 [82] dtypes.i32
84 Ops.STORE dtypes.void [75, 34]
85 Ops.STORE dtypes.void [77, 34]
86 Ops.STORE dtypes.void [78, 34]
87 Ops.STORE dtypes.void [81, 34]
88 Ops.RANGE dtypes.i32 [25] (AxisType.WEAK, 0)
89 Ops.AFTER dtypes.f32 [63, 84, 85, 86, 87, 88]
90 Ops.INDEX dtypes.f32 [89, 32]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.SHL dtypes.i32 [88, 83]
93 Ops.ADD dtypes.i32 [72, 92]
94 Ops.SHRINK dtypes.f32 [62, 93, 73]
95 Ops.LOAD dtypes.f32 [94]
96 Ops.INDEX dtypes.f32 [89, 76]
97 Ops.LOAD dtypes.f32 [96]
98 Ops.INDEX dtypes.f32 [89, 35]
99 Ops.LOAD dtypes.f32 [98]
100 Ops.INDEX dtypes.f32 [89, 80]
101 Ops.LOAD dtypes.f32 [100]
102 Ops.INDEX dtypes.f32 [95, 32]
103 Ops.ADD dtypes.f32 [91, 102]
104 Ops.INDEX dtypes.f32 [95, 76]
105 Ops.ADD dtypes.f32 [97, 104]
106 Ops.INDEX dtypes.f32 [95, 35]
107 Ops.ADD dtypes.f32 [99, 106]
108 Ops.INDEX dtypes.f32 [95, 80]
109 Ops.ADD dtypes.f32 [101, 108]
110 Ops.STORE dtypes.void [90, 103]
111 Ops.STORE dtypes.void [96, 105]
112 Ops.STORE dtypes.void [98, 107]
113 Ops.STORE dtypes.void [100, 109]
114 Ops.AFTER dtypes.void [3, 110, 111, 112, 113]
115 Ops.END dtypes.void [114, 88]
116 Ops.AFTER dtypes.f32 [63, 115]
117 Ops.INDEX dtypes.f32 [116, 32]
118 Ops.LOAD dtypes.f32 [117]
119 Ops.INDEX dtypes.f32 [116, 76]
120 Ops.LOAD dtypes.f32 [119]
121 Ops.INDEX dtypes.f32 [116, 35]
122 Ops.LOAD dtypes.f32 [121]
123 Ops.INDEX dtypes.f32 [116, 80]
124 Ops.LOAD dtypes.f32 [123]
125 Ops.SHRINK dtypes.f32 [1, 72, 73]
126 Ops.STACK dtypes.f32 [118, 120, 122, 124]
127 Ops.STORE dtypes.void [125, 126]
128 Ops.AFTER dtypes.void [3, 127]
129 Ops.SINK dtypes.void [128] KernelInfo(name="r_2_32_4_p2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), optimized=True)
130 Ops.LINEAR dtypes.void [0, 1, 61, 62, 3, 25, 22, 63, 18, 35, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 31, 32, 75, 33, 34, 28, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129]
131 Ops.SINK dtypes.void [21, 60, 130]
