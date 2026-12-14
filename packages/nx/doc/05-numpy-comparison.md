# Nx vs NumPy comparison

This document compares the Nx library (OCaml) with NumPy (Python), highlighting similarities, differences, and providing equivalent code examples.

- [Nx vs NumPy Comparison](#nx-vs-numpy-comparison)
  - [1. Overview](#1-overview)
  - [2. Array Creation](#2-array-creation)
    - [Basic Array Creation](#basic-array-creation)
    - [Advanced Array Creation](#advanced-array-creation)
  - [3. Array Operations](#3-array-operations)
    - [Basic Operations](#basic-operations)
    - [Array Manipulation](#array-manipulation)
    - [Integer Arithmetic and Rounding](#integer-arithmetic-and-rounding)
  - [4. Element Access and Slicing](#4-element-access-and-slicing)
  - [5. Statistical Functions](#5-statistical-functions)
  - [6. Linear Algebra](#6-linear-algebra)
  - [7. Broadcasting](#7-broadcasting)
  - [8. Conditional Operations](#8-conditional-operations)
    - [Masks, Sorting and Grouping](#masks-sorting-and-grouping)
  - [9. Random Number Generation](#9-random-number-generation)
  - [10. Real-World Example: Linear Regression](#10-real-world-example-linear-regression)

## 1. Overview

Nx is a numerical computing library for OCaml, close to NumPy in its names and its broadcasting rules. The two differ in these ways:

- **Arrays are values:** an Nx operation returns a new array and never changes its operands. Where NumPy assigns into an array, Nx's `set` and `scatter` return the updated array. Giving an array up with `donate` lets the operation that reads it write its result into the array's memory.
- **Arrays lie on device sets:** an array made from numbers is a host array, computed by Nx's C kernels. An array may also lie on the devices of a set, and an operation computes where its operands lie.
- **Types fix dtypes:** the operands of an operation share a dtype by their types, and Nx never promotes or casts one implicitly. `cast` converts explicitly. Nx has boolean and bit arrays, and no string arrays.
- **Randomness comes from keys:** every draw is a function of a key, given as `~key` or taken from the enclosing `Rng.with_key` scope. Outside every scope a draw takes the next key of the domain's own, seeded from the system's entropy.
- **Operators live in `Nx.Infix`:** a local open, `Nx.Infix.(a * b + c)`, applies them to arrays inside the parentheses, where integer arithmetic is `Stdlib.( + )`, and `*$`, `+$` take a scalar operand ([nx.mli, Operators](../lib/nx.mli)).
- **Values alone are as accurate as with vectors:** on the CPU, `svdvals` and `eigvalsh` find their values by divide and conquer, as `svd` and `eigh` do, and below order 128 their values have the bits of those calls. NumPy's LAPACK iterates on the bidiagonal (dqds) without vectors, which finds the small singular values of a graded matrix to high relative accuracy; Nx's are accurate relative to the largest value ([nx_cpu.mli](../lib/cpu/nx_cpu.mli)).

If you notice an undocumented difference, please open an issue; it's probably a bug.

## 2. Array creation

### Basic array creation

**Nx:**
```ocaml {.run}
#require "nx"
```

```ocaml {.run}
(* Creating a zeros array *)
let zeros = Nx.zeros Nx.float64 [|3; 3|]

(* Creating a ones array *)
let ones = Nx.ones Nx.float64 [|3; 3|]

(* Creating an array with a specific value *)
let full = Nx.full Nx.float64 [|3; 3|] 5.0

(* Creating a range *)
let range = Nx.arange Nx.int32 0 10 1

(* Creating an identity matrix *)
let identity = Nx.eye Nx.float64 3
```

```output
val zeros : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [3; 3]
  [[0, 0, 0],
   [0, 0, 0],
   [0, 0, 0]]
val ones : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [3; 3]
  [[1, 1, 1],
   [1, 1, 1],
   [1, 1, 1]]
val full : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [3; 3]
  [[5, 5, 5],
   [5, 5, 5],
   [5, 5, 5]]
val range : (int32, Nx.Dtype.int32_elt, Nx.host) Nx.t =
  int32 [10] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
val identity : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [3; 3]
  [[1, 0, 0],
   [0, 1, 0],
   [0, 0, 1]]
```

**NumPy:**
```python
# Creating a zeros array
zeros = np.zeros((3, 3))

# Creating a ones array
ones = np.ones((3, 3))

# Creating an array with a specific value
full = np.full((3, 3), 5.0)

# Creating a range
range_array = np.arange(0, 10, 1)

# Creating an identity matrix
identity = np.identity(3)
```

### Advanced array creation

**Nx:**
```ocaml {.run}
(* Creating from existing data *)
let data = [|1.0; 2.0; 3.0; 4.0|]
let arr = Nx.create Nx.float64 [|2; 2|] data

(* Creating using a function *)
let init_arr = Nx.init Nx.float64 [|3; 3|] (fun idx ->
  float_of_int (idx.(0) + idx.(1)))
```

```output
val data : float array = [|1.; 2.; 3.; 4.|]
val arr : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [2; 2]
  [[1, 2],
   [3, 4]]
val init_arr : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [3; 3]
  [[0, 1, 2],
   [1, 2, 3],
   [2, 3, 4]]
```

**NumPy:**
```python
# Creating from existing data
data = [1.0, 2.0, 3.0, 4.0]
arr = np.array(data).reshape(2, 2)

# Creating using a function
init_arr = np.fromfunction(lambda i, j: i + j, (3, 3))
```

## 3. Array operations

### Basic operations

**Nx:**
```ocaml
(* Element-wise addition *)
let result = Nx.add arr1 arr2

(* Scalar multiplication *)
let scaled = Nx.mul_s arr 2.0

(* Matrix multiplication *)
let matmul_result = Nx.matmul arr1 arr2
```

**NumPy:**
```python
# Element-wise addition
result = arr1 + arr2

# In-place addition
arr1 += arr2

# Scalar multiplication
scaled = arr * 2.0

# Matrix multiplication
matmul_result = arr1 @ arr2  # or np.matmul(arr1, arr2)
```

### Array manipulation

**Nx:**
```ocaml
(* Reshape array *)
let reshaped = Nx.reshape [|1; 6|] arr

(* Transpose array *)
let transposed = Nx.transpose arr

(* Flatten array *)
let flattened = Nx.flatten arr

(* Concatenate arrays *)
let concat = Nx.concatenate ~axis:0 [arr1; arr2]
```

**NumPy:**
```python
# Reshape array
reshaped = arr.reshape(1, 6)

# Transpose array
transposed = arr.transpose()

# Flatten array
flattened = arr.flatten()

# Concatenate arrays
concat = np.concatenate([arr1, arr2], axis=0)
```

### Integer arithmetic and rounding

`round` takes a half away from zero, as C's `round` does, and `roundeven` rounds as `np.round` does. On integers, `div` truncates toward zero and `mod_` takes the sign of the dividend, as `np.fmod` does, where `//` floors and `%` takes the divisor's sign. A negative integer power is `0`, but `1` at a base of `1` and `1` or `-1` at a base of `-1`, where NumPy raises.

**Nx:**
```ocaml {.run}
let x = Nx.create Nx.float32 [| 4 |] [| 0.5; 1.5; 2.5; -2.5 |] in
(Nx.to_array (Nx.round x), Nx.to_array (Nx.roundeven x))
```

```output
- : float array * float array = ([|1.; 2.; 3.; -3.|], [|0.; 2.; 2.; -2.|])
```

```ocaml {.run}
let a = Nx.create Nx.int32 [| 2 |] [| -7l; 7l |]
and b = Nx.create Nx.int32 [| 2 |] [| 2l; -2l |] in
(Nx.to_array (Nx.div a b), Nx.to_array (Nx.mod_ a b))
```

```output
- : int32 array * int32 array = ([|-3l; -3l|], [|-1l; 1l|])
```

```ocaml {.run}
Nx.to_array
  (Nx.pow (Nx.create Nx.int32 [| 3 |] [| 2l; 1l; -1l |])
     (Nx.full Nx.int32 [| 3 |] (-1l)))
```

```output
- : int32 array = [|0l; 1l; -1l|]
```

**NumPy:**
```python
x = np.array([0.5, 1.5, 2.5, -2.5], dtype=np.float32)
np.round(x)                  # [ 0.,  2.,  2., -2.]
a, b = np.array([-7, 7]), np.array([2, -2])
a // b                       # [-4, -4]
a % b                        # [ 1, -1]
np.fmod(a, b)                # [-1,  1]
np.array([2, 1, -1]) ** -1   # ValueError
```

## 4. Element access and slicing

**Nx:**
```ocaml
(* Get a single element *)
let element = Nx.item [0; 1] arr

(* An array with one element replaced (arrays are values) *)
let arr' = Nx.(set [ I 0; I 1 ] (scalar float64 5.0) arr)

(* Get a slice/subarray *)
let row = Nx.get [0] arr
```

**NumPy:**
```python
# Get a single element
element = arr[0, 1]

# Set a single element
arr[0, 1] = 5.0

# Get a slice/subarray
slice = arr[0]
```

`take` reads `0` at a position outside the axis it reads, where `np.take` raises `IndexError`.

**Nx:**
```ocaml {.run}
Nx.to_array
  (Nx.take (Nx.create Nx.int64 [| 2 |] [| 0L; 5L |])
     (Nx.create Nx.float32 [| 3 |] [| 1.; 2.; 3. |]))
```

```output
- : float array = [|1.; 0.|]
```

**NumPy:**
```python
np.take(np.array([1., 2., 3.]), [0, 5])   # IndexError
```

## 5. Statistical functions

`Nx.quantile` sorts NaN last, so a NaN reaches only the upper quantiles, where
`np.quantile` gives NaN for every quantile of a lane that holds one.

Over integers, `mean` is the exact mean truncated toward zero, in the input's dtype, where `np.mean` returns a `float64`. `sum` wraps in the input's dtype, where `np.sum` widens a small integer to `int64`. `argmax` and `argmin` order `-0.` below `+0.`, which NumPy treats as equal.

**Nx:**
```ocaml {.run}
Nx.item [] (Nx.mean (Nx.create Nx.int32 [| 2 |] [| 1l; 2l |]))
```

```output
- : int32 = 1l
```

```ocaml {.run}
Nx.item [] (Nx.sum (Nx.create Nx.int8 [| 2 |] [| 100; 100 |]))
```

```output
- : int = -56
```

```ocaml {.run}
Nx.item [] (Nx.argmax (Nx.create Nx.float32 [| 2 |] [| -0.; 0. |]))
```

```output
- : int64 = 1L
```

**NumPy:**
```python
np.mean(np.array([1, 2], dtype=np.int32))    # 1.5
np.sum(np.array([100, 100], dtype=np.int8))  # 200
np.argmax(np.array([-0.0, 0.0]))             # 0
```

**Nx:**
```ocaml
(* Sum of all elements *)
let total = Nx.sum arr

(* Mean of all elements *)
let avg = Nx.mean arr

(* Min and max values *)
let min_val = Nx.min arr
let max_val = Nx.max arr

(* Sum along an axis *)
let axis_sum = Nx.sum ~axes:[ 0 ] arr

(* Quartiles along an axis, one row per probability *)
let quartiles = Nx.quantile ~axis:0 [| 0.25; 0.5; 0.75 |] arr
```

**NumPy:**
```python
# Sum of all elements
total = np.sum(arr)

# Mean of all elements
avg = np.mean(arr)

# Min and max values
min_val = np.min(arr)
max_val = np.max(arr)

# Sum along an axis
axis_sum = np.sum(arr, axis=0)

# Quartiles along an axis, one row per probability
quartiles = np.quantile(arr, [0.25, 0.5, 0.75], axis=0)
```

## 6. Linear algebra

**Nx:**
```ocaml
(* Matrix inverse *)
let inv_a = Nx.inv a

(* Solve linear system Ax = b *)
let x = Nx.solve a b

(* SVD decomposition, singular values in float64 *)
let u, s, vt = Nx.svd Nx.float64 a

(* Eigenvalue decomposition, in complex128 *)
let eigenvalues, eigenvectors = Nx.eig Nx.complex128 a
```

**NumPy:**
```python
# Matrix inverse
inv_a = np.linalg.inv(a)

# Solve linear system Ax = b
x = np.linalg.solve(a, b)

# SVD decomposition
u, s, vt = np.linalg.svd(a)

# Eigenvalue decomposition
eigenvalues, eigenvectors = np.linalg.eig(a)
```

## 7. Broadcasting

**Nx:**
```ocaml
(* Broadcast a smaller array to match dimensions *)
let broadcasted = Nx.broadcast_to [|3; 3|] smaller_arr

(* Broadcasting happens automatically in operations *)
let result = Nx.add matrix vector
```

**NumPy:**
```python
# Broadcast a smaller array to match dimensions
broadcasted = np.broadcast_to(smaller_arr, (3, 3))

# Broadcasting happens automatically in operations
result = matrix + vector
```

## 8. Conditional operations

**Nx:**
```ocaml
(* Create a boolean mask *)
let mask = Nx.greater_s arr 0.5

(* Apply condition with where *)
let result = Nx.where mask arr1 arr2
```

**NumPy:**
```python
# Create a boolean mask
mask = arr > 0.5

# Apply condition with where
result = np.where(mask, arr1, arr2)
```

### Masks, sorting and grouping

Rows of keys sort column `0` first, where `np.lexsort` sorts by its last key
first. `Nx.unique` numbers groups in order of first appearance, where
`np.unique` numbers them in sorted order.

**Nx:**
```ocaml
(* Positions where a mask holds, and the elements there *)
let hits = Nx.positions mask
let kept = Nx.(slice [ M mask ] x)

(* Sort by a, then by b descending *)
let perm =
  Nx.lexsort
    (Nx.stack ~axis:1
       [ Nx.order_key Nx.uint64 a; Nx.bitwise_not (Nx.order_key Nx.uint64 b) ])

(* Where queries fall among sorted knots *)
let bins = Nx.searchsorted ~side:`Right knots q

(* Group ids, each group's first position and size *)
let g = Nx.unique keys

(* Maxima at indices, and counts per id *)
let m = Nx.scatter ~combine:Nx.Max ~axis:0 indices values base
let counts =
  Nx.reduce_segments Nx.Add ~segments:k ids (Nx.ones Nx.int64 [| Nx.dim 0 ids |])
```

**NumPy:**
```python
# Positions where a mask holds, and the elements there
hits = np.flatnonzero(mask)
kept = x[mask]

# Sort by a, then by b descending
perm = np.lexsort((-b, a))

# Where queries fall among sorted knots
bins = np.searchsorted(knots, q, side="right")

# Group ids, each group's first position and size
uniq, first, ids, counts = np.unique(keys, return_index=True,
                                     return_inverse=True, return_counts=True)

# Maxima at indices, and counts per id
m = base.copy(); np.maximum.at(m, indices, values)
counts = np.bincount(ids, minlength=k)
```

## 9. Random number generation

**Nx:**
```ocaml
(* Generate uniform random numbers *)
let random = Nx.Rng.uniform Nx.float64 [| 3; 3 |]

(* Generate normal distributed random numbers *)
let normal = Nx.Rng.normal Nx.float64 [| 3; 3 |]

(* For reproducibility, draw inside a scope rooted at a key *)
let reproducible =
  Nx.Rng.with_key (Nx.Rng.key 42) (fun () ->
    Nx.Rng.uniform Nx.float64 [| 3; 3 |])

(* Or give each draw its own key; a key is used one way only *)
let keys = Nx.Rng.split ~n:2 (Nx.Rng.key 7)
let a = Nx.Rng.normal ~key:keys.(0) Nx.float64 [| 3 |]
let b = Nx.Rng.normal ~key:keys.(1) Nx.float64 [| 3 |]

(* A shuffle gathers at a random permutation *)
let shuffled = Nx.take (Nx.Rng.permutation 3) a
```

**NumPy:**
```python
# Generate uniform random numbers
random = np.random.rand(3, 3)

# Generate normal distributed random numbers
normal = np.random.randn(3, 3)

# For reproducibility, seed a generator
rng = np.random.default_rng(42)
reproducible = rng.random((3, 3))

# Each generator holds its own state
a = rng.standard_normal(3)
b = rng.standard_normal(3)

# Shuffle
shuffled = rng.permutation(a)
```

## 10. Real-world example: Linear regression

**Nx:**
```ocaml {.run}
(* Generate sample data, in a module so that only its types print *)
module Data = struct
  let x = Nx.linspace Nx.float64 0.0 10.0 100
  let y = Nx.(Infix.((x *$ 2.0) + Rng.normal ~key:(Rng.key 0) float64 [| 100 |]))

  (* Reshape x for design matrix *)
  let x_design =
    Nx.(concatenate ~axis:1 [ ones float64 [| 100; 1 |]; reshape [| 100; 1 |] x ])
end

open Data

(* Compute coefficients using normal equation *)
let coeffs =
  let xtx = Nx.matmul (Nx.transpose x_design) x_design in
  let xty = Nx.matmul (Nx.transpose x_design) (Nx.reshape [| 100; 1 |] y) in
  Nx.solve xtx xty

(* Make predictions, and print the first three *)
let () =
  let y_pred = Nx.matmul x_design coeffs in
  Nx.print Nx.(slice [ R (0, 3) ] y_pred)
```

```output
module Data :
  sig
    val x : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t
    val y : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t
    val x_design : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t
  end
val coeffs : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [2; 1]
  [[-0.041536921],
   [2.0240969]]
float64 [3; 1]
[[-0.041536921],
 [0.16291731],
 [0.36737155]]
```

**NumPy:**
```python
# Generate sample data
x = np.linspace(0, 10, 100)
y = 2 * x + np.random.randn(100)

# Reshape x for design matrix
x_design = np.column_stack((np.ones(100), x))

# Compute coefficients using normal equation
xtx = x_design.T @ x_design
xty = x_design.T @ y.reshape(100, 1)
coeffs = np.linalg.solve(xtx, xty)

# Make predictions
y_pred = x_design @ coeffs
```

<!-- quill eb9f3b06ae75a972135af2a0c3819c45 -->
