# Introduction

Raven is a project to bring modern scientific computing to the OCaml programming language. We're building a comprehensive ecosystem, from low-level numerical libraries and automatic differentiation to high-level machine learning frameworks and interactive notebooks.

Our ambition is to make scientific computing in OCaml feel as natural as it does in Python. This means not just matching Python's capabilities, but delivering the same level of ergonomics, performance, and developer experience that has made Python the de facto standard for scientific computing.

If successful, Raven would establish OCaml as a genuine alternative in the scientific computing landscape. It's an ambitious undertaking, but one we believe is both necessary and achievable.

## Why not just use Python?

Today, Python has an effective monopoly on scientific computing. Unlike web development, where we can choose between multiple mature ecosystems, numerical computing offers essentially one realistic option. This lack of choice is unfortunate.

What's more problematic is that Python, while excellent for quick experimentation, doesn't particularly shine for building robust production systems. Its interpreted nature, dynamic typing, and limited multicore support create real challenges when you need to deploy and maintain large-scale applications.

If you've worked in this space, you've likely experienced this firsthand: rapid prototypes that become production nightmares, debugging sessions where type errors only surface at runtime, or performance bottlenecks that force you to drop down to C extensions.

Often, this mismatch forces a wasteful pattern: researchers prototype in Python, then teams reimplement everything for production in other languages. This induces all kinds of second-order effects on organization structures, team dynamics, development velocity, and workload.

The scientific community deserves better options than being forced into one language, and we believe OCaml occupies a unique sweet spot between rapid experimentation and building production-grade systems. It just needs the scientific ecosystem to match its technical strengths. This is the gap that Raven aims to fill.

In the AI era, we believe OCaml has an important role to play. If you're generating 80% of your code with AI assistance, wouldn't you prefer a language that catches errors at compile time rather than runtime? The productivity gains from AI coding are amplified when you have a type system that gives you stronger guarantees about your generated code. Raven is our contribution to putting OCaml in the spotlight for scientific computing in this new era.

## What does success look like?

Our goal isn't just to build OCaml versions of Python libraries: it's to create a compelling alternative for busy developers who just want the best tool for the job.

Success means two things. First, **OCaml developers shouldn't have to switch to Python for numerical computing**. Whether you're analyzing data, training models, or building computational systems, you should be able to stay in the OCaml ecosystem with the same productivity you'd expect from Python.

Second, **Raven should break into the mainstream scientific computing conversation**. It shouldn't just serve existing OCaml developers: we're building for teams who need to ship reliable systems, not just an OCaml curiosity for language enthusiasts.

We measure success across five key dimensions:

- **Capability parity**: Everything you can do in Python, you should be able to do with Raven
- **Development productivity**: Getting from idea to working prototype is as fast as it would be in Python
- **Developer experience**: Developers get the kind of documentation, tooling, and APIs they dream every project had
- **Production performance**: Match or exceed NumPy/PyTorch performance on the fast path
- **Production readiness**: Teams can ship robust, maintainable Raven-built applications that perform well under real-world conditions

We believe this is achievable through focused execution and strategic choices. We're prioritizing the 80% that matter most, focusing on one blessed workflow per use-case, and building modular components that encourage ecosystem growth, rather than trying to match Python everywhere from day one.

## Why not just use Owl?

Owl deserves credit for the amount of work and love that has been poured into it. It demonstrated that serious numerical computing in OCaml was possible, spanning everything from statistics and signal processing to basic linear algebra and neural networks, and more.

However, Owl can't compete with NumPy or PyTorch on performance, and performance parity isn't optional if we want teams to seriously consider OCaml over Python.

Raven reaches for that performance two ways. Nx runs each operation eagerly on the host's kernels, and `Rune.jit` compiles a whole function through tolk, fusing its operations into few kernels for the CPUs and GPUs its values lie on.

Building for the JIT changes everything about your design: API choices, memory layouts, operator fusion strategies, even how you structure the development experience. Rather than retrofitting these assumptions onto existing work, we decided a clean slate would be more effective.

There's also the ecosystem question. Despite Owl's technical achievements, it hasn't generated the kind of flourishing community we need. We suspect this is partly due to its lack of modularity: without libraries designed as composable building blocks, it's challenging to build a broader ecosystem around the foundation.

Raven is designed from the ground up to (1) compete with Python's scientific computing stack on performance and (2) build the flourishing ecosystem that OCaml's scientific computing community deserves.

## What we're building

Raven is a comprehensive ecosystem that spans the entire scientific computing stack. Here's what we're building:

**Foundation**
- **Nx**: N-dimensional arrays on the host and on devices (NumPy equivalent)
- **Brot**: Fast, HuggingFace-compatible tokenization (HF Tokenizers equivalent)
- **Talon**: Dataframes with typed queries (pandas/Polars equivalent)

**Differentiable Computing**
- **Rune**: Automatic differentiation using OCaml's effect system (JAX equivalent)

**Domain Frameworks**
- **Kaun**: Neural networks and training (PyTorch/Flax equivalent)

**Tooling**
- **Hugin**: Publication-quality plotting (Matplotlib equivalent)
- **Quill**: Notebooks that are Markdown pages (Jupyter equivalent)

Libraries spanning the full scientific computing stack, all designed to work together seamlessly.

**Key Innovations**
While we aim to feel familiar to Python users, Raven brings genuine innovations to scientific computing:

**Nx** expresses every array function through sixteen kinds of primitive operation. The host computes them eagerly, Rune's transformations interpret them, and `Rune.jit` lowers them through tolk to kernels for each device. A value's type carries the device set it lies on, so values of two sets never meet by mistake.

**Rune** implements automatic differentiation using OCaml's effects system. As far as we know, it is the first project of this scale to use effects for autodiff, building on recent research, and implementing Jax's vision for functional numerical computation with a truly functional foundation.

**Quill** rethinks notebooks. A notebook is a Markdown file that GitHub and any editor read as it is. `quill run` stores each cell's outputs and figures in the file, `quill check` fails when they are out of date, `quill html` publishes the notebook as a page, and `quill open` serves a live page that reruns cells as the file changes. The first cell declares the libraries the notebook uses, and quill builds a runner that links exactly those.

**Deployment** is where Raven's story diverges most from Python. The goal is to compile a whole application, model included, into one static binary holding the weights, the tokenizer, the inference engine and the GPU kernels, with nothing to install on the host beyond the GPU's kernel driver.

**Current Focus**
The beta milestone is met: a GPT-2 training step compiles into one GPU program and trains on an H100, with every layer in Raven. The next milestone is 1.0, held to two goal posts: fine-tuning Llama 3.1 70B at 90% or better of PyTorch's throughput, and serving open-weight models from a static binary at 90% or better of vLLM's. See the [roadmap](../roadmap.md) for details.
