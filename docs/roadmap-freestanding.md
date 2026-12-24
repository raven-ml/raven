# Freestanding Raven

_Auditable AI, from model to machine code._

AI takes up a growing share of the world's computing, and it mostly runs on layers that were built for something else. We think it's worth asking which of them a model actually needs. Today, to trust a model server, you have to trust a Linux distribution, the GPU's kernel driver, a vendor's compiler and several gigabytes of Python packages. Very few people could audit all of that, and some of it is closed.

We write Raven's whole stack, from the GPU drivers to the neural networks, and try to keep it simple enough to fit in one person's head. It all lives in one repository, so when a model needs something from the compiler or the driver, we can change them together.

That also makes Raven a good stack to audit. What you'd still have to audit around it is the vendor's compiler, the GPU's driver and Linux. This project is about removing those three.

## Where we are

From a Linux process, Rig already drives NVIDIA and AMD GPUs over PCI with no kernel driver, and it can run work on the GPUs of other machines through an agent.

Our [gpt-oss chat](../apps/gpt-oss) is a single 32 MB executable that needs no CUDA libraries except the GPU vendor's compiler, used to compile its kernels. And [MiniLM](../apps/minilm), a small text embedding model, boots as a unikernel: its image holds the model, the tokenizer and the texts it searches, and it prints the same scores in the virtual machine as on Linux or on a Mac.

A few things are still missing:

- Ahead-of-time compilation. We can't save a compiled function and load it in another program yet.
- The GPU in an image. Our driver-less GPU path is still experimental, and has never run from inside a unikernel.
- Our own machine code. Tolk writes the instructions of x86-64 CPUs itself, but by default still hands the source of other devices' kernels to Clang, NVRTC or AMD's comgr to compile.
- Reproducibility. We're still far from bit-exact results across different hardware, and we have yet to show that an image built on two machines has the same hash.

## The goal post

We build an image of gpt-oss-20b on a machine that has no GPU and no vendor toolchain. The image boots in a virtual machine that is given an NVIDIA RTX 5000 Ada or an AMD Radeon AI PRO R9700, with no Linux inside, and answers a prompt at least as fast as the same model on Linux with the vendor's compiler. Someone else can then build the same image from source, byte for byte, boot it on the same GPU, and get the same answer.

We then boot a second image, Rig's agent, on two machines, and a controller runs gpt-oss-20b on both, sharing a batch of prompts between them.

## The compiler

Most of what Clang and NVRTC do is handle whatever C++ a programmer throws at them. The kernels Tolk generates are a lot simpler: loops, arithmetic, loads and stores, and matrix instructions. So we'll skip the C++ and go from Tolk's representation straight to machine code.

We'll keep the existing compilers as an option. They give us something to test ours against, and a fallback where ours is slower.

**Milestones:**

- **x86-64.** Tolk picks the instructions, allocates the registers and encodes the result. Compiled programs run on the CPU without Clang.
- **NVIDIA.** The same for Ada GPUs, matrix instructions included, with gpt-oss-20b running at least as fast as it does with NVRTC's kernels. NVIDIA doesn't publish a full reference for its instruction set, but [Mesa](https://mesa3d.org)'s open-source compiler already targets these GPUs, and we can learn from it.
- **AMD.** The same for RDNA4 GPUs, whose instruction set AMD documents, at least as fast as with comgr's kernels.
- **Fast kernels without a GPU to test on.** Tolk picks how to lay out each kernel by estimating its cost on the target GPU, so the build machine doesn't need one. We'll start with formulas, and try a small neural network trained on measured kernels.

Tolk is written in OCaml, so an image that keeps the OCaml runtime can also carry the compiler, and compile new programs while it runs.

## Bootable images

A compiled function has to outlive the process that compiled it. You'll write an executable that compiles your functions for a target and saves them to a file, run it from a dune rule, and load the file in your program.

**Milestones:**

- **Ahead-of-time compilation.** Save compiled functions and load them back in a program that contains no compiler. The build machine doesn't need the target's GPU, and loading a file on the wrong GPU, or with the wrong shapes, is an error.
- **An image on the CPU.** MiniLM boots and runs from programs compiled ahead of time.
- **An image on the GPU.** gpt-oss-20b boots on one GPU, NVIDIA or AMD, reads a prompt and writes its answer to the console. The image links [Unikraft](https://unikraft.org), a small library operating system, and Rig's PCI layer needs a version for it.
- **An image without OCaml (stretch goal).** MiniLM again, with its tokenizer inside the compiled function: text in, search results out, and no OCaml runtime in the image.
- **A bare machine (stretch goal).** The gpt-oss-20b image boots from a USB stick on a physical machine, with no host system or virtual machine underneath.

## Several machines

The agent Rig runs on another machine is a small program that opens the machine's GPUs and waits for work, kernels included. That makes it a good candidate for an image: start it in a virtual machine on each host, and none of them needs a GPU driver or a copy of Raven.

**Milestones:**

- **The agent as an image.** Two machines boot the same image, join a controller and run its work on their GPUs. This brings networking into the image, using Unikraft's TCP stack.
- **One model across machines (stretch goal).** Split a model too large for one machine over several. A compiled program runs on one machine today, so this needs a program for each, and transfers between them.
- **RDMA (stretch goal).** Move data directly between the machines' memory, through network cards that Rig drives itself.

## Trust

If you can rebuild an image and rerun it, you don't have to take our word for what it does, or the word of whoever runs it for you.

**Milestones:**

- **Reproducible images.** The same source gives the same image, down to the byte, on any build machine.
- **Repeatable answers.** The same image, on the same GPU model and with the same prompt, gives the same answer every time.
- **Receipts.** Each answer comes with a small file that identifies the image, the weights, the prompt and the output. Anyone with the same GPU model can rerun it and compare.
- **The same answer on any hardware (stretch goal).** You could then check one vendor's GPU against another's, or against a CPU, without trusting either. MiniLM's scores are already identical on the ARM and x86 CPUs we've tried. Doing this for a large model on a GPU, without losing too much speed, is still a research problem.

## What you'll still have to trust

- **The GPU's firmware.** NVIDIA's and AMD's GPUs only start with firmware signed by the vendor, and its source is closed. The image carries it, and Rig only loads the exact files we've pinned.
- **The virtual machine's host.** Our images start in a virtual machine, so the host's Linux and QEMU are still underneath. Booting on a bare machine removes them, and leaves the machine's own firmware.
- **The network between machines.** Rig doesn't encrypt or authenticate the agent's traffic after the first handshake, so the machines have to be on a network you control.
- **The weights.** We can check that they're the ones the model's authors published. How they were trained is out of our hands.
- **The host's compilers.** OCaml and a C compiler build the rest of the image. Both are open source.

## Further out

A possible direction from there is to fit the whole application inside one compiled function: the tokenizer, the model, the loop that serves requests and the driver that feeds the GPU. The compiled output would contain everything from array operations to hardware scheduling and memory management.

The program you ship would need no OCaml runtime, and would use a fixed amount of memory.

Today, only the model's side of that compiles. Brot, Kaun's engine and Rig are ordinary OCaml, and we'd have to rethink parts of all three.

## Support us

If you'd like to work on this with us, or have a use for it, see [Support Raven](support-raven.md).
