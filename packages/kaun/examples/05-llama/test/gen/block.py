# /// script
# requires-python = "==3.13.*"
# dependencies = ["torch==2.15.0", "transformers==5.25.1",
#                 "safetensors==0.8.0", "numpy==2.5.5"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Write the Llama example's block goldens with transformers, or check them.

    uv run packages/kaun/examples/05-llama/test/gen/block.py [--check]

Each case is a directory under packages/kaun/examples/05-llama/test/golden:

    config.json         what LlamaForCausalLM.save_pretrained writes for a
                        model of one decoder layer
    model.safetensors   its weights, as save_pretrained writes them
    expected.safetensors
                        x, the residual stream fed to the layer; y, what
                        transformers' LlamaDecoderLayer makes of it, in
                        float64; inv_freq, the rotary frequencies
                        transformers computes from the config

The cases:

    default   grouped-query attention, 4 heads over 2, head_dim 16 at width
              32, so the heads' width is not the stream's; rope_theta 500
    llama3    4 heads over 1, head_dim 8, rope_type "llama3" whose bands put
              one frequency in each of its three regimes

Two more cases hold a config.json written by hand with both layouts, as a
tool that edits a file may leave it, and expected.safetensors with inv_freq
alone:

    mixed_theta  rope_parameters without a theta, rope_theta 500 at the top
    mixed_both   rope_scaling "llama3" without a theta, rope_parameters at
                 theta 500, rope_theta 500000 at the top

transformers 5.25.1 reads them as convert_rope_params_to_dict
(modeling_rope_utils.py) says: the schedule is rope_scaling when it has a
member, else rope_parameters, and its theta its own, else the top level's.
LlamaConfig.from_dict gives each the rope_parameters MIXED states, which the
run checks before it computes inv_freq.

The stream is 2 lanes of 20 tokens at positions 0 to 19, under a causal mask.
The layer runs in float64 on float32 weights, with the eager attention.
transformers computes the norms, the rotary angles and the softmax in float32
whatever the model's dtype, so y holds float32 roundings there: test_llama.ml
compares at a tolerance that covers them.

Every run also computes each case's y under the standard schedule at theta
10000, which a reader that misses the config's rope_parameters would use. It
fails unless that moves y by more than SCHEDULE_GAP: the tolerance of the
test must sit below.

With --check nothing is written, and the run fails if a config.json,
model.safetensors, x or inv_freq would change, or y would move by more than
CHECK_TOLERANCE. It needs Python and PyTorch, so it is not part of runtest:
run it when a change touches the example's model or Kaun.Rope.
"""
import json
import pathlib
import shutil
import sys
import tempfile

import numpy as np
import torch
from safetensors.numpy import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

HERE = pathlib.Path(__file__).resolve().parent
GOLDEN = HERE.parent / "golden"

BATCH, SEQ, DIM = 2, 20, 32
# Two runs of one machine give the same bytes; other CPUs may round the
# float32 parts otherwise, by some float32 roundings of y's size.
CHECK_TOLERANCE = 1e-6
# The least difference the wrong schedule must make, far above the float32
# roundings that test_llama.ml's tolerance covers.
SCHEDULE_GAP = 1e-2

CASES = {
    "default": dict(num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                    intermediate_size=48, rms_norm_eps=1e-5,
                    rope_parameters={"rope_type": "default",
                                     "rope_theta": 500.0}),
    # Wavelengths 6.3, 63, 630 and 6300 against the bands at 64 / 4 = 16 and
    # 64 / 1 = 64: one pair kept, one blended, two divided by the factor.
    "llama3": dict(num_attention_heads=4, num_key_value_heads=1, head_dim=8,
                   intermediate_size=40, rms_norm_eps=1e-6,
                   rope_parameters={"rope_type": "llama3",
                                    "rope_theta": 10000.0, "factor": 8.0,
                                    "low_freq_factor": 1.0,
                                    "high_freq_factor": 4.0,
                                    "original_max_position_embeddings": 64}),
}

LLAMA3 = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
          "high_freq_factor": 4.0, "original_max_position_embeddings": 64}

# Each mixed file's rotary keys, and the rope_parameters LlamaConfig.from_dict
# gives it.
MIXED = {
    "mixed_theta": ({"rope_theta": 500.0,
                     "rope_parameters": {"rope_type": "default"}},
                    {"rope_type": "default", "rope_theta": 500.0}),
    "mixed_both": ({"rope_theta": 500000.0,
                    "rope_parameters": {"rope_type": "default",
                                        "rope_theta": 500.0},
                    "rope_scaling": LLAMA3},
                   dict(LLAMA3, rope_theta=500000.0)),
}


def config(case, **override):
    kw = dict(CASES[case], **override)
    return LlamaConfig(vocab_size=16, hidden_size=DIM, num_hidden_layers=1,
                       max_position_embeddings=128, tie_word_embeddings=True,
                       attn_implementation="eager", **kw)


def model(case, seed):
    """A float32 model of one layer: the projections drawn at a deviation of
    one over the root of their inputs, the queries' and keys' twice that so
    that the softmax is far from uniform, the norms around one."""
    torch.manual_seed(seed)
    m = LlamaForCausalLM(config(case))
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1 + 0.25 * torch.randn(p.shape))
            else:
                s = 1 / p.shape[-1] ** 0.5
                if "q_proj" in name or "k_proj" in name:
                    s *= 2
                p.copy_(s * torch.randn(p.shape))
    m.eval()
    return m


def forward(m, cfg, x):
    """The layer of m on x, its rotary schedule that of cfg."""
    m = m.double()
    layer = m.model.layers[0]
    rotary = type(m.model.rotary_emb)(cfg)
    pos = torch.arange(SEQ)[None].expand(BATCH, SEQ)
    mask = torch.full((SEQ, SEQ), torch.finfo(torch.float64).min,
                      dtype=torch.float64).triu(1)[None, None]
    with torch.no_grad():
        return layer(x, attention_mask=mask,
                     position_embeddings=rotary(x, pos)), rotary.inv_freq


def write(out, case, seed):
    """Writes the case under out/case."""
    d = out / case
    m = model(case, seed)
    with tempfile.TemporaryDirectory() as tmp:
        m.save_pretrained(tmp)
        d.mkdir(parents=True)
        for f in ("config.json", "model.safetensors"):
            shutil.copy(pathlib.Path(tmp, f), d)
    torch.manual_seed(seed + 1)
    x = torch.randn(BATCH, SEQ, DIM, dtype=torch.float64)
    y, inv_freq = forward(m, m.config, x)
    standard = config(case, rope_parameters={"rope_type": "default",
                                             "rope_theta": 10000.0})
    gap = float((forward(m, standard, x)[0] - y).abs().max())
    print("%s: |y| <= %.3g; the standard schedule moves y by %.3g"
          % (case, float(y.abs().max()), gap))
    if not gap > SCHEDULE_GAP:
        sys.exit("%s: the standard schedule moves y by %g only" % (case, gap))
    save_file({"x": x.numpy(), "y": y.numpy(),
               "inv_freq": inv_freq.double().numpy()},
              str(d / "expected.safetensors"))


def write_mixed(out, case):
    """Writes the mixed case under out/case."""
    rope, expected = MIXED[case]
    d = dict(vocab_size=16, hidden_size=DIM, num_hidden_layers=1,
             num_attention_heads=4, num_key_value_heads=1, head_dim=8,
             intermediate_size=40, rms_norm_eps=1e-6,
             max_position_embeddings=128, tie_word_embeddings=True, **rope)
    text = json.dumps(d, indent=2) + "\n"
    # from_dict fills in the dictionaries it is given.
    c = LlamaConfig.from_dict(json.loads(text))
    if c.rope_parameters != expected:
        sys.exit("%s: rope_parameters %s" % (case, c.rope_parameters))
    (out / case).mkdir(parents=True)
    (out / case / "config.json").write_text(text)
    inv_freq = LlamaRotaryEmbedding(c).inv_freq
    save_file({"inv_freq": inv_freq.double().numpy()},
              str(out / case / "expected.safetensors"))


def same_mixed(a, b):
    """Whether the mixed case directories a and b agree, bit for bit."""
    ok = (a / "config.json").read_bytes() == (b / "config.json").read_bytes()
    ea = load_file(str(a / "expected.safetensors"))
    eb = load_file(str(b / "expected.safetensors"))
    ok = ok and np.array_equal(ea["inv_freq"], eb["inv_freq"])
    print("%s: %s" % (b.name, "unchanged" if ok else "differs"))
    return ok


def same(a, b):
    """Whether the case directories a and b agree: y within CHECK_TOLERANCE,
    the rest bit for bit."""
    ok = True
    for f in ("config.json", "model.safetensors"):
        if (a / f).read_bytes() != (b / f).read_bytes():
            print("%s: differs" % (b / f))
            ok = False
    ea = load_file(str(a / "expected.safetensors"))
    eb = load_file(str(b / "expected.safetensors"))
    for k in ("x", "inv_freq"):
        if not np.array_equal(ea[k], eb[k]):
            print("%s: %s differs" % (b, k))
            ok = False
    d = float(np.abs(ea["y"] - eb["y"]).max())
    print("%s: y moves by %.3g" % (b.name, d))
    return ok and d <= CHECK_TOLERANCE


def main():
    check = "--check" in sys.argv[1:]
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp)
        for seed, case in enumerate(CASES):
            write(out, case, 20261204 + 10 * seed)
        for case in MIXED:
            write_mixed(out, case)
        if check:
            ok = all([same(out / c, GOLDEN / c) for c in CASES]
                     + [same_mixed(out / c, GOLDEN / c) for c in MIXED])
            sys.exit(0 if ok else 1)
        # File by file: a dune in watch mode loses a directory that is removed
        # and made again.
        for case in [*CASES, *MIXED]:
            (GOLDEN / case).mkdir(parents=True, exist_ok=True)
            for f in sorted((out / case).iterdir()):
                shutil.copyfile(f, GOLDEN / case / f.name)
                print("%s/%s: %d bytes" % (case, f.name, f.stat().st_size))


main()
