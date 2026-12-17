# /// script
# requires-python = "==3.13.*"
# dependencies = ["torch==2.15.0", "peft==0.22.0", "transformers==5.25.1",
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
"""Write kaun.hf's PEFT goldens with PEFT, or check them and Kaun_hf.Peft.save.

    dune build packages/kaun/test/hf/gen/write.exe
    uv run packages/kaun/test/hf/gen/adapters.py [--check]

The goldens are under packages/kaun/test/hf/golden/peft, and test_peft.ml
reads them:

    base.safetensors         the tiny model's checkpoint, head tied to the table
    base_untied.safetensors  the same with a head of its own
    tied/                    PEFT's adapter of the tied model: the table, two
                             linear layers of ranks 2 and 3, rsLoRA
    untied/                  PEFT's adapter of the untied model: the table, the
                             head and a linear layer, each with its own factors
    untied_pickle/           the same, saved with safe_serialization=False
    tied_head_rank/          a tied adapter whose config gives the head rank 8
                             over factors of rank 2: PEFT scales the head by
                             alpha / 8 and the table by alpha / 2
    tied_pattern/            the same with the table's rank under the key
                             "embed_tokens", which does not match the head
    tied_bare/               a tied adapter whose ranks come from keys without
                             operators: the table and the head at rank 2 under
                             "embed_tokens" and "lm_head", blocks.0.up at 3
                             under "up", blocks.0.down at the config's 4
    tied_two_keys/           a tied adapter with two keys that match
                             blocks.0.up, "up" at rank 3 and
                             "^blocks\\.0\\.up$" at 1: PEFT takes the first
    expected.safetensors     the token ids, and PEFT's logits for tied/,
                             tied_bare/ and untied/ in float64
    raven/one/, raven/tied/, raven/many/
                             what Kaun_hf.Peft.save writes for the records of
                             test/hf/support, written by gen/write.exe

Each PEFT directory is what save_pretrained wrote, less its README.md, with
the config's target_modules sorted: PEFT holds them as a set, whose order
changes from run to run.

The tiny model is logits = lm_head(h_n), h_0 = embed_tokens(ids),
h_(i+1) = h_i + blocks[i].down(tanh(blocks[i].up(h_i))), with one block in the
goldens. Its weights are multiples of 1/8 and the factors multiples of 1/16,
so float32 holds them exactly. The logits are those of PEFT's loader given
the written directory and the model in float64, so that a test compares them
at float64's rounding.

Every run loads raven/one, raven/tied and raven/many in PEFT: one module of
the model with a head of its own, four of the tied model of one block, and 22
of the tied model of ten blocks (past the 20 from which PEFT condenses
target_modules), with strict_adapter_check="error". It fails on a warning or
if PEFT's forward differs from that of the checkpoint with w + s b a merged
into each adapted weight by more than TOLERANCE. raven/tied carries a token
table, which the merged checkpoint holds in place of its own. Both forwards
run in float64 on weights float32 holds, so they differ by float64's
roundings alone: the largest difference measured is 1.9e-14, on logits up to
13.

With --check nothing is written, and the run also fails if a golden PEFT
writes or one write.exe writes would change. It needs Python, PyTorch and
PEFT, so it is not part of runtest: run it when a change touches
Kaun_hf.Peft. runtest holds the bytes of raven/ that this run checked.
"""
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import warnings

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.numpy import save_file as save_numpy
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel

HERE = pathlib.Path(__file__).resolve().parent
GOLDEN = HERE.parent / "golden" / "peft"
ROOT = HERE.parents[4]
WRITE = ROOT / "_build/default/packages/kaun/test/hf/gen/write.exe"

VOCAB, DIM, WIDE = 11, 6, 8
IDS = [[1, 4, 10, 0, 7], [3, 3, 9, 2, 5]]
PREFIX = "base_model.model."
# Five hundred times the largest difference measured, and a billionth of what a
# multiplier from another rank moves a logit by.
TOLERANCE = 1e-11


class TinyConfig(PretrainedConfig):
    model_type = "raven_tiny"

    def __init__(self, blocks=1, tie_word_embeddings=True, **kw):
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kw)
        self.vocab_size = VOCAB
        self.blocks = blocks


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(DIM, WIDE, bias=True)
        self.down = nn.Linear(WIDE, DIM, bias=False)

    def forward(self, h):
        return h + self.down(torch.tanh(self.up(h)))


class Tiny(PreTrainedModel):
    config_class = TinyConfig
    _tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(VOCAB, DIM)
        self.blocks = nn.ModuleList(Block() for _ in range(config.blocks))
        self.lm_head = nn.Linear(DIM, VOCAB, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, v):
        self.embed_tokens = v

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, v):
        self.lm_head = v

    def forward(self, input_ids):
        h = self.embed_tokens(input_ids)
        for block in self.blocks:
            h = block(h)
        return self.lm_head(h)


def base(tied=True, blocks=1):
    """The tiny model, its weights multiples of 1/8 drawn from a fixed seed.
    The untied model draws its head last, so its other weights are the tied
    model's."""
    torch.manual_seed(20261203)
    m = Tiny(TinyConfig(blocks=blocks, tie_word_embeddings=tied))
    assert (m.lm_head.weight is m.embed_tokens.weight) == tied
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randint(-8, 9, p.shape).float() / 8)
    m.eval()
    return m


def checkpoint(m, tied):
    """The model's entries as a checkpoint stores them: a tied head has none."""
    return {k: v.contiguous() for k, v in m.state_dict().items()
            if not (tied and k == "lm_head.weight")}


def logits(m):
    with torch.no_grad():
        return m(torch.tensor(IDS))


def quiet(f):
    """f's result, having checked that it warned of nothing."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = f()
    if caught:
        sys.exit("unexpected warning: %s" % caught[0].message)
    return result


def peft_logits(directory, tied, blocks=1):
    """PEFT's logits for the adapter directory, loaded strictly onto the tiny
    model in float64."""
    pm = quiet(lambda: PeftModel.from_pretrained(
        base(tied, blocks).double(), str(directory),
        strict_adapter_check="error"))
    pm.eval()
    for name, p in pm.named_parameters():
        assert p.dtype == torch.float64, name
    return pm, logits(pm)


def scale(config, r):
    alpha = config["lora_alpha"]
    return alpha / math.sqrt(r) if config.get("use_rslora") else alpha / r


def merged_logits(directory, tied, blocks=1):
    """The logits of the checkpoint with the directory's base entries in
    place of its own and w + s b a merged into each adapted weight, a table
    once, in float64. The rank is the factors'."""
    config = json.loads((directory / "adapter_config.json").read_text())
    entries = load_file(str(directory / "adapter_model.safetensors"))
    entries = {k[len(PREFIX):]: v.double() for k, v in entries.items()}
    m = base(tied, blocks).double()
    state = dict(m.named_parameters())
    with torch.no_grad():
        for name, v in entries.items():
            module, sep, parameter = name.partition(".base_layer.")
            if sep and not (tied and module == "lm_head"):
                state[module + "." + parameter].copy_(v)
        for name, a in entries.items():
            if name.endswith(".lora_A.weight"):
                module = name[: -len(".lora_A.weight")]
                if tied and module == "lm_head":
                    continue
                b = entries[module + ".lora_B.weight"]
                update = b @ a
            elif name.endswith(".lora_embedding_A"):
                module = name[: -len(".lora_embedding_A")]
                b = entries[module + ".lora_embedding_B"]
                update = (b @ a).T
            else:
                continue
            state[module + ".weight"] += scale(config, a.shape[0]) * update
    return logits(m)


def distance(x, y):
    return float((x - y).abs().max())


def peft_writes(out, name, tied, seed, safe=True, **config):
    """Writes out/name as PEFT's save_pretrained does, with factors that are
    multiples of 1/16, and is the model."""
    pm = quiet(lambda: get_peft_model(base(tied), LoraConfig(**config)))
    torch.manual_seed(seed)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            # A tied head's factors are the table's.
            if "lora_" in n and not (tied and "lm_head" in n):
                p.copy_(torch.randint(-8, 9, p.shape).float() / 16)
    pm.eval()
    with tempfile.TemporaryDirectory() as tmp:
        with warnings.catch_warnings():
            # "Setting `save_embedding_layers` to `True` as embedding layers
            # found in `target_modules`."
            warnings.simplefilter("ignore")
            pm.save_pretrained(tmp, safe_serialization=safe)
        text = pathlib.Path(tmp, "adapter_config.json").read_text()
        config = json.loads(text)
        assert json.dumps(config, indent=2) == text
        config["target_modules"] = sorted(config["target_modules"])
        d = out / name
        d.mkdir(parents=True)
        (d / "adapter_config.json").write_text(json.dumps(config, indent=2))
        weights = "adapter_model" + (".safetensors" if safe else ".bin")
        shutil.copy(pathlib.Path(tmp, weights), d)
    return pm


def scalings(pm):
    """The multiplier of each adapted module of the PEFT model pm."""
    return {n[len(PREFIX):]: m.scaling["default"]
            for n, m in pm.named_modules()
            if isinstance(getattr(m, "scaling", None), dict)}


def write_peft(out):
    """Writes the goldens PEFT makes under out."""
    out.mkdir(parents=True, exist_ok=True)
    meta = {"format": "pt"}
    save_file(checkpoint(base(True), True), str(out / "base.safetensors"),
              metadata=meta)
    save_file(checkpoint(base(False), False),
              str(out / "base_untied.safetensors"), metadata=meta)

    peft_writes(out, "tied", True, 1, r=2, lora_alpha=3, use_rslora=True,
                lora_dropout=0.1, target_modules=["embed_tokens", "up", "down"],
                rank_pattern={r"^blocks\.0\.down$": 3},
                ensure_weight_tying=True)
    # The pattern is one a user writes. Without ensure_weight_tying each
    # module's multiplier comes from a rank that its factors have.
    for name, safe in (("untied", True), ("untied_pickle", False)):
        peft_writes(out, name, False, 2, safe, r=2, lora_alpha=4,
                    target_modules=["embed_tokens", "up", "lm_head"],
                    rank_pattern={"up": 1})
    pm = peft_writes(out, "tied_bare", True, 4, r=4, lora_alpha=6,
                     target_modules=["embed_tokens", "up", "down"],
                     rank_pattern={"embed_tokens": 2, "lm_head": 2, "up": 3},
                     ensure_weight_tying=True)
    assert scalings(pm) == {"embed_tokens": 3.0, "lm_head": 3.0,
                            "blocks.0.up": 2.0, "blocks.0.down": 1.5}, \
        scalings(pm)
    expected = {"ids": np.array(IDS, dtype=np.int64)}
    for name, tied in (("tied", True), ("tied_bare", True), ("untied", False)):
        _, y = peft_logits(out / name, tied)
        # PEFT's forward is that of the weights merged, a tied table once.
        d = distance(y, merged_logits(out / name, tied))
        assert d < TOLERANCE, (name, d)
        expected[name] = y.numpy()
    save_numpy(expected, str(out / "expected.safetensors"))

    pm = peft_writes(out, "tied_two_keys", True, 5, r=2, lora_alpha=6,
                     target_modules=["embed_tokens", "up", "down"],
                     rank_pattern={"up": 3, r"^blocks\.0\.up$": 1},
                     ensure_weight_tying=True)
    assert scalings(pm)["blocks.0.up"] == 2.0, scalings(pm)
    entries = load_file(str(out / "tied_two_keys" / "adapter_model.safetensors"))
    assert entries[PREFIX + "blocks.0.up.lora_A.weight"].shape[0] == 3

    for name, pattern in (("tied_head_rank", "^embed_tokens$"),
                          ("tied_pattern", "embed_tokens")):
        pm = peft_writes(out, name, True, 3, r=8, lora_alpha=6,
                         target_modules=["embed_tokens"],
                         rank_pattern={pattern: 2}, ensure_weight_tying=True)
        assert scalings(pm) == {"embed_tokens": 3.0, "lm_head": 0.75}, \
            scalings(pm)
        entries = load_file(str(out / name / "adapter_model.safetensors"))
        assert entries[PREFIX + "lm_head.lora_A.weight"].shape[0] == 2


def write_raven(out):
    """Writes out/raven with gen/write.exe."""
    if not WRITE.exists():
        sys.exit("missing %s: dune build packages/kaun/test/hf/gen/write.exe"
                 % WRITE)
    (out / "raven").mkdir(parents=True)
    subprocess.run([str(WRITE), str(out / "raven")], check=True)


def check_raven(out):
    """PEFT loads what Kaun_hf.Peft.save wrote, with save's meaning."""
    ok = True
    for name, tied, blocks in (("one", False, 1), ("tied", True, 1),
                               ("many", True, 10)):
        d = out / "raven" / name
        pm, y = peft_logits(d, tied, blocks)
        adapted = [n for n, m in pm.named_modules() if hasattr(m, "scaling")]
        diff = distance(y, merged_logits(d, tied, blocks))
        print("raven/%s: PEFT loads it strictly, no warning; %d modules "
              "adapted; target_modules after load: %s; |PEFT's forward - "
              "merged forward| = %.3g of %.3g"
              % (name, len(adapted),
                 sorted(pm.peft_config["default"].target_modules), diff,
                 float(y.abs().max())))
        ok = ok and diff < TOLERANCE
    return ok


def files(root):
    return sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file())


def main():
    check = "--check" in sys.argv[1:]
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp, "peft")
        write_peft(out)
        write_raven(out)
        ok = check_raven(out)
        if check:
            names = sorted(set(files(out)) | set(files(GOLDEN)))
            for name in names:
                a, b = out / name, GOLDEN / name
                same = (a.exists() and b.exists()
                        and a.read_bytes() == b.read_bytes())
                print("%s: %s" % (name, "unchanged" if same else "differs"))
                ok = ok and same
        elif ok:
            # File by file: a dune in watch mode loses a directory that is
            # removed and made again.
            for name in set(files(GOLDEN)) - set(files(out)):
                (GOLDEN / name).unlink()
            for name in files(out):
                (GOLDEN / name).parent.mkdir(parents=True, exist_ok=True)
                if not ((GOLDEN / name).exists() and (GOLDEN / name).read_bytes()
                        == (out / name).read_bytes()):
                    shutil.copyfile(out / name, GOLDEN / name)
            for name in files(GOLDEN):
                print("%s: %d bytes" % (name, (GOLDEN / name).stat().st_size))
    sys.exit(0 if ok else 1)


main()
