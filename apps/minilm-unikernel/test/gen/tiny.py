# /// script
# requires-python = "==3.13.*"
# dependencies = [
#   "sentence-transformers==6.3.0",
#   "transformers==5.26.0",
#   "tokenizers==0.23.3",
#   "torch==2.15.0",
#   "numpy==2.5.5",
# ]
#
# [tool.uv]
# sources = { torch = { index = "pytorch-cpu" } }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""A tiny model of all-MiniLM-L6-v2's architecture for test_model: a
transformers BertModel of small dimensions, randomly initialised and saved
as transformers saves it, a WordPiece tokenizer over a small vocabulary,
and sentence-transformers' embeddings of fixed texts by that model under
mean pooling and normalisation, at float32 and float64.

    uv run apps/minilm-unikernel/test/gen/tiny.py OUT

OUT is apps/minilm-unikernel/test/tiny.

Writes OUT/config.json, OUT/model.safetensors, OUT/tokenizer.json,
OUT/texts.txt (one text per line), OUT/embeddings32.npy and
OUT/embeddings64.npy, and prints the float32 embeddings' largest distance
to the float64 ones.
"""
import os, sys, tempfile

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer import modules
from transformers import BertConfig, BertModel, BertTokenizerFast

# The fixtures were recorded on one thread.
torch.set_num_threads(1)
out = sys.argv[1]
os.makedirs(out, exist_ok=True)

# test_model's MAX_TOKENS: the longest text below is cut to it.
MAX_TOKENS = 16

specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
words = ["the", "a", "cat", "dog", "sat", "on", "mat", "run", "play", "fast",
         "slow", "cafe", "##ning", "##s", "##ed", "##e"]
letters = [chr(c) for c in range(ord("a"), ord("z") + 1)]
marks = list(".,!?'-")
vocab = specials + words + letters + ["##" + c for c in letters] + marks

config = BertConfig(
    vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2,
    num_attention_heads=4, intermediate_size=64, max_position_embeddings=24,
    type_vocab_size=2, layer_norm_eps=1e-12, hidden_act="gelu")
assert MAX_TOKENS <= config.max_position_embeddings

g = torch.Generator().manual_seed(20261204)
model = BertModel(config).eval()
# Every parameter is drawn, the layer norms' around 1 and 0, so a swapped,
# dropped or misread entry moves the embeddings.
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith("LayerNorm.weight"):
            p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
        else:
            p.copy_(0.3 * torch.randn(p.shape, generator=g))
model.save_pretrained(out)

with tempfile.TemporaryDirectory() as d:
    with open(os.path.join(d, "vocab.txt"), "w") as f:
        f.write("\n".join(vocab) + "\n")
    tokenizer = BertTokenizerFast(os.path.join(d, "vocab.txt"), do_lower_case=True)
tokenizer.save_pretrained(out, legacy_format=False)
for f in ["tokenizer_config.json", "special_tokens_map.json", "vocab.txt"]:
    if os.path.exists(os.path.join(out, f)):
        os.remove(os.path.join(out, f))

texts = [
    "The cat sat on the mat.",
    "dogs running fast!",
    "",
    "A slow dog played, the cat ran.",
    "the cat sat on the mat and the dog sat on the cat, fast.",
    "Café CAFE cafe",
    "zz ☃ 你好 qx",
    "running",
    "the [MASK] sat.",
]
with open(os.path.join(out, "texts.txt"), "w") as f:
    f.write("\n".join(texts) + "\n")

lengths = [len(tokenizer(t)["input_ids"]) for t in texts]
assert max(lengths) > MAX_TOKENS, lengths


def embeddings(dtype):
    t = modules.Transformer(out, max_seq_length=MAX_TOKENS)
    pool = modules.Pooling(t.get_embedding_dimension(), pooling_mode="mean")
    st = SentenceTransformer(modules=[t, pool, modules.Normalize()], device="cpu")
    st.to(dtype)
    e = st.encode(texts, batch_size=len(texts), convert_to_numpy=True)
    assert e.dtype == {torch.float32: np.float32, torch.float64: np.float64}[dtype]
    return e


e32 = embeddings(torch.float32)
e64 = embeddings(torch.float64)
np.save(os.path.join(out, "embeddings32.npy"), e32)
np.save(os.path.join(out, "embeddings64.npy"), e64)
print("token counts", lengths)
print("float32 distance to float64", np.abs(e32.astype(np.float64) - e64).max())
