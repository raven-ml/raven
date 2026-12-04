# /// script
# requires-python = "==3.13.*"
# dependencies = ["torch==2.15.0", "transformers==5.25.1"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Write test/fixtures/config-transformers5.json, or check it.

    uv run apps/gpt-oss/test/gen/resave_config.py [--check]

It is test/checkpoints/gpt-oss-bf16/config.json as transformers 5.25.1 loads
and saves it again: the rotary schedule, rope_theta included, moves under
rope_parameters. test_loading.ml reads both and expects one configuration.
With --check nothing is written, and the run fails if the file would change.
"""
import pathlib
import shutil
import sys
import tempfile

from transformers import AutoConfig

HERE = pathlib.Path(__file__).resolve().parent
SOURCE = HERE.parent / "checkpoints" / "gpt-oss-bf16" / "config.json"
FIXTURE = HERE.parent / "fixtures" / "config-transformers5.json"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        src = pathlib.Path(tmp, "src")
        src.mkdir()
        shutil.copy(SOURCE, src / "config.json")
        out = pathlib.Path(tmp, "out")
        AutoConfig.from_pretrained(src).save_pretrained(out)
        text = (out / "config.json").read_bytes()
    if "--check" in sys.argv[1:]:
        same = FIXTURE.read_bytes() == text
        print("%s: %s" % (FIXTURE.name, "unchanged" if same else "differs"))
        sys.exit(0 if same else 1)
    FIXTURE.write_bytes(text)
    print("%s: %d bytes" % (FIXTURE.name, len(text)))


main()
