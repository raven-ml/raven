#!/bin/sh
# Fetches the sources of brot's dependencies, at the URLs and checksums of
# raven's dune.lock, into _vendor/, and builds them there for the unikraft
# context, since opam builds them for the host compiler only. re builds
# with its own dune files; the others build with topkg and get one here.
# _vendor/ is a dune root of its own, which raven's workspace ignores.
# Then fetches the checkpoint the job embeds into _model/.

set -eu
cd "$(dirname "$0")"
rm -rf _vendor _model
mkdir _vendor _model

fetch() {
  lock=$(ls ../../../dune.lock/"$1".*.pkg)
  url=$(sed -n 's/^ *(url \(.*\))$/\1/p' "$lock")
  sum=$(sed -n 's/^ *sha512=\([0-9a-f]*\).*/\1/p' "$lock")
  curl -fsSL -o _vendor/"$1".tar "$url"
  echo "$sum  _vendor/$1.tar" | shasum -a 512 -c -s
  mkdir _vendor/"$1"
  tar xf _vendor/"$1".tar -C _vendor/"$1" --strip-components 1
  rm _vendor/"$1".tar
  [ $# -gt 1 ] || return 0
  printf '(lang dune 3.0)\n(package (name %s))\n' "$1" > _vendor/"$1"/dune-project
  printf '%s\n' "$2" > _vendor/"$1"/dune
}

fetch re
fetch bytesrw '(subdir src (library (name bytesrw) (public_name bytesrw) (wrapped false)))'
fetch jsont '(subdir src (library (name jsont) (public_name jsont) (wrapped false)))
(subdir src/bytesrw
 (library (name jsont_bytesrw) (public_name jsont.bytesrw) (wrapped false)
  (libraries jsont bytesrw)))'
fetch uucp '(subdir src (library (name uucp) (public_name uucp) (wrapped false)))'
fetch uunf '(subdir src (library (name uunf) (public_name uunf) (wrapped false)))'

printf '(lang dune 3.0)\n(context (default (name unikraft) (toolchain unikraft)))\n' \
  > _vendor/dune-workspace
dune build --root _vendor --profile release @install

# all-MiniLM-L6-v2's files at the revision minilm_hub reads, checked
# against their SHA-256s.
hub=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41

model() {
  curl -fsSL -o _model/"$1" "$hub/$1"
  echo "$2  _model/$1" | shasum -a 256 -c -s
}

model config.json 953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41
model tokenizer.json be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037
model model.safetensors 53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db
