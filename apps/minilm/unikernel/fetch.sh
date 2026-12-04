#!/bin/sh
# Fetches the sources of brot's dependencies, at the URLs and checksums of
# raven's dune.lock, into _vendor/, and builds them there for the unikraft
# context, since opam builds them for the host compiler only. re builds
# with its own dune files; the others build with topkg and get one here.
# _vendor/ is a dune root of its own, which raven's workspace ignores.

set -eu
cd "$(dirname "$0")"
rm -rf _vendor
mkdir _vendor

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
