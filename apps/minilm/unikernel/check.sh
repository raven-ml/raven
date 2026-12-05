#!/bin/sh
# Boots the unikernel IMAGE under QEMU with QUERY, and passes when QEMU
# exits 0 and the console ends with the lines, at least one, that HOST,
# the job built for the host, prints for QUERY. The console starts with
# the firmware's and Unikraft's banners, so a guest that stops early
# leaves one in its last lines, and one that fails after the job leaves
# its error there. A guest that never powers off hangs it until
# interrupted.
#
# Usage: check.sh IMAGE HOST QUERY

set -eu
image=$1 host=$2 query=$3
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

"$host" "$query" > "$dir/want"
[ -s "$dir/want" ] || { echo "check.sh: $host printed nothing" >&2; exit 1; }
# -cpu max: nx.cpu needs AVX2, FMA, F16C and BMI2, which QEMU's default CPU
# lacks under TCG (on KVM, -cpu host). -m: the job, a 15 MB image, ran
# with 36M and failed with 34M under TCG; 64M is about 1.8 times that.
qemu-system-x86_64 -nographic -nodefaults -cpu max -m 64M \
  -serial "file:$dir/console" -kernel "$image" -append "\"$query\""
tr -d '\r' < "$dir/console" | tail -n $(wc -l < "$dir/want") > "$dir/got"
diff "$dir/want" "$dir/got"
