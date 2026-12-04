#!/bin/sh
# Boots the unikernel under QEMU and passes only when QEMU stops with
# status 33, the code 0x10 the unikernel writes to isa-debug-exit once its
# checks pass (QEMU stops with (code << 1) | 1). Any other status fails:
# 3 and 5 are the unikernel's own failures, 0 means it stopped before
# reporting, 1 that QEMU itself failed, as on a missing image or a bad
# flag, and 124 the timeout.
#
# Usage: check.sh IMAGE [QUERY [extra QEMU flags]]
#
# Under TCG, x86-64 on any host, -cpu max gives nx.cpu its AVX2 floor.

set -u

image=$1
query=${2:-A man is eating pasta.}
[ $# -gt 0 ] && shift
[ $# -gt 0 ] && shift

log=$(mktemp)
timeout 300 qemu-system-x86_64 -accel tcg -cpu max -m 512M \
  -nographic -nodefaults -serial "file:$log" \
  -device isa-debug-exit,iobase=0xf4,iosize=0x04 \
  -kernel "$image" -append "\"$query\"" "$@"
status=$?
cat "$log"
rm -f "$log"
echo "== QEMU status $status"
case $status in
  33) echo "PASS"; exit 0 ;;
  3) why="a check failed" ;;
  5) why="an exception escaped" ;;
  0) why="the unikernel stopped without reporting" ;;
  1) why="QEMU failed before or while booting" ;;
  124) why="timed out after 300 s" ;;
  *) why="unexpected status" ;;
esac
echo "FAIL: status $status, $why; want 33"
exit 1
