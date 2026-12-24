#!/bin/sh
# Installed root-owned. No network, user configuration or model code here.
set -eu
PATH=/usr/bin:/bin
export PATH

snapshot() {
    echo "NB43 compaction $1"
    cat /proc/buddyinfo || :
    grep -E '^(compact_(stall|success|fail|migrate_scanned|free_scanned)|thp_fault_(alloc|fallback)) ' /proc/vmstat || :
}

target=/proc/sys/vm/compact_memory
if [ ! -w "$target" ]; then
    echo "NB43 compaction skipped: compact_memory absent or read-only" >&2
    exit 0
fi
snapshot before
if ! printf '1\n' > "$target"; then
    echo "NB43 compaction failed, API may still start" >&2
    exit 1
fi
snapshot after
