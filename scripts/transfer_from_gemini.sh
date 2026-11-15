#!/bin/bash
# Run from your Mac. Pulls a box's alms + resolved shells from Gemini's
# /scratch down to the matching local flamingo_data layout.
#
# science-bs39 (the fat-queue compute node /scratch is reachable from) isn't
# directly reachable from outside the cluster, so this goes through the
# login node (gemini.science.uu.nl, internally science-bs35) as a jump host.
# That jump is expected to be configured in ~/.ssh/config (see repo notes),
# with ControlMaster/ControlPath/ControlPersist set on both hops so the many
# rsync calls below reuse one authenticated connection instead of each
# re-triggering the full two-hop login.
#
# Usage: ./transfer_from_gemini.sh <BOX_NAME> [FIRST_OBSERVER] [LAST_OBSERVER]
# Example: ./transfer_from_gemini.sh L2p8_m9 0 7

set -e

BOX_NAME="${1:?box name required, e.g. L2p8_m9}"
FIRST="${2:-0}"
LAST="${3:-7}"

REMOTE_USER="frugt001"
REMOTE_HOST="science-bs39"   # must be defined in ~/.ssh/config with ProxyJump gemini-login
REMOTE_ROOT="/scratch/frugt001/${BOX_NAME}"
LOCAL_ROOT="$HOME/Desktop/flamingo_data/${BOX_NAME}"

for i in $(seq "$FIRST" "$LAST"); do
    echo "=== observer $i ==="
    mkdir -p "$LOCAL_ROOT/real_cat_$i"

    echo "  syncing pot_der_alms_4096/ ..."
    rsync -avz --progress \
        "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_ROOT}/real_cat_$i/pot_der_alms_4096/" \
        "$LOCAL_ROOT/real_cat_$i/pot_der_alms_4096/"

    echo "  syncing shells_resolved.hdf5 ..."
    rsync -avz --progress \
        "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_ROOT}/real_cat_$i/shells_resolved.hdf5" \
        "$LOCAL_ROOT/real_cat_$i/shells_resolved.hdf5"
done

echo "all done"
