#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."                 # this script lives in examples_hcu/commom_patch/
ROOT=$(pwd -P)
# root applying a patch to a checkout owned by another user trips git's
# "dubious ownership" check; whitelist this checkout and its submodule.
GIT=(git -c "safe.directory=$ROOT" -c "safe.directory=$ROOT/3rdparty/Megatron-LM")

YELLOW=${YELLOW:-'\033[33m'}
RESET=${RESET:-'\033[0m'}

log() { echo -e "${YELLOW}[Patch] $*${RESET}"; }
die() { echo -e "${YELLOW}[Patch] ERROR: $*${RESET}" >&2; exit 1; }

DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then
    DRY_RUN=1
    shift
fi
if [ $# -lt 1 ]; then
    die "usage: $0 [--dry-run] <patch-file> [<patch-file> ...]"
fi
PATCHES=("$@")

"${GIT[@]}" rev-parse --git-dir >/dev/null 2>&1 ||
    die "$ROOT is not a usable git repository for user $(id -un)"

for p in "${PATCHES[@]}"; do
    [ -f "$p" ] || die "no such patch: $p"
done

reverts()  { "${GIT[@]}" apply --check -R "$1" 2>/dev/null; }
applies()  { "${GIT[@]}" apply --check    "$1" 2>/dev/null; }
files_of() { "${GIT[@]}" apply --numstat "$1" | awk 'NF >= 3 { $1=""; $2=""; sub(/^ +/, ""); print }'; }

# $1 = repository inside the superproject ("" for the superproject), $2 = path in it
reset_path() {
    local repo=${1:-.} rel=$2
    if "${GIT[@]}" -C "$repo" cat-file -e "HEAD:$rel" 2>/dev/null; then
        "${GIT[@]}" -C "$repo" checkout -- "$rel"
    else
        rm -rf "${1:+$1/}$rel"
    fi
}

# ---- pass A: classify ------------------------------------------------------
todo=()
for p in "${PATCHES[@]}"; do
    if reverts "$p"; then
        [ "$DRY_RUN" = 1 ] && echo "  in place      $p"
    else
        todo+=("$p")
        [ "$DRY_RUN" = 1 ] && echo "  to apply      $p"
    fi
done
if [ ${#todo[@]} -eq 0 ]; then
    log "already applied: ${#PATCHES[@]} patch(es)"
    exit 0
fi

# ---- pass B: forward-apply; the common case resets nothing -----------------
failed=()
for p in "${PATCHES[@]}"; do
    reverts "$p" && continue
    if [ "$DRY_RUN" = 1 ]; then
        applies "$p" && echo "  clean         $p" || { echo "  collides      $p"; failed+=("$p"); }
        continue
    fi
    if "${GIT[@]}" apply "$p" 2>/dev/null; then
        log "applied: $p"
    else
        failed+=("$p")
    fi
done

if [ ${#failed[@]} -eq 0 ]; then
    [ "$DRY_RUN" = 1 ] && { log "dry run: every missing patch applies as is, nothing would be reset"; exit 0; }
    log "synchronized: ${#PATCHES[@]} patch(es)"
    exit 0
fi

# ---- pass C: reset only the files the colliding patches own ----------------
covering=$(for p in "${failed[@]}"; do files_of "$p"; done | sort -u)
[ -n "$covering" ] || die "colliding patches report no files"

log "collides with the current tree, resetting only these files to HEAD:"
for p in "${failed[@]}"; do
    log "  $p"
done
echo "$covering" | sed "s/^/    /"

if [ "$DRY_RUN" = 1 ]; then
    log "dry run: would reset the files above and re-apply ${#PATCHES[@]} patch(es) onto them"
    exit 0
fi

for path in $covering; do
    case "$path" in
        3rdparty/Megatron-LM/*) reset_path 3rdparty/Megatron-LM "${path#3rdparty/Megatron-LM/}" ;;
        *)                      reset_path "" "$path" ;;
    esac || die "cannot reset $path (owner: $(stat -c '%U' "$path" 2>/dev/null || echo '?'))"
done

# Re-apply the whole group, but only onto the files just reset, so hunks sitting
# on untouched files are neither lost nor re-applied.
INCLUDE=()
for path in $covering; do
    INCLUDE+=("--include=$path")
done
for p in "${PATCHES[@]}"; do
    "${GIT[@]}" apply "${INCLUDE[@]}" "$p" ||
        die "cannot apply $p onto a clean tree (the patch itself is stale)"
done
log "synchronized: ${#PATCHES[@]} patch(es) (${#failed[@]} reset)"
