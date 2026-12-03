#!/usr/bin/env bash
# Frees build cache on Server 2 when no build machine runs. Runs as the runner, with no argument.
# It refuses unless Docker answers and is rootless, no sandbox-* container runs and the platform build lock of
# stack_up.sh can be taken. Then it prunes build cache unused for 72 hours and dangling images, prunes all unused
# build cache when less than 28 GiB is free, and prints the free KiB before and after with one outcome line.
set -euo pipefail

fmt_security='{{range .SecurityOptions}}{{println .}}{{end}}'
fmt_root='{{.DockerRootDir}}'
fmt_names='{{.Names}}'

# The room that stack_up.sh needs after a platform build. stack_up.sh keeps its own 20 GiB guard.
room=$((28 * 1024 * 1024))

refuse() {
  printf 'prune_build_cache: %s; nothing was changed\n' "$1" >&2
  exit 1
}

# prune COMMAND...: one removing call. Its stdout is dropped, its stderr stays, and a failure ends the script here.
prune() {
  "$@" > /dev/null || {
    printf 'prune_build_cache: %s failed\n' "$*" >&2
    exit 1
  }
}

# read_free: sets free_kib to the free KiB of Docker's data folder as a plain decimal integer, or to "" when it
# cannot be read. Every call asks Docker and df again.
read_free() {
  local root avail=""
  free_kib=""
  root=$(docker info --format "$fmt_root" 2> /dev/null) || return 0
  [[ -n $root ]] || return 0
  read -r _ _ _ avail _ < <(df -Pk "$root" | tail -n 1) || true
  # An explicit class: [[:digit:]] and ranges can match other digits in some locales.
  if [[ $avail =~ ^[0123456789]{1,15}$ ]]; then
    free_kib=$((10#$avail))
  fi
}

# show NAME: prints the last read, or unreadable.
show() {
  printf '%s: %s\n' "$1" "${free_kib:-unreadable}"
}

if [[ $# -ne 0 ]]; then
  printf 'usage: prune_build_cache.sh (no argument)\n' >&2
  exit 2
fi

# No here-string below: older bash writes it to a file in TMPDIR, and a refusal before the lock touches no file.
security=$(docker info --format "$fmt_security" 2> /dev/null) || refuse "docker does not answer"
grep -qx 'name=rootless' < <(printf '%s\n' "$security") || refuse "the runner's Docker is not rootless"

names=$(docker ps --format "$fmt_names" 2> /dev/null) || refuse "docker does not answer"
case $'\n'$names in
  *$'\n'sandbox-*) refuse "a build machine is running" ;;
esac

lock=${TMPDIR:-/tmp}/stack_up-platform-build.lock
{ exec 9>> "$lock"; } 2> /dev/null && flock --nonblock 9 ||
  refuse "the platform build lock is held or cannot be taken"

read_free
show before

prune docker builder prune --filter until=72h -f
prune docker image prune -f

read_free
if [[ -n $free_kib ]] && ((10#$free_kib < room)); then
  prune docker builder prune -a -f
fi

read_free
show after
if [[ -n $free_kib ]] && ((10#$free_kib >= room)); then
  printf 'room ok\n'
else
  printf 'room short\n'
fi
