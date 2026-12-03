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

# read_free: sets free_kib to the free KiB of Docker's data folder as decimal digits without leading zeros, of any
# length, or to "" when it cannot be read (a failing df gives no reading). Every call asks Docker and df again.
read_free() {
  local root row avail=""
  free_kib=""
  root=$(docker info --format "$fmt_root" 2> /dev/null) || return 0
  [[ -n $root ]] || return 0
  row=$(df -Pk "$root" | tail -n 1) || return 0
  read -r _ _ _ avail _ < <(printf '%s\n' "$row") || return 0
  # An explicit class: [[:digit:]] and ranges can match other digits in some locales.
  [[ $avail =~ ^[0123456789]+$ ]] || return 0
  free_kib=${avail#"${avail%%[!0]*}"}
  free_kib=${free_kib:-0}
}

# below_room: free_kib is a number below the room. A number with more digits than the room is above it: no wrap.
below_room() {
  [[ -n $free_kib ]] && ((${#free_kib} <= ${#room})) && ((free_kib < room))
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

# The lock stays on descriptor 9 to the end of the script. A refusal prints one line and leaves no file behind.
lock=${TMPDIR:-/tmp}/stack_up-platform-build.lock
lock_refused="the platform build lock is held or cannot be taken"
if [[ -e $lock || -L $lock ]]; then
  # An existing lock is opened read-only: that never creates and never truncates it.
  [[ -f $lock ]] && { exec 9< "$lock"; } 2> /dev/null && flock --nonblock 9 2> /dev/null || refuse "$lock_refused"
else
  # No lock yet: lock a private file, then publish it with ln, which never replaces a lock that appeared meanwhile.
  private=$(mktemp "$lock.XXXXXX" 2> /dev/null) || refuse "$lock_refused"
  { exec 9< "$private"; } 2> /dev/null && flock --nonblock 9 2> /dev/null && ln "$private" "$lock" 2> /dev/null || {
    rm -f -- "$private" 2> /dev/null
    refuse "$lock_refused"
  }
  rm -f -- "$private"
fi

read_free
show before

prune docker builder prune --filter until=72h -f
prune docker image prune -f

read_free
if below_room; then
  prune docker builder prune -a -f
fi

read_free
show after
if [[ -n $free_kib ]] && ! below_room; then
  printf 'room ok\n'
else
  printf 'room short\n'
fi
