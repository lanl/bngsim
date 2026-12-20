#!/usr/bin/env bash
# Install Ubuntu packages on a GitHub-hosted runner: ci/apt_install.sh PKG...
#
# Two things go wrong on hosted runners, and this handles both.
#
# 1. A hung apt-get. One sat in a step for 79 minutes with no output, and only
#    the job's limit ended it. Each apt-get call has 3 minutes, a failed or hung
#    attempt is tried once more after 15 s, and apt waits up to 2 minutes for a
#    dpkg lock (unattended-upgrades on a fresh runner) and retries a download 3
#    times before any of that applies. The calling step should still carry a
#    timeout-minutes of its own.
#
# 2. No Ubuntu archive configured. Some ubuntu-26.04 images ship an empty
#    /etc/apt/sources.list.d/ubuntu.sources (a runner-images bug, December 2026), so
#    `apt-get update` lists only packages.microsoft.com and every install fails
#    with "Unable to locate package". Where that file is empty or missing and
#    /etc/apt/sources.list names no archive either, the standard one is written
#    for this release before anything else. Drop this part once the upstream
#    image is fixed.
set -euo pipefail

if [ "$#" -eq 0 ]; then
  echo "usage: $0 PACKAGE..." >&2
  exit 2
fi

sources=/etc/apt/sources.list.d/ubuntu.sources

has_archive() {
  # A deb822 URIs: line with a value in ubuntu.sources, or an active deb line in
  # sources.list. Any value counts: a healthy hosted runner names no Ubuntu host
  # there but a mirror list, "URIs: mirror+file:/etc/apt/apt-mirrors.txt".
  { [ -s "$sources" ] && grep -Eq '^[[:space:]]*URIs:[[:space:]]*[^[:space:]]' "$sources"; } ||
    { [ -s /etc/apt/sources.list ] &&
      grep -Eq '^[[:space:]]*deb[[:space:]]' /etc/apt/sources.list; }
}

restore_sources() {
  # shellcheck disable=SC1091
  . /etc/os-release
  local codename="${VERSION_CODENAME:?no VERSION_CODENAME in /etc/os-release}"
  local main security keyring=""
  # The archive key's file has been .gpg; look for the name this release uses,
  # and leave Signed-By out where neither is there, so apt uses its trusted keys.
  local k
  for k in /usr/share/keyrings/ubuntu-archive-keyring.gpg /usr/share/keyrings/ubuntu-archive-keyring.pgp; do
    if [ -f "$k" ]; then
      keyring=$'\nSigned-By: '"$k"
      break
    fi
  done
  case "$(dpkg --print-architecture)" in
    amd64 | i386)
      main=http://archive.ubuntu.com/ubuntu/
      security=http://security.ubuntu.com/ubuntu/
      ;;
    *)
      main=http://ports.ubuntu.com/ubuntu-ports/
      security=$main
      ;;
  esac
  echo "::warning::No Ubuntu archive is configured on this runner (empty $sources); writing the standard one for $codename"
  sudo tee "$sources" >/dev/null <<EOF
Types: deb
URIs: $main
Suites: $codename $codename-updates $codename-backports
Components: main restricted universe multiverse$keyring

Types: deb
URIs: $security
Suites: $codename-security
Components: main restricted universe multiverse$keyring
EOF
}

if ! has_archive; then
  restore_sources
fi

opts=(-o DPkg::Lock::Timeout=120 -o Acquire::Retries=3)

attempt() {
  timeout --kill-after=30 180 sudo apt-get "${opts[@]}" update &&
    timeout --kill-after=30 180 sudo apt-get "${opts[@]}" install -y "$@"
}

attempt "$@" || {
  echo "::warning::apt-get failed or hung; trying once more"
  sleep 15
  attempt "$@"
}
