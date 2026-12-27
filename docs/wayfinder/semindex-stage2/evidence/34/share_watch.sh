#!/bin/bash
# evidence/34: during one run, give the body its own share of every rate-limited port, and record
# what each port's classes sent and dropped.
#
# The emulator's bw_set builds one HTB class 5:1 per port, on the host end and the switch end of
# each link, and everything waits in its one queue. MODE says what is put under 5:1 as soon as it appears:
#   none   nothing; only the counters are recorded
#   share  two classes: 5:10 for body packets, guaranteed SHARE % of the rate, served first;
#          5:20 for everything else, the rest. Each queues up to LIMIT packets.
#          Either may use the whole rate while the other is idle, so the link rate is unchanged.
#   equal  share, but the body is not served first: both classes have the same priority
#
# Why LIMIT is 1000: it is the queue 5:1 has by itself (veth's txqueuelen), so the share is the only
# thing that differs from "none".
# 2026-12-25 fix: it was 40, from an assumed send buffer of 212992 bytes. cefnetd's sendto blocks when
# the packets it has queued fill that buffer, which would hold the body before its class. Cefore's
# sysctl file sets 32 MiB, which two full ports (about 4.6 MB) never fill, and in an overload
# test 40 packets cut the goodput to a third, probably by losing fragments of index replies.
#
# A body packet is one whose first name segment is "content" (Interests and Data alike). It is read
# from the CCNx header, not searched for as text: sync replies carry body names in their payload.
# Later IP fragments have no name and fall to 5:20; a 512-byte body is never fragmented.
#
# Usage: bash share_watch.sh OUT PARENT_PID MODE KBIT [SHARE] [LIMIT] [PERIOD_S]
# Runs until killed or PARENT_PID is gone. OUT lines (tab separated):
#   ts  applied|failed  <ns> <iface>
#   ts  tc       <ns> <iface> <class> <sent_bytes> <sent_pkts> <dropped> <queued_pkts>
set -u
export LC_ALL=C

out=$1 parent=$2 mode=$3 kbit=$4 share=${5:-20} limit=${6:-1000} period=${7:-1}

# cBPF: IPv4, not a later fragment, UDP, then past the CCNx fixed+optional headers (their length is
# byte 7), the message TLV and the name TLV: first segment is type 1, length 7, "conten(t)".
BODY_BPF='18,40 0 0 12,21 0 15 2048,40 0 0 20,69 13 0 8191,48 0 0 23,21 0 11 17,177 0 0 14,80 0 0 29,12 0 0 0,7 0 0 0,64 0 0 30,21 0 5 65543,64 0 0 34,21 0 3 1668247156,72 0 0 38,21 0 1 25966,6 0 0 4294967295,6 0 0 0'

# tc in the root namespace (ns "-") or in the host whose shell has this pid.
in_ns() { if [ "$1" = - ]; then shift; "$@"; else nsenter -t "$1" -n "${@:2}"; fi; }

batch() {
  local dev=$1 body_prio=0
  [ "$mode" = equal ] && body_prio=1
  case "$mode" in
    share | equal)
      echo "class add dev $dev parent 5:1 classid 5:10 htb rate $((kbit * share * 10))bit ceil ${kbit}kbit burst 1600 cburst 1600 prio $body_prio quantum 1514"
      echo "class add dev $dev parent 5:1 classid 5:20 htb rate $((kbit * (100 - share) * 10))bit ceil ${kbit}kbit burst 1600 cburst 1600 prio 1 quantum 1514"
      echo "qdisc add dev $dev parent 5:10 handle 10: pfifo limit $limit"
      echo "qdisc add dev $dev parent 5:20 handle 20: pfifo limit $limit"
      echo "filter add dev $dev parent 5: protocol ip prio 1 bpf bytecode \"$BODY_BPF\" flowid 5:10"
      # Without a catch-all, HTB sends unclassified packets past the rate limit.
      echo "filter add dev $dev parent 5: protocol all prio 2 u32 match u32 0 0 flowid 5:20" ;;
  esac
}

declare -A applied=()
exec >"$out"
while kill -0 "$parent" 2>/dev/null; do
  targets=("- -")
  while read -r pid name; do targets+=("$pid ${name#mininet:}"); done \
    < <(ps -eo pid=,args= | awk '$NF ~ /^mininet:h[0-9]+$/ {print $1, $NF}')
  for t in "${targets[@]}"; do
    read -r pid ns <<<"$t"
    cls= dev= sent=
    while read -r d; do
      dev=${d%%@*}
      case "$dev" in s[0-9]*-eth*|h[0-9]*-eth*) ;; *) continue ;; esac
      stats=$(in_ns "$pid" tc -s class show dev "$dev" 2>/dev/null)
      [[ $stats == *"class htb 5:1 "* ]] || continue
      if [ "$mode" != none ] && [ -z "${applied[$ns/$dev]:-}" ]; then
        # One try per port: a half-built port is not the arm it claims to be, so main34.sh
        # refuses the run on "failed" instead of this loop patching it later in the window.
        word=failed
        batch "$dev" | in_ns "$pid" tc -batch - && word=applied
        applied[$ns/$dev]=1
        printf '%s\t%s\t%s\t%s\n' "$EPOCHREALTIME" "$word" "$ns" "$dev"
      fi
      ts=$EPOCHREALTIME
      while read -r -a f; do
        case "${f[0]:-}" in
          class) cls=${f[2]} ;;
          Sent) sent="${f[1]}"$'\t'"${f[3]}"$'\t'"${f[6]%,}" ;;
          backlog) printf '%s\ttc\t%s\t%s\t%s\t%s\t%s\n' "$ts" "$ns" "$dev" "$cls" "$sent" "${f[2]%p}" ;;
        esac
      done <<<"$stats"
    done < <(in_ns "$pid" ip -o link show 2>/dev/null | awk -F': ' '{print $2}')
  done
  sleep "$period"
done
