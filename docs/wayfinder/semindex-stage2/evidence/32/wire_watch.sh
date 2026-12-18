#!/bin/bash
# evidence/31: sample the wire counters of the Mininet line's switch ports during one run.
#
# Every PERIOD_S seconds, one line per switch port that exists at that moment:
#   - kind "if": /sys/class/net/<if>/ifindex and statistics/{tx_bytes,rx_bytes,tx_packets,
#     rx_packets,tx_dropped}
#   - kind "tc": per traffic-control class on that port (the HTB class of a bandwidth limit),
#     the "Sent <bytes> bytes <pkt> pkt (dropped <n>," numbers of `tc -s class show dev <if>`
# Each line carries its own CLOCK_REALTIME epoch seconds ($EPOCHREALTIME, taken right before
# that port is read), the clock the agents' ts_ms come from.
#
# It only reads counters. Ports appear when Mininet builds the line and vanish at teardown, so a
# port that is missing, or disappears between two reads, is skipped for that tick. The loop ends
# when it is killed or when PARENT_PID is gone, so a killed sweep leaves no root loop behind.
#
# Usage: bash wire_watch.sh OUT PARENT_PID [PERIOD_S] [IFACE_GLOB]
#   OUT is truncated and starts with a header line. IFACE_GLOB defaults to the switch ports.
set -u
export LC_ALL=C  # $EPOCHREALTIME's decimal mark follows the locale

out=$1
parent=$2
period=${3:-0.5}
glob=${4:-'s[0-9]*-eth[0-9]*'}

exec >"$out"
printf 'ts\tkind\tiface\tkey\ttx_bytes\trx_bytes\ttx_packets\trx_packets\ttx_dropped\n'

while kill -0 "$parent" 2>/dev/null; do
  for p in /sys/class/net/$glob; do
    [ -e "$p/ifindex" ] || continue
    ifc=${p##*/}
    ts=$EPOCHREALTIME
    { read -r idx <"$p/ifindex" &&
      read -r txb <"$p/statistics/tx_bytes" &&
      read -r rxb <"$p/statistics/rx_bytes" &&
      read -r txp <"$p/statistics/tx_packets" &&
      read -r rxp <"$p/statistics/rx_packets" &&
      read -r txd <"$p/statistics/tx_dropped"; } 2>/dev/null || continue
    printf '%s\tif\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$ts" "$ifc" "$idx" "$txb" "$rxb" "$txp" "$rxp" "$txd"

    ts=$EPOCHREALTIME
    cls=
    while read -r -a f; do
      case "${f[0]:-}" in
        class) cls="${f[1]}/${f[2]}" ;;
        Sent)
          [ -n "$cls" ] && printf '%s\ttc\t%s\t%s\t%s\t-\t%s\t-\t%s\n' "$ts" "$ifc" "$cls" "${f[1]}" "${f[3]}" "${f[6]%,}"
          cls= ;;
      esac
    done < <(tc -s class show dev "$ifc" 2>/dev/null)
  done
  sleep "$period"
done
