#!/usr/bin/env bash
# Makes the demo meeting: synthetic voices (ffmpeg's flite) with pauses,
# as a 48 kHz WAV that Chrome plays in place of a microphone.
set -euo pipefail
out="${1:-meeting.wav}"
tmp="$(mktemp -d)"
lines=(
  "slt|Good morning everyone. Let's go through the budget for next quarter."
  "rms|Thanks. Marketing needs fifteen thousand cedis for the product launch in February."
  "slt|That works for me. Kofi, can you send the revised budget sheet by Friday?"
  "awb|Yes, I will send it on Friday morning, after finance has checked it."
  "rms|Good. One open question is whether we hire a second designer before March."
  "slt|Let's decide that at next week's meeting, once we see the launch numbers."
)
i=0
: > "$tmp/list.txt"
ffmpeg -loglevel error -y -f lavfi -i anullsrc=r=48000:cl=mono -t 1.2 "$tmp/gap.wav"
ffmpeg -loglevel error -y -f lavfi -i anullsrc=r=48000:cl=mono -t 2.5 "$tmp/lead.wav"
echo "file '$tmp/lead.wav'" >> "$tmp/list.txt"
for l in "${lines[@]}"; do
  voice="${l%%|*}"; text="${l#*|}"
  ffmpeg -loglevel error -y -f lavfi -i "flite=text='${text}':voice=${voice}" -ar 48000 -ac 1 "$tmp/$i.wav"
  echo "file '$tmp/$i.wav'" >> "$tmp/list.txt"
  echo "file '$tmp/gap.wav'" >> "$tmp/list.txt"
  i=$((i + 1))
done
# a long quiet tail: Chrome loops the file, and the demo ends the meeting before it repeats
ffmpeg -loglevel error -y -f lavfi -i anullsrc=r=48000:cl=mono -t 30 "$tmp/tail.wav"
echo "file '$tmp/tail.wav'" >> "$tmp/list.txt"
ffmpeg -loglevel error -y -f concat -safe 0 -i "$tmp/list.txt" -ar 48000 -ac 1 -c:a pcm_s16le "$out"
rm -rf "$tmp"
echo "wrote $out"
