#!/usr/bin/env bash
# Studio voice + picture cleanup for a phone video.
# Usage: ./clean.sh input.mp4 output.mp4
# Needs: ffmpeg, Python 3 with numpy/scipy/soundfile, and DeepFilterNet (`pip install deepfilternet`).
set -euo pipefail
IN="$1"; OUT="$2"; WORK="$(mktemp -d)"
# Hum/whine notches. Tune these by ear for each recording (60 Hz mains and its harmonics are a common start).
NOTCHES="${NOTCHES:-60 120 180 240}"

# 1) Extract audio at 48 kHz mono (DeepFilterNet's native rate)
ffmpeg -v error -y -i "$IN" -vn -ac 1 -ar 48000 "$WORK/orig.wav"

# 2) Notch filters for steady hum
NF=$(for f in $NOTCHES; do printf 'bandreject=f=%s:width_type=q:w=30,' "$f"; done)
ffmpeg -v error -y -i "$WORK/orig.wav" -af "${NF%,}" "$WORK/pre.wav"

# 3) DeepFilterNet3 noise and room-echo removal
deepFilter "$WORK/pre.wav" -o "$WORK/df"
DF="$(ls "$WORK"/df/*.wav | head -n1)"

# 4) Warm EQ + de-ess: cut low rumble, add a little body, tame boxiness and harsh "s" sounds
ffmpeg -v error -y -i "$DF" -af "highpass=f=80,equalizer=f=180:t=q:w=1:g=2.5,equalizer=f=400:t=q:w=1.2:g=-2,equalizer=f=3000:t=q:w=1:g=1.5,deesser=i=0.4,acompressor=threshold=-20dB:ratio=2.5:attack=10:release=150" "$WORK/chain.wav"

# 5) Light studio reverb (about 13% wet, short room) -> stereo
python3 "$(dirname "$0")/rev.py" "$WORK/chain.wav" "$WORK/rev.wav"

# 6) Loudness to -13.8 LUFS (good for YouTube and phones)
ffmpeg -v error -y -i "$WORK/rev.wav" -af "loudnorm=I=-13.8:TP=-1.0:LRA=11" -ar 48000 "$WORK/final_audio.wav"

# 7) Picture: gentle denoise, contrast-adaptive sharpen, light unsharp; mux the new audio
ffmpeg -v error -y -i "$IN" -i "$WORK/final_audio.wav" -map 0:v:0 -map 1:a:0 \
  -vf "hqdn3d=1.5:1.5:3:3,cas=0.35,unsharp=5:5:0.35:5:5:0" \
  -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -c:a aac -b:a 256k -movflags +faststart "$OUT"
echo "Done: $OUT  (work files in $WORK)"
