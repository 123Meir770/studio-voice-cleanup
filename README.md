# Studio Voice Cleanup

Turns a video recorded on a phone into something that sounds like it was recorded in a studio, and makes the picture a little clearer. I made this for a Chanukah blessing video: the voice sounded like a phone in a room, and the picture was soft.

I'm not a programmer. I directed the work and checked the results, and the scripts were written with AI help (Grok). Everything runs locally with free, open-source tools, with no paid audio services.

![Before and after](before_after_comparison.png)

## What it does

**Audio**
1. **Notch filters** remove steady hum and whine.
2. **[DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet)** removes background noise and room echo.
3. **Warm EQ** cuts rumble, adds body to the voice and reduces boxiness.
4. **De-esser and light compression** soften harsh "s" sounds and even out the level.
5. **Light reverb** (`rev.py`, about 13% wet, short room) brings back a natural "studio room" feel after the cleanup.
6. **Loudness** is normalized to -13.8 LUFS.

**Video**
- `hqdn3d` for gentle denoise, `cas` for contrast-adaptive sharpening, and a light `unsharp`.

## How to run it

```bash
pip install numpy scipy soundfile deepfilternet
./clean.sh my_phone_video.mp4 cleaned.mp4
# optional: choose your own hum frequencies
NOTCHES="50 100 150" ./clean.sh my_phone_video.mp4 cleaned.mp4
```

You need `ffmpeg` installed. The notch frequencies and EQ amounts in `clean.sh` are starting points, and every recording needs its own tuning by ear. For the original video, the exact notch settings were picked by ear for that recording.

## Background blur experiment (`vid.py`)

`vid.py` was the first version of the picture step. It uses MediaPipe person segmentation to keep the speaker and a fixed menorah area sharp and blur the background. In real footage the mask didn't follow the speaker closely enough, so the final video used the simple sharpen chain above with no blur. The script is kept here as an experiment. Its menorah zone coordinates are specific to that video, and it needs the MediaPipe `selfie_multiclass_256x256.tflite` model in `models/`.

## Not included

No videos or raw recordings are in this repo, to respect the privacy of the people in them.
