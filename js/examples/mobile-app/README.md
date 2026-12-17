# WebEyeTrack mobile app

A responsive app for phones and laptops. No fullscreen, no screen-size setup.

- Tap (or click) 5 dots on a phone, 9 on a larger screen, to calibrate.
- Calibration is kept per screen shape and orientation for the session. Rotate the phone and it reuses the calibration for that orientation, or asks you to calibrate it once.
- "Check accuracy" shows one random dot and reports how far off the gaze was.
- MediaPipe runs on CPU on iPhone and iPad (the GPU delegate gives wrong results there) and on GPU elsewhere, falling back to CPU. Add `?delegate=GPU` or `?delegate=CPU` to the URL to force one.

## Run locally

```bash
cd js
npm ci --ignore-scripts
npm run build
cd examples/mobile-app
npm install
npm run dev   # serves on your LAN; phones need HTTPS for the camera
```

## Deploy

`vercel.json` builds the library first, then this app. On Vercel, set the project's root directory to `js/examples/mobile-app`.
