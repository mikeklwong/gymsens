# gymsens Lab — browser video testing

This is the companion **Gradio + Hugging Face Spaces** interface for `gymsens`. The Python inference engine and FastAPI customer-facing API remain independent; this is a **research/testing app**, not a production gym dashboard.

## What actually works

- Upload an authorized MP4/MOV/AVI/MKV/WebM video (up to 90 seconds, 150 MB).
- Render its first frame, click corners to define 1–12 **interaction polygons**, optionally define separate **belongings polygons**.
- Run the actual `gym_occupancy.process_frame` engine with YOLO11n (fast) or YOLO11s (stronger), ByteTrack and the occupancy timers.
- Watch/download an annotated H.264 video with bounding boxes, labels and equipment occupancy zones.
- Export `predictions.csv`, `report.json`, and `zones.json`.
- Upload ground truth CSV (`station_id,start_s,end_s,state`) to calculate per-equipment **free precision**, **false-free among occupied** and **unknown fraction**.
- Repeat on the same clip with a different approved model to compare outputs. This version **does not accept arbitrary executable software or untrusted model weights uploads**.

**What it doesn't do:** Run actual 4K in the web app (frames are downscaled to <=1600 px); simulate genuine gym activity without input video; autonomously learn correctness from its own predictions; expose webcam/RTSP feeds; guarantee item/key accuracy; automatically show correctness without labels. The web demo does not retrain the supervised model. For deployment/privacy and commercial licensing see main README.

## Run locally

Python 3.11 strongly recommended, and FFmpeg bundled by `imageio-ffmpeg` is used for H.264 outputs.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements-lab.txt
python lab_app.py
```

Open `http://127.0.0.1:7860`. The first YOLO model run downloads weights; CPU inference may be slow even at 1 FPS. Never upload videos without permission.

### First real experiment

1. Record an **approved** 20–60 second fixed-angle shot of an empty and occupied station.
2. Upload it in tab 1 and click **Load first video frame**.
3. Click 3+ corners of the floor area where the machine user stands, type `Squat Rack 1`, click **Save machine interaction zone**.
4. Click 3+ corners around any bag/bottle area and click **Save belongings zone**, or save without points to reuse the interaction area.
5. Tab 2 → YOLO11 nano → **Analyze video with gymsens**. Download annotated video and predictions.
6. Download zones JSON to obtain exact station ID; create truth CSV as below, upload and rerun to score accuracy.

```csv
station_id,start_s,end_s,state
squat_rack_1,0,20,occupied
squat_rack_1,20,40,free
```

Those example labels are illustrative; they must reflect verified activity in the video you process. A rack marked `free` with no truth provided is merely a prediction.

## Publish to Hugging Face Spaces (PRIVATE)

**Current platform caveat:** Hugging Face now requires an eligible paid account to create Gradio/Docker compute Spaces, even if the CPU Basic hardware has no hourly cost. GPU hardware can accrue usage fees. See the official [Spaces overview](https://huggingface.co/docs/hub/spaces-overview). No paid GPU is requested or provisioned by this repo.

**No Hugging Face account/token is connected to ChatGPT at present.** The repository contains a safe opt-in deploy workflow; publishing cannot occur until its owner supplies the account authorization. Avoid sending tokens in chat.

### Easiest: GitHub Actions, no command line needed

1. [Create/sign into Hugging Face](https://huggingface.co/join). Confirm your plan is eligible to create a Gradio Space.
2. Visit [HF Access Tokens](https://huggingface.co/settings/tokens) and create an appropriate fine-grained token with permission to **write a Space** in your own namespace.
3. In GitHub `mikeklwong/gymsens`, go to **Settings → Secrets and variables → Actions → New repository secret**. Name it exactly `HF_TOKEN` and paste the token. **Never put it in a code file, issue, PR, or chat.**
4. Go to [Actions](https://github.com/mikeklwong/gymsens/actions) → **Deploy private gymsens Lab Space** → **Run workflow**. Enter `your_huggingface_username/gymsens-lab` and run it.
5. After the workflow succeeds, open `https://huggingface.co/spaces/<yourname>/gymsens-lab` while signed into Hugging Face. The workflow **creates a private Space** (or updates an existing private Space); it deliberately refuses to update an existing public Space.
6. The first boot may take time to install torch/YOLO; model weights download only on first inference. The CPU-only default may be too slow for 4K and long videos: start with short 720p/1080p clips, 1–2 FPS.

### Alternative: stage files manually or deploy via Python

```bash
python -m pip install huggingface_hub
python scripts/deploy_space.py --dry-run
# Set HF_TOKEN as an environment variable in your own terminal, never in source control.
python scripts/deploy_space.py --space-id yourusername/gymsens-lab
```

The deploy script copies only eight explicit files (`app.py`, `lab_core.py`, core source, evaluator, README card, requirements), ensuring that your main GitHub `.env`, training databases, video clips or credentials cannot accidentally enter the Space. It validates a private target and does not configure expensive GPU hardware.

### Data protection

A private Space restricts who can access the app, but video uploads and generated outputs are still processed/cached on Hugging Face infrastructure. Do **not** use real RWC video until UCF explicitly authorizes this processing location and retention policy. For sensitive pilot footage, prefer local/on-prem inference instead of cloud upload. The lab app has Gradio cache cleanup and its own best-effort 24h result cleanup, but host backups and provider retention are outside its control.

### Troubleshooting

- `ImportError: ultralytics`: install `requirements-lab.txt` / review build logs.
- `Could not decode`: convert to standard H.264 MP4; ensure the first frame is readable.
- `CPU slow`: choose YOLO11 nano, 1 FPS, 20-second clip; optional paid GPU only after permission.
- `No accuracy score`: supply correct labels from an independent reviewer, not software predictions.
- `No station`: ensure all polygons are saved; the interaction zone refers to user's floor position.
- `HF_TOKEN missing`: add the GitHub Actions repository secret. Do not paste tokens in chat.
- `Payment/eligibility`: confirm your Hugging Face plan supports compute Spaces before enabling a paid plan.
