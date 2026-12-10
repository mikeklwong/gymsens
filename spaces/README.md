---
title: gymsens Lab
emoji: 🏋️
colorFrom: blue
colorTo: slate
sdk: gradio
app_file: app.py
pinned: false
short_description: Private browser video testing for gym equipment availability
---

# gymsens Lab

**Research prototype.** Upload permitted short videos, click equipment zones, run real gymsens/YOLO inference, download annotated video and CSV, and optionally evaluate against independently labeled truth.

**PRIVATE SPACE REQUIRED for real gym footage.** Uploads and generated overlays can contain recognizable people and are temporarily cached by Gradio and Hugging Face; follow gym policies, privacy laws, video permissions, and retention requirements. **Do not upload locker-room footage or member footage without authorization.**

- **Performance:** default host CPU, sampled video <= 90 seconds, 150 MB; frames downscaled to 1600px max. This does not validate 4K field deployment.
- **Accuracy:** no labels = no accuracy estimate. Keys are not recognized by standard YOLO; a detected bag/bottle is not proof of ownership.
- **Learning:** the UI deliberately runs the rule-based baseline for comparison. The separate supervised learner only improves after verified staff labels.
- **Model weights:** pre-trained YOLO11 nano or small; download at first inference. Ultralytics licensing may require AGPL compliance or enterprise licensing for commercial use.
- **No arbitrary code or weights uploads:** Only these trusted models are selectable for this first web version.

Source: https://github.com/mikeklwong/gymsens
