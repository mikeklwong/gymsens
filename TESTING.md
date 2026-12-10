# gymsens testing and pilot acceptance guide

**Status:** This repository has automated logic/interface tests, **not measured detection accuracy in a real gym**. Do not treat a green CI badge as proof that an occupied station will never be labeled `free`.

## 1. CI / synthetic tests (no camera, no model download)

From the repository root on Python 3.11:

```bash
python -m pip install -r requirements-dev.txt fastapi uvicorn
python -m compileall -q gym_core.py gym_occupancy.py gymsens_api.py gymsens_learning.py evaluate.py
python -m pytest -q
```

The automated suite covers polygon association, time-based occupancy, person track outputs, belongings crop inference contracts, missing-object safeguards, state transitions, video-file output, camera-loss handling, API tenant isolation, preventing prerecorded status from masquerading as live, and supervised learning safeguards. **YOLO responses are stubbed** in these tests; real model weights and cameras are not evaluated here.

## 2. Video inference with actual YOLO weights (operator-run, requires video)

Install `requirements.txt` on a local computer with GUI support. Secure permission to capture and process the scene. Place a consented video at `test.mp4` (do not commit it).

```bash
python gym_occupancy.py probe --source test.mp4 --allow-low-res-prototype
python gym_occupancy.py calibrate --source test.mp4 --allow-low-res-prototype --zones test-zones.json
python gym_occupancy.py run --source test.mp4 --allow-low-res-prototype --zones test-zones.json --history-csv predictions.csv --show
```

**Important:** Actual YOLO weights are downloaded automatically if missing. The physical camera position must remain fixed during the test; equipment calibration should match that recording's aspect ratio and angle. If running headless, omit `--show` but calibrate the zones first on a GUI workstation or prepare a matching normalized calibration JSON. The `--allow-low-res-prototype` flag only bypasses the 4K gate for experiments, not the accuracy limitations of lower-resolution footage.

## 3. Label video ground truth independently

Create `ground_truth.csv` with columns `station_id,start_s,end_s,state`. Station IDs must exactly match the calibration. Times are seconds in the source video, and `[start_s, end_s)` intervals must not overlap for the same station. Label **actual usability** rather than visual proximity. Skip ambiguous intervals by labeling `unknown`; the evaluator omits unknown ground-truth intervals.

Example:

```csv
station_id,start_s,end_s,state
squat_rack_1,0,12,free
squat_rack_1,12,42,occupied
squat_rack_1,42,65,free
```

Run the evaluator:

```bash
python evaluate.py --predictions predictions.csv --truth ground_truth.csv
```

To make evaluation fail (nonzero exit code) if *user-defined* per-station criteria are breached:

```bash
python evaluate.py --predictions predictions.csv --truth ground_truth.csv \
  --max-false-free-rate 0.02 --min-free-precision 0.98 \
  --max-unknown-fraction 0.25 --min-samples 30
```

These example thresholds are **aspirational pilot criteria**, not validated commercial guarantees or a statistical sample-size determination. A station fails evaluation if its labeled prediction coverage is insufficient, and a requested metric cannot be computed without examples of the corresponding condition. Avoid claiming success from a small or single-camera clip.

### Scenario matrix

| Scenario | Expected output / safety check |
|---|---|
| Walk-by near equipment, not using | Should not falsely claim occupancy; if occluded use `unknown` |
| User approaches and uses station | `occupied` after entry dwell |
| User rests between sets | Remains `occupied` |
| User leaves a water bottle or bag | Avoid premature `free`; validate detection recall |
| User leaves completely | `free` only after exit and clear confirmation |
| Two adjacent racks / crossing users | No improper double assignment; ambiguous views use `unknown` |
| Partial body occlusion, mirror, spotting, or cleaning | Prefer `unknown` over false `free` |
| Disconnect, stalled stream, tracker stop | `unknown`, not stale `free` |
| Replay video fed to API | `unknown` (recording is never live) |
| Unseen camera angle, lighting, crowd, equipment type | Evaluate independently; no assumption of transferability |

Keep a separate holdout set from *another day or angle*. For any learning model, use independently verified labels and compare against the rule baseline. The current learning model can veto `free` but cannot override `occupied`/`unknown` to `free`.

## 4. Hardware and field-test prerequisites

- Written gym approval for privacy, camera angle, signage, network setup, scope, and storage policy. Do not record or monitor changing rooms, bathrooms, or unauthorized patrons.
- Compatible RTSP/H.264 (or supported codec) stream at 4K minimum by current production default, with a camera placement that resolves bottles and people at each chosen machine; 4K alone is insufficient for tiny objects.
- Dedicated network/camera permissions and no hardcoded credentials; no third-party app integration until formally authorized.
- A clear recording of positive and negative examples. The standard model does **not** recognize keys; a custom annotated model would be necessary.
- Treat inference hardware/latency and network recovery as separate acceptance measurements. GitHub Actions does not have access to a gym's camera, local GPU, or production RTSP network.

## 5. Risk and status

**Covered by automated tests:** Python core logic, mocked YOLO inference interfaces, simulated state transitions, CSV evaluation, stale-camera behavior, and API contract.

**Not yet validated:** true YOLO/ByteTrack accuracy in a real gym, generalization to varied machine types, missed belongings/keys, physical network/PoE performance, member consent at the pilot location, or claimed business outcomes. These require authorized footage and/or the actual camera.