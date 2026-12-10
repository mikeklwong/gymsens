"""End-to-end interface tests for mocked YOLO outputs and stale-camera safety.

These tests do NOT establish accuracy of real YOLO weights on gym footage.
"""
import json
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from gym_core import Association, Calibration, StationConfig, StationRuntime
from gym_occupancy import (
    LatestFrameReader, item_predictions, person_predictions, process_frame, status_payload,
)
from gymsens_api import create_app


class TensorStub:
    def __init__(self, data):
        self.data = np.asarray(data)

    def cpu(self):
        return self

    def numpy(self):
        return self.data

    def int(self):
        return TensorStub(self.data.astype(int))

    def tolist(self):
        return self.data.tolist()


class BoxesStub:
    def __init__(self, xyxy, labels, confidences, ids=None):
        self.xyxy = TensorStub(np.asarray(xyxy, dtype=float).reshape(-1, 4))
        self.conf = TensorStub(confidences)
        self.cls = TensorStub(labels)
        self.id = TensorStub(ids) if ids is not None else None

    def __len__(self):
        return len(self.conf.data)


class ResultStub:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeYolo:
    def __init__(self, boxes, names=None):
        self.boxes = boxes
        self.names = names or {0: "person", 1: "bottle", 2: "backpack", 3: "banana"}
        self.calls = []

    def track(self, frame, **kwargs):
        self.calls.append(("track", kwargs, frame.shape))
        return [ResultStub(self.boxes)]

    def predict(self, crops, **kwargs):
        self.calls.append(("predict", kwargs, [c.shape for c in crops]))
        return [ResultStub(self.boxes) for _ in crops]


def station(sid, rect):
    x1, y1, x2, y2 = rect
    poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    return StationConfig(sid, sid, poly, poly)


def test_yolo_person_output_converts_pixels_to_normalized_footpoint():
    model = FakeYolo(BoxesStub([[100, 30, 300, 430]], [0], [.95], ids=[12]))
    people = person_predictions(model, np.zeros((500, 1000, 3), dtype=np.uint8),
                                SimpleNamespace(person_conf=.35, person_imgsz=960))
    assert len(people) == 1
    assert people[0].track_id == 12
    assert people[0].foot == (0.2, 0.86)
    assert model.calls[0][1]["classes"] == [0]


def test_yolo_item_crops_reject_unlisted_labels_and_keep_global_positions():
    st = station("rack", (.1, .1, .9, .9))
    frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
    model = FakeYolo(BoxesStub([[30, 40, 70, 95]], [1], [.9]))
    args = SimpleNamespace(item_conf=.35, item_imgsz=960, min_item_pixels=12)
    items = item_predictions((model,), frame, Calibration(1000, 1000, [st]), args)
    assert len(items) == 1
    assert items[0].label == "bottle"
    assert .12 < items[0].center[0] < .20
    assert .14 < items[0].center[1] < .22
    assert model.calls[0][1]["classes"] == [1, 2]
    invalid_model = FakeYolo(BoxesStub([[30, 40, 70, 95]], [3], [.9]),
                             names={3: "banana"})
    assert item_predictions((invalid_model,), frame, Calibration(1000, 1000, [st]), args) == []


def test_yolo_item_too_small_is_rejected():
    st = station("rack", (.1, .1, .9, .9))
    model = FakeYolo(BoxesStub([[20, 30, 26, 35]], [1], [.9]))
    args = SimpleNamespace(item_conf=.35, item_imgsz=960, min_item_pixels=12)
    items = item_predictions((model,), np.zeros((1000, 1000, 3), dtype=np.uint8),
                             Calibration(1000, 1000, [st]), args)
    assert items == []


def test_station_timeline_walkby_use_rest_leave_and_reconnect():
    st = station("rack", (.15, .30, .45, .95))
    association = Association([st])
    state = StationRuntime(st)
    args = SimpleNamespace(person_conf=.35, person_imgsz=960,
                           item_conf=.35, item_imgsz=960, min_item_pixels=12,
                           item_interval=1.5, enter_seconds=3, exit_seconds=25,
                           free_confirm_seconds=4, item_unattended_limit=300)
    frame = np.zeros((500, 1000, 3), dtype=np.uint8)
    blank = FakeYolo(BoxesStub([], [], [], ids=[]))
    inside = FakeYolo(BoxesStub([[180, 150, 330, 460]], [0], [.9], ids=[3]))
    outside = FakeYolo(BoxesStub([[600, 150, 750, 460]], [0], [.9], ids=[3]))
    empty_items = FakeYolo(BoxesStub([], [], []))
    last_check = -1e9
    ambiguous = {st.id: False}

    def step(now, model):
        nonlocal last_check, ambiguous
        _, _, last_check, ambiguous = process_frame(
            frame, now, Calibration(1000, 500, [st]), association,
            {st.id: state}, model, (empty_items,), args, last_check, [], ambiguous)
        return state.state

    assert step(0, outside) == "unknown"  # passing by != claimed
    assert step(4.1, outside) == "free"  # clear confirmation
    assert step(5, inside) == "unknown"  # entry dwell
    assert step(8.1, inside) == "occupied"  # user confirmed
    assert step(15, inside) == "occupied"  # resting between sets
    assert step(16, blank) == "occupied"  # exit grace
    assert step(42, blank) == "unknown"  # clear pending
    assert step(46.1, blank) == "free"


def test_camera_reader_clear_frame_on_disconnect():
    reader = LatestFrameReader("unused")
    reader.frame = np.zeros((24, 32, 3), dtype=np.uint8)
    reader.online = True
    reader._mark_offline()
    frame, _, _, online = reader.snapshot()
    assert frame is None
    assert not online


def test_camera_snapshot_disconnect_cannot_expose_last_free():
    st = station("rack", (.1, .1, .5, .8))
    state = StationRuntime(st)
    state.state = "free"
    payload = status_payload(Calibration(3840, 2160, [st]), {"rack": state},
                             3840, 2160, True, camera_online=False,
                             reason="stream_or_inference_stale")
    assert payload["stations"]["rack"]["state"] == "unknown"
    assert payload["camera_online"] is False


def test_api_never_exposes_recorded_video_as_live(tmp_path):
    d = tmp_path / "demo"
    d.mkdir()
    from datetime import datetime, timezone
    payload = {
        "mode": "recorded_video", "camera_online": True,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "stations": {"rack": {"name": "Rack", "state": "free"}},
    }
    (d / "status.json").write_text(json.dumps(payload), encoding="utf-8")
    key = "example-staff-credential-do-not-use"
    client = TestClient(create_app(data_dir=tmp_path,
                   api_keys_json=json.dumps({key: {"gym_id": "demo", "role": "read"}})))
    response = client.get("/v1/gyms/demo/equipment", headers={"X-API-Key": key})
    assert response.status_code == 200
    assert response.json()["stale"] is True
    assert response.json()["equipment"][0]["availability"] == "unknown"


def test_evaluation_cli_fails_on_dangerous_false_free(tmp_path, capsys):
    from evaluate import main
    predictions = tmp_path / "predictions.csv"
    ground_truth = tmp_path / "truth.csv"
    predictions.write_text("time_s,station_id,predicted_state\n1,rack,free\n2,rack,occupied\n", encoding="utf-8")
    ground_truth.write_text("station_id,start_s,end_s,state\nrack,0,4,occupied\n", encoding="utf-8")
    import sys
    original = sys.argv
    try:
        sys.argv = ["evaluate.py", "--predictions", str(predictions), "--truth", str(ground_truth),
                    "--max-false-free-rate", "0"]
        import pytest
        with pytest.raises(SystemExit) as e:
            main()
        assert e.value.code == 1
        assert '"passed": false' in capsys.readouterr().out
        sys.argv = ["evaluate.py", "--predictions", str(predictions), "--truth", str(ground_truth),
                    "--max-false-free-rate", "0.5"]
        main()
        assert '"passed": true' in capsys.readouterr().out
    finally:
        sys.argv = original


def test_evaluator_rejects_missing_coverage(tmp_path, capsys):
    from evaluate import main
    import sys
    predictions = tmp_path / "predictions.csv"
    ground_truth = tmp_path / "truth.csv"
    predictions.write_text("time_s,station_id,predicted_state\n1,other,free\n", encoding="utf-8")
    ground_truth.write_text("station_id,start_s,end_s,state\nrack,0,4,occupied\n", encoding="utf-8")
    original = sys.argv
    try:
        sys.argv = ["evaluate.py", "--predictions", str(predictions), "--truth", str(ground_truth)]
        import pytest
        with pytest.raises(SystemExit) as e:
            main()
        assert e.value.code == 1
        assert "insufficient labeled samples" in capsys.readouterr().out
    finally:
        sys.argv = original