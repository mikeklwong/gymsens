"""Tests for Gradio video testing engine without requiring YOLO downloads."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from gym_core import PersonObs, ItemObs
from lab_core import (
    add_point, add_station, analyze_video, calibration_from_layout, load_truth,
    new_layout, read_video_info, remove_station, save_belongings,
    video_path,
)


def clip(tmp_path, duration=9):
    p=tmp_path / "fixture.mp4"
    w=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*"mp4v"),5,(320,180))
    if not w.isOpened():
        pytest.skip("VideoWriter unavailable")
    for n in range(5*duration):
        frame=np.zeros((180,320,3),dtype=np.uint8)
        cv2.putText(frame,str(n),(15,50),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
        w.write(frame)
    w.release()
    return p


def layout_for(video):
    l=new_layout(read_video_info(video))
    for x,y in ((15,30),(250,30),(250,155),(15,155)):
        l=add_point(l,x,y)
    l=add_station(l,"Squat Rack 1")
    l=save_belongings(l)
    return l


def test_can_click_draw_and_export_calibration(tmp_path):
    p=clip(tmp_path)
    layout=layout_for(str(p))
    calibration=calibration_from_layout(layout)
    assert calibration.stations[0].id=="squat_rack_1"
    assert len(calibration.stations[0].interaction)==4
    assert len(calibration.stations[0].belongings)==4
    assert len(remove_station(layout)["stations"])==0


def test_dont_accept_bad_video_or_stale_layout(tmp_path):
    with pytest.raises(ValueError): video_path(str(tmp_path/"notfound.mp4"))
    bad = tmp_path / "script.py"
    bad.write_text("print(1)")
    with pytest.raises(ValueError, match="supported video format"):
        video_path(str(bad))
    p=clip(tmp_path)
    layout=layout_for(str(p))
    layout["path"]=str(tmp_path/"other.mp4")
    with pytest.raises(ValueError,match="different video"):
        analyze_video(str(p),layout,model_loader=lambda a:(None,None,None))


def test_uploaded_truth_rejects_unsupported_stations(tmp_path):
    path=tmp_path/"truth.csv"
    path.write_text("station_id,start_s,end_s,state\nwrong,0,5,occupied\n")
    with pytest.raises(ValueError,match="Unknown station"):
        load_truth(str(path),{"squat_rack_1"})


def test_video_inference_exports_real_artifacts_with_injected_detector(tmp_path):
    p=clip(tmp_path)
    layout=layout_for(str(p))
    truth=tmp_path/"truth.csv"
    truth.write_text("station_id,start_s,end_s,state\nsquat_rack_1,0,5,occupied\nsquat_rack_1,5,9,free\n")
    calls={"n":0}

    def fake_detector(frame, now, calibration, association, runtimes,
                      people_model, item_models, args, last_item_check, items, ambiguous):
        calls["n"]+=1
        for rt in runtimes.values():
            rt.state="occupied" if now<5 else "free"
            rt.reason="fixture_verified_truth"
        return [PersonObs(1,(.1,.2,.3,.8))] if now<5 else [],[],now,ambiguous

    out_video,table,notes,pred_csv,report,zone_json=analyze_video(
        str(p),layout,str(truth),"YOLO11 nano (faster)",2.0,
        model_loader=lambda args:(object(),object(),None),process_fn=fake_detector)
    assert Path(out_video).is_file() and Path(out_video).stat().st_size>100
    assert Path(pred_csv).is_file() and Path(report).is_file()
    assert "Ground-truth comparison" in notes
    assert table[0][1]=="free"
    body=json.loads(Path(report).read_text())
    assert body["samples"]>10
    assert body["labeled_metrics"]["squat_rack_1"]["false_free_rate_among_occupied"]==0
    assert json.loads(Path(zone_json).read_text())["version"]==2
    with open(pred_csv) as f: assert len(list(csv.DictReader(f)))>10
    assert calls["n"]==body["samples"]
    cap=cv2.VideoCapture(out_video)
    assert cap.isOpened() and cap.read()[0]
    cap.release()
