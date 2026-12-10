"""Browser-video experiment core for gymsens Lab.

Real YOLO inference delegates to existing gymsens camera pipeline. The video
is used transiently for this research demo; no user identities are stored.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from types import SimpleNamespace
from typing import Callable

import cv2
import numpy as np

from evaluate import evaluate
from gym_core import Association, Calibration, StationConfig, StationRuntime, save_calibration
from gym_occupancy import get_yolo_models, process_frame

MAX_UPLOAD_BYTES = 150 * 1024 * 1024
MAX_DURATION_SECONDS = 90
MAX_OUTPUT_FRAMES = 240
MAX_STATIONS = 12
MAX_PREVIEW_WIDTH = 1200
MAX_ANALYSIS_WIDTH = 1600
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
MODEL_CHOICES = {"YOLO11 nano (faster)": "yolo11n.pt", "YOLO11 small (stronger)": "yolo11s.pt"}


def video_path(value):
    """Normalize Gradio file objects and verify size before decoding."""
    if isinstance(value, str):
        path = value
    elif isinstance(value, dict):
        path = value.get("path") or value.get("name")
    else:
        path = getattr(value, "name", None)
    if not path or not Path(path).is_file():
        raise ValueError("Upload a video first.")
    p = Path(path)
    if p.suffix.lower() not in VIDEO_EXTS:
        raise ValueError("Please upload a supported video format (MP4, MOV, AVI, MKV, M4V, WebM).")
    if not 0 < p.stat().st_size <= MAX_UPLOAD_BYTES:
        raise ValueError("Video must be nonempty and at most 150 MB.")
    return str(p)


def read_video_info(path):
    path = video_path(path)
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise ValueError("OpenCV could not decode this video. Try a standard H.264 MP4.")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not (0.5 <= fps <= 240) or width < 64 or height < 64 or width > 7680 or height > 4320:
            raise ValueError("Invalid or unsupported video dimensions/frame rate.")
        duration = (count / fps) if count > 0 else None
        if duration is not None and duration > MAX_DURATION_SECONDS + 0.25:
            raise ValueError(f"Trim the video to {MAX_DURATION_SECONDS} seconds or less.")
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Video has no readable frames.")
        if frame.shape[1] != width or frame.shape[0] != height:
            width, height = frame.shape[1], frame.shape[0]
        return {"path": path, "width": width, "height": height, "fps": fps,
                "count": count, "duration": duration, "frame": frame}
    finally:
        cap.release()


def new_layout(info):
    width = min(MAX_PREVIEW_WIDTH, info["width"])
    height = int(round(info["height"] * width / info["width"]))
    return {"path": info["path"], "width": info["width"], "height": info["height"],
            "preview_width": width, "preview_height": height,
            "stations": [], "points": [], "mode": "interaction"}


def require_layout(layout):
    if not isinstance(layout, dict) or not layout.get("path"):
        raise ValueError("Load a video before configuring equipment zones.")
    return layout


def add_point(layout, x, y):
    layout = dict(require_layout(layout))
    px, py = int(x), int(y)
    if not (0 <= px < layout["preview_width"] and 0 <= py < layout["preview_height"]):
        raise ValueError("Click within the video preview.")
    layout["points"] = [*layout["points"], [round(px / layout["preview_width"], 6),
                                                  round(py / layout["preview_height"], 6)]]
    if len(layout["points"]) > 20:
        raise ValueError("Too many polygon vertices. Undo a point or save the zone.")
    return layout


def add_station(layout, name):
    layout = dict(require_layout(layout))
    if layout["mode"] != "interaction":
        raise ValueError("Finish the belongings zone for the previous station first.")
    name = (name or "").strip()[:64]
    sid = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if not sid:
        raise ValueError("Enter an equipment name (e.g. Squat Rack 1).")
    if any(s["id"] == sid for s in layout["stations"]):
        raise ValueError("This equipment name is already configured.")
    if len(layout["stations"]) >= MAX_STATIONS:
        raise ValueError(f"The browser demo supports up to {MAX_STATIONS} stations.")
    poly = [list(p) for p in layout["points"]]
    st = StationConfig(sid, name, poly, poly)
    st.validate()
    layout["stations"] = [*layout["stations"], {"id": sid, "name": name,
                                                    "interaction": poly, "belongings": poly}]
    layout["points"], layout["mode"] = [], "belongings"
    return layout


def save_belongings(layout):
    layout = dict(require_layout(layout))
    if layout["mode"] != "belongings" or not layout["stations"]:
        raise ValueError("Add an interaction zone before saving belongings.")
    if layout["points"]:
        if len(layout["points"]) < 3:
            raise ValueError("Belongings zone requires three or more corners.")
        poly = [list(p) for p in layout["points"]]
    else:
        poly = layout["stations"][-1]["interaction"]
    last = {**layout["stations"][-1], "belongings": poly}
    StationConfig(**last).validate()
    layout["stations"] = [*layout["stations"][:-1], last]
    layout["points"], layout["mode"] = [], "interaction"
    return layout


def undo_point(layout):
    layout = dict(require_layout(layout))
    layout["points"] = layout["points"][:-1]
    return layout


def remove_station(layout):
    layout = dict(require_layout(layout))
    layout["stations"] = layout["stations"][:-1]
    layout["points"], layout["mode"] = [], "interaction"
    return layout


def calibration_from_layout(layout):
    layout = require_layout(layout)
    if layout["mode"] != "interaction" or layout["points"]:
        raise ValueError("Finish the current zone before running analysis.")
    stations = [StationConfig(**s) for s in layout["stations"]]
    calibration = Calibration(layout["width"], layout["height"], stations)
    calibration.validate(layout["width"], layout["height"])
    return calibration


def layout_summary(layout):
    if not layout:
        return "**Step 1:** Upload a short video, then load its first frame."
    if layout["mode"] == "belongings":
        return (f"**Belongings zone for {layout['stations'][-1]['name']}:** click its bag/bottle area, "
                "then press **Save belongings zone**. Or save with no points to reuse its interaction zone.")
    return (f"**{len(layout['stations'])} equipment zones saved.** "
            f"Click 3+ corners where a person would stand to use the next machine "
            f"({len(layout['points'])} points selected), name it, then press **Add equipment**.")


def draw_preview(layout):
    layout = require_layout(layout)
    info = read_video_info(layout["path"])
    frame = cv2.resize(info["frame"], (layout["preview_width"], layout["preview_height"]))
    return cv2.cvtColor(draw_layout(frame, layout), cv2.COLOR_BGR2RGB)


def draw_layout(frame, layout):
    frame = frame.copy()
    h, w = frame.shape[:2]
    overlay = frame.copy()
    for st in layout["stations"]:
        for key, color in (("interaction", (35, 190, 60)), ("belongings", (0, 175, 250))):
            vertices = np.array([[int(x * w), int(y * h)] for x, y in st[key]], dtype=np.int32)
            cv2.fillPoly(overlay, [vertices], color)
            cv2.polylines(frame, [vertices], True, color, 2)
        x, y = st["interaction"][0]
        cv2.putText(frame, st["name"], (max(4,int(x*w)),max(19,int(y*h))),
                    cv2.FONT_HERSHEY_SIMPLEX, .65,(255,255,255),2,cv2.LINE_AA)
    frame = cv2.addWeighted(overlay, .18, frame, .82, 0)
    pending = np.array([[int(x*w), int(y*h)] for x,y in layout["points"]], dtype=np.int32)
    if len(pending) >= 2:
        cv2.polylines(frame, [pending], False, (240, 150, 35), 3)
    for x,y in pending:
        cv2.circle(frame, tuple(map(int,(x,y))), 6, (240,150,35), -1)
    return frame


def annotation_frame(frame, calibration, runtimes, people, items, now, source_resolution):
    out = frame.copy()
    h,w = out.shape[:2]
    fill = out.copy()
    colors={"free":(40,170,70),"occupied":(40,60,220),"unknown":(0,185,245)}
    for st in calibration.stations:
        state=runtimes[st.id].state
        pts=np.asarray([[int(x*w),int(y*h)] for x,y in st.interaction],dtype=np.int32)
        cv2.fillPoly(fill,[pts],colors[state])
    out=cv2.addWeighted(fill,.17,out,.83,0)
    for st in calibration.stations:
        state=runtimes[st.id].state
        pts=np.asarray([[int(x*w),int(y*h)] for x,y in st.interaction],dtype=np.int32)
        cv2.polylines(out,[pts],True,colors[state],2)
        x,y=pts[0]
        cv2.putText(out,f"{st.name}: {state.upper()}",(max(5,int(x)),max(23,int(y))),
                    cv2.FONT_HERSHEY_SIMPLEX,.64,(255,255,255),2,cv2.LINE_AA)
    for person in people:
        x1,y1,x2,y2=person.bbox
        cv2.rectangle(out,(int(x1*w),int(y1*h)),(int(x2*w),int(y2*h)),(235,190,40),2)
    for item in items:
        x1,y1,x2,y2=item.bbox
        p=(int(x1*w),int(y1*h))
        cv2.rectangle(out,p,(int(x2*w),int(y2*h)),(235,60,200),2)
        cv2.putText(out,item.label,(p[0],max(18,p[1]-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,(235,60,200),2)
    cv2.rectangle(out,(0,0),(w,28),(22,24,30),-1)
    cv2.putText(out,f"gymsens Lab | t={now:.1f}s | original {source_resolution[0]}x{source_resolution[1]}",
                (8,20),cv2.FONT_HERSHEY_SIMPLEX,.53,(255,255,255),1,cv2.LINE_AA)
    return out


def load_truth(path, station_ids):
    if not path:
        return None
    p=Path(path)
    if not p.is_file() or p.stat().st_size>1024*1024:
        raise ValueError("Ground-truth file must be a CSV under 1 MB.")
    with p.open(encoding="utf-8-sig", newline="") as f:
        rows=list(csv.DictReader(f))
    if len(rows)>2000 or not rows:
        raise ValueError("Ground truth must include 1–2000 intervals.")
    if not {"station_id","start_s","end_s","state"}.issubset(rows[0]):
        raise ValueError("Truth CSV requires station_id,start_s,end_s,state columns.")
    for row in rows:
        if row["station_id"] not in station_ids:
            raise ValueError(f"Unknown station in CSV: {row['station_id']}")
        if row["state"] not in ("free","occupied","unknown"):
            raise ValueError("Truth state must be free, occupied, or unknown.")
        if not (0<=float(row["start_s"])<float(row["end_s"])<=MAX_DURATION_SECONDS+.1):
            raise ValueError("Invalid truth interval timestamps.")
    return rows


def clear_old_results(root=None, age_seconds=24*3600):
    """Best effort lifecycle cleanup; Gradio may hold its own upload/output cache."""
    root=Path(root or Path(tempfile.gettempdir()) / "gymsens_lab_results")
    if not root.is_dir():return
    for d in root.iterdir():
        try:
            if d.is_dir() and (time.time()-d.stat().st_mtime)>age_seconds:
                shutil.rmtree(d)
        except OSError:pass


def analyze_video(video, layout, truth_file=None, model_name="YOLO11 nano (faster)",
                  process_fps=2.0, progress:Callable|None=None,
                  model_loader=None, process_fn=None):
    """Run the real gymsens detection/policy stack on a small consented clip.

    model_loader/process_fn exist for deterministic unit tests and are not UI inputs.
    """
    info=read_video_info(video)
    layout=require_layout(layout)
    if Path(layout["path"]).resolve()!=Path(info["path"]).resolve():
        raise ValueError("Calibrated zones belong to a different video. Reload the current video.")
    calibration=calibration_from_layout(layout)
    calibration.validate(info["width"],info["height"])
    if model_name not in MODEL_CHOICES:
        raise ValueError("Unknown model selection. Only approved built-in weights are supported.")
    rate=float(process_fps)
    if not 1.0<=rate<=4.0:
        raise ValueError("Processing speed must be between 1 and 4 frames/second.")
    truth=load_truth(truth_file,{s.id for s in calibration.stations})
    analysis_w=min(info["width"], MAX_ANALYSIS_WIDTH)
    analysis_h=max(2,int(round(analysis_w*info["height"]/info["width"])))
    analysis_w-=analysis_w%2;analysis_h-=analysis_h%2
    effective_step=max(1,int(round(info["fps"]/rate)))
    actual_fps=info["fps"]/effective_step
    args=SimpleNamespace(model=MODEL_CHOICES[model_name],item_model=MODEL_CHOICES[model_name],
                         extra_item_model=None,person_conf=.35,person_imgsz=960,
                         item_conf=.35,item_imgsz=960,min_item_pixels=12,item_interval=1.5,
                         enter_seconds=3,exit_seconds=25,free_confirm_seconds=4,
                         item_unattended_limit=300)
    if progress:progress(0,desc="Loading actual YOLO weights (first run may download them)")
    loader=model_loader or get_yolo_models
    people_model,item_model,extra_model=loader(args)
    association=Association(calibration.stations)
    runtimes={s.id:StationRuntime(s) for s in calibration.stations}
    process_fn=process_fn or process_frame
    last_item_check=-1e9
    items_cached=[]
    item_ambiguous={s.id:False for s in calibration.stations}
    result_root=Path(tempfile.gettempdir())/"gymsens_lab_results"
    clear_old_results(result_root)
    result_root.mkdir(exist_ok=True)
    output_dir=Path(tempfile.mkdtemp(prefix="run-",dir=result_root))
    output_video=output_dir/"annotated.mp4"
    output_csv=output_dir/"predictions.csv"
    output_report=output_dir/"report.json"
    output_zones=output_dir/"zones.json"
    cap=cv2.VideoCapture(info["path"])
    if not cap.isOpened():raise ValueError("The video could not be reopened for analysis.")
    writer=None
    predictions=[]
    processed=0
    total_frames=info["count"] if info["count"]>0 else MAX_OUTPUT_FRAMES*effective_step
    try:
        import imageio_ffmpeg
        writer=imageio_ffmpeg.write_frames(str(output_video),(analysis_w,analysis_h),
                                         fps=actual_fps,codec="libx264",quality=6,
                                         pix_fmt_in="rgb24",output_params=["-pix_fmt","yuv420p"])
        writer.send(None)
        frame_idx=0
        while processed<MAX_OUTPUT_FRAMES:
            ok,frame=cap.read()
            if not ok:break
            if frame_idx%effective_step:
                frame_idx+=1
                continue
            now=frame_idx/info["fps"]
            if now>MAX_DURATION_SECONDS+.001:break
            frame_idx+=1
            image=cv2.resize(frame,(analysis_w,analysis_h),interpolation=cv2.INTER_AREA)
            people,items_cached,last_item_check,item_ambiguous=process_fn(
                image,now,calibration,association,runtimes,people_model,
                (item_model,extra_model),args,last_item_check,items_cached,item_ambiguous)
            for st in calibration.stations:
                rt=runtimes[st.id]
                predictions.append({"time_s":round(now,3),"station_id":st.id,
                                    "predicted_state":rt.state,"rule_state":rt.state,
                                    "reason":rt.reason,"model_version":"rules"})
            output_frame=annotation_frame(image,calibration,runtimes,people,items_cached,now,
                                          (info["width"],info["height"]))
            writer.send(cv2.cvtColor(output_frame,cv2.COLOR_BGR2RGB).tobytes())
            processed+=1
            if progress and processed%10==0:
                progress(min(.99,frame_idx/max(total_frames,1)),
                         desc=f"Analyzed {processed} samples ({now:.1f} seconds)")
        if processed==0:raise ValueError("The uploaded video has no decodable samples.")
    except Exception:
        shutil.rmtree(output_dir,ignore_errors=True)
        raise
    finally:
        cap.release()
        if writer is not None:
            try:writer.close()
            except OSError:pass
    with output_csv.open("w",newline="",encoding="utf-8") as f:
        fields=["time_s","station_id","predicted_state","rule_state","reason","model_version"]
        csvwriter=csv.DictWriter(f,fieldnames=fields)
        csvwriter.writeheader();csvwriter.writerows(predictions)
    output_zones.write_text(json.dumps(save_calibration("ignored",info["width"],info["height"],calibration.stations),indent=2),encoding="utf-8")
    metrics=evaluate(predictions,truth) if truth else None
    states={st.id:runtimes[st.id].state for st in calibration.stations}
    report={"kind":"gymsens_lab_video_test","model":MODEL_CHOICES[model_name],
            "original_resolution":[info["width"],info["height"]],
            "analysis_resolution":[analysis_w,analysis_h],"samples":processed,
            "sample_rate_fps":round(actual_fps,2),"length_analyzed_seconds":round((processed-1)/actual_fps,2),
            "final_states":states,"labeled_metrics":metrics,
            "warning":"PRELIMINARY PROTOTYPE: sampled and downscaled offline video; not live 4K accuracy validation."}
    output_report.write_text(json.dumps(report,indent=2),encoding="utf-8")
    table=[[st.name,runtimes[st.id].state,runtimes[st.id].reason] for st in calibration.stations]
    notes=[f"### Analysis completed — {processed} sampled frames",
           f"**Model:** {model_name} · **Analyzed:** {report['length_analyzed_seconds']} seconds "
           f"at {report['sample_rate_fps']} FPS · **Resolution:** {analysis_w}×{analysis_h}",
           "**Limitations:** This is offline research evaluation. Analysis is downscaled and sampled "
           "for browser hosting. It does not represent production 4K performance or prove small-object recognition."]
    if metrics:
        notes.append("**Ground-truth comparison** (sample-based):")
        for sid,m in metrics.items():
            notes.append(f"- `{sid}`: false-free {m['false_free_rate_among_occupied']}, "
                         f"free precision {m['free_precision']}, unknown {m['unknown_fraction']} "
                         f"({m['labeled_samples']} labeled samples)")
    else:
        notes.append("**No accuracy score yet:** add a CSV of independently labeled ground truth. "
                     "The software cannot establish correctness from its own predictions.")
    if progress:progress(1,desc="Finished")
    return (str(output_video),table,"\n\n".join(notes),str(output_csv),
            str(output_report),str(output_zones))
