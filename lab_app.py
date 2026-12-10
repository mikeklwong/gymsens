"""Gradio frontend for gymsens Lab. Runs real gymsens inference on short clips."""
from __future__ import annotations

import os

import gradio as gr

from lab_core import (
    MODEL_CHOICES, add_point, add_station, analyze_video, draw_preview,
    layout_summary, new_layout, read_video_info, remove_station,
    save_belongings, undo_point,
)


def open_video(video):
    info = read_video_info(video)
    layout = new_layout(info)
    summary = (f"**Loaded:** {info['width']}×{info['height']} · {info['fps']:.1f} FPS"
               + (f" · {info['duration']:.1f} s" if info['duration'] is not None else "")
               + "\n\n" + layout_summary(layout))
    return layout, draw_preview(layout), summary


def select_point(layout, evt: gr.SelectData):
    if not isinstance(evt.index, (tuple, list)) or len(evt.index) != 2:
        raise gr.Error("Click an equipment-zone corner in the preview.")
    x, y = evt.index
    updated = add_point(layout, x, y)
    return updated, draw_preview(updated), layout_summary(updated)


def save_station_ui(layout, name):
    updated = add_station(layout, name)
    return updated, draw_preview(updated), layout_summary(updated)


def save_belongings_ui(layout):
    updated = save_belongings(layout)
    return updated, draw_preview(updated), layout_summary(updated)


def undo_ui(layout):
    updated = undo_point(layout)
    return updated, draw_preview(updated), layout_summary(updated)


def remove_ui(layout):
    updated = remove_station(layout)
    return updated, draw_preview(updated), layout_summary(updated)


def run_ui(video, layout, ground_truth, model_choice, fps, progress=gr.Progress()):
    return analyze_video(video, layout, ground_truth, model_choice, fps, progress)


def create_app():
    with gr.Blocks(title="gymsens Lab · Equipment availability testing",
                   analytics_enabled=False, delete_cache=(3600, 3600)) as demo:
        gr.Markdown(
            "# 🏋️ gymsens Lab\n"
            "**Test gym equipment availability from a video, without a physical camera.** "
            "This research prototype calls the actual YOLO + gymsens occupancy code, "
            "not an animation or simulated prediction."
        )
        gr.Markdown(
            "⚠️ **Video privacy:** Only upload clips you have permission to process. "
            "Gradio and your hosting provider temporarily cache uploaded and annotated video. "
            "Use a **PRIVATE Hugging Face Space** for real gym footage. "
            "Do not use videos from locker rooms, restrooms, or without appropriate consent/authorization."
        )
        zone_state = gr.State(value=None)
        with gr.Tab("1 · Upload and mark machines"):
            with gr.Row():
                with gr.Column(scale=1):
                    source = gr.File(label="Gym test footage", file_types=[".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"],
                                     type="filepath")
                    load = gr.Button("Load first video frame", variant="primary")
                    gr.Markdown("Short clips only: **90 seconds / 150 MB maximum**. "
                                "MP4 (H.264) is recommended. Only the first 12 machines can be annotated in one run.")
                    station_name = gr.Textbox(label="Machine name", placeholder="e.g. Squat Rack 1")
                    save_machine = gr.Button("Save machine interaction zone")
                    save_items = gr.Button("Save belongings zone / reuse machine zone")
                    with gr.Row():
                        undo = gr.Button("Undo corner")
                        remove = gr.Button("Remove last machine")
                    status = gr.Markdown("**Step 1:** Upload a video, then load its first frame.")
                with gr.Column(scale=2):
                    preview = gr.Image(label="Click 3+ corners to draw each equipment zone",
                                       type="numpy", interactive=False, height=510)
                    gr.Markdown("**Green** is the user interaction zone; **amber** is the belongings zone; "
                                "**blue** points are the unfinished polygon. Draw around the floor space "
                                "where a user stands, not just the machine itself.")
        with gr.Tab("2 · Run actual AI detector"):
            with gr.Row():
                model = gr.Dropdown(choices=list(MODEL_CHOICES), value=list(MODEL_CHOICES)[0],
                                    label="Trusted YOLO model size (COCO weights)", interactive=True)
                processing_fps = gr.Slider(1, 4, value=2, step=1,
                                           label="Analyzed frames / second (CPU: start at 1–2)")
            ground_truth = gr.File(label="Optional ground-truth CSV (station_id,start_s,end_s,state)",
                                    file_types=[".csv"], type="filepath")
            gr.Markdown("The pretrained YOLO detector recognizes people and supported belongings. "
                        "It is **not** a pretrained gym-equipment-usage model. "
                        "The existing temporal rules decide equipment availability. "
                        "The learned safety overlay is intentionally disabled for baseline experiments; "
                        "you may compare the two YOLO sizes by running each separately on the same clip.")
            run = gr.Button("Analyze video with gymsens", variant="primary")
            result_note = gr.Markdown("No experiment has been run yet.")
            result_video = gr.Video(label="Annotated result · actual computer-vision output", interactive=False)
            result_table = gr.Dataframe(headers=["Machine", "Final state", "Reason"],
                                        datatype=["str", "str", "str"],
                                        label="Equipment classifications", interactive=False)
            with gr.Row():
                predictions_file = gr.File(label="Predictions CSV")
                report_file = gr.File(label="Analysis report JSON")
                zone_file = gr.File(label="Reusable zone configuration JSON")
        with gr.Tab("3 · Understand test accuracy"):
            gr.Markdown(
                "### How to obtain meaningful results\n"
                "1. Annotate a video with actual **free** and **occupied** intervals, measured in video seconds.\n"
                "2. Use the exact machine IDs shown in the downloaded zone JSON (not just display names).\n"
                "3. Upload the CSV in tab 2 and run the same video again.\n"
                "4. Compare **false-free rate**, **free precision**, and **unknown fraction**. "
                "An empty accuracy report means **no independent labels were supplied**, not 100% accuracy.\n\n"
                "Example ground-truth file:\n"
                "```csv\nstation_id,start_s,end_s,state\n"
                "squat_rack_1,0,20,occupied\n"
                "squat_rack_1,20,40,free\n```\n"
                "**Important limits:** The demo downsizes frames to at most 1600 pixels wide "
                "and samples at 1–4 FPS. Bags and bottles may be missed, and small keys "
                "are **not** supported by standard YOLO weights. Do not infer production 4K accuracy."
            )
        load.click(open_video, inputs=source, outputs=[zone_state, preview, status])
        preview.select(select_point, inputs=zone_state, outputs=[zone_state, preview, status])
        save_machine.click(save_station_ui, inputs=[zone_state, station_name],
                           outputs=[zone_state, preview, status])
        save_items.click(save_belongings_ui, inputs=zone_state,
                         outputs=[zone_state, preview, status])
        undo.click(undo_ui, inputs=zone_state, outputs=[zone_state, preview, status])
        remove.click(remove_ui, inputs=zone_state, outputs=[zone_state, preview, status])
        run.click(run_ui, inputs=[source, zone_state, ground_truth, model, processing_fps],
                  outputs=[result_video, result_table, result_note,
                           predictions_file, report_file, zone_file],
                  concurrency_limit=1)
    return demo


demo = create_app()

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1, max_size=3)
    demo.launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
                server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
                max_file_size="150mb", show_error=True,
                theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"))
