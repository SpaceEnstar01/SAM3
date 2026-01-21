import os
import torch
import matplotlib.pyplot as plt
from PIL import Image

from sam3.model_builder import build_sam3_video_predictor
from sam3.visualization_utils import (
    prepare_masks_for_visualization,
    visualize_formatted_frame_output,
)

# ---------- paths ----------
image_path = "/media/disk/A/X/lab2/sam3/zexuan/test/cloth.jpg"
output_path = "/media/disk/A/X/lab2/sam3/zexuan/test/test_clothsam3.jpg"

# ---------- build predictor ----------
gpus_to_use = [0] if torch.cuda.is_available() else []
predictor = build_sam3_video_predictor(gpus_to_use=gpus_to_use)

# ---------- start session ----------
response = predictor.handle_request(
    dict(
        type="start_session",
        resource_path=image_path,
    )
)
session_id = response["session_id"]

# ---------- add text prompt ----------
# 必须用“强语义”prompt
prompt_text = "person"   # 可改成 car / dog / bottle / chair
frame_idx = 0

response = predictor.handle_request(
    dict(
        type="add_prompt",
        session_id=session_id,
        frame_index=frame_idx,
        text=prompt_text,
    )
)

# ---------- propagate (关键一步) ----------
outputs_per_frame = {}
for response in predictor.handle_stream_request(
    dict(
        type="propagate_in_video",
        session_id=session_id,
    )
):
    outputs_per_frame[response["frame_index"]] = response["outputs"]

# ---------- visualize ----------
outputs_vis = prepare_masks_for_visualization(outputs_per_frame)

img = Image.open(image_path).convert("RGB")

# plt.figure(figsize=(8, 6))
visualize_formatted_frame_output(
    frame_idx,
    [img],
    outputs_list=[outputs_vis],
    titles=[f"SAM3 result: '{prompt_text}'"],
)

plt.gcf().savefig(output_path, bbox_inches="tight")
plt.close("all")
# plt.axis("off")
# plt.savefig(output_path, bbox_inches="tight")
# plt.close()

print("Saved result to:", output_path)

# ---------- cleanup ----------
predictor.handle_request(
    dict(
        type="close_session",
        session_id=session_id,
    )
)
predictor.shutdown()


