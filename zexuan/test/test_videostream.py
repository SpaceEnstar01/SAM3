import cv2
import torch
from PIL import Image
from sam3.model_builder import build_sam3_video_predictor
from sam3.visualization_utils import prepare_masks_for_visualization, visualize_formatted_frame_output

# 初始化 SAM3 predictor，使用 GPU 0
gpus_to_use = [0] if torch.cuda.is_available() else []
predictor = build_sam3_video_predictor(gpus_to_use=gpus_to_use)

# 打开摄像头
cap = cv2.VideoCapture(0)

# 创建 session，传入 "camera" 作为 resource_path 避免文件检查
response = predictor.handle_request({"type": "start_session", "resource_path": "camera"})
session_id = response["session_id"]

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 转 RGB + PIL
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_frame = Image.fromarray(frame_rgb)

        # 推理单帧（使用 add_frame 替代视频路径）
        outputs = predictor.handle_request({
            "type": "add_frame",
            "session_id": session_id,
            "frame": pil_frame
        })["outputs"]

        # 可视化 mask
        vis_frame = visualize_formatted_frame_output(
            0,
            [pil_frame],
            outputs_list=[prepare_masks_for_visualization({0: outputs})],
            titles=None,
            figsize=(6, 4),
            return_frame=True
        )

        # 显示
        cv2.imshow("SAM3 Real-time", cv2.cvtColor(vis_frame, cv2.COLOR_RGB2BGR))

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    predictor.handle_request({"type": "close_session", "session_id": session_id})
    predictor.shutdown()

