import torch
from PIL import Image
import matplotlib.pyplot as plt
from sam3.model_builder import build_sam3_video_predictor
from sam3.visualization_utils import prepare_masks_for_visualization, visualize_formatted_frame_output

# 初始化 SAM3 predictor
gpus_to_use = [0] if torch.cuda.is_available() else []
predictor = build_sam3_video_predictor(gpus_to_use=gpus_to_use)

# 加载图片
image_path = "/media/disk/A/X/lab2/sam3/zexuan/test/test.png"
img = Image.open(image_path).convert("RGB")

# 创建 session
response = predictor.handle_request({"type": "start_session", "resource_path": image_path})
session_id = response["session_id"]

# 添加文本 prompt
prompt_text = "object"
frame_index = 0
response = predictor.handle_request({
    "type": "add_prompt",
    "session_id": session_id,
    "frame_index": frame_index,
    "text": prompt_text
})
outputs = response["outputs"]

# 准备 mask 可视化
outputs_vis = prepare_masks_for_visualization({frame_index: outputs})

# 使用 matplotlib 保存结果
plt.figure(figsize=(8, 6))
visualize_formatted_frame_output(frame_index, [img], outputs_list=[outputs_vis], titles=None)
plt.axis('off')
plt.savefig("/media/disk/A/X/lab2/sam3/zexuan/test/test_sam3ed.png", bbox_inches='tight')
plt.close()

print("输出已保存到 test_sam3ed.png")

# 关闭 session
predictor.handle_request({"type": "close_session", "session_id": session_id})
predictor.shutdown()

