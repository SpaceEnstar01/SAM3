import os
import torch
from PIL import Image
import sam3
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import plot_results
import matplotlib.pyplot as plt

# -------------------------
# 配置区
# -------------------------
IMAGE_PATH = "/media/disk/A/X/lab2/sam3/zexuan/test/kids.jpg"
OUTPUT_PATH = "/media/disk/A/X/lab2/sam3/zexuan/test/kids02_sam3ed.jpg"

TEXT_PROMPTS = [
    "clothes",
    "shirt",
    "pants",
    "jacket",
    "person"
]

CONFIDENCE_THRESHOLD = 0.5
MIN_MASK_AREA_RATIO = 0.01  # mask 占整图面积比例阈值（1%）

# -------------------------
# 设备和 torch 配置
# -------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# -------------------------
# 构建模型
# -------------------------
sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
bpe_path = f"{sam3_root}/sam3/assets/bpe_simple_vocab_16e6.txt.gz"

model = build_sam3_image_model(bpe_path=bpe_path)
model.to(device)
model.eval()

# -------------------------
# 加载图片
# -------------------------
image = Image.open(IMAGE_PATH).convert("RGB")
width, height = image.size
image_area = width * height

# -------------------------
# 构建 processor
# -------------------------
processor = Sam3Processor(model, confidence_threshold=CONFIDENCE_THRESHOLD)
inference_state = processor.set_image(image)

# -------------------------
# 检测函数
# -------------------------
def detect_object_by_text(prompt: str):
    """检测 text prompt 是否存在，返回 detected(bool), score(float), area_ratio(float)"""
    processor.reset_all_prompts(inference_state)

    state = processor.set_text_prompt(
        state=inference_state,
        prompt=prompt
    )

    masks = state.get("masks", None)
    scores = state.get("scores", None)

    if masks is None or len(masks) == 0:
        return False, 0.0, 0.0

    # 取最高置信度的 mask
    best_idx = torch.argmax(scores)
    best_mask = masks[best_idx]
    best_score = scores[best_idx].item()

    # mask 面积比例
    mask_area = (best_mask > 0).sum().item()
    area_ratio = mask_area / image_area

    detected = area_ratio >= MIN_MASK_AREA_RATIO
    return detected, best_score, area_ratio

# -------------------------
# 主检测流程
# -------------------------
print(f"Image: {IMAGE_PATH}")
print("Detection results:")

any_detected = False
for prompt in TEXT_PROMPTS:
    detected, score, area_ratio = detect_object_by_text(prompt)
    if detected:
        any_detected = True
        print(f"[FOUND] {prompt:10s} | score={score:.3f} | area_ratio={area_ratio:.3f}")
    else:
        print(f"[MISS ] {prompt:10s} | score={score:.3f} | area_ratio={area_ratio:.3f}")

# -------------------------
# 输出最终结论
# -------------------------
print("-" * 40)
if any_detected:
    print("Conclusion: CLOTHING / PERSON DETECTED in image.")
else:
    print("Conclusion: NO CLOTHING / PERSON detected.")

# -------------------------
# 可选：保存可视化结果
# -------------------------
plt.figure(figsize=(8, 6))
plot_results(image, inference_state)
plt.axis("off")
plt.savefig(OUTPUT_PATH, bbox_inches="tight")
plt.close()
print("Saved visualized result to:", OUTPUT_PATH)

