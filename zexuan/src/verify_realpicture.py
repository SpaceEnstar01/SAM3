import os
import torch
from PIL import Image
import sam3
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# -------------------------
# 配置区
# ------------------------1
IMAGE_PATH = "/media/disk/A/X/lab2/sam3/zexuan/test/11.jpg"


TEXT_PROMPTS = [
    "foam",
    "bubbles",
    "soap foam",
    "soap bubbles",
    "frothy foam",
    "foamy surface",
    "bubble clusters",

    "lather",
    "sprayed white foam",
   "powdery white foam",
    "white foamy spray residue",
]



CONFIDENCE_THRESHOLD = 0.5
MIN_AREA_RATIO = 0.005        # 最小 mask 面积（0.5%）
MIN_FINAL_SCORE = 0.001        # 最终判定阈值
MIN_SINGLE_MASK_RATIO = 0.001   # 单个 mask 最小 0.1%

MIN_SEMANTIC_SCORE = 0.3      # 【新增】语义兜底阈值（bubbles）
MIN_TINY_AREA_RATIO = 0.0005 # 【新增】允许的极小面积（0.05%）

# -------------------------
# Torch & device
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
# Processor
# -------------------------
processor = Sam3Processor(model, confidence_threshold=CONFIDENCE_THRESHOLD)
inference_state = processor.set_image(image)

# -------------------------
# 单 prompt 检测
# -------------------------

def evaluate_prompt(prompt: str):
    processor.reset_all_prompts(inference_state)

    state = processor.set_text_prompt(
        state=inference_state,
        prompt=prompt
    )

    masks = state.get("masks")
    scores = state.get("scores")

    if masks is None or len(masks) == 0:
        return 0.0, 0.0, 0.0

    total_area = 0
    valid_mask_count = 0

    for mask in masks:
        area = (mask > 0).sum().item()
        area_ratio = area / image_area

        if area_ratio >= MIN_SINGLE_MASK_RATIO:
            total_area += area
            valid_mask_count += 1

    if total_area == 0:
        return max(scores).item(), 0.0, 0.0

    total_area_ratio = total_area / image_area
    semantic_score = scores.max().item()

    final_score = semantic_score * total_area_ratio

    return semantic_score, total_area_ratio, final_score



# -------------------------
# 主逻辑：选“最可能的语义”
# -------------------------
results = []

for prompt in TEXT_PROMPTS:
    score, area_ratio, final_score = evaluate_prompt(prompt)
    results.append({
        "label": prompt,
        "score": score,
        "area_ratio": area_ratio,
        "final_score": final_score
    })

# 排序
results.sort(key=lambda x: x["final_score"], reverse=True)

best = results[0]

print(f"Image: {IMAGE_PATH}")
print("-" * 40)

for r in results:
    print(
        f"{r['label']:8s} | "
        f"score={r['score']:.3f} | "
        f"area={r['area_ratio']:.3f} | "
        f"final={r['final_score']:.4f}"
    )

print("-" * 40)

# if best["final_score"] >= MIN_FINAL_SCORE:
#     print(f"DETECTED OBJECT: {best['label']}")
# else:
#     print("DETECTED OBJECT: NONE")


if (
    best["final_score"] >= MIN_FINAL_SCORE
    or (
        best["score"] >= MIN_SEMANTIC_SCORE
        and best["area_ratio"] >= MIN_TINY_AREA_RATIO
    )
):
    print(f"DETECTED OBJECT: {best['label']}")
else:
    print("DETECTED OBJECT: NONE")



