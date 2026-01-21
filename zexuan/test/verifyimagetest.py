import os
import torch
import matplotlib.pyplot as plt
from PIL import Image

import sam3
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import plot_results

# -------- paths --------
image_path = "/media/disk/A/X/lab2/sam3/zexuan/test/kids.jpg"
output_path = "/media/disk/A/X/lab2/sam3/zexuan/test/kids01_sam3ed.jpg"

# -------- torch config --------
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

device = "cuda" if torch.cuda.is_available() else "cpu"

# -------- build image model --------
sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
bpe_path = f"{sam3_root}/sam3/assets/bpe_simple_vocab_16e6.txt.gz"

model = build_sam3_image_model(bpe_path=bpe_path)
model.to(device)
model.eval()

# -------- load image --------
image = Image.open(image_path).convert("RGB")

# -------- processor --------
processor = Sam3Processor(model, confidence_threshold=0.5)

# 1. set image
inference_state = processor.set_image(image)

# 2. reset prompts
processor.reset_all_prompts(inference_state)

# 3. text prompt（一定要具体）
inference_state = processor.set_text_prompt(
    state=inference_state,
    prompt="person",   # 可换成 face / shoe / car
)

# -------- visualize & save --------
plt.figure(figsize=(8, 6))
plot_results(image, inference_state)
plt.axis("off")
plt.savefig(output_path, bbox_inches="tight")
plt.close()

print("Saved result to:", output_path)

