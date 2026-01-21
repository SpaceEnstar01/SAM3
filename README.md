# SAM3-Based Segmentation Applications

This project implements SAM3-based segmentation solutions for various real-world applications including bubble detection, clothing recognition, and other open-vocabulary segmentation tasks, built on Meta's SAM3 model architecture.

## Features

- **Bubble Detection**: Multi-prompt detection system for identifying foam, bubbles, and soap residues in images
- **Clothing Recognition**: Open-vocabulary detection for various clothing items (shirts, pants, jackets, etc.)
- **Flexible Configuration**: Adjustable thresholds and parameters for different use cases
- **Multi-Prompt Strategy**: Evaluates multiple text prompts and selects the best match

## Requirements

- Python 3.8 or higher
- PyTorch 2.0 or higher
- CUDA-compatible GPU (recommended)
- Conda environment manager

## Installation

1. **Clone the repository:**
```bash
git clone <your-repo-url>
cd sam3
```

2. **Create and activate Conda environment:**
```bash
conda create -n Olam python=3.12
conda activate Olam
```

3. **Install dependencies:**
```bash
pip install -e .
```

4. **Install additional dependencies for notebooks (optional):**
```bash
pip install -e ".[notebooks]"
```

## Model Download

Large model files are not tracked in this repository. Please download them from the official SAM3 repository:

- **Model files location**: `zexuan/model/`
  - `model.safetensors` - 3.3GB
  - `sam3.pt` - 3.3GB

**Download instructions:**
1. Request access to SAM3 checkpoints on [Hugging Face](https://huggingface.co/facebook/sam3)
2. Authenticate using `hf auth login` after generating an access token
3. Place the model files in `zexuan/model/` directory

For more information, visit: https://ai.meta.com/sam3/

## Usage

### Bubble Detection

Run the bubble detection script:

```bash
conda activate Olam
cd zexuan/src
python3 verify_realpicture.py
```

**Configuration:**
- Edit `IMAGE_PATH` in `verify_realpicture.py` to specify your image
- Adjust thresholds in the configuration section if needed

### Clothing Recognition

Run the clothing detection script:

```bash
conda activate Olam
cd zexuan/src
python3 verify_cloth.py
```

**Configuration:**
- Edit `IMAGE_PATH` in `verify_cloth.py` to specify your image
- Modify `TEXT_PROMPTS` list to add or remove clothing categories

## Example Output

When running `verify_realpicture.py`, you'll see output like:

```
Image: /media/disk/A/X/lab2/sam3/zexuan/test/15.jpg
----------------------------------------
foam     | score=0.566 | area=0.431 | final=0.2440
sprayed white foam | score=0.552 | area=0.247 | final=0.1366
soap foam | score=0.535 | area=0.252 | final=0.1347
...
----------------------------------------
DETECTED OBJECT: foam
```

**Output Explanation:**
- **score**: Semantic confidence score (0-1) indicating how well the prompt matches the detected region
- **area**: Ratio of detected mask area to total image area (0-1)
- **final**: Combined score calculated as `score × area`, used for ranking prompts
- **DETECTED OBJECT**: The best matching prompt based on the final score

The script evaluates multiple text prompts and selects the one with the highest final score, providing robust detection even when objects are partially visible or have varying appearances.

## Project Structure

```
sam3/
├── zexuan/
│   ├── src/
│   │   ├── verify_realpicture.py  # Bubble detection script
│   │   └── verify_cloth.py        # Clothing detection script
│   ├── test/                      # Test images
│   └── model/                     # Model files (not tracked)
├── examples/                      # SAM3 example notebooks
└── sam3/                          # Core SAM3 implementation
```

## FAQ

**Q: Why am I getting "DETECTED OBJECT: NONE"?**
A: This means no objects met the detection thresholds. Try:
- Lowering `MIN_FINAL_SCORE` or `MIN_SEMANTIC_SCORE`
- Adjusting `MIN_TINY_AREA_RATIO` for smaller objects
- Adding more relevant text prompts to `TEXT_PROMPTS`

**Q: How do I add detection for new object categories?**
A: Create a new script similar to `verify_realpicture.py` or `verify_cloth.py`, and modify the `TEXT_PROMPTS` list with relevant terms for your category.

**Q: Can I use CPU instead of GPU?**
A: Yes, the code automatically falls back to CPU if CUDA is not available, though inference will be significantly slower.

**Q: Where can I find more information about SAM3?**
A: Visit the official SAM3 project page: https://ai.meta.com/sam3/

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on how to contribute to this project.

## License

This project is licensed under the SAM License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

This project is built on **SAM3 (Segment Anything Model 3)** by Meta AI Research. 

For more information about SAM3, please visit:
- **Official Project**: https://ai.meta.com/sam3/
- **Research Paper**: https://ai.meta.com/research/publications/sam-3-segment-anything-with-concepts/
- **Demo**: https://segment-anything.com/

Special thanks to the Meta AI Research team for developing and open-sourcing SAM3.
###2025-12
###和技术的深度交互是个神奇的感觉 