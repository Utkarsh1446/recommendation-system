# Multimodal Classification Setup Guide

Complete setup instructions for image and video classification using CLIP and OCR.

---

## Prerequisites

- Python 3.11+
- 2GB+ free disk space (for CLIP model download)
- 4GB+ RAM recommended
- GPU (optional but recommended for better performance)

---

## Installation

### 1. Install Python Dependencies

```bash
# Install all dependencies including multimodal
pip install -r requirements.txt
```

This will install:
- `torch` + `transformers` (for CLIP)
- `Pillow` (image processing)
- `opencv-python` (video frame extraction)
- `imageio` + `imageio-ffmpeg` (alternative video reader)
- `pytesseract` (OCR wrapper)
- `ftfy` + `regex` (CLIP dependencies)

### 2. Install Tesseract OCR

Tesseract is required for text extraction from images/videos.

**macOS:**
```bash
brew install tesseract
```

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install tesseract-ocr
```

**Windows:**
1. Download installer from: https://github.com/UB-Mannheim/tesseract/wiki
2. Run installer (default location: `C:\Program Files\Tesseract-OCR`)
3. Add to PATH:
   ```bash
   setx PATH "%PATH%;C:\Program Files\Tesseract-OCR"
   ```

**Verify installation:**
```bash
tesseract --version
# Should output: tesseract 5.x.x
```

### 3. Install FFmpeg (for video support)

**macOS:**
```bash
brew install ffmpeg
```

**Ubuntu/Debian:**
```bash
sudo apt-get install ffmpeg
```

**Windows:**
1. Download from: https://ffmpeg.org/download.html
2. Extract and add to PATH

### 4. Download CLIP Model (Optional Pre-download)

The CLIP model (~600MB) will be downloaded automatically on first use. To pre-download:

```python
from transformers import CLIPModel, CLIPProcessor

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

print("CLIP model downloaded successfully!")
```

Models are cached in `~/.cache/huggingface/`

---

## GPU Setup (Optional)

For 5-10x faster image/video classification, enable GPU:

### Check GPU Availability

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU count: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
```

### Install GPU PyTorch (if not already)

**CUDA 11.8:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**CUDA 12.1:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**ROCm (AMD):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm5.6
```

The CLIP model will automatically use GPU if available.

---

## Verify Installation

### 1. Check All Dependencies

```bash
python -c "
import torch
import transformers
import PIL
import cv2
import imageio
import pytesseract
print('✅ All multimodal dependencies installed!')
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
"
```

### 2. Test CLIP Model Loading

```bash
python -c "
from src.services.content_id.multimodal import get_clip_model

print('Loading CLIP model...')
model, processor = get_clip_model()

if model is not None:
    print('✅ CLIP model loaded successfully!')
    import torch
    device = next(model.parameters()).device
    print(f'Running on: {device}')
else:
    print('❌ CLIP model failed to load')
"
```

### 3. Test OCR

```bash
python -c "
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from src.services.content_id.multimodal import extract_text_from_image

# Create test image with text
img = Image.new('RGB', (400, 100), color='white')
draw = ImageDraw.Draw(img)
draw.text((10, 30), 'Hello OCR!', fill='black')

text = extract_text_from_image(img)
print(f'Extracted text: {repr(text)}')

if 'Hello' in text or 'OCR' in text:
    print('✅ OCR working!')
else:
    print('⚠️ OCR may not be working correctly')
"
```

### 4. Test Full Classification

```bash
python -c "
from PIL import Image
import numpy as np
from src.services.content_id import classify_multimodal_content

# Create random test image
img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
img = Image.fromarray(img_array)

print('Classifying test image...')
result = classify_multimodal_content(
    media_source=img,
    media_type='image',
    text='This is a test image about technology',
    extract_ocr=False  # Skip OCR for speed
)

print(f'✅ Classification successful!')
print(f'Universe: {result[\"universe\"]}')
print(f'Categories: {len(result[\"categories\"])}')
print(f'Processing time: {result[\"metadata\"][\"processing_time_ms\"]}ms')
"
```

---

## Configuration

### 1. Change CLIP Model

To use a different CLIP model, edit `src/services/content_id/multimodal.py`:

```python
# Default
CLIP_MODEL = "openai/clip-vit-base-patch32"  # 600MB, fast

# Larger model (better accuracy, slower)
CLIP_MODEL = "openai/clip-vit-large-patch14"  # 1.7GB
```

### 2. Adjust Video Frame Sampling

Edit `src/services/content_id/multimodal.py`:

```python
# In classify_video function
frames = sample_video_frames(video_source, num_frames=5)  # Change 5 to desired number
```

More frames = better accuracy but slower.

### 3. Configure Visual/Text Fusion Weights

Edit `src/services/content_id/fuse.py`:

```python
# In classify_multimodal_content function
merged_categories = _merge_category_scores(
    visual_categories,
    text_categories,
    visual_weight=0.6,  # Adjust: 0.0-1.0
    text_weight=0.4,    # Should sum to 1.0
)
```

---

## Usage Examples

### 1. Classify Image from URL

```python
from src.services.content_id import classify_multimodal_content

result = classify_multimodal_content(
    media_source="https://example.com/crypto_chart.jpg",
    media_type="image",
    text="ETH breaking $3000!",
    extract_ocr=True,
)

print(f"Universe: {result['universe']}")
print(f"Categories: {result['categories'][:3]}")
print(f"OCR Text: {result['metadata']['ocr_length']} chars")
```

### 2. Classify Image from File

```python
result = classify_multimodal_content(
    media_source="/path/to/image.jpg",
    media_type="image",
    extract_ocr=True,
)
```

### 3. Classify Image from Base64

```python
import base64
from PIL import Image
import io

# Convert image to base64
with open("image.jpg", "rb") as f:
    base64_str = base64.b64encode(f.read()).decode()

result = classify_multimodal_content(
    media_source=base64_str,
    media_type="image",
)
```

### 4. Classify Video

```python
result = classify_multimodal_content(
    media_source="/path/to/video.mp4",
    media_type="video",
    text="Product demo walkthrough",
    extract_ocr=False,  # Skip OCR for speed
)

print(f"Visual confidence: {result['metadata']['visual_confidence']}")
```

### 5. Via API

```bash
# Classify image
curl -X POST http://localhost:8000/classify/image \
  -H "Content-Type: application/json" \
  -d '{
    "image_source": "https://example.com/image.jpg",
    "text": "Optional caption",
    "extract_ocr": true
  }'

# Classify video
curl -X POST http://localhost:8000/classify/video \
  -H "Content-Type: application/json" \
  -d '{
    "video_source": "/path/to/video.mp4",
    "text": "Optional description",
    "extract_ocr": false
  }'
```

---

## Troubleshooting

### Issue: "CLIP model failed to load"

**Cause:** Model download failed or insufficient disk space

**Solution:**
```bash
# Check disk space
df -h

# Manually download model
python -c "
from transformers import CLIPModel, CLIPProcessor
CLIPModel.from_pretrained('openai/clip-vit-base-patch32')
CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
"

# Check cache
ls -lh ~/.cache/huggingface/hub/
```

### Issue: "pytesseract.TesseractNotFoundError"

**Cause:** Tesseract not installed or not in PATH

**Solution:**
```bash
# Check if installed
tesseract --version

# If not found, install (see Installation section above)

# macOS: Find path
which tesseract

# Set path manually in Python
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r'/usr/local/bin/tesseract'
```

### Issue: "OpenCV failed to open video"

**Cause:** Codec not supported or FFmpeg not installed

**Solution:**
```bash
# Install FFmpeg
brew install ffmpeg  # macOS
sudo apt-get install ffmpeg  # Ubuntu

# Try alternative video reader (imageio)
# Edit multimodal.py to prefer imageio over cv2
```

### Issue: OCR extracts gibberish

**Cause:** Low image quality or wrong language

**Solution:**
- Increase image resolution before OCR
- Install language data packs:
  ```bash
  # List available languages
  tesseract --list-langs

  # Install additional languages (macOS)
  brew install tesseract-lang
  ```

### Issue: "CUDA out of memory"

**Cause:** GPU memory insufficient

**Solution:**
```python
# Process on CPU instead
import torch
torch.cuda.is_available = lambda: False

# Or use smaller CLIP model
# Change CLIP_MODEL to "openai/clip-vit-base-patch16"
```

### Issue: Slow classification (>10s per image)

**Cause:** Running on CPU

**Solution:**
- Enable GPU (see GPU Setup above)
- Disable OCR: `extract_ocr=False`
- Use smaller CLIP model
- Reduce video frame count

---

## Performance Benchmarks

**Hardware:** M1 MacBook Pro (CPU only)

| Task | Cold Start | Warm | With OCR |
|------|------------|------|----------|
| Image classification | ~8s | ~1.2s | ~2.5s |
| Video (5 frames) | ~12s | ~6s | ~15s |

**Hardware:** NVIDIA RTX 3090 (GPU)

| Task | Cold Start | Warm | With OCR |
|------|------------|------|----------|
| Image classification | ~10s | ~200ms | ~1.5s |
| Video (5 frames) | ~15s | ~1.5s | ~8s |

---

## Production Deployment

### 1. Pre-load Models at Startup

Models are automatically loaded in `src/app.py`. Ensure sufficient startup time:

```python
# In app.py
@app.on_event("startup")
def on_startup():
    # ... other models ...

    # Preload CLIP (may take 5-10s on first run)
    from src.services.content_id.multimodal import get_clip_model
    get_clip_model()
```

### 2. GPU Deployment

```yaml
# docker-compose.yml
services:
  app:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

### 3. Async Processing

For high-volume production, use async task queue:

```python
from celery import Celery

celery_app = Celery('tasks', broker='redis://localhost:6379')

@celery_app.task
def classify_image_async(image_url):
    return classify_multimodal_content(
        media_source=image_url,
        media_type="image"
    )

# Submit task
result = classify_image_async.delay("https://example.com/image.jpg")
```

### 4. Caching

Cache classification results to avoid reprocessing:

```python
import hashlib
from functools import lru_cache

@lru_cache(maxsize=1000)
def classify_cached(image_url):
    return classify_multimodal_content(image_url, "image")
```

---

## Next Steps

1. ✅ Verify installation (run all test commands above)
2. ✅ Test with sample images/videos
3. ✅ Adjust configuration for your use case
4. ✅ Enable GPU for production
5. ✅ Set up monitoring and logging
6. ✅ Implement caching/async processing

---

## Additional Resources

- **CLIP Paper:** https://arxiv.org/abs/2103.00020
- **CLIP Model Card:** https://huggingface.co/openai/clip-vit-base-patch32
- **Tesseract Documentation:** https://tesseract-ocr.github.io/
- **OpenCV Documentation:** https://docs.opencv.org/
- **Classification Guide:** See `CLASSIFICATION_GUIDE.md`

---

**Questions?** Check `CLASSIFICATION_GUIDE.md` or open an issue.

Happy classifying! 🎨📹🚀
