# Content Classification System Guide

## Overview

The Content Classification System provides intelligent, automated content understanding for the recommendation engine. It uses 100% free/open-source models to classify, categorize, and assess content quality without any paid APIs.

**Version:** 3.0.0
**License:** Free & Open-Source

---

## Features

### 1. Multi-Label Classification
- **Hierarchical taxonomy** with 20+ parent categories and 80+ children
- **Zero-shot classification** using BART-MNLI (no training required)
- **Automatic universe tagging** (Humanverse/Builderverse/Bridge)
- **Confidence scoring** for all categories

### 2. Topic & Keyword Extraction
- **KeyBERT** for semantic keyword extraction (uses sentence-transformers)
- **RAKE** as statistical fallback
- **Automatic topic distillation** to top 5 relevant themes
- **N-gram support** (unigrams to trigrams)

### 3. Named Entity Recognition
- **Standard NER** via spaCy (people, orgs, places, products)
- **Crypto/tech gazetteers** (chains, tickers, protocols, tools)
- **Gazetteer matching** for domain-specific entities

### 4. Quality & Safety Signals
- **Toxicity detection** (profanity-check)
- **Spam detection** (regex heuristics + pattern matching)
- **Readability metrics** (Flesch reading ease, grade level)
- **NSFW detection** (keyword-based heuristics)
- **PII detection** (Presidio for email, phone, SSN, etc.)
- **Deduplication** (MinHash signatures for near-duplicate detection)

### 5. Rule-Based Adjustments
- **Regex overrides** from `config/labeling_rules.yaml`
- **Entity-based boosting** (e.g., crypto entities → Crypto category)
- **Synonym matching** from taxonomy
- **Score adjustments** and penalties

### 6. Multimodal Support (NEW) 🎨📹
- **Image classification** using CLIP (zero-shot visual classification)
- **Video classification** via frame sampling and aggregation
- **OCR text extraction** from images/videos (pytesseract)
- **Visual + text fusion** (60% visual, 40% text weighting)
- **Supports URLs, file paths, and base64** for images

---

## Quick Start

### 1. Install Dependencies

```bash
# Install classification dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm

# Install Tesseract OCR (for image text extraction)
# macOS:
brew install tesseract

# Ubuntu/Debian:
sudo apt-get install tesseract-ocr

# Windows:
# Download installer from: https://github.com/UB-Mannheim/tesseract/wiki
```

### 2. Run Database Migration

```bash
# Add classification fields to database
alembic upgrade head
```

### 3. Start the Server

```bash
# Development
uvicorn src.app:app --reload

# Production
uvicorn src.app:app --host 0.0.0.0 --port 8000
```

### 4. Classify Content

```bash
curl -X POST http://localhost:8000/classify/ \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Just deployed my first smart contract on Ethereum!",
    "title": "My first deployment"
  }'
```

---

## API Endpoints

### POST `/classify/`

Classify content with full analysis.

**Request:**
```json
{
  "text": "Content text here...",
  "title": "Optional title",
  "url": "https://optional-url.com",
  "enable_zero_shot": true,
  "enable_keywords": true,
  "enable_ner": true,
  "enable_quality": true,
  "enable_rules": true
}
```

**Response:**
```json
{
  "categories": [
    {"name": "Crypto & Web3", "score": 0.87},
    {"name": "DeFi", "score": 0.65}
  ],
  "universe": "builder",
  "universe_confidence": 0.82,
  "topics": ["ethereum", "smart contracts", "deployment"],
  "keywords": [
    {"phrase": "smart contract", "score": 0.91},
    {"phrase": "ethereum", "score": 0.85}
  ],
  "entities": {
    "CHAIN": ["Ethereum"],
    "TICKER": ["ETH"]
  },
  "entity_tags": ["CHAIN:Ethereum", "TICKER:ETH"],
  "quality": {
    "overall_quality": 0.85,
    "toxicity_score": 0.0,
    "spam": {"is_spam": false, "spam_score": 0.0},
    "readability": {"flesch_reading_ease": 65.2, "complexity": "medium"},
    "nsfw": {"is_nsfw": false, "nsfw_score": 0.0},
    "pii": {"has_pii": false},
    "flags": []
  },
  "metadata": {
    "language": "en",
    "length": 48,
    "processing_time_ms": 234.5,
    "applied_rules": ["crypto_tokens"],
    "applied_penalties": []
  }
}
```

### POST `/classify/batch`

Batch classify multiple contents.

**Request:**
```json
{
  "contents": [
    {"text": "First post..."},
    {"text": "Second post...", "title": "Title 2"}
  ],
  "batch_size": 10
}
```

**Response:** Array of classification results (same schema as `/classify/`)

### POST `/classify/moderate`

Quick moderation check (skips classification for speed).

**Request:**
```json
{
  "text": "Content to moderate..."
}
```

**Response:**
```json
{
  "is_safe": true,
  "toxicity_score": 0.05,
  "spam_score": 0.0,
  "nsfw_score": 0.0,
  "has_pii": false,
  "overall_quality": 0.78,
  "flags": [],
  "recommendation": "approve"
}
```

**Recommendations:**
- `approve` - Safe to publish
- `approve_with_pii_warning` - Safe but contains PII
- `reject_toxic` - Contains toxic content
- `reject_spam` - Spam detected
- `flag_nsfw` - NSFW content flagged
- `review_required` - Manual review needed

### GET `/classify/taxonomy`

Get taxonomy structure.

**Response:**
```json
{
  "version": "1.0",
  "categories": {
    "Crypto & Web3": {
      "universe": "builder",
      "children": ["DeFi", "NFTs", "L2 & Scaling"],
      "synonyms": ["crypto", "web3", "blockchain"]
    }
  },
  "universes": {
    "human": "Content about human experiences...",
    "builder": "Content about building, creating...",
    "bridge": "Content bridging both worlds..."
  },
  "total_labels": 87,
  "thresholds": {
    "min_category_confidence": 0.25,
    "bridge_threshold": 0.15
  }
}
```

### POST `/classify/image` 🎨

Classify images using CLIP visual classification + OCR.

**Request:**
```json
{
  "image_source": "https://example.com/image.jpg",  // URL, file path, or base64
  "text": "Optional caption or description",
  "title": "Optional title",
  "extract_ocr": true,
  "include_explanation": false
}
```

**Response:** Same schema as `/classify/` plus:
```json
{
  "metadata": {
    ...
    "media_type": "image",
    "has_text": true,
    "has_ocr": true,
    "ocr_length": 125,
    "visual_confidence": 0.78
  }
}
```

**Supported Image Sources:**
- **URLs**: `https://example.com/image.jpg`
- **File paths**: `/path/to/image.png`
- **Base64**: `data:image/png;base64,iVBORw0KG...` or raw base64 string

**Example:**
```bash
curl -X POST http://localhost:8000/classify/image \
  -H "Content-Type: application/json" \
  -d '{
    "image_source": "https://pbs.twimg.com/media/example.jpg",
    "text": "Check out this crypto chart!",
    "extract_ocr": true
  }'
```

### POST `/classify/video` 📹

Classify videos by sampling frames.

**Request:**
```json
{
  "video_source": "/path/to/video.mp4",  // File path or URL
  "text": "Optional description",
  "title": "Optional title",
  "extract_ocr": true,
  "include_explanation": false
}
```

**How it works:**
1. Samples 5 frames uniformly distributed across video
2. Runs CLIP classification on each frame
3. Aggregates predictions using mean scores
4. Extracts text from frames via OCR (optional)
5. Merges visual + text classifications

**Response:** Same schema as `/classify/image`

**Example:**
```bash
curl -X POST http://localhost:8000/classify/video \
  -H "Content-Type: application/json" \
  -d '{
    "video_source": "/data/demo_video.mp4",
    "text": "Product demo walkthrough",
    "extract_ocr": false
  }'
```

### GET `/classify/health`

Health check for classification service.

**Response includes:**
- `taxonomy_loaded`: bool
- `num_labels`: int
- `clip_available`: bool (multimodal support)

---

## Configuration

### Taxonomy (`config/taxonomy.yaml`)

Defines hierarchical content categories and universe mapping.

**Structure:**
```yaml
version: "1.0"

categories:
  Crypto & Web3:
    universe: builder
    children:
      - DeFi
      - L2 & Scaling
      - NFTs
    synonyms:
      - "crypto"
      - "web3"
      - "airdrop"

  Love & Relationships:
    universe: human
    children:
      - Dating & Romance
      - Breakups & Healing
    synonyms:
      - "relationship"
      - "dating"

universes:
  human: "Content focused on human experiences, emotions, relationships..."
  builder: "Content about building, creating, entrepreneurship, tech..."
  bridge: "Content bridging both - philosophy, personal growth..."

thresholds:
  min_category_confidence: 0.25
  bridge_threshold: 0.15
```

**Adding Categories:**
1. Choose parent category name
2. Set universe (`human`, `builder`, or `bridge`)
3. Add children (optional)
4. Add synonyms for matching
5. Restart server to reload

### Labeling Rules (`config/labeling_rules.yaml`)

Regex-based overrides and penalties.

**Overrides Example:**
```yaml
overrides:
  - name: crypto_tokens
    if:
      regex_any:
        - "\\b(ETH|BTC|SOL)\\b"
        - "\\bairdrop"
    add_categories:
      - "Crypto & Web3"
    set_universe: "builder"
    boost_score: 0.3
```

**Penalties Example:**
```yaml
penalties:
  - name: giveaway_spam
    if:
      regex_any:
        - "\\bWIN\\s+(FREE|\\$\\d+)"
        - "\\bCLICK\\s+HERE\\s+NOW"
    penalty: -0.5  # Reduce quality score
```

**Entity Gazetteers:**
```yaml
entity_gazetteers:
  chains:
    - "Ethereum"
    - "Solana"
    - "Arbitrum"
  tickers:
    - "ETH"
    - "BTC"
    - "SOL"
  defi_protocols:
    - "Uniswap"
    - "Aave"
```

---

## Integration

### Automatic Classification on Ingest

Classification is automatically applied when ingesting content via:

**API:**
```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '[{
    "text": "Content text...",
    "author_id": "user123",
    "media_type": "text"
  }]'
```

**Pipeline:**
```bash
python -m src.pipelines.ingest_contents data/sample_contents.jsonl
```

Classification results are stored in `content_metadata` table:
- `categories` (JSONB)
- `topics` (JSONB array)
- `keywords` (JSONB)
- `entities` (JSONB)
- `entity_tags` (JSONB array)
- `language` (string)
- `quality_score` (float)
- `toxicity_score` (float)
- `spam_score` (float)
- `nsfw_score` (float)
- `has_pii` (boolean)
- `quality_flags` (JSONB array)
- `readability` (JSONB)

### Programmatic Usage

```python
from src.services.content_id import classify_content

result = classify_content(
    text="Just launched our DeFi protocol!",
    title="Launch Announcement",
    url="https://example.com/post/123"
)

print(f"Universe: {result['universe']}")
print(f"Categories: {result['categories'][:3]}")
print(f"Quality: {result['quality']['overall_quality']}")
```

**Batch Classification:**
```python
from src.services.content_id import batch_classify

contents = [
    {"text": "Post 1..."},
    {"text": "Post 2...", "title": "Title 2"},
]

results = batch_classify(contents, batch_size=10)
```

**Explanation:**
```python
from src.services.content_id import explain_classification

explanation = explain_classification(result)
print(explanation)
# 🌐 Universe: BUILDER (confidence: 85.0%)
# 📂 Categories: Crypto & Web3 (0.87), DeFi (0.65)
# 🏷️  Topics: ethereum, smart contracts
# ✅ Quality: 85.0%
```

---

## Models Used

### 1. Zero-Shot Classification
- **Model:** `facebook/bart-large-mnli`
- **Alternative:** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`
- **Task:** Multi-label text classification
- **License:** Apache 2.0

### 2. Keyword Extraction
- **Primary:** KeyBERT (uses `all-MiniLM-L6-v2`)
- **Fallback:** RAKE (statistical)
- **License:** MIT

### 3. Named Entity Recognition
- **Model:** spaCy `en_core_web_sm`
- **License:** MIT

### 4. Quality Assessment
- **Toxicity:** `profanity-check` (linear SVM)
- **PII:** `presidio-analyzer` (regex + NER)
- **Readability:** `textstat` (statistical formulas)
- **Deduplication:** `datasketch` MinHash

### 5. Language Detection
- **Model:** `langdetect` (port of Google's language-detection)

### 6. Multimodal Classification (NEW)
- **Model:** `openai/clip-vit-base-patch32` (CLIP)
- **Task:** Zero-shot image/video classification
- **Size:** ~600MB download
- **License:** MIT
- **OCR:** pytesseract (wrapper for Tesseract OCR engine)
- **Video processing:** OpenCV / imageio

**All models run locally (CPU by default, GPU optional). No external API calls.**

---

## Performance

### Latency (Single Content)

**Text Classification:**
- **Cold start:** ~2-5 seconds (model loading)
- **Warm:** ~200-500ms per content
- **Batch (10 items):** ~2-3 seconds

**Image Classification:**
- **Cold start:** ~5-10 seconds (CLIP model loading ~600MB)
- **Warm:** ~500ms-1.5s per image (CPU)
- **Warm (GPU):** ~100-300ms per image
- **With OCR:** Add ~500ms-2s per image

**Video Classification:**
- **5 frames:** ~3-8 seconds (depends on video length and frame extraction)
- **With OCR:** Add ~2-10s (5 frames × OCR time)

### Optimizations
1. **@lru_cache on model loaders** - Models loaded once and reused
2. **Text truncation** - Zero-shot uses first 512 chars
3. **Batch processing** - Process multiple contents efficiently
4. **Feature flags** - Disable components you don't need

### Scaling
- **Horizontal:** Deploy multiple instances behind load balancer
- **GPU (recommended for multimodal):** CLIP automatically uses GPU if available (torch.cuda)
- **Async:** Wrap classify_content in async task queue (Celery, RQ)
- **Batch images:** Process multiple images in parallel using multiprocessing

---

## Testing

```bash
# Run all classification tests
pytest tests/test_classification.py -v

# Run API tests
pytest tests/test_classify_api.py -v

# Run specific test
pytest tests/test_classification.py::test_classify_crypto_content -v
```

**Test Coverage:**
- Taxonomy loading and mapping
- Zero-shot classification accuracy
- Keyword extraction
- Entity recognition (standard + crypto)
- Quality assessment (toxicity, spam, PII)
- Full classification pipeline
- Batch processing
- API endpoints
- Edge cases (empty, long, special chars)

---

## Troubleshooting

### spaCy Model Not Found
```bash
python -m spacy download en_core_web_sm
```

### Slow Classification
- Check if models are cached (warm start should be <500ms)
- Disable unused features via feature flags
- Use batch processing for multiple items
- Consider GPU if processing large volumes

### Low Category Confidence
- Add more synonyms to taxonomy.yaml
- Add regex overrides in labeling_rules.yaml
- Lower `min_category_confidence` threshold (default 0.25)

### Wrong Universe Assignment
- Check category→universe mapping in taxonomy.yaml
- Add overrides in labeling_rules.yaml with `set_universe`
- Adjust `bridge_threshold` (default 0.15)

### Database Migration Fails
```bash
# Check current revision
alembic current

# Downgrade and retry
alembic downgrade -1
alembic upgrade head
```

---

## Roadmap

### Planned Features
- [ ] **Image classification** using CLIP
- [ ] **Video analysis** with frame sampling
- [ ] **Active learning** - Human feedback loop for label corrections
- [ ] **Admin review UI** - Web interface for reviewing auto-classifications
- [ ] **Custom model training** - Fine-tune on your domain
- [ ] **Multi-language support** - Expand beyond English
- [ ] **Embedding-based clustering** - Auto-discover new categories

### Contributions Welcome
- Add new categories to taxonomy
- Improve regex patterns in labeling rules
- Add domain-specific gazetteers
- Optimize performance
- Write more tests

---

## Examples

### Example 1: Crypto Post
**Input:**
```
Just deployed my first smart contract on Arbitrum!
Gas fees were only $0.15. The L2 experience is incredible.
```

**Output:**
- Universe: `builder` (95% confidence)
- Categories: `Crypto & Web3` (0.89), `L2 & Scaling` (0.72)
- Topics: `arbitrum`, `smart contract`, `gas fees`, `l2`
- Entities: `CHAIN: [Arbitrum]`
- Quality: 0.88

### Example 2: Relationship Post
**Input:**
```
After 3 years together, we decided to take a break.
It's tough but I know it's the right decision for both of us.
Grateful for the growth.
```

**Output:**
- Universe: `human` (88% confidence)
- Categories: `Love & Relationships` (0.85), `Breakups & Healing` (0.71)
- Topics: `relationship`, `growth`, `decision`
- Entities: None
- Quality: 0.82

### Example 3: Startup Post
**Input:**
```
Just closed our Series A! $10M led by a16z.
Hiring 20 engineers. Let's build the future of fintech!
```

**Output:**
- Universe: `builder` (92% confidence)
- Categories: `Startups` (0.91), `Funding & VC` (0.78), `Fintech` (0.65)
- Topics: `series a`, `hiring`, `fintech`, `engineers`
- Entities: `ORG: [a16z]`
- Quality: 0.87

### Example 4: Bridge Content
**Input:**
```
The philosophy of decentralized systems mirrors ancient
concepts of distributed trust in human communities.
```

**Output:**
- Universe: `bridge` (68% confidence)
- Categories: `Philosophy` (0.82), `Crypto & Web3` (0.58), `Society & Culture` (0.51)
- Topics: `philosophy`, `decentralization`, `trust`, `communities`
- Entities: None
- Quality: 0.79

### Example 5: Image with Crypto Chart 🎨
**Input:**
```
Image: https://pbs.twimg.com/media/eth_price_chart.jpg
Text: "ETH breaking $3000! Bullish momentum continues."
```

**Output:**
- Universe: `builder` (91% confidence)
- Categories: `Crypto & Web3` (0.88), `DeFi` (0.72), `Trading` (0.65)
- Topics: `eth`, `price`, `bullish`
- Entities: `TICKER: [ETH]`
- Visual Confidence: 0.84
- OCR Text: "$3,000 ETH/USD +12.5%"
- Quality: 0.86

### Example 6: Product Demo Video 📹
**Input:**
```
Video: /data/demo.mp4 (30 seconds, showing UI walkthrough)
Text: "Check out our new dashboard design!"
```

**Output:**
- Universe: `builder` (79% confidence)
- Categories: `Design & UI/UX` (0.82), `Product` (0.71), `Startups` (0.58)
- Topics: `dashboard`, `design`, `interface`
- Entities: None
- Visual Confidence: 0.77 (averaged across 5 frames)
- OCR Text: "Analytics Dashboard\nRevenue Growth +45%\nUser Retention 89%"
- Quality: 0.88

### Example 7: Meme Image 🖼️
**Input:**
```
Image: meme.jpg (image with text overlay)
No accompanying text
```

**Output:**
- Universe: `human` (82% confidence)
- Categories: `Humor & Memes` (0.89), `Social Media` (0.61)
- Topics: `meme`, `humor`
- Entities: None
- Visual Confidence: 0.91
- OCR Text: "Me: Opens VS Code\nComputer: **fan noises**"
- Quality: 0.92

---

## License

This classification system uses only free and open-source components:
- HuggingFace models (Apache 2.0 / MIT)
- spaCy (MIT)
- KeyBERT (MIT)
- All other dependencies (see requirements.txt)

**No paid APIs. No proprietary models. 100% self-hosted.**

---

## Support

For issues or questions:
1. Check this guide
2. Review test files for examples
3. Check logs (`logs/app.log`)
4. Open issue on GitHub

Happy classifying! 🚀
