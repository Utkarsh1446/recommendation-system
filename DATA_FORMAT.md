# Data Format Requirements

This document specifies the exact data formats required to use the Emotion-Aware Recommendation Engine. All formats use standard JSON structures with specific field requirements.

---

## Table of Contents

1. [Content Ingestion Format](#1-content-ingestion-format)
2. [Multimodal Classification Format (NEW)](#2-multimodal-classification-format-new)
3. [User Creation Format](#3-user-creation-format)
4. [Interaction Recording Format](#4-interaction-recording-format)
5. [Recommendation Request Format](#5-recommendation-request-format)
6. [Response Formats](#6-response-formats)
7. [Batch Import Format (JSONL)](#7-batch-import-format-jsonl)
8. [Field Specifications](#8-field-specifications)
9. [Validation Rules](#9-validation-rules)

---

## 1. Content Ingestion Format

### API Endpoint: `POST /ingest`

### Request Body (JSON Array)

```json
[
  {
    "text": "string (required)",
    "media_type": "text|image|video|audio|link (optional, default: text)",
    "author_id": "string (required)",
    "topic": "string (optional)",
    "raw_meta": {} (optional, JSON object)
  }
]
```

### Example

```json
[
  {
    "text": "Rise and grind! 5 habits that changed my founder journey forever.",
    "media_type": "text",
    "author_id": "builder001",
    "topic": "startups"
  },
  {
    "text": "Late night thoughts: what if we rebuilt social media around reputation?",
    "media_type": "text",
    "author_id": "builder012",
    "topic": "reflection",
    "raw_meta": {
      "source": "twitter",
      "engagement_count": 1500
    }
  }
]
```

### Field Details

| Field | Type | Required | Description | Constraints |
|-------|------|----------|-------------|-------------|
| `text` | string | ✅ Yes | Main content text | Min 1 char, max 10,000 chars recommended |
| `media_type` | enum | ❌ No | Content type | One of: `text`, `image`, `video`, `audio`, `link`. Default: `text` |
| `author_id` | string | ✅ Yes | Unique author identifier | Max 255 chars |
| `topic` | string | ❌ No | Content topic/category | Max 255 chars. Helps with initial categorization |
| `raw_meta` | object | ❌ No | Additional metadata | Any valid JSON object. Stored as-is for future use |

### What Happens During Ingestion

1. **Text is required** - The system generates:
   - Semantic embedding (384-dim vector via sentence-transformers)
   - Emotional analysis (7 emotions via HuggingFace)
   - Sentiment scores (positive/neutral/negative)
   - **Content classification** (zero-shot, keywords, entities, quality)

2. **Auto-generated fields** (you don't provide these):

   **Emotion & Tone:**
   - `primary_emotion` - Detected from text (e.g., "joy", "sadness")
   - `secondary_emotion` - Second-highest emotion
   - `tone` - Inferred tone (e.g., "warm", "assertive", "neutral")
   - `energy_level` - Inferred energy ("high", "medium", "low")
   - `category` - Legacy content category (e.g., "startups", "relationships", "humor")
   - `ideal_time_slot` - Best time to show (e.g., "8-10" for morning motivation)

   **Universe & Intent:**
   - `universe` - Content universe ("humanverse", "builderverse", "bridge")
   - `intent` - For builder content ("teach", "flex", "question", "reflect", "meme")
   - `cognitive_depth` - Depth level ("surface", "deep")

   **Classification (NEW in v3.0):**
   - `categories` - Multi-label taxonomy categories with scores (e.g., [{"name": "Crypto & Web3", "score": 0.87}])
   - `topics` - Top topic keywords extracted (e.g., ["ethereum", "smart contracts"])
   - `keywords` - Ranked keywords with scores
   - `entities` - Named entities by type (e.g., {"CHAIN": ["Ethereum"], "PERSON": ["Vitalik"]})
   - `entity_tags` - Flat entity tags (e.g., ["CHAIN:Ethereum", "TICKER:ETH"])
   - `language` - Detected language (ISO code, e.g., "en")
   - `quality_score` - Overall quality (0-1, higher is better)
   - `toxicity_score` - Toxicity level (0-1, 0=clean)
   - `spam_score` - Spam likelihood (0-1)
   - `nsfw_score` - NSFW likelihood (0-1)
   - `has_pii` - Whether content contains PII (boolean)
   - `quality_flags` - Quality issues (e.g., ["toxic", "spam"])
   - `readability` - Readability metrics (Flesch score, grade level, complexity)

3. **Indexed in FAISS** - For fast semantic search

### Response Format

```json
{
  "ingested": 2,
  "total": 2
}
```

---

## 2. Multimodal Classification Format (NEW)

The system supports **image and video classification** using CLIP visual models and OCR text extraction. This section covers the data formats for multimodal content.

### 2.1 Image Classification

#### API Endpoint: `POST /classify/image`

#### Request Body (JSON)

```json
{
  "image_source": "string (required)",
  "text": "string (optional)",
  "title": "string (optional)",
  "extract_ocr": "boolean (optional, default: true)",
  "include_explanation": "boolean (optional, default: false)"
}
```

#### Example: Image URL

```json
{
  "image_source": "https://example.com/crypto_chart.jpg",
  "text": "ETH breaking $3000! Bullish momentum continues.",
  "extract_ocr": true
}
```

#### Example: Image File Path

```json
{
  "image_source": "/path/to/local/image.jpg",
  "text": "Product screenshot",
  "extract_ocr": true
}
```

#### Example: Base64 Image

```json
{
  "image_source": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA...",
  "text": "Uploaded image",
  "extract_ocr": false
}
```

#### Field Details

| Field | Type | Required | Description | Constraints |
|-------|------|----------|-------------|-------------|
| `image_source` | string | ✅ Yes | Image URL, file path, or base64 string | Valid URL (http/https), absolute file path, or base64 (with or without data URI prefix) |
| `text` | string | ❌ No | Accompanying caption/description | Max 10,000 chars. Merged with visual classification |
| `title` | string | ❌ No | Image title | Max 500 chars |
| `extract_ocr` | boolean | ❌ No | Extract text from image via OCR | Default: `true`. Adds 500ms-2s processing time |
| `include_explanation` | boolean | ❌ No | Include human-readable explanation | Default: `false` |

#### Image Format Requirements

| Aspect | Requirement |
|--------|-------------|
| **Formats** | JPEG, PNG, GIF, BMP, WEBP |
| **Min Resolution** | 224x224 pixels (CLIP input size) |
| **Max Resolution** | No hard limit, but resized to 224x224 for classification |
| **Max File Size** | 50MB recommended for reasonable processing time |
| **Color Space** | RGB (automatically converted if grayscale) |

#### What Happens During Image Classification

1. **Image Loading**:
   - Downloaded (if URL) or loaded from file/base64
   - Converted to RGB PIL Image
   - Resized to 224x224 for CLIP

2. **Visual Classification**:
   - CLIP model classifies image into taxonomy categories
   - Returns top 10 categories with confidence scores
   - Visual confidence calculated as mean score

3. **OCR Text Extraction** (if enabled):
   - Tesseract extracts text from image
   - OCR text added to full_text for additional classification

4. **Text Classification** (if text/OCR provided):
   - Zero-shot classification on combined text
   - Keyword extraction
   - Named entity recognition
   - Quality assessment

5. **Fusion**:
   - Visual categories (60% weight) + Text categories (40% weight)
   - Merged and re-ranked by score

6. **Universe Determination**:
   - Based on final merged categories
   - Confidence calculated from category scores

#### Response Format

```json
{
  "categories": [
    {"name": "Crypto & Web3", "score": 0.88},
    {"name": "DeFi", "score": 0.72},
    {"name": "Trading", "score": 0.65}
  ],
  "universe": "builder",
  "universe_confidence": 0.91,
  "topics": ["eth", "price", "bullish"],
  "keywords": [
    {"phrase": "eth price", "score": 0.89},
    {"phrase": "bullish momentum", "score": 0.82}
  ],
  "entities": {
    "TICKER": ["ETH"]
  },
  "entity_tags": ["TICKER:ETH"],
  "quality": {
    "overall_quality": 0.86,
    "toxicity_score": 0.0,
    "spam": {"is_spam": false, "spam_score": 0.0},
    "readability": {"flesch_reading_ease": 72.5, "complexity": "simple"},
    "nsfw": {"is_nsfw": false, "nsfw_score": 0.0},
    "pii": {"has_pii": false},
    "flags": []
  },
  "metadata": {
    "language": "en",
    "media_type": "image",
    "has_text": true,
    "has_ocr": true,
    "ocr_length": 25,
    "visual_confidence": 0.84,
    "processing_time_ms": 1234.5,
    "applied_rules": ["crypto_tokens"],
    "applied_penalties": []
  }
}
```

---

### 2.2 Video Classification

#### API Endpoint: `POST /classify/video`

#### Request Body (JSON)

```json
{
  "video_source": "string (required)",
  "text": "string (optional)",
  "title": "string (optional)",
  "extract_ocr": "boolean (optional, default: true)",
  "include_explanation": "boolean (optional, default: false)"
}
```

#### Example

```json
{
  "video_source": "/data/demo_video.mp4",
  "text": "Product walkthrough showing new dashboard features",
  "title": "Dashboard Demo v2.0",
  "extract_ocr": false
}
```

#### Field Details

| Field | Type | Required | Description | Constraints |
|-------|------|----------|-------------|-------------|
| `video_source` | string | ✅ Yes | Video file path or URL | Absolute file path or valid URL. Must be accessible |
| `text` | string | ❌ No | Accompanying video description | Max 10,000 chars |
| `title` | string | ❌ No | Video title | Max 500 chars |
| `extract_ocr` | boolean | ❌ No | Extract text from video frames | Default: `true`. Adds 2-10s processing time |
| `include_explanation` | boolean | ❌ No | Include human-readable explanation | Default: `false` |

#### Video Format Requirements

| Aspect | Requirement |
|--------|-------------|
| **Formats** | MP4, AVI, MOV, MKV, WEBM (any format supported by OpenCV/FFmpeg) |
| **Codecs** | H.264, H.265, VP8, VP9 recommended |
| **Min Duration** | 1 second (enough for 1 frame) |
| **Max Duration** | No hard limit, but 5 frames sampled regardless of length |
| **Max File Size** | 500MB recommended |
| **Resolution** | Any resolution (frames resized to 224x224 for CLIP) |
| **Frame Rate** | Any FPS (sampling is time-based, not frame-based) |

#### What Happens During Video Classification

1. **Frame Sampling**:
   - 5 frames sampled uniformly across video duration
   - Example: 30s video → frames at 0s, 7.5s, 15s, 22.5s, 30s
   - Each frame resized to 224x224

2. **Per-Frame Classification**:
   - CLIP classifies each frame independently
   - OCR extracts text from each frame (if enabled)
   - 5 classification results + up to 5 OCR texts

3. **Aggregation**:
   - Category scores averaged across all frames
   - OCR texts concatenated
   - Visual confidence = mean of per-frame confidences

4. **Text Classification**:
   - Combined: title + description + OCR texts
   - Standard text classification pipeline applied

5. **Fusion**:
   - Aggregated visual (60%) + Text (40%)
   - Final categories determined

#### Response Format

Same as image classification, with additional metadata:

```json
{
  "metadata": {
    "media_type": "video",
    "has_text": true,
    "has_ocr": true,
    "ocr_length": 156,
    "visual_confidence": 0.77,
    "processing_time_ms": 6542.3
  }
}
```

---

### 2.3 Text Classification (Standalone)

For text-only content without images/videos.

#### API Endpoint: `POST /classify/`

#### Request Body (JSON)

```json
{
  "text": "string (required)",
  "title": "string (optional)",
  "url": "string (optional)",
  "enable_zero_shot": "boolean (optional, default: true)",
  "enable_keywords": "boolean (optional, default: true)",
  "enable_ner": "boolean (optional, default: true)",
  "enable_quality": "boolean (optional, default: true)",
  "enable_rules": "boolean (optional, default: true)"
}
```

#### Example

```json
{
  "text": "Just deployed my first smart contract on Ethereum! The gas fees were surprisingly low with the new L2 rollup.",
  "title": "My first ETH deployment",
  "enable_zero_shot": true,
  "enable_keywords": true,
  "enable_ner": true,
  "enable_quality": true,
  "enable_rules": true
}
```

#### Field Details

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `text` | string | ✅ Yes | Content text to classify (min 5 chars) |
| `title` | string | ❌ No | Content title (prepended to text) |
| `url` | string | ❌ No | Source URL (used for domain heuristics) |
| `enable_zero_shot` | boolean | ❌ No | Enable zero-shot classification (default: true) |
| `enable_keywords` | boolean | ❌ No | Enable keyword extraction (default: true) |
| `enable_ner` | boolean | ❌ No | Enable named entity recognition (default: true) |
| `enable_quality` | boolean | ❌ No | Enable quality assessment (default: true) |
| `enable_rules` | boolean | ❌ No | Enable rule-based adjustments (default: true) |

#### Response Format

Same as image classification (without visual_confidence, has_ocr fields).

---

### 2.4 Batch Classification

#### API Endpoint: `POST /classify/batch`

For classifying multiple text contents in one request.

#### Request Body (JSON)

```json
{
  "contents": [
    {"text": "string", "title": "string (optional)", "url": "string (optional)"}
  ],
  "batch_size": "integer (optional, default: 10)"
}
```

#### Constraints

- Min: 1 content item
- Max: 100 content items per request
- Batch size: 1-50 (controls memory usage)

#### Response Format

Array of classification results (same schema as single classification).

---

### 2.5 Moderation Check

Quick safety/quality check without full classification.

#### API Endpoint: `POST /classify/moderate`

#### Request Body (JSON)

```json
{
  "text": "string (required)"
}
```

#### Response Format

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
- `flag_nsfw` - NSFW content
- `review_required` - Manual review needed

---

## 3. User Creation Format

### API Endpoint: `POST /users`

### Request Body (JSON)

```json
{
  "archetype_hint": "pure_normie|bridge|smart_curious|semi_web3|web3_native (optional)"
}
```

### Example

```json
{
  "archetype_hint": "smart_curious"
}
```

### Field Details

| Field | Type | Required | Description | Valid Values |
|-------|------|----------|-------------|--------------|
| `archetype_hint` | enum | ❌ No | Initial user type for cold-start persona | `pure_normie` (10% builder), `bridge` (30% builder), `smart_curious` (50% builder), `semi_web3` (70% builder), `web3_native` (90% builder) |

### What Happens

1. **User created** with ID
2. **Persona initialized** with archetype preset topic affinities
3. **WRS set to 0.0** (Web3 Resonance Score)
4. **Confidence set to 0.2** (low confidence, cold-start)

### Response Format

```json
{
  "user_id": 1,
  "archetype": "smart_curious"
}
```

---

## 3. Interaction Recording Format

### API Endpoint: `POST /interact`

### Request Body (JSON)

```json
{
  "user_id": "integer (required)",
  "content_id": "integer (required)",
  "type": "like|save|comment|share|skip (required)",
  "dwell_ms": "integer (optional)"
}
```

### Example

```json
{
  "user_id": 1,
  "content_id": 42,
  "type": "save",
  "dwell_ms": 8500
}
```

### Field Details

| Field | Type | Required | Description | Constraints |
|-------|------|----------|-------------|-------------|
| `user_id` | integer | ✅ Yes | User ID from `/users` endpoint | Must exist in database |
| `content_id` | integer | ✅ Yes | Content ID from ingestion | Must exist in database |
| `type` | enum | ✅ Yes | Interaction type | One of: `like`, `save`, `comment`, `share`, `skip` |
| `dwell_ms` | integer | ❌ No | Time spent viewing (milliseconds) | Min 0, recommended range: 500-30000 |

### Interaction Type Semantics

| Type | Weight | Meaning | Impact on Persona |
|------|--------|---------|-------------------|
| `like` | 1.0 | Identification | Boosts topic/intent/tone affinity |
| `save` | 1.2 | Regulation/healing | **Strong** depth preference signal, boosts novelty |
| `comment` | 1.3 | Cognitive engagement | **Strong** intent preference (question/reflect) |
| `share` | 1.5 | Self-expression | **Strongest** social expression signal |
| `skip` | -1.0 | Disinterest | Reduces topic/intent/tone affinity |

### Dwell Time Guidelines

- **< 2 seconds**: Surface content preference
- **2-5 seconds**: Medium engagement
- **5-10 seconds**: Good engagement
- **> 10 seconds**: Deep content preference signal

### What Happens

1. **Interaction logged** to `interactions` table
2. **Emotion state updated** (drift service, EWMA on vectors)
3. **WRS updated** (if builder content)
4. **Persona updated** (8 facets, EWMA, normalized)

### Response Format

```json
{
  "status": "recorded",
  "interaction_id": 123
}
```

---

## 4. Recommendation Request Format

### API Endpoint: `GET /recommend`

### Query Parameters

```
?user_id={integer}&k={integer}
```

### Example

```
GET /recommend?user_id=1&k=20
```

### Parameter Details

| Parameter | Type | Required | Description | Constraints |
|-----------|------|----------|-------------|-------------|
| `user_id` | integer | ✅ Yes | User ID | Must exist in database |
| `k` | integer | ❌ No | Number of recommendations | Default: 20, max recommended: 100 |

### What Happens

1. **User state loaded** (emotion state, persona profile)
2. **Dual-feed mix calculated** (builder/human/bridge ratios)
3. **Semantic search** via FAISS (k×3 candidates)
4. **Filtering by universe** to meet dual-feed targets
5. **Scoring** with all factors (emotion, persona, time, depth, intent, universe)
6. **Diversity applied** (topic/author caps, serendipity injection)
7. **Explanations generated** for each recommendation

### Response Format

See [Section 5](#5-response-formats)

---

## 5. Response Formats

### Recommendation Response

```json
{
  "user_id": 1,
  "items": [
    {
      "content": {
        "id": 42,
        "text": "Built my first API today. Feels like magic.",
        "media_type": "text",
        "author_id": "builder052",
        "topic": "learning",
        "primary_emotion": "joy",
        "tone": "warm",
        "category": "learning",
        "universe": "builderverse"
      },
      "score": 0.87,
      "why": "matches your interest in startups crypto markets design; fits your preference for in-depth content"
    }
  ],
  "user_valence": 0.35,
  "user_energy": 0.42
}
```

### Persona Response

```json
{
  "user_id": 1,
  "confidence": 0.82,
  "version": 45,
  "updated_at": "2024-01-15T14:30:00Z",
  "summary": {
    "top_interests": [
      {
        "topic": "startups crypto markets design",
        "strength": 0.45
      },
      {
        "topic": "psychology art storytelling",
        "strength": 0.25
      },
      {
        "topic": "philosophy",
        "strength": 0.15
      }
    ],
    "preferred_intents": [
      {
        "intent": "learn",
        "strength": 0.40
      },
      {
        "intent": "reflect",
        "strength": 0.30
      }
    ],
    "depth_preference": "in-depth",
    "novelty_appetite": 0.65,
    "social_sharing": "private",
    "universe_mix": {
      "builder": 65.0,
      "human": 35.0
    },
    "most_active_times": [
      {
        "time_slot": "8-10",
        "frequency": 0.25
      },
      {
        "time_slot": "22-24",
        "frequency": 0.20
      },
      {
        "time_slot": "14-16",
        "frequency": 0.15
      }
    ]
  },
  "sample_size": 150
}
```

---

## 6. Batch Import Format (JSONL)

For bulk ingestion via pipeline: `python src/pipelines/ingest_contents.py --src file.jsonl`

### Format: JSON Lines (JSONL)

Each line is a complete JSON object (NOT an array).

### File: `data/sample_contents.jsonl`

```jsonl
{"text": "Rise and grind! 5 habits that changed my founder journey forever.", "author_id": "builder001", "topic": "startups"}
{"text": "Shipped v1 in 48 hours. Here's what I learned about MVP validation.", "author_id": "builder002", "topic": "startups"}
{"text": "Love is just two people choosing each other, every single day.", "author_id": "human001", "topic": "relationships"}
{"text": "Curiosity is the foundation of growth. Never stop asking why.", "author_id": "bridge001", "topic": "philosophy"}
```

### Required Fields (per line)

```json
{
  "text": "string (required)",
  "author_id": "string (required)",
  "media_type": "string (optional, default: text)",
  "topic": "string (optional)",
  "raw_meta": {} (optional)
}
```

### Example with All Fields

```jsonl
{"text": "The hardest part of building isn't code. It's staying consistent when nobody's watching.", "media_type": "text", "author_id": "builder003", "topic": "motivation", "raw_meta": {"platform": "twitter", "likes": 342}}
{"text": "Late night thought: what if the life you're living isn't the one you want?", "media_type": "text", "author_id": "human007", "topic": "emotional", "raw_meta": {"time_posted": "23:45"}}
```

### How to Create JSONL

**Python**:
```python
import json

data = [
    {"text": "Content 1", "author_id": "author1", "topic": "tech"},
    {"text": "Content 2", "author_id": "author2", "topic": "life"}
]

with open("contents.jsonl", "w") as f:
    for item in data:
        f.write(json.dumps(item) + "\n")
```

**Command Line** (from CSV):
```bash
# Convert CSV to JSONL
python << EOF
import csv, json
with open('input.csv', 'r') as csv_file:
    reader = csv.DictReader(csv_file)
    with open('output.jsonl', 'w') as jsonl_file:
        for row in reader:
            jsonl_file.write(json.dumps(row) + '\n')
EOF
```

---

## 7. Field Specifications

### Content Text Guidelines

**Required**: Every content must have text (even if it's an image/video, provide caption/description)

**Length**:
- Minimum: 1 character
- Recommended: 20-2000 characters
- Maximum: 10,000 characters (model limit: 512 tokens)

**Language**: English (emotion/sentiment models are English-trained)

**Quality**:
- Avoid pure URLs without context
- Avoid single-word posts (insufficient for emotion analysis)
- Prefer complete thoughts/sentences

**Examples**:

✅ **Good**:
```json
{"text": "Just realized I've been overthinking for 3 hours. Classic.", "author_id": "user123"}
```

❌ **Bad**:
```json
{"text": "lol", "author_id": "user123"}  // Too short, no context
```

✅ **Good**:
```json
{"text": "Check out this amazing design system I built: [describes features and benefits]", "author_id": "designer"}
```

❌ **Bad**:
```json
{"text": "https://example.com/design", "author_id": "designer"}  // No context
```

### Author ID Guidelines

**Format**: Any string, max 255 characters

**Consistency**: Use the same `author_id` for the same author across all content

**Examples**:
- `"builder001"` (sequential IDs)
- `"alice_smith"` (usernames)
- `"550e8400-e29b-41d4-a716-446655440000"` (UUIDs)

### Topic Guidelines

**Optional but recommended** - Helps with initial categorization

**Format**: Single word or phrase, max 255 characters

**Recommended topics**:

**Humanverse**:
- `relationships`, `love`, `dating`
- `lifestyle`, `food`, `wellness`, `fitness`
- `humor`, `memes`, `entertainment`
- `psychology`, `art`, `music`, `emotional`, `storytelling`

**Builderverse**:
- `startups`, `crypto`, `markets`, `design`
- `learning`, `strategy`, `building`, `productivity`
- `technology`, `programming`, `devtools`

**Bridge**:
- `philosophy`, `psychology`, `creativity`
- `personal_growth`, `trends`, `culture`

---

## 8. Validation Rules

### Content Ingestion Validation

```python
# Text validation
assert len(text) >= 1, "Text cannot be empty"
assert len(text) <= 10000, "Text too long"

# Media type validation
assert media_type in ["text", "image", "video", "audio", "link"], "Invalid media_type"

# Author ID validation
assert len(author_id) <= 255, "author_id too long"

# Topic validation (if provided)
if topic:
    assert len(topic) <= 255, "topic too long"
```

### Interaction Validation

```python
# User must exist
assert user_exists(user_id), "User not found"

# Content must exist
assert content_exists(content_id), "Content not found"

# Type validation
assert type in ["like", "save", "comment", "share", "skip"], "Invalid interaction type"

# Dwell time validation (if provided)
if dwell_ms is not None:
    assert dwell_ms >= 0, "dwell_ms cannot be negative"
    assert dwell_ms <= 600000, "dwell_ms too large (max 10 minutes)"
```

### Recommendation Request Validation

```python
# User must exist
assert user_exists(user_id), "User not found"

# k validation
assert k > 0, "k must be positive"
assert k <= 100, "k too large (max 100)"
```

---

## 9. Common Use Cases & Examples

### Use Case 1: Social Media Platform

**Scenario**: Ingesting tweets

```json
[
  {
    "text": "Just shipped our v2 with real-time collaboration. Users are loving it! 🚀",
    "media_type": "text",
    "author_id": "alice_founder",
    "topic": "startups",
    "raw_meta": {
      "tweet_id": "1234567890",
      "likes": 342,
      "retweets": 89,
      "timestamp": "2024-01-15T10:30:00Z"
    }
  }
]
```

### Use Case 2: Blog Platform

**Scenario**: Ingesting blog post excerpts

```json
[
  {
    "text": "The Art of Deep Work: In an age of constant distraction, the ability to focus deeply is becoming a superpower. Here's how I built a deep work routine that 10x'd my productivity...",
    "media_type": "text",
    "author_id": "cal_newport",
    "topic": "productivity",
    "raw_meta": {
      "post_id": "blog-123",
      "word_count": 2500,
      "read_time_minutes": 10,
      "published_at": "2024-01-10T08:00:00Z"
    }
  }
]
```

### Use Case 3: Video Platform

**Scenario**: Ingesting video captions/descriptions

```json
[
  {
    "text": "How I Built a $10M ARR SaaS in 18 Months - No VC Money. In this video, I break down the exact playbook: finding PMF, growth loops, and scaling without burning cash.",
    "media_type": "video",
    "author_id": "saas_founder_jane",
    "topic": "startups",
    "raw_meta": {
      "video_id": "vid-456",
      "duration_seconds": 842,
      "views": 125000,
      "thumbnail_url": "https://example.com/thumb.jpg"
    }
  }
]
```

### Use Case 4: Multi-User Session

**Scenario**: Complete user journey

```json
// 1. Create user
POST /users
{
  "archetype_hint": "smart_curious"
}
// Response: {"user_id": 1, "archetype": "smart_curious"}

// 2. User browses, likes a post
POST /interact
{
  "user_id": 1,
  "content_id": 10,
  "type": "like",
  "dwell_ms": 3000
}

// 3. User saves another post (deep content)
POST /interact
{
  "user_id": 1,
  "content_id": 25,
  "type": "save",
  "dwell_ms": 12000
}

// 4. User skips something
POST /interact
{
  "user_id": 1,
  "content_id": 30,
  "type": "skip",
  "dwell_ms": 800
}

// 5. Get recommendations (persona now learned from 3 interactions)
GET /recommend?user_id=1&k=20
// Response includes persona-matched content

// 6. Check what the system learned
GET /persona/1
// Response shows updated topic affinities, depth preference, etc.
```

---

## 10. Error Handling

### Common Errors & Fixes

**Error: `Content not found`**
```json
{
  "detail": "Content not found"
}
```
**Fix**: Ensure `content_id` exists. Check via database or `/recommend` to see available content.

**Error: `User not found`**
```json
{
  "detail": "User not found"
}
```
**Fix**: Create user first via `POST /users`.

**Error: `Persona not found`**
```json
{
  "detail": "Persona not found"
}
```
**Fix**: User must have at least one interaction. Persona initializes on first interaction.

**Error: Invalid enum value**
```json
{
  "detail": [
    {
      "loc": ["body", "type"],
      "msg": "value is not a valid enumeration member",
      "type": "type_error.enum"
    }
  ]
}
```
**Fix**: Check that `type` is one of: `like`, `save`, `comment`, `share`, `skip`.

---

## 11. Best Practices

### Content Ingestion
1. **Batch ingestion**: Use JSONL files for bulk imports (faster)
2. **Include topics**: Helps with cold-start categorization
3. **Preserve metadata**: Store original IDs, timestamps in `raw_meta`
4. **Clean text**: Remove excessive whitespace, ensure valid UTF-8

### Interaction Recording
1. **Always include dwell_ms**: Critical for depth preference learning
2. **Record skips**: Negative signals are as important as positive
3. **Timestamp accuracy**: Ensure server time sync for time-of-day matching

### Persona Management
1. **Let it learn**: Persona needs 20+ interactions for high confidence
2. **Check confidence**: Use `GET /persona/{id}` to see `confidence` score
3. **Reset carefully**: `DELETE /persona/{id}` loses all learned preferences

### Recommendations
1. **Over-fetch**: Request k=20-30 for better diversity
2. **Show explanations**: Display the `why` field to users (transparent AI)
3. **Log feedback**: Record clicks/dismissals as new interactions

---

## 12. Data Migration

### Migrating from Existing System

If you have existing content/users:

**Step 1: Export to JSONL**
```python
import json

# Your existing data
existing_posts = get_all_posts()  # Your function

with open("import.jsonl", "w") as f:
    for post in existing_posts:
        item = {
            "text": post.content,
            "author_id": post.author_username,
            "topic": post.category,
            "raw_meta": {
                "legacy_id": post.id,
                "created_at": post.created_at.isoformat()
            }
        }
        f.write(json.dumps(item) + "\n")
```

**Step 2: Ingest**
```bash
python src/pipelines/ingest_contents.py --src import.jsonl
```

**Step 3: Create Users**
```python
import requests

existing_users = get_all_users()  # Your function

for user in existing_users:
    # Guess archetype from user profile
    archetype = guess_archetype(user)  # Your heuristic

    resp = requests.post("http://localhost:8000/users", json={
        "archetype_hint": archetype
    })
    user_id = resp.json()["user_id"]

    # Store mapping: old_id -> new_id
    save_mapping(user.id, user_id)
```

**Step 4: Import Interaction History** (optional)
```python
# Import historical likes/saves to bootstrap personas
for interaction in get_historical_interactions():
    new_user_id = get_new_user_id(interaction.user_id)
    new_content_id = get_new_content_id(interaction.post_id)

    requests.post("http://localhost:8000/interact", json={
        "user_id": new_user_id,
        "content_id": new_content_id,
        "type": map_interaction_type(interaction.type),
        "dwell_ms": interaction.dwell_time or 3000
    })
```

---

## 13. Testing Your Data

### Minimal Test Dataset

Create `test_data.jsonl`:
```jsonl
{"text": "Morning motivation: Rise and build something great today!", "author_id": "motivator1", "topic": "motivation"}
{"text": "Love this sunset. Nature is the best artist.", "author_id": "nature_lover", "topic": "lifestyle"}
{"text": "Shipped my first API today. Feels amazing!", "author_id": "dev1", "topic": "startups"}
{"text": "Why do we overthink everything? Anxiety is exhausting.", "author_id": "thinker1", "topic": "psychology"}
{"text": "lol this meme is too real 😂", "author_id": "memer1", "topic": "humor"}
```

### Test Flow

```bash
# 1. Ingest
python src/pipelines/ingest_contents.py --src test_data.jsonl

# 2. Create test user
curl -X POST http://localhost:8000/users \
  -H "Content-Type: application/json" \
  -d '{"archetype_hint": "smart_curious"}'
# Note the user_id from response

# 3. Record interactions
curl -X POST http://localhost:8000/interact \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "content_id": 1, "type": "like", "dwell_ms": 3000}'

curl -X POST http://localhost:8000/interact \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "content_id": 3, "type": "save", "dwell_ms": 8000}'

# 4. Get recommendations
curl "http://localhost:8000/recommend?user_id=1&k=5"

# 5. Check persona
curl "http://localhost:8000/persona/1"
```

### Expected Results

After 2 interactions:
- Persona should show low confidence (~0.2)
- Top interests should reflect liked/saved topics
- Recommendations should lean toward those topics

After 20+ interactions:
- Confidence should be ~0.7+
- Clear topic preferences visible
- Recommendations highly personalized

---

## 14. Quick Reference

### API Endpoints Summary

| Method | Endpoint | Purpose | Request Body |
|--------|----------|---------|--------------|
| GET | `/health` | Health check | - |
| POST | `/ingest` | Add content | `[{text, author_id, ...}]` |
| POST | `/users` | Create user | `{archetype_hint?}` |
| POST | `/interact` | Record interaction | `{user_id, content_id, type, dwell_ms?}` |
| GET | `/recommend` | Get recommendations | Query: `?user_id={id}&k={n}` |
| GET | `/persona/{id}` | View persona | - |
| DELETE | `/persona/{id}` | Reset persona | - |
| **POST** | **`/classify/`** | **Classify text** | **`{text, title?, url?}`** |
| **POST** | **`/classify/image`** | **Classify image** | **`{image_source, text?, extract_ocr?}`** |
| **POST** | **`/classify/video`** | **Classify video** | **`{video_source, text?, extract_ocr?}`** |
| **POST** | **`/classify/batch`** | **Batch classify** | **`{contents: [{text}], batch_size?}`** |
| **POST** | **`/classify/moderate`** | **Moderate content** | **`{text}`** |
| **GET** | **`/classify/taxonomy`** | **Get taxonomy** | **-** |
| **GET** | **`/classify/health`** | **Classification health** | **-** |

### Field Quick Reference

**Content Ingestion**:
- `text` ✅ required
- `author_id` ✅ required
- `media_type` ❌ optional (default: text)
- `topic` ❌ optional (helps categorization)

**Image Classification (NEW)**:
- `image_source` ✅ required (URL, file path, or base64)
- `text` ❌ optional (caption/description)
- `title` ❌ optional
- `extract_ocr` ❌ optional (default: true)

**Video Classification (NEW)**:
- `video_source` ✅ required (file path or URL)
- `text` ❌ optional (description)
- `title` ❌ optional
- `extract_ocr` ❌ optional (default: true)

**Text Classification (NEW)**:
- `text` ✅ required (min 5 chars)
- `title` ❌ optional
- `url` ❌ optional
- `enable_*` ❌ optional feature flags

**Interaction**:
- `user_id` ✅ required
- `content_id` ✅ required
- `type` ✅ required (like/save/comment/share/skip)
- `dwell_ms` ❌ optional (but recommended)

**Recommendation**:
- `user_id` ✅ required (query param)
- `k` ❌ optional (default: 20)

### Multimodal Format Requirements (NEW)

**Images:**
- **Formats**: JPEG, PNG, GIF, BMP, WEBP
- **Min Size**: 224×224 pixels
- **Max Size**: 50MB recommended
- **Input**: URL, file path, or base64 string
- **Processing**: Auto-resized to 224×224, converted to RGB

**Videos:**
- **Formats**: MP4, AVI, MOV, MKV, WEBM
- **Codecs**: H.264, H.265, VP8, VP9
- **Min Duration**: 1 second
- **Max Size**: 500MB recommended
- **Frame Sampling**: 5 frames uniformly distributed
- **Input**: File path or URL

**OCR Requirements:**
- Tesseract OCR installed (see MULTIMODAL_SETUP.md)
- Works on images and video frames
- Adds 500ms-2s per image processing time

---

## Support

For questions or issues with data formats:
1. Check validation errors in API responses
2. Refer to example JSONL: `data/sample_contents.jsonl`
3. Run test suite: `pytest tests/test_api.py -v`
4. See API docs: `http://localhost:8000/docs` (when running)

---

**All data formats follow standard JSON/JSONL conventions. No proprietary formats.**

**Multimodal support (v3.0+)**: Images and videos supported via CLIP and OCR. See `CLASSIFICATION_GUIDE.md` and `MULTIMODAL_SETUP.md` for setup.
