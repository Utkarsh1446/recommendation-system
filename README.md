# Emotion-Aware Recommendation Engine

Production-ready MVP of an emotion-aware, time-adaptive, cognitive-resonant recommendation system.

## Features

- **24-hour emotional rhythm** with time-bucket content matching
- **Emotional metadata tagging** using free Hugging Face models
- **User emotional signature** derived from interactions (like/save/comment/share/skip)
- **Mirror → regulate** emotion progression
- **Web3 Cognitive Resonance** layer (topic/intent/depth, anti-fatigue entropy)
- **Dual-feed model** (Humanverse × Builderverse) with bridge content
- **Interaction-Driven Persona System** (NEW) - learns persistent user preferences with EWMA
- **FAISS vector search** for semantic similarity
- **PostgreSQL/SQLite** storage with SQLModel ORM

## Tech Stack

- **Python 3.11+**
- **FastAPI** (API framework)
- **PostgreSQL** (or SQLite for local dev)
- **SQLModel + Alembic** (ORM + migrations)
- **FAISS** (vector index)
- **Hugging Face Transformers** (emotion/sentiment models)
- **Sentence Transformers** (embeddings)

## Setup

### 1. Clone and create virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env with your DATABASE_URL
```

### 4. Start database (Docker)

```bash
docker-compose up -d postgres
```

### 5. Run migrations

```bash
make db
# Or: alembic upgrade head
```

### 6. Ingest sample data

```bash
make ingest
# Or: python src/pipelines/ingest_contents.py --src data/sample_contents.jsonl
```

### 7. Run the API

```bash
make dev
# Or: uvicorn src.app:app --reload --host 0.0.0.0 --port 8000
```

## API Usage

### Health check
```bash
curl http://localhost:8000/health
```

### Ingest content
```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '[{"text": "Rise and grind! Here are 5 habits successful founders...", "media_type": "text", "author_id": "builder123", "topic": "startups"}]'
```

### Record interaction
```bash
curl -X POST http://localhost:8000/interact \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "content_id": 10, "type": "save", "dwell_ms": 5000}'
```

### Get recommendations
```bash
curl "http://localhost:8000/recommend?user_id=1&k=10"
```

### Get user persona (NEW)
```bash
curl "http://localhost:8000/persona/1"
```

### Reset persona (NEW)
```bash
curl -X DELETE "http://localhost:8000/persona/1"
```

## Testing

```bash
make test
# Or: pytest tests/ -v
```

## Project Structure

```
emotionrec/
├── src/
│   ├── app.py                 # FastAPI entry point
│   ├── config.py              # Configuration
│   ├── db.py                  # Database session
│   ├── models/                # SQLModel database models
│   ├── schemas/               # Pydantic request/response schemas
│   ├── routers/               # FastAPI route handlers
│   ├── services/              # Core business logic
│   └── pipelines/             # Data processing pipelines
├── data/
│   └── sample_contents.jsonl  # Sample posts
├── tests/                     # Test suite
├── alembic/                   # Database migrations
├── docker-compose.yml
├── Makefile
└── requirements.txt
```

## Models Used (All Free)

- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **Emotion**: `j-hartmann/emotion-english-distilroberta-base`
- **Sentiment**: `cardiffnlp/twitter-roberta-base-sentiment`

## Architecture Highlights

### Time-Adaptive Rhythm
Content is scored based on 12 time buckets (6–8 AM awakening, 8–10 AM focus, ..., 3–5 AM existential), each with preferred emotions, tones, and content types.

### Emotional Signature
User interactions update a vector-based emotional state:
- **like** = identification
- **save** = regulation/healing
- **comment** = cognitive engagement
- **share** = self-expression
- **skip** = disinterest

### Mirror → Regulate
The system first mirrors the user's current emotional state, then gradually nudges toward positive regulation over subsequent recommendations.

### Dual-Feed Model
Users are onboarded with a taste quiz that sets initial Humanverse/Builderverse ratios (10:90 to 90:10). A Web3 Resonance Score (WRS) tracks engagement with builder content and dynamically adjusts the mix.

### Cognitive Resonance
Builder content is tagged with intent (teach/flex/question/reflect/meme) and cognitive depth (surface/deep). Anti-fatigue entropy prevents topic/author spam and injects 10% serendipity.

---

## Persona System (NEW)

The system now includes an **Interaction-Driven Persona** layer that learns persistent user preferences from behavior alone—no surveys, no explicit ratings, 100% free/open-source.

### What It Does

1. **Learns from interactions**: Every like, save, comment, share, and skip updates 8 persona facets
2. **EWMA updates**: Uses exponentially weighted moving average for smooth, recency-aware learning
3. **Privacy-first**: No PII beyond user_id; all computations local; DELETE endpoint for full reset
4. **Transparent**: GET endpoint shows human-readable top preferences and confidence scores
5. **Exploration-aware**: Novelty preference controls serendipity injection (5-15%)

### Persona Facets

The system tracks these dimensions (all config-driven):

- **Topic Affinity** (6 categories): love/relationships, lifestyle/food, humor/memes, psychology/art, startups/crypto, philosophy
- **Intent Preferences** (5 types): learn, reflect, question, meme, flex/shareable
- **Tone × Energy** (9 combinations): warm/neutral/assertive × low/medium/high
- **Depth & Format**: surface vs deep, short vs long form, text/image/video
- **Novelty Appetite** (0-1): how much serendipity user tolerates
- **Time Windows**: learned preferred browsing slots from behavior
- **Social Expression** (0-1): propensity to share vs privately save
- **Universe Mix**: Humanverse ↔ Builderverse ratio (derived from WRS)

### How It Works

#### Signal Processing

Interaction weights from `config/persona.yaml`:

```yaml
like:      # Identification
  topic_affinity: 1.0
  intent_pref: 0.8

save:      # Regulation/healing
  depth_format: 1.5  # Strong depth signal
  novelty_boost: 0.1

comment:   # Cognitive engagement
  intent_pref: 1.5   # Strong intent signal
  depth_format: 1.2

share:     # Self-expression
  social_expression: 2.0  # Strongest social signal

skip:      # Disinterest
  topic_affinity: -1.0
```

#### Update Algorithm

1. **Extract features** from interaction + content metadata → sparse deltas
2. **Apply EWMA**: `new_value = (1 - α) × old + α × delta` (α=0.3)
3. **Normalize** all categorical distributions to probabilities
4. **Apply bounds** (floor/ceiling) to prevent over-specialization
5. **Calculate confidence** from sample size & recency

#### Scoring Integration

Persona adds a **0.35 weight** (highest) to the scoring function:

```python
score = 0.25 × emotion_sim
      + 0.35 × persona_sim     # NEW - highest weight
      + 0.15 × time_fit
      + 0.10 × depth_match
      + 0.10 × intent_match
      + 0.05 × universe_bias
      - fatigue_penalty
      + serendipity
```

### Configuration

All parameters in `config/persona.yaml`:

- **EWMA alpha** (learning rate): 0.3
- **Half-life** (recency decay): 14 days
- **Confidence threshold**: 20 interactions
- **Exploration bounds**: 5-15% based on novelty
- **Interaction weights**: per facet, per type
- **Archetype presets**: cold-start defaults

### API Examples

**Get persona summary**:
```bash
curl http://localhost:8000/persona/1
```

Response:
```json
{
  "user_id": 1,
  "confidence": 0.82,
  "version": 45,
  "summary": {
    "top_interests": [
      {"topic": "startups crypto markets design", "strength": 0.45},
      {"topic": "psychology art storytelling", "strength": 0.25}
    ],
    "preferred_intents": [
      {"intent": "learn", "strength": 0.40},
      {"intent": "reflect", "strength": 0.30}
    ],
    "depth_preference": "in-depth",
    "novelty_appetite": 0.65,
    "social_sharing": "private",
    "universe_mix": {"builder": 65.0, "human": 35.0},
    "most_active_times": [
      {"time_slot": "8-10", "frequency": 0.25},
      {"time_slot": "22-24", "frequency": 0.20}
    ]
  },
  "sample_size": 150
}
```

**Reset persona**:
```bash
curl -X DELETE http://localhost:8000/persona/1
```

### Explanations

Recommendations now include persona reasons:

```json
{
  "content": {...},
  "score": 0.87,
  "why": "matches your interest in startups crypto markets design; fits your preference for in-depth content"
}
```

Never exposes emotion labels—only neutral, actionable reasons.

### Evaluation

Run persona metrics:

```bash
python src/pipelines/eval_persona.py
```

Metrics:
- **Stability**: cosine similarity week-over-week
- **Acceptance lift**: positive interaction rate vs baseline
- **Serendipity acceptance**: by novelty bucket
- **Topic entropy**: Shannon entropy of recommended topics

### Privacy & Safety

- **No PII**: only user_id
- **No external calls**: all processing local
- **Transparent**: GET endpoint shows what the system knows
- **Erasable**: DELETE endpoint resets to cold-start
- **Config-driven**: all weights in YAML, auditable

## License

MIT
