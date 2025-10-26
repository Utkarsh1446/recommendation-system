# System Architecture

## Overview

The Emotion-Aware Recommendation Engine is a production-ready system that combines **emotional intelligence**, **time-adaptive rhythms**, **cognitive resonance**, and **interaction-driven persona learning** to deliver personalized content recommendations. All components use free/open-source technologies with no external API dependencies.

---

## Architectural Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           CLIENT / USER INTERFACE                            │
└────────────────┬────────────────────────────────────────────┬────────────────┘
                 │                                            │
                 │ HTTP Requests                              │ HTTP Responses
                 │                                            │
┌────────────────▼────────────────────────────────────────────▼────────────────┐
│                            FastAPI Application                                │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐│
│  │   Health    │  │   Ingest    │  │  Interact   │  │    Recommend       ││
│  │   Router    │  │   Router    │  │   Router    │  │    Router          ││
│  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────────────┘│
│                                      │               │                       │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │                          Persona Router (NEW)                           ││
│  │                    GET /persona/{id}  DELETE /persona/{id}              ││
│  └─────────────────────────────────────────────────────────────────────────┘│
└────────────────┬─────────────────────────────────────────────────────────────┘
                 │
                 │ Service Layer Calls
                 │
┌────────────────▼─────────────────────────────────────────────────────────────┐
│                              SERVICE LAYER                                    │
│                                                                               │
│  ┌────────────────────┐  ┌────────────────────┐  ┌─────────────────────────┐│
│  │   Embeddings       │  │    Emotions        │  │   Time Weights          ││
│  │  (Sentence-Trans)  │  │  (HuggingFace)     │  │  (24-hr Rhythm)         ││
│  │  - all-MiniLM-L6   │  │  - emotion-base    │  │  - 12 time buckets      ││
│  │  - 384-dim vectors │  │  - sentiment-base  │  │  - tone/energy mapping  ││
│  └────────────────────┘  └────────────────────┘  └─────────────────────────┘│
│                                                                               │
│  ┌────────────────────┐  ┌────────────────────┐  ┌─────────────────────────┐│
│  │   FAISS Index      │  │    Drift           │  │   Dual Feed             ││
│  │  - Vector search   │  │  (Emotion State)   │  │  (Humanverse/Builder)   ││
│  │  - Cosine sim      │  │  - Mirror→regulate │  │  - WRS tracking         ││
│  │  - CPU-optimized   │  │  - Valence/energy  │  │  - Bridge content       ││
│  └────────────────────┘  └────────────────────┘  └─────────────────────────┘│
│                                                                               │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │                    PERSONA SERVICE (NEW)                                ││
│  │  - Feature extraction from interactions                                ││
│  │  - EWMA updates (α=0.3, 14-day half-life)                              ││
│  │  - 8 facets: topic/intent/tone-energy/depth/novelty/time/social/mix    ││
│  │  - Normalization & confidence tracking                                 ││
│  │  - Persona→vector conversion (28-dim)                                  ││
│  └─────────────────────────────────────────────────────────────────────────┘│
│                                                                               │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │                       SCORING & RANKING                                 ││
│  │  score = 0.25×emotion + 0.35×persona + 0.15×time + 0.10×depth          ││
│  │        + 0.10×intent + 0.05×universe - fatigue + serendipity           ││
│  │  - Diversity enforcement (topic/author caps)                            ││
│  │  - Exploration rate (5-15% based on novelty)                            ││
│  │  - Human-readable explanations                                          ││
│  └─────────────────────────────────────────────────────────────────────────┘│
└────────────────┬─────────────────────────────────────────────────────────────┘
                 │
                 │ Database Queries
                 │
┌────────────────▼─────────────────────────────────────────────────────────────┐
│                         DATABASE LAYER (PostgreSQL)                           │
│                                                                               │
│  ┌────────────────┐  ┌────────────────────┐  ┌─────────────────────────────┐│
│  │   Contents     │  │ Content Metadata   │  │   Users                     ││
│  │  - text        │  │  - emotions        │  │  - archetype_hint           ││
│  │  - author_id   │  │  - tone/energy     │  │  - wrs (Web3 score)         ││
│  │  - topic       │  │  - embed (384-dim) │  │  - persona_version          ││
│  │  - created_at  │  │  - universe/intent │  │  - created_at               ││
│  └────────────────┘  └────────────────────┘  └─────────────────────────────┘│
│                                                                               │
│  ┌────────────────┐  ┌────────────────────┐  ┌─────────────────────────────┐│
│  │ Interactions   │  │ User Emotion State │  │ Persona Profiles (NEW)      ││
│  │  - user_id     │  │  - valence         │  │  - blob (JSONB)             ││
│  │  - content_id  │  │  - energy          │  │    · topic_affinity         ││
│  │  - type        │  │  - vector          │  │    · intent_pref            ││
│  │  - dwell_ms    │  │  - updated_at      │  │    · tone_energy            ││
│  │  - ts          │  │                    │  │    · depth_format           ││
│  └────────────────┘  └────────────────────┘  │    · novelty/time/social    ││
│                                              │  - confidence               ││
│  ┌────────────────┐  ┌────────────────────┐  │  - version                  ││
│  │ Rec History    │  │ Rec Explanations   │  └─────────────────────────────┘│
│  │  - served_ids  │  │  - content_id      │                                 │
│  │  - scores      │  │  - why (text)      │  ┌─────────────────────────────┐│
│  │  - ts          │  │  - ts              │  │ Persona History (NEW)       ││
│  └────────────────┘  └────────────────────┘  │  - diff (JSONB)             ││
│                                              │  - ts                       ││
│                                              └─────────────────────────────┘│
└────────────────┬─────────────────────────────────────────────────────────────┘
                 │
                 │ File System I/O
                 │
┌────────────────▼─────────────────────────────────────────────────────────────┐
│                            STORAGE & CONFIG                                   │
│                                                                               │
│  ┌────────────────────┐  ┌────────────────────┐  ┌─────────────────────────┐│
│  │  FAISS Index       │  │  Model Cache       │  │  Config Files           ││
│  │  - faiss.index     │  │  - transformers/   │  │  - persona.yaml         ││
│  │  - id_map.json     │  │  - sentence-trans/ │  │  - .env                 ││
│  └────────────────────┘  └────────────────────┘  └─────────────────────────┘│
└───────────────────────────────────────────────────────────────────────────────┘
```

---

## Component Details

### 1. **API Layer (FastAPI)**

**Purpose**: HTTP interface for all client interactions.

**Routers**:
- **Health** (`/health`) - System health check
- **Ingest** (`POST /ingest`) - Bulk content ingestion with auto-tagging
- **Interact** (`POST /interact`) - Record user interactions, update all state layers
- **Recommend** (`GET /recommend`) - Personalized recommendations with explanations
- **Persona** (`GET /persona/{id}`, `DELETE /persona/{id}`) - Persona management

**Flow**:
```
Client Request → Router → Schema Validation → Service Layer → Database → Response
```

---

### 2. **Service Layer**

#### **2.1 Embeddings Service**
- **Model**: `sentence-transformers/all-MiniLM-L6-v2` (free, 384-dim)
- **Purpose**: Convert text to semantic vectors
- **Used for**: Content search, emotion state tracking
- **Cache**: LRU-cached model singleton

#### **2.2 Emotions Service**
- **Models**:
  - `j-hartmann/emotion-english-distilroberta-base` (7 emotions)
  - `cardiffnlp/twitter-roberta-base-sentiment` (3 sentiments)
- **Purpose**: Auto-tag content with emotional metadata
- **Outputs**: primary_emotion, secondary_emotion, tone, energy_level, category
- **Mapping**: Emotions → metadata fields (custom heuristics)

#### **2.3 Time Weights Service**
- **Algorithm**: 12 time buckets (6-8 AM, 8-10 AM, ..., 5-6 AM)
- **Purpose**: Match content to user's current time-of-day state
- **Features**:
  - Preferred emotions per bucket
  - Tone/energy preferences
  - Category biases (morning=learning, night=reflection)
- **Scoring**: `calculate_time_match_score()` returns 0-1 fit

#### **2.4 FAISS Index Service**
- **Algorithm**: IndexFlatIP (cosine similarity via dot product)
- **Purpose**: Fast semantic search over content embeddings
- **Operations**:
  - `build()` - Initial index construction
  - `add()` - Incremental updates
  - `search()` - K-nearest neighbors
  - `save()/load()` - Persistence
- **Mapping**: Maintains FAISS index position → content ID

#### **2.5 Drift Service (Emotional State)**
- **Algorithm**: EWMA on interaction-weighted content vectors
- **Purpose**: Track user's evolving emotional signature
- **State**: (valence, energy, high-dim vector)
- **Updates**:
  - Like (1.0×): move toward content
  - Save (1.2×): stronger pull (regulation signal)
  - Comment (1.3×): cognitive engagement
  - Share (1.5×): self-expression
  - Skip (-1.0×): move away
- **Regulation**: `get_regulation_target()` - mirror current state, then nudge positive

#### **2.6 Dual-Feed Service**
- **Algorithm**: WRS (Web3 Resonance Score) tracking
- **Purpose**: Dynamic Humanverse/Builderverse content mixing
- **Ratios**:
  - Pure Normie: 10% builder, 90% human
  - Web3 Native: 90% builder, 10% human
- **Updates**: Positive engagement with builder content → WRS ↑
- **Constraints**: Always maintain 10-15% bridge content

#### **2.7 Persona Service (NEW)**
- **Algorithm**: EWMA on 8 categorical/scalar facets
- **Purpose**: Learn persistent user preferences from interactions alone
- **Facets**:
  1. **Topic Affinity** (6 categories): normalized probability distribution
  2. **Intent Preferences** (5 types): learn/reflect/question/meme/flex
  3. **Tone × Energy** (9 combos): warm/neutral/assertive × low/med/high
  4. **Depth & Format**: surface/deep, short/long, text/image/video
  5. **Novelty**: 0-1 scalar (serendipity tolerance)
  6. **Time Windows**: 12-bucket frequency distribution
  7. **Social Expression**: 0-1 scalar (share vs save propensity)
  8. **Universe Mix**: builder/human ratio (from WRS)

- **Update Flow**:
  ```
  Interaction → extract_features() → EWMA update → normalize()
  → apply_bounds() → calculate_confidence() → save to DB
  ```

- **Confidence**: `f(sample_size, recency)` with 14-day half-life decay

- **Exploration**: Novelty-driven rate (5-15%)

#### **2.8 Scoring & Ranking Service**
- **Algorithm**: Weighted multi-factor scoring
- **Formula**:
  ```
  score = w_emotion × emotion_sim(user_vec, content_vec)
        + w_persona × persona_sim(user_persona, content_persona)  ← HIGHEST
        + w_time × time_fit(time_bucket, time_prefs)
        + w_depth × depth_match(user_depth_pref, content_depth)
        + w_intent × intent_match(user_intent_pref, content_intent)
        + w_universe × universe_bias(user_mix, content_universe)
        - fatigue_penalty(recent_topics, recent_authors)
        + serendipity_boost(novelty)
  ```

- **Weights** (from `config/persona.yaml`):
  - emotion: 0.25
  - **persona: 0.35** ← highest
  - time: 0.15
  - depth: 0.10
  - intent: 0.10
  - universe: 0.05

- **Diversity**:
  - Topic repetition cap: 3
  - Author repetition cap: 2
  - Serendipity injection: 5-15% (novelty-driven)

- **Explanations**: Human-readable reasons (never raw emotion labels)

---

### 3. **Database Layer (PostgreSQL/SQLite)**

**Schema**:

```sql
-- Content
CREATE TABLE contents (
    id SERIAL PRIMARY KEY,
    text TEXT NOT NULL,
    media_type VARCHAR(20),
    author_id VARCHAR(255),
    topic VARCHAR(255),
    raw_meta JSONB,
    created_at TIMESTAMP
);

-- Content metadata (emotional/cognitive tags + embeddings)
CREATE TABLE content_metadata (
    id SERIAL PRIMARY KEY,
    content_id INTEGER REFERENCES contents(id),
    primary_emotion VARCHAR(50),
    secondary_emotion VARCHAR(50),
    tone VARCHAR(50),
    energy_level VARCHAR(20),
    category VARCHAR(100),
    ideal_time_slot VARCHAR(10),
    universe VARCHAR(20),
    intent VARCHAR(20),
    cognitive_depth VARCHAR(20),
    embed JSONB,  -- 384-dim vector
    sentiment_scores JSONB,
    emotion_scores JSONB
);

-- Users
CREATE TABLE users (
    id SERIAL PRIMARY KEY,
    archetype_hint VARCHAR(50),
    wrs FLOAT DEFAULT 0.0,
    persona_version INTEGER DEFAULT 0,
    created_at TIMESTAMP
);

-- User emotional state
CREATE TABLE user_emotion_state (
    user_id INTEGER PRIMARY KEY REFERENCES users(id),
    valence FLOAT,
    energy FLOAT,
    vector JSONB,  -- High-dim emotion vector
    updated_at TIMESTAMP
);

-- Persona profiles (NEW)
CREATE TABLE persona_profiles (
    user_id INTEGER PRIMARY KEY REFERENCES users(id),
    blob JSONB,  -- All 8 facets
    version INTEGER,
    confidence FLOAT,
    updated_at TIMESTAMP
);

-- Persona history (NEW)
CREATE TABLE persona_history (
    id SERIAL PRIMARY KEY,
    user_id INTEGER REFERENCES users(id),
    diff JSONB,
    ts TIMESTAMP
);

-- Interactions
CREATE TABLE interactions (
    id SERIAL PRIMARY KEY,
    user_id INTEGER REFERENCES users(id),
    content_id INTEGER REFERENCES contents(id),
    type VARCHAR(20),  -- like/save/comment/share/skip
    dwell_ms INTEGER,
    ts TIMESTAMP
);

-- Recommendation history
CREATE TABLE rec_history (
    id SERIAL PRIMARY KEY,
    user_id INTEGER REFERENCES users(id),
    served_ids JSONB,
    scores JSONB,
    ts TIMESTAMP
);

-- Recommendation explanations
CREATE TABLE rec_explanations (
    id SERIAL PRIMARY KEY,
    user_id INTEGER REFERENCES users(id),
    content_id INTEGER REFERENCES contents(id),
    why TEXT,
    ts TIMESTAMP
);
```

---

## Data Flow Diagrams

### **Flow 1: Content Ingestion**

```
Input: JSONL/API (text, author_id, topic)
   ↓
[Ingest Router]
   ↓
Generate embedding ──→ [Embeddings Service] → 384-dim vector
   ↓
Analyze emotions ────→ [Emotions Service] → emotional tags
   ↓
Infer metadata ──────→ tone, energy, category, time_slot, universe, intent
   ↓
[Save to DB]
   ├─→ contents table (raw text)
   ├─→ content_metadata table (all tags + embed)
   └─→ FAISS index (vector + ID)
   ↓
Output: {ingested: N, total: M}
```

### **Flow 2: User Interaction**

```
Input: {user_id, content_id, type, dwell_ms}
   ↓
[Interact Router]
   ↓
Save interaction ────→ interactions table
   ↓
┌─────────────────────┬─────────────────────┬──────────────────────┐
│                     │                     │                      │
Update Emotion State  Update WRS           Update Persona (NEW)
│                     │                     │                      │
[Drift Service]       [Dual-Feed Service]  [Persona Service]
│                     │                     │                      │
- Weighted EWMA       - Builder content?    - Extract features
- Blend vectors       - Positive → WRS ↑   - EWMA per facet
- Update valence/     - Skip → WRS ↓       - Normalize
  energy              - Adjust mix ratio   - Update confidence
│                     │                     │                      │
Save → user_emotion   Save → users.wrs     Save → persona_profiles
       _state table                                .blob
   ↓
Output: {status: "recorded", interaction_id: ID}
```

### **Flow 3: Recommendation Generation**

```
Input: {user_id, k=20}
   ↓
[Recommend Router]
   ↓
Load user data ──────→ user_emotion_state, persona_profiles, recent interactions
   ↓
Determine dual-feed mix ──→ [Dual-Feed Service] → builder%, human%, bridge%
   ↓
Get semantic candidates ──→ [FAISS Search] → k×3 candidates (over-fetch)
   ↓
Filter by universe ────→ Match universe targets
   ↓
Score each candidate
   ├─→ Emotion similarity (user_vec ⋅ content_vec)
   ├─→ Persona similarity (persona_vec ⋅ content_persona_vec) ← HIGHEST
   ├─→ Time fit (current_slot vs ideal_slot + time_prefs)
   ├─→ Depth match (user depth pref vs content depth)
   ├─→ Intent match (user intent pref vs content intent)
   ├─→ Universe bias (user mix vs content universe)
   ├─→ Regulation (mirror→regulate logic)
   ├─→ Fatigue penalty (topic/author repetition)
   └─→ Serendipity boost (novelty-driven)
   ↓
[Scoring Service] → sorted list
   ↓
Apply diversity ──────→ Topic/author caps, inject serendipity
   ↓
Generate explanations ──→ Human-readable "why" for each item
   ↓
Save to rec_history, rec_explanations
   ↓
Output: {user_id, items: [{content, score, why}, ...], user_valence, user_energy}
```

---

## Configuration System

### **File: `config/persona.yaml`**

All persona behavior is config-driven:

```yaml
ewma:
  alpha: 0.3              # Learning rate
  half_life_days: 14      # Recency decay

interaction_weights:
  like:
    topic_affinity: 1.0
    intent_pref: 0.8
  save:
    depth_format: 1.5     # Strong depth signal
    novelty_boost: 0.1
  # ... (all 5 types)

scoring_weights:
  emotion: 0.25
  persona: 0.35           # Highest weight
  time: 0.15
  depth: 0.10
  intent: 0.10
  universe: 0.05

exploration:
  base_rate: 0.05
  max_rate: 0.15
  novelty_multiplier: 0.1

bounds:
  topic_affinity:
    min: 0.01
    max: 0.80
  # ... (all facets)

cold_start:
  archetype_presets:
    web3_native:
      topic_affinity:
        startups_crypto: 0.60
        # ...
```

### **File: `.env`**

Environment-specific settings:

```env
DATABASE_URL=postgresql://...
FAISS_INDEX_PATH=./data/faiss.index
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMOTION_MODEL=j-hartmann/emotion-english-distilroberta-base
```

---

## Key Algorithms

### **1. EWMA Update (Persona)**

```python
def ewma_update(current: float, delta: float, alpha: float) -> float:
    return (1 - alpha) * current + alpha * delta

# For distributions:
for key, delta_val in delta.items():
    current_val = current.get(key, 0.0)
    if delta_val > 0:
        updated[key] = (1 - alpha) * current_val + alpha * delta_val
    else:  # Decay
        updated[key] = max(0.0, (1 - alpha) * current_val + alpha * delta_val)

# Normalize to probability distribution
total = sum(updated.values())
normalized = {k: v/total for k, v in updated.items()}
```

### **2. Persona Similarity**

```python
def persona_similarity(user_persona: np.ndarray, content_persona: np.ndarray) -> float:
    # Both vectors are 28-dim (6 topics + 5 intents + 9 tone-energy + 5 depth/format + 3 scalars)
    norm_user = user_persona / (np.linalg.norm(user_persona) + 1e-8)
    norm_content = content_persona / (np.linalg.norm(content_persona) + 1e-8)
    return float(np.dot(norm_user, norm_content))
```

### **3. Confidence Calculation**

```python
def calculate_confidence(sample_count: int, now: datetime, last_updated: datetime) -> float:
    min_samples = 20
    sample_confidence = min(1.0, sample_count / min_samples)

    days_since = (now - last_updated).days
    half_life = 14
    recency_factor = 0.5 ** (days_since / half_life)

    return sample_confidence * recency_factor
```

---

## Performance Characteristics

| Component | Latency | Notes |
|-----------|---------|-------|
| Embedding generation | ~50ms | Cached model, CPU |
| Emotion analysis | ~30ms | Cached model, CPU |
| FAISS search (k=60) | ~5ms | IndexFlatIP, 1K-100K items |
| Persona update | ~10ms | JSONB update, normalization |
| Scoring (60 candidates) | ~20ms | Vectorized numpy ops |
| Full recommendation | ~150ms | End-to-end (cold) |

**Scaling**:
- Content: 100K+ items (FAISS CPU handles 1M+)
- Users: 10K+ concurrent (PostgreSQL pooling)
- Throughput: 100+ recs/sec (single instance)

---

## Privacy & Security

1. **No PII**: Only user_id stored
2. **No external calls**: All ML models run locally
3. **Transparent**: GET /persona shows what system knows
4. **Erasable**: DELETE /persona resets to cold-start
5. **Config-driven**: All weights auditable in YAML
6. **No emotion labels to users**: Explanations use neutral language

---

## Testing Strategy

### Unit Tests
- `test_time_weights.py` - Time bucket mapping
- `test_scoring.py` - Emotion regulation, scoring
- `test_entropy.py` - Diversity, serendipity
- `test_persona.py` - EWMA updates, normalization
- `test_api.py` - Integration flows

### Evaluation Metrics
- Persona stability (cosine similarity week-over-week)
- Acceptance rate (positive interactions / total)
- Serendipity acceptance (by novelty bucket)
- Topic entropy (Shannon)

---

## Deployment

```bash
# 1. Setup
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Database
docker-compose up -d postgres
alembic upgrade head

# 3. Ingest data
python src/pipelines/ingest_contents.py --src data/sample_contents.jsonl

# 4. Run
uvicorn src.app:app --host 0.0.0.0 --port 8000

# 5. Test
pytest tests/ -v
```

---

## Future Extensions

1. **Multi-modal**: Add image/video embeddings (CLIP)
2. **Social graph**: Friend-based collaborative filtering
3. **A/B testing**: Exploration policy experimentation
4. **Real-time**: WebSocket for live feed updates
5. **Federated learning**: Privacy-preserving cross-user patterns

---

## License

MIT - Free for commercial and personal use.
