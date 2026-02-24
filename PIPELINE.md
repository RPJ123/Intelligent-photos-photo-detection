# Intelligent Photos — Pipeline of Execution

Application similar to Google Photos: learn from images to identify **world entities** (people, pets, objects) and **actions/scenes**, support **custom labels** for living entities, and answer **natural-language queries** (e.g. *"a picture of me and my cat at the beach"*).

---

## 1. High-Level Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                        INTELLIGENT PHOTOS PIPELINE                               │
└─────────────────────────────────────────────────────────────────────────────────┘

  ┌──────────────┐     ┌──────────────────┐     ┌─────────────────────┐
  │   INGEST     │────▶│   FEATURE / DL    │────▶│   ENTITY LABELING    │
  │   Photos     │     │   EXTRACTION      │     │   (prompt for names) │
  └──────────────┘     └──────────────────┘     └──────────┬──────────┘
         │                          │                       │
         │                          ▼                       ▼
         │                 ┌──────────────────┐     ┌─────────────────────┐
         │                 │  SCENE / ACTION  │     │   STORAGE & INDEX    │
         │                 │  RECOGNITION     │     │   (searchable store)  │
         │                 └────────┬─────────┘     └──────────┬──────────┘
         │                          │                          │
         │                          └────────────┬─────────────┘
         │                                       ▼
         │                              ┌─────────────────────┐
         └─────────────────────────────▶│   QUERY PARSING     │
                                        │   (NLP → entities   │
                                        │   + scene/action)   │
                                        └──────────┬──────────┘
                                                   │
                                                   ▼
                                        ┌─────────────────────┐
                                        │   RETRIEVAL & RANK   │
                                        │   Return photos      │
                                        └─────────────────────┘
```

---

## 2. Stage-by-Stage Execution

### Stage 1 — Ingest

- **Input:** Photo album upload (folder / zip / UI upload).
- **Output:** List of image paths + basic EXIF/metadata (date, location if present).
- **Notes:** Support JPEG/PNG/HEIC; optional resize for model input; keep originals for display.

### Stage 2 — Feature / DL Extraction (per image)

| Component | Role | Suggested approach |
|-----------|------|--------------------|
| **Object detection** | Bounding boxes for people, animals, common objects | Pre-trained model (e.g. YOLO, DETR, or COCO-based) |
| **Face / entity regions** | Crops for “who is in this photo” | Face detection (e.g. RetinaFace/MTCNN) → optional face embedding (e.g. ArcFace/InsightFace) for clustering same person |
| **Scene / place** | Indoor/outdoor, beach, park, etc. | Scene classifier or vision encoder (e.g. CLIP, ResNet on Places) |
| **Action / activity** | Running, swimming, eating, etc. | Action recognition or CLIP-style “action” embeddings |

- **Output per image:**  
  - Bounding boxes + class labels (person, cat, dog, etc.)  
  - Face/entity crops + **anonymous IDs** (e.g. `person_1`, `person_2`, `cat_1`) from clustering  
  - Scene and action tags or embeddings  

This is the core “DL” part: **training** can be:
- **Option A (demo-friendly):** Use only **pre-trained** models (no training); “learning” = clustering + you assigning labels.
- **Option B (custom learning):** Fine-tune a small classifier or adapter on your data for your own categories/entities.

For a **demo**, Option A is enough: pre-trained models provide entities and categories; the system “learns” **your** names via the labeling step.

### Stage 3 — Entity labeling (your custom names)

- **Trigger:** After processing an album (or batch), show detected **living entities** with default IDs: `person_1`, `person_2`, `cat_1`, etc.
- **Flow:**
  - For each such ID, show a few **example thumbnails** (crops or highlighted regions).
  - **Prompt:** “Who is person_1?” → user types a label (e.g. “me”, “John”, “mom”).
  - Store mapping: `person_1` → “me”, `cat_1` → “my cat”, etc.
- **Output:** Same entity index as before, plus **label map** (anonymous_id → user-defined name). Optional: persist face embeddings so “person_1” can be matched in future uploads.

### Stage 4 — Storage & index

- **Store:**
  - Image paths and metadata.
  - Per-image: bounding boxes, entity IDs, scene/action tags (or embeddings).
  - Global: entity_id → user label; optional face embedding per entity.
- **Index:**  
  - For **semantic search** (e.g. “beach”, “running”): use vector index (e.g. FAISS, Annoy, or SQLite + embedding column) on scene/action (and optionally CLIP image embedding).  
  - For **entity filter** (“me”, “my cat”): filter by entity_id or label.  
- **Output:** Searchable store: by entity label, by scene/action, by embedding similarity.

### Stage 5 — Query parsing (NLP)

- **Input:** User query string, e.g. *“a picture of me and my cat at the beach”*.
- **Steps:**
  1. **Entity extraction:** Identify “me” and “my cat” → resolve to `person_1`, `cat_1` (or whatever IDs you assigned).
  2. **Scene/action extraction:** “at the beach” → scene = beach; optional “picture of” = no specific action.
- **Output:** Structured query: `{ entities: ["person_1","cat_1"], scene: "beach", optional_action: null }` (or equivalent).

Implementation options: simple keyword/heuristic rules, or a small NER/classification model, or LLM API (e.g. “extract entities and place from this sentence”) for demo flexibility.

### Stage 6 — Retrieval & rank

- **Retrieval:**
  - Filter images that contain **all** requested entities (from Stage 4 index).
  - Optionally filter or re-rank by **scene** (e.g. “beach”) and **action**.
- **Ranking:** Combine:
  - Match score (all entities present + scene/action match).
  - Optional: embedding similarity between query and image (if using CLIP).
- **Output:** Ordered list of photo IDs/paths to show in the UI.

---

## 3. End-to-End Execution Order (summary)

1. **One-time / periodic:**  
   - Load pre-trained models (object, face, scene/action).  
   - Optional: train or fine-tune on a suggested dataset (e.g. COCO, Open Images, or your own) if you want custom categories.

2. **Per album upload:**  
   - Ingest → DL extraction (objects, faces/entities, scene, action) → assign default entity IDs (person_1, cat_1, …) → **prompt user for labels** → save labels + write to storage & index.

3. **Per user query:**  
   - Parse query (entities + scene/action) → retrieve from index → rank → return photo list.

4. **Demo:**  
   - Small sample album + pre-computed index + simple UI (upload, label, search box) so you can show: upload → label “me” / “my cat” → ask “me and my cat at the beach” → see results.

---

## 4. Suggested Dataset (for training, optional)

- **No training (demo):** Your own photos only; models are pre-trained (e.g. COCO, face models).
- **With training:**  
  - **COCO** / **Open Images:** object detection + captions.  
  - **Places365 / Places410:** scene recognition.  
  - **Custom:** A few hundred photos you label for “me”, “my cat”, “beach”, etc., to fine-tune a small head or adapter.

For a **demo**, starting with **pre-trained models + your own small album** is enough; dataset can be added later for “learning” custom world entities at scale.

---

## 5. Demo readiness

- **Backend:** Single entrypoint (e.g. FastAPI) with:  
  - `POST /album` — upload album, run pipeline, return entity list to label.  
  - `POST /label` — submit entity_id → label.  
  - `GET /search?q=...` — return ranked photo list.
- **Frontend:** Simple UI: upload area, labeling modal (thumbnails + text input per entity), search bar, photo grid results.
- **Sample data:** One small folder of 10–20 images (people + pet + beach/park) + pre-run pipeline so the demo works without waiting for extraction.

---

## 6. Git & hosting (to be implemented)

- **Git-ready:**  
  - `.gitignore` (data, models, venv, `.env`).  
  - Clear `README.md` with setup and run instructions.  
  - Optional: `requirements.txt` / `pyproject.toml`, Dockerfile.
- **Hostable:**  
  - Backend: containerized (Docker); can be deployed to Railway, Render, Fly.io, or a VPS.  
  - Frontend: static build (e.g. React/Vite) deployable to same app or Netlify/Vercel.  
  - Steps: clone → install → configure (paths, optional API keys) → run backend + frontend → optional one-click deploy from repo.

---

## 7. Next step

Once you confirm this pipeline, the next step is to generate the actual project (repo structure, DL integration, labeling API, search, and minimal UI) and add **concrete Git + hosting steps** in the README.
