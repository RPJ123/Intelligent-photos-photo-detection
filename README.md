<<<<<<< HEAD
# Intelligent Photos

DL-powered photo album: **object & entity detection**, **multi-label tagging** (e.g. me, human, person, man; my cat, cat, person cat), and **natural-language search** (e.g. *"me and my cat at the beach"*).

## Features

- **Upload** an album → automatic detection of people, cats, dogs (YOLO) and scene tags (CLIP).
- **Person clustering** → **face-based**: MTCNN + InceptionResnetV1 (VGGFace2) so different people get different IDs (`person_1`, `person_2`). Cat/dog use CLIP crop embeddings.
- **Entity clustering** → stable IDs across photos; per-type thresholds (tighter for faces, looser for pets).
- **Multi-label entities** → assign several labels per entity (e.g. "me", "human", "person", "man").
- **Natural-language search** → query like "me and my cat at the beach" or "photos with a car" or "chair at the beach" (entities, objects, and scene).

## Project structure

```
IntelligentPhotos/
├── backend/
│   ├── main.py           # FastAPI app
│   ├── config.py         # Paths, ML settings
│   ├── api/routes.py     # Upload, labels, search API
│   ├── db/storage.py     # SQLite storage
│   ├── ml/               # DL models
│   │   ├── detector.py   # YOLO object detection
│   │   ├── scene.py      # CLIP scene tags
│   │   └── embedding.py  # CLIP crop embedding (clustering)
│   ├── models/           # Pydantic schemas
│   └── services/         # Ingest, extraction, clustering, query, retrieval
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
├── data/                 # Created at runtime (uploads, DB)
├── requirements.txt
├── run.py
├── PIPELINE.md
└── DL_RELEVANCE_AND_YOUR_INVOLVEMENT.md
```

## Setup (local)

1. **Clone and enter the project**
   ```bash
   cd IntelligentPhotos
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   # source .venv/bin/activate  # macOS/Linux
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   First run will download YOLOv8n and CLIP (OpenAI ViT-B/32) when you first upload.

4. **Run the app**
   ```bash
   python run.py
   ```
   Open **http://localhost:8000** in your browser.

5. **Demo flow**
   - Upload a few photos (people/pets and e.g. beach/park).
   - After processing, label each entity with **multi-label** (e.g. `me, human, person, man` and `my cat, cat, person cat`).
   - Search: e.g. `me and my cat at the beach`.

## Git-ready

- **.gitignore** already excludes: `data/`, `uploads/`, `*.db`, `venv/`, `models/`, `.env`, etc.
- **Version control:** initialize and push as usual:
  ```bash
  git init
  git add .
  git commit -m "Initial Intelligent Photos project"
  git remote add origin <your-repo-url>
  git push -u origin main
  ```

## Hosting (deploy steps)

### Option A: Single server (e.g. VPS, Railway, Render)

1. **Docker (included below)**  
   Build and run the backend; serve the frontend from the same container.

2. **Without Docker**  
   - Set `PYTHONPATH` to project root (or run from project root).  
   - Run: `python run.py` or `uvicorn backend.main:app --host 0.0.0.0 --port 8000`.  
   - Point a reverse proxy (e.g. Nginx) to port 8000; serve static from `frontend/` or build and put `frontend/dist` in the same app.

### Option B: Docker

1. **Build**
   ```bash
   docker build -t intelligent-photos .
   ```

2. **Run**
   ```bash
   docker run -p 8000:8000 -v intelligent-photos-data:/app/data intelligent-photos
   ```
   Data (DB, uploads) will persist in the named volume.

3. **Deploy**  
   Push the image to a registry and run the same `docker run` (or use Docker Compose / Kubernetes) on your host or managed service (Railway, Render, Fly.io, etc.).

### Option C: Frontend and backend separately

- **Backend:** Deploy `backend/` (e.g. with the Dockerfile or `uvicorn`) and set CORS if the frontend is on another origin.
- **Frontend:** Serve the contents of `frontend/` as static files (e.g. Netlify, Vercel, or any static host). Set the API base URL in `frontend/app.js` (e.g. `const API = "https://your-api.com/api";`) or use an env-based config.

## Environment (optional)

- No env vars are required for local run.
- For production you can set:
  - `DATA_DIR` / paths in `backend/config.py` if you want data outside the project dir.

## Label reset and DB reset

- **Reset labels (album):** `POST /api/album/{album_id}/reset-labels` — sets all entity labels in that album back to type defaults (person→person/human, etc.). Use when labels are wrong or everyone was labeled the same; then re-label each entity with **different** names.
- **Delete album:** `DELETE /api/album/{album_id}?delete_files=true` — removes the album and its photos/entities from the DB; optionally deletes the upload folder so you can re-upload the same photos for fresh clustering.
- **Reset entire library:** `POST /api/db/reset?delete_upload_files=true` — removes all albums, photos, and entities; optionally wipes `data/uploads`. Use to start completely fresh.

In the UI: **Reset labels in this album**, **Delete this album**, and **Reset entire library** (with confirmations). Each entity row (person_1, person_2, …) is a different person or pet — give each a different display name so search can tell them apart.

## Docs

- **PIPELINE.md** — End-to-end pipeline (ingest → DL → labeling → storage → query → retrieval).
- **DL_RELEVANCE_AND_YOUR_INVOLVEMENT.md** — Role of DL, model choices, multi-label design, and how your labels/training fit in.
- **docs/RECOGNITION_AND_CLUSTERING.md** — Face-based person clustering, per-type eps, separation, and reset.

## License

Use and modify as you like.
=======
# Intelligent-photos-photo-detection
>>>>>>> f5128946e06fb85f836fb48b7ce9259f2558035b
