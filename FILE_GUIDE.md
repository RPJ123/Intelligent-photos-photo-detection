# Intelligent Photos — File-by-file explanation

This document explains what each file and folder in the project does.

---

## Root

| File | Purpose |
|------|--------|
| **README.md** | Project overview, features, setup (venv, pip, run), project structure, Git and hosting steps, link to other docs. |
| **PIPELINE.md** | End-to-end pipeline: ingest → DL extraction → entity labeling → storage → query parsing → retrieval. Diagram and stage-by-stage description. |
| **DL_RELEVANCE_AND_YOUR_INVOLVEMENT.md** | Why DL is used, which models (YOLO, CLIP, face), multi-label design, and how your labels/training fit in (fine-tune, custom classes). |
| **FILE_GUIDE.md** | This file — short explanation of each project file. |
| **requirements.txt** | Python dependencies: FastAPI, uvicorn, Pillow, ultralytics, opencv, torch, transformers, facenet-pytorch, scikit-learn, etc. |
| **run.py** | Entrypoint to run the app: adds project root to `sys.path`, then runs `uvicorn` on `backend.main:app` (reload, port 8000). |
| **Dockerfile** | Docker image: Python 3.11, install deps, copy backend + frontend, run uvicorn. For deployment. |
| **.gitignore** | Ignores venv, `__pycache__`, `data/`, `*.db`, `uploads/`, `.env`, `models/`, logs, etc. |

---

## backend/

| File | Purpose |
|------|--------|
| **backend/__init__.py** | Marks `backend` as a package. |
| **backend/main.py** | FastAPI app: CORS, includes API router, mounts frontend (static files from `frontend/` or `frontend/dist/`), `/health` endpoint. |
| **backend/config.py** | Paths (`DATA_DIR`, `UPLOADS_DIR`, `DB_PATH`), ML settings (detection confidence, `PERSON_CLUSTER_EPS`, `PET_CLUSTER_EPS`, `SCENE_TOP_K`), image limits (`MAX_IMAGE_DIMENSION`, `SAVE_JPEG_QUALITY`), `DEFAULT_LABELS_BY_TYPE`, `get_uploads_path()`. |

---

## backend/api/

| File | Purpose |
|------|--------|
| **backend/api/__init__.py** | Exposes `router`. |
| **backend/api/routes.py** | All HTTP endpoints: `POST /api/album/upload`, `GET /api/album/{id}`, `GET/POST` photos/entities, `PUT /api/entities/labels`, `GET /api/search`, `POST /api/search-by-image`, `POST /api/album/{id}/reset-labels`, `DELETE /api/album/{id}`, `POST /api/db/reset`, `GET /api/photo/{album_id}/{filename}`. |

---

## backend/db/

| File | Purpose |
|------|--------|
| **backend/db/__init__.py** | Exposes `Storage`, `get_storage`. |
| **backend/db/storage.py** | SQLite storage (thread-safe, new connection per operation): create album, add/get photos (with `object_tags`), upsert/get entities, reset album labels, delete album, reset DB. Tables: `albums`, `photos`, `entities`. |

---

## backend/ml/

| File | Purpose |
|------|--------|
| **backend/ml/__init__.py** | Exposes `ObjectDetector`, `SceneEncoder`, `CropEmbedder`, `FaceEncoder`. |
| **backend/ml/detector.py** | YOLO (ultralytics): `detect()` returns person/cat/dog boxes; `detect_entities_and_objects()` returns those plus a list of other COCO class names (car, chair, etc.) per image. |
| **backend/ml/face.py** | Face pipeline: MTCNN (detect face in crop) + InceptionResnetV1 (VGGFace2) to produce a 512-d face embedding for person clustering. Returns `None` if no face. |
| **backend/ml/scene.py** | CLIP (transformers): `get_scene_tags(image)` returns top-k scene labels (beach, park, etc.); `encode_image()` for vector. |
| **backend/ml/embedding.py** | CLIP crop embedding: used for clustering when no face (person fallback) and for cat/dog crops. Returns a flat vector. |

---

## backend/models/

| File | Purpose |
|------|--------|
| **backend/models/__init__.py** | Re-exports entity, photo, and search models. |
| **backend/models/entity.py** | Pydantic: `BoundingBox`, `DetectedEntity`, `EntityRecord` (entity_id, labels, primary_label, type), `EntityLabelsUpdate`. |
| **backend/models/photo.py** | Pydantic: `PhotoRecord`, `PhotoInDB` (id, album_id, path, entity_ids, scene_tags, object_tags, …), `AlbumSummary`, `ProcessingResult`. |
| **backend/models/search.py** | Pydantic: `StructuredQuery` (entity_label_groups, scene_keywords, object_keywords), `SearchResult`, `SearchResponse`. |

---

## backend/services/

| File | Purpose |
|------|--------|
| **backend/services/__init__.py** | Exposes ingest, extraction, clustering, query_parser, retrieval. |
| **backend/services/ingest.py** | Saves uploaded files to `data/uploads/{album_id}/`, resizes if over `MAX_IMAGE_DIMENSION`, calls `run_extraction()`, persists photos and default entity records. |
| **backend/services/extraction.py** | For each image: runs detector (entities + object tags), face embed for person / CLIP crop for pet or fallback, scene tags; runs `assign_entity_ids()`; builds `PhotoInDB` list and `entities_to_label` with sample paths. |
| **backend/services/clustering.py** | `assign_entity_ids()`: per type (person/cat/dog), builds embedding matrix, runs DBSCAN with type-specific eps (`PERSON_CLUSTER_EPS` / `PET_CLUSTER_EPS`), assigns `person_1`, `person_2`, `cat_1`, etc. |
| **backend/services/query_parser.py** | `parse_query(q)`: strips “photos of”, “a/the”, splits on “and”/“with”; extracts scene (at/in/on …); builds entity_label_groups with optional synonyms (I→me); extracts object_keywords from a fixed term list. Returns `StructuredQuery`. |
| **backend/services/retrieval.py** | `search_photos(query, album_id)`: loads photos and entities, matches each photo to query (all entity groups, scene keywords, object keywords); returns sorted `SearchResult` list with scores and matched_entities/scenes/objects. |

---

## frontend/

| File | Purpose |
|------|--------|
| **frontend/index.html** | Single-page UI: header, upload section (file input, Upload), labels section (hint, Reset labels, Delete album, entity cards), search section (By text / By image, search input or file, results grid), “Start over” (Reset entire library). |
| **frontend/style.css** | Styles: CSS variables (dark theme), layout, cards, form fields, entity cards, search tabs, result grid, button variants (secondary, danger). |
| **frontend/app.js** | Logic: upload (FormData to `/api/album/upload`), render entity cards (display name + aliases, Save), reset labels (POST reset-labels, update inputs), delete album (DELETE album), reset DB (POST db/reset), text search, search-by-image, render search results. |

---

## docs/

| File | Purpose |
|------|--------|
| **docs/RECOGNITION_AND_CLUSTERING.md** | Face-based person clustering (MTCNN + InceptionResnetV1), per-type eps, separation (one entity_id = one person/pet), reset options, tuning `PERSON_CLUSTER_EPS`. |

---

## data/ (created at runtime)

| Path | Purpose |
|------|--------|
| **data/** | Created by config. Holds uploads and DB. |
| **data/uploads/** | One folder per album (`data/uploads/{album_id}/`); resized images stored here. |
| **data/intelligent_photos.db** | SQLite database (albums, photos, entities). |

---

## Summary flow

1. **Upload** → `routes.upload_album` → `ingest.ingest_album` → save files, resize → `extraction.run_extraction` → detector + face/CLIP + clustering → storage.add_photos + upsert_entity.
2. **Labels** → User edits in UI → `PUT /api/entities/labels` → storage.upsert_entity.
3. **Search** → User query → `GET /api/search` → query_parser.parse_query → retrieval.search_photos → return photo list.
4. **Reset** → Reset labels: all entities in album set to type defaults. Delete album or reset DB: remove rows (and optionally delete files).
