# The Pitch Visualizer

**From Words to Storyboard** — An AI-powered service that transforms narrative text into a multi-panel visual storyboard using open-source models.

---

## Project Description & Capabilities

The Pitch Visualizer is a full-stack web application that accepts a block of narrative text (e.g., a customer success story or a pitch script), intelligently breaks it into key scenes, enhances each scene into a rich visual prompt, and generates a unique AI image for every panel. The result is a cinematic storyboard displayed in a modern web interface.

### Key Features

| Feature | Description |
|---|---|
| **Narrative Segmentation** | Uses spaCy NLP to split text into logical scene-level sentences |
| **Intelligent Prompt Engineering** | Rule-based enhancement with keyword detection + optional LLM refinement via TinyLlama |
| **AI Image Generation** | Stable Diffusion XL via HuggingFace Inference API (free), with local SD fallback |
| **User-Selectable Styles** | 4 visual styles: Photorealistic, Anime, Digital Art, Comic Book |
| **Visual Consistency** | Style descriptors are prepended to every prompt to maintain a uniform look |
| **Dynamic UI** | Progressive panel-by-panel rendering with loading states |
| **Cascading Fail-Safe** | 3-tier fallback: HF API → Local SD model → Placeholder image |

---

## Project Structure

```
pitch-visualizer/
│
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI application entry point
│   ├── routes.py                # API endpoints and page routes
│   ├── services/
│   │   ├── __init__.py
│   │   ├── segmentation.py      # spaCy NLP sentence segmentation
│   │   ├── prompt_engineering.py # Rule-based + LLM prompt enhancement
│   │   └── image_generator.py   # Cascading image generation (API/Local/Placeholder)
│   └── templates/
│       ├── index.html           # Input form UI (TailwindCSS)
│       └── result.html          # Storyboard canvas with progressive rendering
│
├── static/
│   └── generated_images/       # Auto-created; stores generated PNG files
│
├── models/                     # Auto-created; for local HF model cache
├── requirements.txt
└── README.md
```

---

## Setup & Installation (Step-by-Step)

### Prerequisites

- **Python 3.10+** installed
- **pip** package manager
- **Internet connection** (for first-run model downloads and HF API)
- **GPU (optional):** CUDA-compatible GPU recommended for local SD; CPU works fine with HF API

### Step 1: Clone / Navigate to Project

```bash
cd pitch-visualizer
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

- **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **Windows (CMD):**
  ```cmd
  venv\Scripts\activate.bat
  ```
- **Linux/macOS:**
  ```bash
  source venv/bin/activate
  ```

### Step 3: Install Python Dependencies

```bash
pip install -r requirements.txt
```

This installs: FastAPI, Uvicorn, Jinja2, spaCy, transformers, diffusers, accelerate, torch, huggingface_hub, Pillow, and other required packages.

### Step 4: Download spaCy Language Model

```bash
python -m spacy download en_core_web_sm
```

This downloads the English NLP pipeline (~12 MB) used for sentence segmentation.

### Step 5: API Key Management (Optional but Recommended)

The application uses the **HuggingFace Inference API** (free tier) for image generation. For higher rate limits, set your HuggingFace token:

1. Create a free account at [huggingface.co](https://huggingface.co)
2. Go to **Settings → Access Tokens → New Token** (read permissions are sufficient)
3. Set the token as an environment variable:

   - **Windows (PowerShell):**
     ```powershell
     $env:HF_TOKEN="hf_your_token_here"
     ```
   - **Linux/macOS:**
     ```bash
     export HF_TOKEN="hf_your_token_here"
     ```

> **Note:** The app works WITHOUT a token for public models, but you may encounter rate limits during heavy use. Setting a token ensures reliable access.

### Step 6: Run the Application

```bash
# Windows users should also set UTF-8 encoding:
# PowerShell: $env:PYTHONUTF8="1"

uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### Step 7: Open in Browser

Navigate to: **http://127.0.0.1:8000**

---

## How to Use

1. **Enter your narrative** in the text area (minimum 3–5 sentences for best results)
2. **Select a visual style** from the dropdown:
   - **Photorealistic** — 8K resolution, realistic lighting, sharp focus
   - **Anime** — Studio Ghibli-inspired, vibrant colors, cel shaded
   - **Digital Art** — ArtStation-trending, cinematic, concept art
   - **Comic Book** — Graphic novel style, bold ink outlines
3. **Click "Generate Storyboard"**
4. Watch as each scene is segmented, enhanced, and rendered panel by panel
5. Each panel shows the original caption + the AI-enhanced prompt + the generated image

---

## Design Choices & Architecture

### 1. Narrative Segmentation (`segmentation.py`)

**Choice: spaCy over NLTK**

We use spaCy's `en_core_web_sm` pipeline for sentence tokenization. spaCy was chosen over NLTK because:
- It provides more accurate sentence boundary detection, especially for complex punctuation
- It handles abbreviations, ellipses, and quoted speech more reliably
- The `doc.sents` iterator is computationally efficient

Sentences shorter than 5 characters are filtered out to prevent blank or trivial scene panels.

```python
doc = nlp(text)
sentences = [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 5]
```

### 2. Prompt Engineering Methodology (`prompt_engineering.py`)

**This is the most critical component.** Simply passing a raw sentence to Stable Diffusion produces poor results because narrative text is conceptual, not visual. Our prompt engineering pipeline transforms abstract concepts into concrete visual descriptions.

#### Two-Tier Enhancement Strategy

**Tier 1 — Rule-Based Enhancement (Primary, Instant)**

A deterministic keyword-detection system that:
1. **Prepends the style prefix** at the start of the prompt (position matters — diffusion models weight early tokens more heavily)
2. **Scans for mood/setting keywords** (e.g., "struggle" → "tense atmosphere, moody lighting, dark shadows") from a curated dictionary of 14 semantic categories
3. **Appends universal quality boosters**: "ultra-detailed environment, depth of field, masterful composition"

Example transformation:
```
Input:  "A small startup struggled with customer retention"
Style:  Photorealistic

Output: "photorealistic, 8k resolution, highly detailed, realistic lighting,
         sharp focus, A small startup struggled with customer retention,
         tense atmosphere, moody lighting, dark shadows,
         ultra-detailed environment, depth of field, masterful composition,
         consistent visual character design, visually stunning"
```

**Tier 2 — LLM Enhancement (Optional Fallback)**

If a local LLM is available (default: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`), the system uses it to generate free-form cinematic descriptions. The LLM is instructed to act as a "cinematic director" and expand sentences with:
- Camera angles
- Environment descriptors
- Character traits
- Mood lighting

> The LLM tier is opt-in and requires ~2GB RAM. Set `LLM_MODEL_ID` env var to customize.

#### Why Style Goes First

Diffusion models like SDXL use CLIP text encoders that apply more attention weight to tokens appearing earlier in the prompt. By placing the style descriptor (e.g., "anime style, vibrant colors, studio ghibli") at the **beginning** rather than the end, we ensure the style has maximum influence over the generated image. This is the key to making the style dropdown actually affect the visual output.

### 3. Image Generation (`image_generator.py`)

**Choice: Cascading Fail-Safe Architecture**

Rather than depending on a single generation method that could fail, we implemented three tiers:

| Priority | Method | Requires | Speed |
|---|---|---|---|
| 1st | HuggingFace Inference API | Internet connection | ~10-30s |
| 2nd | Local Stable Diffusion | Model download (~1GB+) | ~30-120s |
| 3rd | Placeholder Image | Nothing | Instant |

- **HF Inference API** uses `huggingface_hub.InferenceClient.text_to_image()` with `stabilityai/stable-diffusion-xl-base-1.0` — this produces high-quality 1024x1024 images without any local GPU requirement
- **Local SD** (fallback) uses `segmind/tiny-sd` via the `diffusers` library — a miniaturized SD model for low-VRAM systems
- **Placeholder** renders a dark-themed image with the prompt text — ensures the UI never breaks

### 4. Visual Consistency Strategy

All prompts across a storyboard share:
- The **same style prefix** (from the user's dropdown selection)
- The **same quality suffixes** ("consistent visual character design, visually stunning")
- The **same model** (SDXL) for all panels in a single generation run

This ensures a uniform artistic tone across the entire storyboard.

### 5. Frontend Architecture

- **Input page** (`index.html`): Clean form with TailwindCSS, glassmorphism card design
- **Result page** (`result.html`): JavaScript-driven progressive rendering that:
  1. Calls `/api/segment` to split text into scenes
  2. Iterates scene-by-scene, calling `/api/generate_panel` for each
  3. Appends each panel to the DOM as it arrives (no waiting for all panels)
  4. Shows real-time loading status with the current scene being processed

---

## API Reference

### `POST /api/segment`

Segments narrative text into scenes.

**Request:**
```json
{ "text": "Your narrative text here..." }
```

**Response:**
```json
{ "sentences": ["Scene 1 text", "Scene 2 text", "Scene 3 text"] }
```

### `POST /api/generate_panel`

Generates an enhanced prompt and image for a single scene.

**Request:**
```json
{ "sentence": "A single scene description", "style": "Photorealistic" }
```

**Response:**
```json
{
  "original_text": "A single scene description",
  "enhanced_prompt": "photorealistic, 8k resolution, ..., A single scene description, ...",
  "image_url": "/static/generated_images/gen_abc123.png"
}
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | *(none)* | HuggingFace API token for higher rate limits |
| `HF_IMAGE_MODEL` | `stabilityai/stable-diffusion-xl-base-1.0` | Model used for HF API image generation |
| `SD_MODEL_ID` | `segmind/tiny-sd` | Model used for local SD fallback |
| `LLM_MODEL_ID` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Model used for LLM prompt enhancement |
| `PYTHONUTF8` | `1` | Required on Windows to avoid encoding errors |

---

## Example Input & Output

### Input Text
```
A small startup struggled with customer retention. The founder worked late nights
analyzing declining metrics on multiple monitors. After months of research, the team
discovered a breakthrough AI solution. The product launch was met with overwhelming
success and media coverage.
```

### Style: Digital Art

### Generated Storyboard (4 panels)

| Panel | Caption | Enhanced Prompt (abbreviated) |
|---|---|---|
| 1 | "A small startup struggled with customer retention" | digital art, trending on artstation, ..., tense atmosphere, moody lighting, ... |
| 2 | "The founder worked late nights analyzing declining metrics..." | digital art, trending on artstation, ..., cinematic composition, ... |
| 3 | "After months of research, the team discovered a breakthrough AI solution" | digital art, trending on artstation, ..., warm golden lighting, triumphant mood, ... |
| 4 | "The product launch was met with overwhelming success and media coverage" | digital art, trending on artstation, ..., warm golden lighting, triumphant mood, ... |

Each panel renders a unique AI-generated image reflecting the scene's mood, environment, and the chosen artistic style.

---

## Troubleshooting

| Issue | Solution |
|---|---|
| `UnicodeEncodeError` on Windows | Set `$env:PYTHONUTF8="1"` before running |
| Images are placeholders only | Check internet connection; set `HF_TOKEN` for API access |
| Port 8000 already in use | Use `--port 8001` in the uvicorn command |
| spaCy model not found | Run `python -m spacy download en_core_web_sm` |
| Rate limited by HF API | Create a free HF account and set `HF_TOKEN` |

---

## Tech Stack

- **Backend:** FastAPI + Uvicorn
- **NLP:** spaCy (`en_core_web_sm`)
- **Image Generation:** HuggingFace Inference API (SDXL) + diffusers (local fallback)
- **LLM (Optional):** TinyLlama via HuggingFace transformers
- **Frontend:** HTML5 + TailwindCSS (CDN) + Vanilla JavaScript
- **Templates:** Jinja2
- **Language:** Python 3.10+
