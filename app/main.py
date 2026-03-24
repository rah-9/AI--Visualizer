from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
import os

from app.routes import router

app = FastAPI(title="The Pitch Visualizer")

# Ensure static directories and model caches exist locally
os.makedirs(os.path.join("static", "generated_images"), exist_ok=True)
os.makedirs("models", exist_ok=True)

# Mount the static file serving for generated storyboard images
app.mount("/static", StaticFiles(directory="static"), name="static")

# Include web routes and APIs
app.include_router(router)
