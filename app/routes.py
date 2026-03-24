from fastapi import APIRouter, Request, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import uuid
import os

from app.services.segmentation import segment_text
from app.services.prompt_engineering import prompt_engineer
from app.services.image_generator import image_generator

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")

class SegmentRequest(BaseModel):
    text: str

class GeneratePanelRequest(BaseModel):
    sentence: str
    style: str

@router.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Render the primary input form"""
    return templates.TemplateResponse(request, "index.html")

@router.post("/generate", response_class=HTMLResponse)
async def generate_page(request: Request, text: str = Form(...), style: str = Form("Photorealistic")):
    """Handles the standard form submission and delegates to the result canvas"""
    return templates.TemplateResponse(request, "result.html", {
        "text": text,
        "style": style
    })

@router.post("/api/segment")
async def segment_api(req: SegmentRequest):
    """API endpoint to intelligently segment full narratives into scene-level sentences"""
    sentences = segment_text(req.text)
    return {"sentences": sentences}

@router.post("/api/generate_panel")
async def generate_panel_api(req: GeneratePanelRequest):
    """API endpoint invoked sequentially by the frontend to render one scene at a time"""
    try:
        # Generate rich image prompt from user sentence
        enhanced_prompt = prompt_engineer.enhance_prompt(req.sentence, req.style)
        
        # Determine paths
        image_filename = f"gen_{uuid.uuid4().hex}.png"
        image_path = os.path.join("static", "generated_images", image_filename)
        
        # Process visual generation
        image_generator.generate_image(enhanced_prompt, image_path)
        
        return {
            "original_text": req.sentence,
            "enhanced_prompt": enhanced_prompt,
            "image_url": f"/static/generated_images/{image_filename}"
        }
    except Exception as e:
        import traceback
        traceback.print_exc() # Print full stack trace to terminal
        raise HTTPException(status_code=500, detail=str(e))
