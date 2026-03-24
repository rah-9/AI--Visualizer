import os
import logging
from PIL import Image

logger = logging.getLogger(__name__)

# Model ID for HuggingFace Inference API (free tier, open-source models)
HF_MODEL = os.getenv("HF_IMAGE_MODEL", "stabilityai/stable-diffusion-xl-base-1.0")

class ImageGenerator:
    def __init__(self):
        self._hf_client = None
        self._local_pipeline = None
        self._local_available = None

    def _get_hf_client(self):
        """Lazy-init the HuggingFace InferenceClient."""
        if self._hf_client is None:
            from huggingface_hub import InferenceClient
            token = os.getenv("HF_TOKEN", None)
            self._hf_client = InferenceClient(token=token)
        return self._hf_client

    def _try_hf_api(self, prompt: str, output_path: str) -> bool:
        """Strategy 1: Use HuggingFace free Inference API (no local download needed)."""
        try:
            client = self._get_hf_client()
            print(f"[*] Generating image via HuggingFace Inference API ({HF_MODEL})...")
            
            image = client.text_to_image(prompt, model=HF_MODEL)
            image.save(output_path)
            
            file_size = os.path.getsize(output_path)
            print(f"[OK] Image generated via HF API ({file_size} bytes): {output_path}")
            return True
            
        except Exception as e:
            print(f"[WARN] HF API failed: {e}")
            return False

    def _try_local_sd(self, prompt: str, output_path: str) -> bool:
        """Strategy 2: Use locally downloaded Stable Diffusion model (fallback)."""
        try:
            import torch
            from diffusers import DiffusionPipeline
            
            if self._local_available is False:
                return False
                
            if self._local_pipeline is None:
                model_id = os.getenv("SD_MODEL_ID", "segmind/tiny-sd")
                device = "cuda" if torch.cuda.is_available() else "cpu"
                dtype = torch.float16 if device == "cuda" else torch.float32
                
                print(f"[*] Loading local SD model {model_id} on {device.upper()}...")
                self._local_pipeline = DiffusionPipeline.from_pretrained(
                    model_id, torch_dtype=dtype, use_safetensors=True
                )
                if device == "cuda":
                    self._local_pipeline = self._local_pipeline.to("cuda")
                    self._local_pipeline.enable_attention_slicing()
                    
                self._local_available = True
            
            image = self._local_pipeline(
                prompt, height=512, width=512,
                num_inference_steps=15, guidance_scale=7.0
            ).images[0]
            
            image.save(output_path)
            print(f"[OK] Image generated locally: {output_path}")
            return True
            
        except Exception as e:
            print(f"[WARN] Local SD failed: {e}")
            self._local_available = False
            return False

    def _generate_placeholder(self, prompt: str, output_path: str):
        """Strategy 3: Generate placeholder image (always works, last resort)."""
        img = Image.new('RGB', (512, 512), color=(30, 30, 45))
        
        try:
            from PIL import ImageDraw
            draw = ImageDraw.Draw(img)
            
            words = prompt[:200].split()
            lines, current_line = [], ""
            for word in words:
                test = current_line + " " + word if current_line else word
                if len(test) > 40:
                    lines.append(current_line)
                    current_line = word
                else:
                    current_line = test
            if current_line:
                lines.append(current_line)
            
            draw.text((20, 20), "[Scene Preview]", fill=(120, 130, 255))
            draw.text((20, 50), "(Image generation unavailable)", fill=(150, 150, 160))
            
            y = 100
            for line in lines[:10]:
                draw.text((20, y), line, fill=(200, 200, 210))
                y += 25
        except Exception:
            pass
        
        img.save(output_path)
        print(f"[OK] Placeholder saved: {output_path}")
        return output_path

    def generate_image(self, prompt: str, output_path: str):
        """
        Cascading fail-safe image generation:
        1. HuggingFace Inference API (free, instant, no download)
        2. Local Stable Diffusion model (if downloaded/cached)
        3. Placeholder image (always works)
        """
        if self._try_hf_api(prompt, output_path):
            return output_path
        
        if self._try_local_sd(prompt, output_path):
            return output_path
        
        return self._generate_placeholder(prompt, output_path)

# Singleton instance
image_generator = ImageGenerator()
