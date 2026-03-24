import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
import logging

logger = logging.getLogger(__name__)

# Swapped to a tiny LLM for fast, low-RAM CPU execution
MODEL_ID = os.getenv("LLM_MODEL_ID", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# Style mappings for prompt suffix
STYLE_MAP = {
    "Photorealistic": "photorealistic, 8k resolution, highly detailed, realistic lighting, sharp focus",
    "Anime": "anime style, vibrant colors, studio ghibli, detailed background, cel shaded",
    "Digital Art": "digital art, trending on artstation, cinematic lighting, concept art",
    "Comic Book": "comic book graphic novel style, bold lines, cel shaded, dramatic lighting, ink outlines"
}

# Keywords that help build richer prompts via rules
MOOD_KEYWORDS = {
    "struggle": "tense atmosphere, moody lighting, dark shadows",
    "success": "warm golden lighting, triumphant mood, bright atmosphere",
    "fail": "cold blue lighting, somber mood, desolate environment",
    "happy": "warm sunlight, cheerful colors, bright and vibrant",
    "dark": "dramatic chiaroscuro lighting, deep shadows, noir atmosphere",
    "fight": "dynamic action pose, motion blur, intense dramatic lighting",
    "love": "soft warm golden hour lighting, romantic bokeh, dreamy atmosphere",
    "rain": "wet reflective surfaces, moody overcast sky, atmospheric fog",
    "city": "urban cityscape, neon lights, modern architecture, busy streets",
    "nature": "lush green landscape, natural sunlight, serene wilderness",
    "war": "battlefield, smoke and debris, dramatic red sky, intense atmosphere",
    "space": "cosmic nebula background, stars, zero gravity, sci-fi atmosphere",
    "ocean": "vast ocean horizon, crashing waves, deep blue tones, maritime",
    "fire": "blazing flames, ember particles, warm orange glow, intense heat",
}

def _rule_based_enhance(sentence: str, style: str) -> str:
    """
    A lightweight rule-based prompt enhancer that works instantly with zero downloads.
    Expands a simple sentence into a rich visual prompt using keyword detection.
    """
    style_prefix = STYLE_MAP.get(style, "cinematic digital art, ultra-detailed")
    
    # Detect mood/setting keywords
    lower = sentence.lower()
    mood_parts = []
    for keyword, descriptor in MOOD_KEYWORDS.items():
        if keyword in lower:
            mood_parts.append(descriptor)
    
    # Build a rich default prompt if no keywords matched
    if not mood_parts:
        mood_parts.append("cinematic composition, dramatic lighting, professional photography")
    
    mood_str = ", ".join(mood_parts[:3])  # Cap at 3 mood descriptors
    
    # CRITICAL: Style goes FIRST for maximum model attention weight
    enhanced = (
        f"{style_prefix}, {sentence}, {mood_str}, "
        f"ultra-detailed environment, depth of field, masterful composition, "
        f"consistent visual character design, visually stunning"
    )
    return enhanced


class PromptEngineer:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = None
        self.model = None
        self._llm_available = None  # None = not yet checked, True/False after

    def _try_load_model(self):
        """Attempt to load the LLM. Returns True if successful, False otherwise."""
        if self._llm_available is not None:
            return self._llm_available
            
        try:
            logger.info(f"Attempting to load LLM ({MODEL_ID}) on {self.device.upper()}...")
            print(f"[*] Attempting to load LLM ({MODEL_ID}) on {self.device.upper()}...")
            
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                MODEL_ID,
                trust_remote_code=True
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=True
            )
            
            if self.device == "cuda":
                self.model = self.model.to("cuda")
            
            self._llm_available = True
            print(f"[OK] LLM loaded successfully on {self.device.upper()}")
            return True
            
        except Exception as e:
            logger.warning(f"Could not load LLM: {e}. Falling back to rule-based prompt enhancement.")
            print(f"[WARN] LLM unavailable ({e}). Using rule-based prompt enhancement instead.")
            self._llm_available = False
            return False

    def _llm_enhance(self, sentence: str, style: str) -> str:
        """Use the loaded LLM to enhance the prompt."""
        style_suffix = STYLE_MAP.get(style, "cinematic digital art, ultra-detailed")
        
        messages = [
            {
                "role": "user",
                "content": (
                    "You are an expert cinematic director. Expand the following narrative sentence "
                    "into an explicitly detailed visual image prompt. Include specific camera angles, "
                    "environment descriptors, architectural style, character traits, and mood lighting. "
                    "Output ONLY the image prompt immediately, nothing else.\n\n"
                    f"Sentence: {sentence}"
                )
            }
        ]
        
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        if self.device == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=True,
                temperature=0.7,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        full_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the generated part after the prompt
        generated = full_text[len(prompt_text):].strip() if len(full_text) > len(prompt_text) else full_text.strip()
        generated = generated.replace('\n', ' ').replace('"', '')
        
        if len(generated) < 10:
            # LLM produced garbage, fall back
            return _rule_based_enhance(sentence, style)
        
        final_prompt = f"{generated}, {style_suffix}, consistent visual character design, visually stunning"
        return final_prompt

    def enhance_prompt(self, sentence: str, style: str) -> str:
        """
        Main entry point. Tries LLM first, falls back to rule-based enhancement.
        """
        if self._try_load_model():
            try:
                result = self._llm_enhance(sentence, style)
                print(f"[PROMPT] LLM Prompt: {result}")
                return result
            except Exception as e:
                logger.warning(f"LLM generation failed: {e}. Using rule-based fallback.")
                print(f"[WARN] LLM generation failed: {e}. Using rule-based fallback.")
        
        result = _rule_based_enhance(sentence, style)
        print(f"[PROMPT] Rule-based Prompt: {result}")
        return result

# Singleton instance for the backend session
prompt_engineer = PromptEngineer()
