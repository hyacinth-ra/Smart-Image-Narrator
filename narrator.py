import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from gtts import gTTS

MAX_NEW_TOKENS = 50
def load_model():
    """Load and return the BLIP processor and model. Call once and cache."""
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return processor, model


def generate_caption(image: Image.Image, processor, model) -> str:
    """Generate a text caption for a PIL Image."""
    inputs = processor(image.convert("RGB"), return_tensors="pt")
    out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, num_beams=4)
    return processor.decode(out[0], skip_special_tokens=True)


def text_to_speech(caption: str, output_path: str = "description.mp3") -> str:
    """Convert caption text to an MP3 file. Returns the output path."""
    tts = gTTS(text=caption, lang="en")
    tts.save(output_path)
    return output_path
