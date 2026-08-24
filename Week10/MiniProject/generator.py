import io
import os
import random
import time
import urllib.parse

import requests
from PIL import Image

# Pollinations.ai — free image generation API, no signup or API key required.
BASE_URL = "https://image.pollinations.ai/prompt"
GALLERY_DIR = os.path.join(os.path.dirname(__file__), "outputs", "gallery")


def generate_image(prompt, negative_prompt=""):
    """
    Calls the free Pollinations.ai image API and returns a PIL Image.
    No API key required. Raises RuntimeError with a friendly message on failure.
    """
    if not prompt.strip():
        raise RuntimeError("Prompt cannot be empty.")

    # Pollinations has no dedicated negative-prompt field, so we fold it
    # into the prompt in a way the model still respects reasonably well.
    full_prompt = prompt.strip()
    if negative_prompt.strip():
        full_prompt += f", avoid: {negative_prompt.strip()}"

    encoded_prompt = urllib.parse.quote(full_prompt)
    url = f"{BASE_URL}/{encoded_prompt}"

    params = {
        "width": 1024,
        "height": 1024,
        "nologo": "true",
        "seed": random.randint(0, 999_999),
    }

    try:
        response = requests.get(url, params=params, timeout=120)
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Could not reach the image service: {exc}") from exc

    if not response.ok:
        raise RuntimeError(
            f"Generation failed ({response.status_code}): {response.text[:200]}"
        )

    try:
        image = Image.open(io.BytesIO(response.content))
        image.load()
    except Exception as exc:
        raise RuntimeError(f"Server did not return a valid image: {exc}") from exc

    return image


def save_to_gallery(image, prompt):
    """Saves the generated image to outputs/gallery and returns its path."""
    os.makedirs(GALLERY_DIR, exist_ok=True)

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    safe_prompt = "".join(
        c if c.isalnum() or c in (" ", "-", "_") else "" for c in prompt
    ).strip().replace(" ", "_")[:40] or "image"

    filename = f"{timestamp}_{safe_prompt}.png"
    filepath = os.path.join(GALLERY_DIR, filename)
    image.save(filepath)
    return filepath


def list_gallery():
    """Returns gallery image paths, most recent first."""
    if not os.path.isdir(GALLERY_DIR):
        return []
    files = [
        os.path.join(GALLERY_DIR, f)
        for f in os.listdir(GALLERY_DIR)
        if f.lower().endswith(".png")
    ]
    return sorted(files, key=os.path.getmtime, reverse=True)
