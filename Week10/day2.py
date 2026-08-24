#img2img = image to image generation
#here we provide an existing image + text prompt
"""
With img2img, we can tell the model:

Start from this image, but transform it according to my prompt.

This gives us much more control.

"""
#Denoising strength ; how much am i allowing the AI to forget the original image??


# image = existing_image

# result = generate(
#     image=image,
#     prompt="A cinematic medieval castle"
# )

#diffuser implementation example
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image
import torch


pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5"
)

pipe = pipe.to("cuda")


image = Image.open(
    "input.png"
).convert("RGB")


result = pipe(
    prompt="A cinematic medieval castle at sunset",
    image=image,
    strength=0.6,
    guidance_scale=7.5
).images[0]


result.save(
    "img2img_output.png"
)


#InPainting: modifying a specific portion of an image.
#A Mask tells the model this is the region u are allowed to regenerate
from diffusers import AutoPipelineForInpainting
from PIL import Image


pipe = AutoPipelineForInpainting.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-inpainting"
)

image = Image.open(
    "input.png"
).convert("RGB")

mask = Image.open(
    "mask.png"
).convert("RGB")


result = pipe(
    prompt="A black leather jacket",
    image=image,
    mask_image=mask
).images[0]


result.save(
    "inpainted.png"
)

#######################

"""
Think of it like editing a house:

txt2img
Build a new house from the description.

img2img
Renovate the entire house while using the existing house as a reference.

Inpainting
Replace only the kitchen.
"""

#If we want a model to prepare a picture with THIS exact pose, Control Net comes in which adds an additional structure controls signal(edges , human pose, depth etc) to the diffusion process

#MAjor controlNet types:-
#Canny edge (extracts imp edges)
#Open Pose (human body positions)
#Depth (represent approximate diff.)
#Scribble (provides a rough drawing basically concept art)

#Temporal consistency maintainance
