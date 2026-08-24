#Discriminative Ai: the model is trying to predict and recognize something 
#On the other hand, Generative AI be like "Create an image of a cat sitting in rainy cafe"

#We might wonder how does Ai creates images . Thats where Diffusion Models come in!

#The basic idea is:
#"Start with noise and gradually turn that noise into a meaningful image."( u do gaussian denoising step by step)
#2 Processes:

#Forward Diffusion: We take the real image and gradually add noise.
#Reverse Diffusion: Noise -> Progressively denoised image

#so this is the fundamental idea behind diffusion based img Generation

"""
"A cinematic photograph
 of a rainy street..."
            ↓
       Text Encoder
            ↓
      Text Embedding
            ↓
       ┌─────────────┐
Noise →│ Denoising   │
       │   Process   │
       └─────────────┘
            ↓
         Image

"""

# so a diffusion model is a generative model that learns to transform noisy data into structured data through an iterative denoising process.

#Forward:
#--> timestamps are made and then, at each step noise is added. Diffusion models use Gaussian noise
# --> then predicted noise and actual noise are compared ; if prediction is bad -> high loss , if prediction is good -> low loss
#--> so during this process/training it not only learns that "if these pixels are shown,  draw a dog", instead it learns textures, edges, shapes, color, spatial relationships, lighting, compositions etccc

#Generation is the Reverse Process

#But there is a problem! Doing thousands of millions of operations an image can be computationally expensive.
#So thats where Stable Diffusion comes in which uses a concept called Latent diffusion.

"""
Image
  ↓
Encoder
  ↓
Latent Representation (embedding)
  ↓
Diffusion / Denoising
  ↓
Latent Representation
  ↓
Decoder
  ↓
Image
"""

#During training, a diffusion model progressively adds noise to real images and learns to predict the noise at different timesteps. During generation, it starts from random noise and repeatedly removes predicted noise, gradually producing a structured image.

#After embeddings are formed, U net is used which is the core neural network used for predicting noise.
#It predicts what noise should be removed while taking the prompt into account.
#Now a mechanism is actually needed to connect words to the visual features which is called cross attention.
#then comes the job of the scheduler

#But after all of this process, we need an proper actual image which is attained by the help of a VAE.
#Variational Auto Encoder ; Encoding ---> image -> VAE ENcoder -> latent representation
#; Decoding ---> latent representation -> VAE Decoder -> image


#A basic prompt structure for Image engineering:-
"""
Subject  (what u want)
+ Action / Pose 
+ Environment  (where the subject exists)
+ Composition (how to scene is framed like closeup , potrait, full body , aerial view etc)
+ Lighting
+ Camera/Perspective (bokeh background , 35mm photography etc)
+ Style (an artistic style like oil painted, water colored, concept art, anime etc)
+ Quality / Detail
"""

#E.g:-A black wolf standing on a snowy mountain, cinematic composition, dramatic moonlight, dark atmospheric environment, realistic photography, highly detailed.

#Moreover a negative prompt tells the model what u dont want like blurry, low quality, distorted, extra fingers,
#deformed hands, bad anatomy, text, watermark etc

