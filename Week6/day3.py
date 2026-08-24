#CPU vs GPU(Graphics Processing Unit)
#--> CPU is designed to do perform many diff kinds of tasks like opening chrome, playing music etc..
#Whereas GPU is designed to perform the same mathematical operation on thousands of numbers simultaneously  ( its like parallelism)

#Why DL loves GPUs?? TensorFlow actually performs repeated Matrix Multiplication which is one of the most parallelizable operations for computing.

#While CPU contains 4-16 cores , GPU contains thousands of small cores
#--> The same work done by CPU in 3 hrs can be done by GPU in 10 minutes

#CUDA (Compute Unified Device Architecture)--> NVIDIA's platform that allows software like TensorFlow to use NVIDIA GPUs

import tensorflow as tf
print(tf.config.list_physical_devices())

#My laptop doesnt have a GPU ( its uses Intel i5 CPU)
#SO we can use Google Collab as it provides free GPU and no CUDA installation

#!nvidia-smi  --> SMI is basically System Management Interface
#Basically a tool provided by NVIDIA , it displays info about the GPU

#Execution Time BenchMarking
#Benchmarking: Measuring the performance of something under the same conditions
#GPU wins when u have large datasets, Img processing, NLP and many epochs. If the dataset is small , then it'll lose bcz sending data to GPU also takes time

#Concept of Performance Optimization--> improving one of more of these:-
"""
🚀 Faster training
💾 Lower memory usage
⚡ Better GPU utilization
📈 Same or better accuracy in less time
"""

#Mixed Precision Training: Modern GPUs can use lower precision numbers ( 16 bit instead of 32 bit) for faster computation and lower mem. usage
