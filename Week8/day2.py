#LLM Landscape:

#GPT Family: How it evolved ?? Changes over time??
#RLHF(Reinforcement Learning with Human Feedbacks) introduction in the GPT 3 model

#Encoder--> read and understand the sentence (BERT)  --> basically bidirectional
#Decoder --> translate that into French/generates text(GPT)
#Encoder-Decoder --> combines both (T5)

#BERT looks left and right(basically fill in the blanks), while GPT only looks Left and predicts what has to come afterwards (one by one)

#GpT o --> "o" means omni ( images, videos, audio , text)

#Masked attention: when GPT generates, it must not peek at the future words

"""
Scaling Laws are empirical observations showing that model performance improves predictably as you increase:

-Model Size (Parameters)
-Training Data
-Compute (Training Time / FLOPs)
"""

#Scaling works better if all of these are increased together

#Concept of Tokens: whenever some text is sent to GPT, its first converted into Tokens(smallest unit a model processes)

#Tokenizers:
#BPE(Byte Pair Encoding)
#BERT
#SentencePiece (_ symbol represents the beginning of something) -> so it can be used across various languages


from transformers import AutoTokenizer

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

text = "Electroencephalography"

tokens = tokenizer.tokenize(text)

token_ids = tokenizer.convert_tokens_to_ids(tokens) #NN never sees words rather it always sees IDs

encoded = tokenizer(text)

decoded = tokenizer.decode(encoded["input_ids"]) #input ids are the actual ids sent to the model

print("\nOriginal Sentence:")
print(text)

print("\nTokens:")
print(tokens)

print("\nToken IDs:")    #Basically useful when 2 sentences as it shows that which sentence starts from here . For 1 sentence , they are all zeros
print(token_ids)

print("\nEncoded Dictionary:")
print(encoded)
 
print("\nDecoded Text:")           #number ->words
print(decoded)


#attention mask: It tells the model which tokens are real (1) and which are padding (0).
#[CLS] is a special classification token added in the start of every BERT sequence, while [SEP] is the sentence separator
#While tokenization (##) means "This token continues the previous token."
