#Taking a pre trained model and training it a little more on ur own small dataset for a specific task is referred as Fine-Tuning
#Two types:-
#Full fine Tuning (train all parameters)
#Parameter efficient fine tuning (PEFT)--> only train a small amount of paramaters

#Full Fine Tuning should be preferred only when u have abundant GPU resouces, maximum accuracy is critical
#PEFT should be used when fast experimentation is required, u have lower storage and deployment costs

#Modern LLMs use PEFT.

#LoRA--> Low Rank Adaptation
#its basically a subset of PEFT
#--> ORiginal weights(Frozen)+ small adapter matrices (changes)
#PEFT is basically a lib which allows to use LoRA(created by Hugging Face)


from peft import (
    LoraConfig,    #tells to build the LoRA adapters (settings menu)
    get_peft_model    #for attachment
)

#instead of storing Model A + Model B + Model C
#They do Base Model + Adapter 1+ Adapter 2 + Adapter 3 ....