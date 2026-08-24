#Transformers

#Before transformers, there were models like RNN, LSTM etc which were used to read the text sequentially.
#But diff problems arose like :
#Long term dependency problem ( forgetting the earlier info as u move forward )
#No parallelization
#Context bottleneck ( a word having 2 diff meanings got converted into a single hidden state)

#Then the idea of ATTENTION arose which meant that what if words were to interact with one another dynamically 
#remember imp words and ignore the irrelevant ones

#"The cat sat on the mat because it was soft".    Soft--> mat
#So transformers calculate Importance of each word
#But how does it know about importance??
#-->Transformers  create three vectors for every word (Q,K,V)
#Query (Your question)
#Key (The label)
#Value  (Actual info.)

#if query & key are similar --> high score otherwise low
#after getting scores , it converts to prob. using softmax

#Every word in the sentence has access to every other word . Thats called Self-attention
#If sentence 1 pays attention to sentence 2 -> cross attention
#If sentence 1 pays attention to itself -> self attention

#Attention heads are created and after that their results are combined using concatenation.
#different heads learn different types of relationships (syntax, semantics, long-range dependencies, etc.). Combining multiple specialized perspectives gives a much richer representation than a single attention mechanism.


#Read the article "Attention is All You Need"
