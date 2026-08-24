import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)


class SelfAttention(nn.Module):

    def __init__(self, embed_dim):

        super().__init__()

        self.embed_dim = embed_dim

        self.query = nn.Linear(embed_dim, embed_dim)

        self.key = nn.Linear(embed_dim, embed_dim)

        self.value = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):

        Q = self.query(x)

        K = self.key(x)

        V = self.value(x)

        scores = torch.matmul(Q, K.transpose(-2, -1))

        scores = scores / (self.embed_dim ** 0.5)

        attention = F.softmax(scores, dim=-1)

        output = torch.matmul(attention, V)

        return output, attention


embed_dim = 8

sequence_length = 5

batch_size = 1


x = torch.rand(batch_size, sequence_length, embed_dim)


model = SelfAttention(embed_dim)

output, attention = model(x)

print("Input Shape :", x.shape)

print("Output Shape :", output.shape)

print("\nAttention Matrix\n")

print(attention)