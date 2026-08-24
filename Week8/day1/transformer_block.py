import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)


class MultiHeadAttention(nn.Module):

    def __init__(self, embed_dim, num_heads):

        super().__init__()

        assert embed_dim % num_heads == 0

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

        self.fc_out = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):

        batch_size = x.shape[0]

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim)

        Q = Q.transpose(1,2)
        K = K.transpose(1,2)
        V = V.transpose(1,2)

        scores = torch.matmul(Q, K.transpose(-2,-1))
        scores = scores / (self.head_dim ** 0.5)

        attention = F.softmax(scores, dim=-1)

        out = torch.matmul(attention, V)

        out = out.transpose(1,2).contiguous()

        out = out.view(batch_size, -1, self.embed_dim)

        out = self.fc_out(out)

        return out


class FeedForward(nn.Module):

    def __init__(self, embed_dim, hidden_dim):

        super().__init__()

        self.fc1 = nn.Linear(embed_dim, hidden_dim)

        self.fc2 = nn.Linear(hidden_dim, embed_dim)

    def forward(self, x):

        x = F.relu(self.fc1(x))

        x = self.fc2(x)

        return x


class TransformerBlock(nn.Module):

    def __init__(self, embed_dim, num_heads, hidden_dim):

        super().__init__()

        self.attention = MultiHeadAttention(embed_dim, num_heads)

        self.norm1 = nn.LayerNorm(embed_dim)

        self.ffn = FeedForward(embed_dim, hidden_dim)

        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x):

        attention = self.attention(x)

        x = self.norm1(x + attention)

        forward = self.ffn(x)

        out = self.norm2(x + forward)

        return out


embed_dim = 8

num_heads = 2

hidden_dim = 32

sequence_length = 5

batch_size = 1

x = torch.rand(batch_size, sequence_length, embed_dim)

model = TransformerBlock(embed_dim, num_heads, hidden_dim)

output = model(x)

print("Input Shape :", x.shape)

print("Output Shape :", output.shape)