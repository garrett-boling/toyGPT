import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 64 # how many discrete sequences will we process in parallel?
block_size = 256 # what is the maximum content length for predictions?
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
device = 'cpu' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2
# ============

torch.manual_seed(1337)

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# here are all the unique characters that exist in our text file
# to gather text file: wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
chars = sorted(list(set(text)))
vocab_size = len(chars)

# map from characters to ints
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i, ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: pull in string, spit out list of ints
decode = lambda l: ''.join([itos[i] for i in l]) # decodes: take a list of ints, spit out a string

# train and test splits
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data)) # the first 90% of the dataset will be used for training, the rest for validation/testing
train_data = data[:n]
val_data = data[n:]

# data loading
def get_batch(split):
    # create a small batch of data of (inputs) x, and (targets) y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    '''
    estimate the loss on train and val sets at the current iteration
    used to track progress during training
    :return:
    '''
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class Head(nn.Module):
    """ one self attention head of the transformer """

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False) # what do i contain?
        self.query = nn.Linear(n_embd, head_size, bias=False) # what am i looking for?
        self.value = nn.Linear(n_embd, head_size, bias=False) # what information do i need to pass forward?
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        '''
        input of size (batch, time-step, channels)
        output of size (batch, time-step, head size)
        B = batch size
        T = time steps
        C = channels (embedding dimension)
        '''
        B,T,C = x.shape
        k = self.key(x) # (B, T, head size), key
        q = self.query(x) # (B, T, head size), query

        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5 # (B, T, head size) @ (B, head size, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        wei = self.dropout(wei)

        # perform the weighted aggregation of the values
        v = self.value(x) # (B, T, head size)
        out = wei @ v # (B, T, T) @ (B, T, head size) -> (B, T, head size)
        return out

class MultiHeadAttention(nn.Module):
    '''
    multiple heads of self-attention running in parallel
    '''

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)]) # manages a list of heads running in parallel
        self.proj = nn.Linear(head_size * num_heads, n_embd) # combines the output of all heads, projects it back to the embedding dimension
        self.dropout = nn.Dropout(dropout) # regularizes the combined output to prevent overfitting

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1) # concatenate the output of all heads along the last dimension (head size)
        out = self.dropout(self.proj(out)) # project the concatenated output back to the embedding dimension and apply dropout for regularization
        return out

class FeedForward(nn.Module):
    '''
    a simple linear layer followed by a non-linearity
    '''

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), # expand embedding dimension to 4x its size, allowing the model to learn more complex representations and interactions between features
            nn.ReLU(), # apply a non-linear activation function to introduce non-linearity into the model, enabling it to learn more complex patterns in the data
            nn.Linear(4 * n_embd, n_embd), # project back to the original embedding dimension, ensuring that the output of the feedforward network can be added to the input of the transformer block (residual connection)
            nn.Dropout(dropout), # regularize the output of the feedforward network to prevent overfitting by randomly setting a fraction of the output units to zero during training
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    '''
    transformer block: communication followed by computation
    '''

    def __init__(self, n_embd, n_head):
        # n_embd: embedding dimension, n_head: number of heads we want to use
        super().__init__()
        head_size = n_embd // n_head # calculate the size of each head by dividing the embedding dimension by the number of heads
        self.sa = MultiHeadAttention(n_head, head_size) # self-attention layer that allows the model to attend to different parts of the input sequence simultaneously
        self.ffwd = FeedForward(n_embd) # feedforward layer that processes the output of the self-attention layer, allowing the model to learn complex transformations of the input data
        self.ln1 = nn.LayerNorm(n_embd) # layer normalization applied before the self-attention layer to stabilize and accelerate training by normalizing the input features across the embedding dimension
        self.ln2 = nn.LayerNorm(n_embd)# layer normalization applied before the self-attention layer to stabilize and accelerate training by normalizing the input features across the embedding dimension

    def forward(self, x):
        '''
        The input x is added back to the output of both the self-attention and feedforward layers.
        This helps preserve the original information and improves gradient flow during training.
        Layer Normalization: Applied before the self-attention and feedforward layers to stabilize training.
        Self-Attention: Captures relationships between tokens in the sequence.
        Feedforward Network: Enriches token representations independently for each position.
        :param x: input
        :return: Output: A tensor of the same shape as the input, with transformed representations.
        '''
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd) # final layer normalization
        self.lm_head = nn.Linear(n_embd, vocab_size)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        # idx and targets are both (B, T) tensor of ints
        tok_emb = self.token_embedding_table(idx) # (B, T, C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T, C)
        x = tok_emb + pos_emb # (B, T, C)
        x = self.blocks(x) # (B, T, C)
        x = self.ln_f(x) # (B, T, C)
        logits = self.lm_head(x) # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

model = GPTLanguageModel()
m = model.to(device)
# print number of parameters in the model
print(sum(p.numel() for p in m.parameters())/1e6, 'M parameters')

# create a PyTorch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):
    # every once in a while, evaluate the loss on train and val sets
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# generate from the model
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
