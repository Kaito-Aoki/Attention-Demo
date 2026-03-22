# ---- Disclaimer ----
# This is a minimal demonstration for learning purposes, not a production classifier.
# No Positional Encoding is added for simplicity.
# --------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
import os

EMBEDDING_DIM = 4
LR = 3e-3
EPOCHS = 1000

vocab = {"bank": 0, "river": 1, "money": 2}
vocab_size = len(vocab)

# --- target ---
finance  = 0
location = 1

train_1 = torch.tensor([vocab["bank"], vocab["river"]])     # [0, 1]
train_2 = torch.tensor([vocab["bank"], vocab["money"]])     # [0, 2]

train_batch = torch.stack([train_1, train_2])               # (2, 2)
target_batch = torch.tensor([location, finance])            # (2,)

# --- Self-Attention ---
class Self_Attention(nn.Module):
    def __init__(self, n_dim=EMBEDDING_DIM, vocab_size=vocab_size):
        super().__init__()

        self.n_embeddings = n_dim
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(self.vocab_size, embedding_dim=EMBEDDING_DIM)

        self.WQ = nn.Linear(self.n_embeddings, self.n_embeddings)
        self.WK = nn.Linear(self.n_embeddings, self.n_embeddings)
        self.WV = nn.Linear(self.n_embeddings, self.n_embeddings)

        self.head = nn.Linear(out_features=2, in_features=self.n_embeddings)

    def forward(self, x):
        # convert into embeddings
        x = self.embedding(x)

        # x shape is (2, 2, 4) which is batch, tokens, dims
        # x @ w_qkv => (2, 2, 4) @ (4, 4) => QKV: (2, 2, 4)     Just input transformed into 3 catagories

        Q = self.WQ(x)                  #    Q  : (2, 2, 4)     batch, queries, dim
        K = self.WK(x)                  #    K  : (2, 2, 4)     batch, keys, dim
        V = self.WV(x)                  #    V  : (2, 2, 4)     batch, values, dim

        # Q: (2, 2[queries], 4[dim]) @ K: (2, 4[dim], 2[keys]) = (2, 2, 2) two batch, two queries, two keys
        scores = Q @ K.transpose(-2, -1) / (self.n_embeddings ** 0.5)

        # --- for future ref
        # # creating mask
        # mask = torch.triu(torch.ones(scores.shape), diagonal=1) * float('-inf')
        # masked_scores = scores + mask
        # --- for future ref in slm

        # probablity over keys
        p_scores = F.softmax(scores, dim=-1)

        # pscores: (2, 2, 2) @ V: (2, 2, 4) = (2, 2, 4) two batch, two att_weighted vals, 4 dims each
        att_weighted = p_scores @ V

        # Residual connection
        x = x + att_weighted
        
        # X: (2, 2, 4) - mean across sequence, [IT DESTROYS THE ORDER OF WORDS]
        x = torch.mean(x, dim=-2)
        # X: (2, 4)    - two batch 4 dims
        
        return self.head(x)
    
# --- Model block ---
torch.manual_seed(42)
model = Self_Attention(EMBEDDING_DIM, vocab_size)

def train():
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        output = model(train_batch)
        loss = loss_fn(output, target_batch)
        loss.backward()
        optimizer.step()

        if epoch % 200 == 0:
            print(f"Epoch: {epoch} | Loss: {loss:.4f}")

    torch.save(model.state_dict(), "Model.pt")
    print("Training Done!")

if os.path.exists("Model.pt"):
    model.load_state_dict(torch.load("Model.pt", weights_only=True))
    model.eval()
    print("Loaded saved model")
else:
    print("Training...")
    train()
    model.eval()

# ---- INFERENCE ----
print("\n---Inference---\n")

user_input = input("Enter two words: ").split()
indices = torch.tensor([vocab[w] for w in user_input]).unsqueeze(0)
with torch.no_grad():
    output = model(indices)
prediction = torch.argmax(output, dim=-1)
print(output)

if prediction.item() == location:
    print("Model Output: location")
else:
    print("Model Output: Finance")