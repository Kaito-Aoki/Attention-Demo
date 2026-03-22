# Self-Attention Classifier from Scratch

A minimal self-attention mechanism built from scratch in PyTorch, trained to disambiguate the word **"bank"** — does it mean a riverbank or a financial institution?

> **Disclaimer:** This is a learning project, not a production classifier. The goal is to understand how self-attention works under the hood.

---

## What does it do?

The word "bank" is ambiguous. Its meaning depends on the context around it:

- *"bank river"* → location 🏞️
- *"bank money"* → finance 💰

This is exactly the kind of problem self-attention was designed to solve — letting a token look at surrounding tokens to figure out what it means.

---

## How the attention math works

At its core, self-attention asks: *"given this token, which other tokens should I pay attention to?"*

**1. Embeddings**: Each word is assigned an integer index, and that index maps to a learned vector. So `bank = 0` might become `[0.1, -0.3, 1.5, -3.5]` with `embedding_dim = 4`. This vector is the token's identity — it lives in *meaning space* and gets updated during training.

**2. Q, K, V Transformation**: We take that meaning-space vector and project it into three separate transformed spaces, each with a different role. And crucially — we do this for **every single token** in the sequence. Every token gets its own Q, K and V:

- **Query (Q)** — projects the token from meaning space into *questioning space*: "what am I looking for?"
- **Key (K)**   — projects the token from meaning space into *key space*: “what questions am I useful for?”
- **Value (V)** — projects the token from meaning space into *content space*: "what do I actually pass forward if selected?"

**3. Attention Scores**
```
scores = Q @ Kᵀ / sqrt(embedding_dim)
```

- The dot product of Q and K measures the overlap between the two vectors — how aligned they are in their respective spaces. High overlap means "this token is relevant to what I'm looking for." Since every token has a Q and every token has a K, every token gets to ask its question against every other token's key. Dividing by `sqrt(d)` keeps the scores from getting too large before softmax.

**4. Softmax → Weighted Sum**
```
p_scores = softmax(scores)
att_weighted = p_scores @ V
```

Softmax normalizes scores into weights that sum to 1.
Higher score → larger share of the output, smaller shares for others.

Mathematically it's a probability distribution; in practice it's used as
how much each token contributes to the final output.

**5. Residual + Pool + Classify**
The attention output is added back to the input (residual connection), averaged across the sequence, and passed to a linear layer that outputs the final class.

- Note: Standard transformers include Layer Normalization after the residual connection, but I omitted it here to keep the mechanism as minimal as possible.
---

## What I learned building this

- How Q, K, V actually work — not just the formula but *why* there are three separate projections
- How tensor shapes flow through the attention mechanism `(batch, tokens, dim)`
- Why scaled dot-product matters (without the `sqrt(d)` scaling, softmax saturates)
- What residual connections do intuitively — they let the model preserve the original embedding while adding attention context
- That even a tiny 2-example toy problem is enough to verify the mechanism works

---

## How to run it

**Install dependencies:**
```bash
pip install torch
```

**Run:**
```bash
python self_attention_classifier.py
```

On first run it trains and saves `Model.pt`. On subsequent runs it loads the saved model directly.

**At inference**, enter two words from the vocab:
```
Enter two words: bank money
```

**Vocab:** `bank`, `river`, `money`

---

## Architecture

```
[Input Tokens] (2,)
      │
      ▼
[Embedding Layer] → (2, 4)
      │
      ├──> W_Q ─> Query (2, 4)
      ├──> W_K ─> Key   (2, 4)
      └──> W_V ─> Value (2, 4)
      │
      ▼
[Scaled Dot-Product Attention] → (2, 4)
      │
      ▼
[Residual Add + Mean Pool] → (4,)
      │
      ▼
[Linear Classifier] → (2,)  [Finance | Location]
```

---

## Files

```
self_attention_classifier.py   # the implementation
Model.pt                       # saved weights (generated after training)
```