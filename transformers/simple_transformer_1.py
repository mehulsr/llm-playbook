"""
Simple character-level transformer language model.

Trains a small autoregressive transformer on repeated text patterns
and generates new text from learned distributions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class SimpleTransformer(nn.Module):
    """A minimal transformer language model.

    Architecture:
        token embedding + positional embedding
        → N transformer encoder layers (with causal mask)
        → linear projection to vocabulary logits
    """

    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=2, max_seq_len=64):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.output_proj = nn.Linear(d_model, vocab_size)
        self.max_seq_len = max_seq_len

    def forward(self, x):
        """Forward pass.

        Args:
            x: Token indices of shape (batch, seq_len).

        Returns:
            Logits of shape (batch, seq_len, vocab_size).
        """
        seq_len = x.shape[1]
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)

        # Combine token and positional embeddings
        x = self.token_embedding(x) + self.position_embedding(positions)

        # Causal mask prevents attending to future tokens
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device)

        # Pass through transformer encoder stack
        x = self.transformer(x, mask=mask)

        # Project hidden states to vocabulary logits
        logits = self.output_proj(x)
        return logits


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TextDataset(Dataset):
    """Character-level dataset that produces (input, target) pairs for
    next-token prediction.

    Each sample is a contiguous chunk of ``seq_len + 1`` characters where
    the input is the first ``seq_len`` characters and the target is shifted
    by one position.
    """

    def __init__(self, text, seq_len=64):
        self.seq_len = seq_len

        # Build character-level vocabulary
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self.char_to_idx = {c: i for i, c in enumerate(self.chars)}
        self.idx_to_char = {i: c for c, i in self.char_to_idx.items()}

        # Encode the full text as a tensor of indices
        self.data = torch.tensor([self.char_to_idx[c] for c in text], dtype=torch.long)

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        chunk = self.data[idx : idx + self.seq_len + 1]
        x = chunk[:-1]  # Input:  characters [0 .. seq_len-1]
        y = chunk[1:]    # Target: characters [1 .. seq_len]
        return x, y

    def decode(self, indices):
        """Convert a tensor of token indices back to a string."""
        return "".join(self.idx_to_char[i.item()] for i in indices)


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def compute_loss(model, x, y):
    """Compute mean cross-entropy loss for next-token prediction.

    Args:
        model: The transformer model.
        x: Input token indices  — shape (batch, seq_len).
        y: Target token indices — shape (batch, seq_len).

    Returns:
        Scalar loss tensor.
    """
    logits = model(x)  # (batch, seq_len, vocab_size)

    # Flatten to (batch * seq_len, vocab_size) vs (batch * seq_len,)
    batch_size, seq_len, vocab_size = logits.shape
    loss = F.cross_entropy(
        logits.view(batch_size * seq_len, vocab_size),
        y.view(batch_size * seq_len),
        reduction="mean",
    )
    return loss


def train(model, train_loader, optimizer, scheduler, num_epochs=5):
    """Run the training loop.

    Args:
        model:        The transformer model.
        train_loader: DataLoader yielding (x, y) batches.
        optimizer:    Optimizer instance.
        scheduler:    Learning-rate scheduler (stepped once per epoch).
        num_epochs:   Number of full passes over the dataset.

    Returns:
        The trained model.
    """
    model.train()

    for epoch in range(num_epochs):
        total_loss = 0.0
        num_batches = 0

        for x, y in train_loader:
            if torch.cuda.is_available():
                x, y = x.cuda(), y.cuda()

            optimizer.zero_grad()
            loss = compute_loss(model, x, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        # Step the LR scheduler once per epoch
        scheduler.step()

        avg_loss = total_loss / num_batches
        lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {avg_loss:.4f}, LR: {lr:.6f}")

    return model


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate_sample(model, dataset, prompt="The ", max_tokens=50):
    """Autoregressively generate text from the model.

    Args:
        model:      Trained transformer model.
        dataset:    TextDataset (used for encoding / decoding).
        prompt:     Seed string to kick off generation.
        max_tokens: Number of new tokens to generate.

    Returns:
        The full generated string (prompt + new tokens).
    """
    model.eval()

    # Encode the prompt into token indices
    tokens = [dataset.char_to_idx.get(c, 0) for c in prompt]
    x = torch.tensor(tokens, dtype=torch.long).unsqueeze(0)

    if torch.cuda.is_available():
        x = x.cuda()

    generated_tokens = []

    with torch.no_grad():
        for _ in range(max_tokens):
            # Predict next-token distribution from the last position
            logits = model(x)
            next_token_logits = logits[0, -1, :]

            # Sample from the softmax distribution
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, 1)

            generated_tokens.append(next_token.item())

            # Append the new token; use a sliding window to stay within max_seq_len
            x = torch.cat([x, next_token.unsqueeze(0)], dim=1)
            if x.shape[1] > dataset.seq_len:
                x = x[:, -dataset.seq_len :]

    generated_text = "".join(dataset.idx_to_char[t] for t in generated_tokens)
    return prompt + generated_text


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    # Repeated simple sentences so the tiny model has enough signal to learn
    training_text = (
        "The quick brown fox jumps over the lazy dog. The lazy dog sleeps all day. "
        "A quick brown fox is faster than a lazy dog. The dog is lazy but happy. "
        "Quick foxes jump over lazy dogs. The brown fox is very quick indeed. "
    ) * 30

    # Dataset & dataloader
    seq_len = 32
    dataset = TextDataset(training_text, seq_len=seq_len)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

    print(f"Vocabulary size: {dataset.vocab_size}")
    print(f"Dataset size:    {len(dataset)} sequences")
    print(f"Sample chars:    {dataset.chars[:20]}")

    # Model
    model = SimpleTransformer(
        vocab_size=dataset.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_seq_len=seq_len,
    )

    if torch.cuda.is_available():
        model = model.cuda()
        print("Using CUDA")

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters:      {num_params:,}")

    # Optimizer with weight decay + cosine annealing schedule
    num_epochs = 5
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    # Train
    print("\nStarting training...")
    print("-" * 50)
    model = train(model, train_loader, optimizer, scheduler, num_epochs=num_epochs)

    # Generate a few samples
    print("-" * 50)
    print("\nGenerated samples:")
    for prompt in ["The quick", "A lazy ", "The dog "]:
        sample = generate_sample(model, dataset, prompt=prompt, max_tokens=50)
        print(f"  '{prompt}' → '{sample}'")


if __name__ == "__main__":
    main()