import torch
import torch.nn as nn

from config import (
    D_MODEL,
    NHEAD,
    NUM_ENCODER_LAYERS,
    DIM_FEEDFORWARD,
    DROPOUT
)


class TransformerPoem(nn.Module):

    def __init__(self, vocab_size, max_len=100):

        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            D_MODEL,
            padding_idx=0
        )

        self.position_embedding = nn.Embedding(
            max_len,
            D_MODEL
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=NHEAD,
            dim_feedforward=DIM_FEEDFORWARD,
            dropout=DROPOUT,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=NUM_ENCODER_LAYERS
        )

        self.fc = nn.Linear(
            D_MODEL,
            vocab_size
        )

    def generate_square_subsequent_mask(self, size):

        mask = torch.triu(
            torch.ones(size, size),
            diagonal=1
        ).bool()

        return mask

    def forward(self, x):

        batch_size, seq_len = x.shape

        positions = torch.arange(
            0,
            seq_len,
            device=x.device
        ).unsqueeze(0).expand(batch_size, seq_len)

        x = self.token_embedding(x) + self.position_embedding(positions)

        mask = self.generate_square_subsequent_mask(seq_len).to(x.device)

        output = self.transformer(
            x,
            mask=mask
        )

        logits = self.fc(output)

        return logits


if __name__ == "__main__":

    batch_size = 8
    seq_len = 33
    vocab_size = 5002

    model = TransformerPoem(vocab_size)

    x = torch.randint(
        0,
        vocab_size,
        (batch_size, seq_len)
    )

    logits = model(x)

    print("输入:", x.shape)
    print("输出:", logits.shape)