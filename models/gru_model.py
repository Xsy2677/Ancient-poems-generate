import torch
import torch.nn as nn

from config import (
    EMBED_SIZE,
    HIDDEN_SIZE,
    NUM_LAYERS
)


class GRUPoem(nn.Module):

    def __init__(self, vocab_size):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            EMBED_SIZE,
            padding_idx=0
        )

        self.gru = nn.GRU(
            input_size=EMBED_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=0.2
        )

        self.fc = nn.Linear(
            HIDDEN_SIZE,
            vocab_size
        )

    def forward(self, x, hidden=None):

        x = self.embedding(x)

        output, hidden = self.gru(
            x,
            hidden
        )

        logits = self.fc(output)

        return logits, hidden


if __name__ == "__main__":

    batch_size = 8
    seq_len = 33
    vocab_size = 5002

    model = GRUPoem(vocab_size)

    x = torch.randint(
        0,
        vocab_size,
        (batch_size, seq_len)
    )

    logits, hidden = model(x)

    print("输入:", x.shape)
    print("输出:", logits.shape)
    print("隐藏层:", hidden.shape)