import os
import math
import pickle

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt

from config import *
from data.dataset import PoemDataset
from models.transformer_model import TransformerPoem


def train():

    dataset = PoemDataset()

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    with open(VOCAB_PATH, "rb") as f:
        vocab = pickle.load(f)

    vocab_size = len(vocab["char2id"])

    model = TransformerPoem(
        vocab_size
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        ignore_index=0
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_loss = float("inf")

    loss_history = []
    os.makedirs("figures", exist_ok=True)

    with open("train/figures/all_results.txt", "a", encoding="utf-8") as f:
        f.write("\n========== Transformer训练过程 ==========\n")

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0

        for inputs, targets in dataloader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = criterion(
                outputs.reshape(-1, vocab_size),
                targets.reshape(-1)
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0
            )

            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)

        loss_history.append(avg_loss)
        ppl = math.exp(avg_loss)
        with open("figures/all_results.txt", "a", encoding="utf-8") as f:
            f.write(
                f"Epoch {epoch + 1}: "
                f"Loss={avg_loss:.6f}, "
                f"PPL={ppl:.6f}\n"
            )

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss={avg_loss:.4f}"
        )

        if avg_loss < best_loss:

            best_loss = avg_loss

            torch.save(
                model.state_dict(),
                TRANSFORMER_MODEL_PATH
            )

            print("Transformer模型已保存")

    os.makedirs("train/figures", exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Transformer Training Loss")
    plt.savefig("figures/transformer_loss.png")
    plt.close()

    with open(
            "figures/transformer_loss.txt",
            "w",
            encoding="utf-8"
    ) as f:
        for epoch, loss in enumerate(loss_history, start=1):
            f.write(
                f"Epoch {epoch}: Loss={loss:.6f}\n"
            )

    print("Transformer训练完成")


if __name__ == "__main__":
    train()