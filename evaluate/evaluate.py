import os
import math
import pickle

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import *
from data.dataset import PoemDataset
from models.gru_model import GRUPoem
from models.transformer_model import TransformerPoem
from generate.generator import PoemGenerator
from metrics import format_accuracy, repetition_rate


RESULT_PATH = "train/figures/all_results.txt"


def evaluate_model(model_type="gru"):

    dataset = PoemDataset()

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    with open(VOCAB_PATH, "rb") as f:
        vocab = pickle.load(f)

    vocab_size = len(vocab["char2id"])

    if model_type == "gru":
        model = GRUPoem(vocab_size).to(DEVICE)
        model_path = GRU_MODEL_PATH

    elif model_type == "transformer":
        model = TransformerPoem(vocab_size).to(DEVICE)
        model_path = TRANSFORMER_MODEL_PATH

    else:
        raise ValueError("model_type只能是 gru 或 transformer")

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=DEVICE
        )
    )

    model.eval()

    criterion = nn.CrossEntropyLoss(
        ignore_index=0
    )

    total_loss = 0

    with torch.no_grad():

        for inputs, targets in dataloader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            if model_type == "gru":
                outputs, _ = model(inputs)
            else:
                outputs = model(inputs)

            loss = criterion(
                outputs.reshape(-1, vocab_size),
                targets.reshape(-1)
            )

            total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)

    ppl = math.exp(avg_loss)

    return avg_loss, ppl


def evaluate_generation():

    generator = PoemGenerator(
        model_type="gru"
    )

    poems = []

    first_lines = [
        "明月松间照古城",
        "江南烟雨入清秋",
        "一夜东风吹柳色",
        "山外青山楼外楼",
        "落日孤舟过远山"
    ]

    heads = [
        "春夏秋冬",
        "风花雪月",
        "山河日月",
        "梅兰竹菊",
        "天地人和"
    ]

    for line in first_lines:
        poems.append(
            generator.continue_first_line(
                line,
                k=12,
                temperature=0.7
            )
        )

    for head in heads:
        poems.append(
            generator.generate_acrostic(
                head,
                k=12,
                temperature=0.7
            )
        )

    acc = format_accuracy(poems)

    rep = sum(
        repetition_rate(poem)
        for poem in poems
    ) / len(poems)

    return acc, rep


def save_metrics(
        gru_loss,
        gru_ppl,
        trans_loss,
        trans_ppl,
        acc,
        rep
):

    os.makedirs("train/figures", exist_ok=True)

    with open(
            RESULT_PATH,
            "a",
            encoding="utf-8"
    ) as f:

        f.write("\n========== 模型对比 ==========\n")
        f.write(f"GRU Loss: {gru_loss:.4f}\n")
        f.write(f"GRU PPL : {gru_ppl:.4f}\n\n")

        f.write(f"Transformer Loss: {trans_loss:.4f}\n")
        f.write(f"Transformer PPL : {trans_ppl:.4f}\n\n")

        f.write(f"格式合规率: {acc:.4f}\n")
        f.write(f"平均重复率: {rep:.4f}\n")


if __name__ == "__main__":

    gru_loss, gru_ppl = evaluate_model("gru")

    trans_loss, trans_ppl = evaluate_model("transformer")

    acc, rep = evaluate_generation()

    save_metrics(
        gru_loss,
        gru_ppl,
        trans_loss,
        trans_ppl,
        acc,
        rep
    )

    print("\n========== 模型对比 ==========")
    print(f"GRU Loss: {gru_loss:.4f}")
    print(f"GRU PPL : {gru_ppl:.4f}")

    print()

    print(f"Transformer Loss: {trans_loss:.4f}")
    print(f"Transformer PPL : {trans_ppl:.4f}")

    print()

    print(f"格式合规率: {acc:.4f}")
    print(f"平均重复率: {rep:.4f}")

    print(f"\n指标已追加到 {RESULT_PATH}")