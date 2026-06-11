import re
import pickle
from collections import Counter

from config import DATA_PATH, PROCESSED_DATA_PATH, VOCAB_PATH


def is_qijue(line):
    """
    判断是否为七言绝句
    格式：
    7字，7字。
    7字，7字。
    """

    line = line.strip()

    parts = re.split("[，。]", line)

    parts = [p for p in parts if p]

    if len(parts) != 4:
        return False

    for sentence in parts:
        if len(sentence) != 7:
            return False

    return True


def build_dataset():
    poems = []

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if is_qijue(line):
                poems.append(line)

    print("七言绝句数量：", len(poems))

    with open(PROCESSED_DATA_PATH, "w", encoding="utf-8") as f:
        for poem in poems:
            f.write(poem + "\n")

    return poems


def build_vocab(poems):
    chars = []

    for poem in poems:
        chars.extend(list(poem))

    counter = Counter(chars)

    vocab = ["<PAD>", "<UNK>", "<SOS>", "<EOS>"]

    vocab.extend(sorted(counter.keys()))

    char2id = {c: i for i, c in enumerate(vocab)}
    id2char = {i: c for i, c in enumerate(vocab)}

    with open(VOCAB_PATH, "wb") as f:
        pickle.dump(
            {
                "char2id": char2id,
                "id2char": id2char
            },
            f
        )

    print("词表大小：", len(vocab))


if __name__ == "__main__":
    poems = build_dataset()
    build_vocab(poems)