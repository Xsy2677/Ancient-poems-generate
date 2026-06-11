import pickle

import torch
from torch.utils.data import Dataset

from config import PROCESSED_DATA_PATH, VOCAB_PATH


class PoemDataset(Dataset):

    def __init__(self):

        with open(VOCAB_PATH, "rb") as f:
            vocab = pickle.load(f)

        self.char2id = vocab["char2id"]
        self.id2char = vocab["id2char"]

        self.pad_id = self.char2id["<PAD>"]
        self.sos_id = self.char2id["<SOS>"]
        self.eos_id = self.char2id["<EOS>"]
        self.unk_id = self.char2id["<UNK>"]

        self.samples = []

        with open(PROCESSED_DATA_PATH, "r", encoding="utf-8") as f:
            for line in f:

                line = line.strip()

                if not line:
                    continue

                ids = [self.sos_id]

                for ch in line:
                    ids.append(
                        self.char2id.get(
                            ch,
                            self.unk_id
                        )
                    )

                ids.append(self.eos_id)

                self.samples.append(ids)

        self.max_len = max(
            len(x)
            for x in self.samples
        )

        print("数据集大小：", len(self.samples))
        print("最大长度：", self.max_len)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        ids = self.samples[idx]

        input_ids = ids[:-1]
        target_ids = ids[1:]

        input_ids = input_ids + \
                    [self.pad_id] * (
                        self.max_len - len(ids)
                    )

        target_ids = target_ids + \
                     [self.pad_id] * (
                         self.max_len - len(ids)
                     )

        return (
            torch.tensor(input_ids),
            torch.tensor(target_ids)
        )


if __name__ == "__main__":

    dataset = PoemDataset()

    x, y = dataset[0]

    print("输入shape:", x.shape)
    print("输出shape:", y.shape)

    print(x[:20])
    print(y[:20])