import pickle
import random
import torch

from config import *
from models.gru_model import GRUPoem
from models.transformer_model import TransformerPoem
from generate.sampling import topk_temperature_sampling


class PoemGenerator:

    def __init__(self, model_type="gru"):

        with open(VOCAB_PATH, "rb") as f:
            vocab = pickle.load(f)

        self.char2id = vocab["char2id"]
        self.id2char = vocab["id2char"]

        self.sos_id = self.char2id["<SOS>"]
        self.eos_id = self.char2id["<EOS>"]
        self.unk_id = self.char2id["<UNK>"]

        self.vocab_size = len(self.char2id)


        self.model_type = model_type

        if model_type == "gru":
            self.model = GRUPoem(self.vocab_size).to(DEVICE)
            model_path = GRU_MODEL_PATH

        elif model_type == "transformer":
            self.model = TransformerPoem(self.vocab_size).to(DEVICE)
            model_path = TRANSFORMER_MODEL_PATH

        else:
            raise ValueError("model_type只能是 gru 或 transformer")

        self.model.load_state_dict(
            torch.load(model_path, map_location=DEVICE)
        )

        self.model.eval()

        self.banned_chars = {
            "，", "。",
            "<PAD>", "<UNK>", "<SOS>", "<EOS>"
        }

        self.common_chars = list(
            "春风花月山水云天夜雨江南人心秋日"
        )

    def sample_next_char(self, text, k=20, temperature=0.8):

        ids = [self.sos_id]

        for ch in text:
            ids.append(self.char2id.get(ch, self.unk_id))

        x = torch.tensor([ids], dtype=torch.long).to(DEVICE)


        with torch.no_grad():

            if self.model_type == "gru":
                outputs, _ = self.model(x)

            else:
                outputs = self.model(x)

        logits = outputs[0, -1]

        next_id = topk_temperature_sampling(
            logits,
            k=k,
            temperature=temperature
        )

        return self.id2char[next_id]

    def generate_line(
            self,
            prefix_text,
            first_char=None,
            k=12,
            temperature=0.7
    ):
        """
        生成固定7字诗句，防止卡死
        """

        if first_char is None:
            line = ""
        else:
            line = first_char

        max_try = 200
        try_count = 0

        while len(line) < 7 and try_count < max_try:

            try_count += 1

            ch = self.sample_next_char(
                prefix_text + line,
                k=k,
                temperature=temperature
            )


            if ch in self.banned_chars:
                continue

            if ch in line:
                continue

            line += ch

        while len(line) < 7:
            line += random.choice(self.common_chars)

        return line

    def continue_first_line(
            self,
            first_line,
            k=12,
            temperature=0.7
    ):
        """
        首句续写
        """

        if len(first_line) != 7:
            raise ValueError("首句必须为7个汉字")

        poem = first_line + "，"

        line2 = self.generate_line(
            poem,
            k=k,
            temperature=temperature
        )
        poem += line2 + "。"

        line3 = self.generate_line(
            poem,
            k=k,
            temperature=temperature
        )
        poem += line3 + "，"

        line4 = self.generate_line(
            poem,
            k=k,
            temperature=temperature
        )
        poem += line4 + "。"

        return poem

    def generate_acrostic(
            self,
            head_chars,
            k=12,
            temperature=0.7
    ):
        """
        藏头诗
        """

        if len(head_chars) != 4:
            raise ValueError("藏头字必须是4个汉字")

        poem = ""

        line1 = self.generate_line(
            prefix_text=head_chars[0],
            first_char=head_chars[0],
            k=k,
            temperature=temperature
        )
        poem += line1 + "，"

        line2 = self.generate_line(
            prefix_text=poem + head_chars[1],
            first_char=head_chars[1],
            k=k,
            temperature=temperature
        )
        poem += line2 + "。"

        line3 = self.generate_line(
            prefix_text=poem + head_chars[2],
            first_char=head_chars[2],
            k=k,
            temperature=temperature
        )
        poem += line3 + "，"

        line4 = self.generate_line(
            prefix_text=poem + head_chars[3],
            first_char=head_chars[3],
            k=k,
            temperature=temperature
        )
        poem += line4 + "。"

        return poem


if __name__ == "__main__":

    generator = PoemGenerator(
        model_type="transformer"
    )

    print(
        generator.continue_first_line(
            "春风又绿江南岸",
            k=12,
            temperature=0.7
        )
    )

    print(
        generator.generate_acrostic(
            "春夏秋冬",
            k=12,
            temperature=0.7
        )
    )