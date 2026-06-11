import os
import torch

# =========================
# 项目根目录
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =========================
# 数据路径
# =========================

DATA_PATH = os.path.join(
    BASE_DIR,
    "ancient_poems",
    "chinese_poem.txt"
)

PROCESSED_DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "qijue.txt"
)

VOCAB_PATH = os.path.join(
    BASE_DIR,
    "data",
    "vocab.pkl"
)

# =========================
# 训练参数
# =========================

BATCH_SIZE = 128

EPOCHS = 30

LEARNING_RATE = 0.001

EMBED_SIZE = 256

HIDDEN_SIZE = 512

NUM_LAYERS = 2

MAX_LEN = 40

# =========================
# Transformer参数
# =========================

D_MODEL = 256

NHEAD = 8

NUM_ENCODER_LAYERS = 4

DIM_FEEDFORWARD = 1024

DROPOUT = 0.1

# =========================
# 设备
# =========================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# =========================
# 模型保存路径
# =========================

GRU_MODEL_PATH = os.path.join(
    BASE_DIR,
    "checkpoints",
    "gru_best.pth"
)

TRANSFORMER_MODEL_PATH = os.path.join(
    BASE_DIR,
    "checkpoints",
    "transformer_best.pth"
)