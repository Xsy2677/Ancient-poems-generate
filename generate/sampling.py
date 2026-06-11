import torch
import torch.nn.functional as F


def top_k_sampling(logits, k=20):
    """
    Top-K采样
    """

    values, indices = torch.topk(logits, k)

    probs = F.softmax(values, dim=-1)

    choice = torch.multinomial(
        probs,
        num_samples=1
    )

    next_id = indices[choice]

    return next_id.item()


def temperature_sampling(
        logits,
        temperature=1.0
):
    """
    Temperature采样
    """

    logits = logits / temperature

    probs = F.softmax(
        logits,
        dim=-1
    )

    next_id = torch.multinomial(
        probs,
        num_samples=1
    )

    return next_id.item()


def topk_temperature_sampling(
        logits,
        k=20,
        temperature=1.0
):
    """
    Top-K + Temperature
    """

    logits = logits / temperature

    values, indices = torch.topk(
        logits,
        k
    )

    probs = F.softmax(
        values,
        dim=-1
    )

    choice = torch.multinomial(
        probs,
        num_samples=1
    )

    next_id = indices[choice]

    return next_id.item()


if __name__ == "__main__":

    logits = torch.randn(5000)

    print(
        top_k_sampling(
            logits,
            k=20
        )
    )

    print(
        temperature_sampling(
            logits,
            temperature=1.0
        )
    )

    print(
        topk_temperature_sampling(
            logits,
            k=20,
            temperature=1.0
        )
    )