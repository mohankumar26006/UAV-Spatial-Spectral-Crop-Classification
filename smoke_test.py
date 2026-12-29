import torch
from model import HMS3FNet


def main():
    torch.manual_seed(42)
    model = HMS3FNet().eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 270, 15, 15))
    assert logits.shape == (2, 9)
    assert torch.isfinite(logits).all()
    count = sum(p.numel() for p in model.parameters())
    assert count == 72633, count
    print("Passed: 72,633 parameters and two sets of nine finite logits")


if __name__ == "__main__":
    main()
