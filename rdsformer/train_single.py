"""Train RDSFormer with a single secret image."""

from config import Args
from training import train as run_training


def train(args=None):
    run_training(args or Args(), num_secret=1)


if __name__ == "__main__":
    train()
