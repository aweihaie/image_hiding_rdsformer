"""Train RDSFormer with multiple secrets per cover."""

from config import Args
from training import train as run_training


def train(args=None):
    args = args or Args()
    if args.num_secret < 2:
        raise ValueError("Multi-image training requires num_secret >= 2")
    run_training(args, num_secret=args.num_secret)


if __name__ == "__main__":
    train()
