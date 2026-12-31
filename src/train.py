
import pickle
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

from model import MusicLSTM


# Configuration
DATA_PATH = Path("dataset/training_data.pkl")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "music_model.pth"

BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")


class MusicDataset(Dataset):
    def __init__(self, sequences):
        self.inputs = torch.tensor(
            [item[0] for item in sequences],
            dtype=torch.long
        )
        self.targets = torch.tensor(
            [item[1] for item in sequences],
            dtype=torch.long
        )

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]


def train_model():
    print("Loading training dataset...")

    with open(DATA_PATH, "rb") as file:
        data = pickle.load(file)

    sequences = data["sequences"]
    vocab_size = len(data["vocabulary"])

    dataset = MusicDataset(sequences)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    model = MusicLSTM(vocab_size).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print(f"Training samples: {len(dataset)}")
    print(f"Unique pitches: {vocab_size}")
    print(f"Device: {DEVICE}")
    print("\nStarting training...\n")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for inputs, targets in loader:
            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            predictions = model(inputs)

            loss = criterion(predictions, targets)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(loader)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {average_loss:.4f}"
        )

    MODEL_DIR.mkdir(exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab_size": vocab_size,
            "vocabulary": data["vocabulary"],
            "sequence_length": data["sequence_length"]
        },
        MODEL_PATH
    )

    print("\nTraining completed!")
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
