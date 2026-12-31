
import torch
import torch.nn.functional as F
import pretty_midi
import pickle
import random

from pathlib import Path
from src.model import MusicLSTM


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "training_data.pkl"
MODEL_PATH = BASE_DIR / "models" / "music_model.pth"
OUTPUT_DIR = BASE_DIR / "output"

DEVICE = torch.device("cpu")


def generate_music(length=150, temperature=0.9):

    print("Loading trained music model...")

    # Check required files
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

    with open(DATA_PATH, "rb") as file:
        data = pickle.load(file)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    vocabulary = data["vocabulary"]
    sequence_length = data["sequence_length"]

    model = MusicLSTM(
        vocab_size=len(vocabulary)
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Random starting sequence
    seed = [
        random.randrange(len(vocabulary))
        for _ in range(sequence_length)
    ]

    generated = []

    print("Generating new musical notes...")

    with torch.no_grad():

        for _ in range(length):

            inputs = torch.tensor(
                [seed],
                dtype=torch.long,
                device=DEVICE
            )

            predictions = model(inputs)

            probabilities = F.softmax(
                predictions[0] / temperature,
                dim=0
            )

            next_note = torch.multinomial(
                probabilities,
                num_samples=1
            ).item()

            generated.append(next_note)

            seed = seed[1:] + [next_note]

    return [
        int(vocabulary[index])
        for index in generated
    ]

def save_midi(notes, filename="melodylab_composition.mid"):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    midi = pretty_midi.PrettyMIDI()

    piano = pretty_midi.Instrument(
        program=pretty_midi.instrument_name_to_program(
            "Acoustic Grand Piano"
        )
    )

    current_time = 0.0
    duration = 0.4

    for pitch in notes:

        note = pretty_midi.Note(
            velocity=90,
            pitch=int(pitch),
            start=current_time,
            end=current_time + duration
        )

        piano.notes.append(note)

        current_time += duration

    midi.instruments.append(piano)

    output_path = OUTPUT_DIR / Path(filename).name

    midi.write(str(output_path))

    return output_path


if __name__ == "__main__":

    notes = generate_music(
        length=150,
        temperature=0.9
    )

    output_file = save_midi(
        notes,
        "melodylab_composition.mid"
    )

    print("\nMusic generated successfully!")
    print(f"Total notes: {len(notes)}")
    print(f"Saved to: {output_file}")