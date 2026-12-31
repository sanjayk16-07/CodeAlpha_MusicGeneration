
from pathlib import Path
import pickle
import music21

MIDI_DIR = Path("dataset/midi")
OUTPUT_DIR = Path("dataset")
SEQUENCE_LENGTH = 40


def extract_notes(midi_file):
    """Extract note pitches from a MIDI file."""
    notes = []

    try:
        midi = music21.converter.parse(str(midi_file))

        parts = midi.flatten().notes

        for element in parts:
            if isinstance(element, music21.note.Note):
                notes.append(str(element.pitch.midi))

            elif isinstance(element, music21.chord.Chord):
                notes.extend(
                    str(pitch.midi) for pitch in element.pitches
                )

    except Exception as error:
        print(f"Skipped {midi_file.name}: {error}")

    return notes


def prepare_dataset():
    midi_files = list(MIDI_DIR.glob("*.mid"))
    midi_files += list(MIDI_DIR.glob("*.midi"))

    print(f"Found {len(midi_files)} MIDI files.")

    all_notes = []

    for index, midi_file in enumerate(midi_files, start=1):
        notes = extract_notes(midi_file)
        all_notes.extend(notes)

        print(
            f"[{index}/{len(midi_files)}] "
            f"{midi_file.name}: {len(notes)} notes"
        )

    if len(all_notes) <= SEQUENCE_LENGTH:
        raise ValueError("Not enough notes to create training sequences.")

    vocabulary = sorted(set(all_notes))
    note_to_int = {
        note: index for index, note in enumerate(vocabulary)
    }

    sequences = []

    for index in range(len(all_notes) - SEQUENCE_LENGTH):
        sequence = all_notes[index:index + SEQUENCE_LENGTH]
        target = all_notes[index + SEQUENCE_LENGTH]

        sequences.append((
            [note_to_int[note] for note in sequence],
            note_to_int[target]
        ))

    dataset = {
        "sequences": sequences,
        "vocabulary": vocabulary,
        "note_to_int": note_to_int,
        "sequence_length": SEQUENCE_LENGTH
    }

    output_file = OUTPUT_DIR / "training_data.pkl"

    with open(output_file, "wb") as file:
        pickle.dump(dataset, file)

    print("\nDataset preprocessing complete!")
    print(f"Total notes: {len(all_notes)}")
    print(f"Unique pitches: {len(vocabulary)}")
    print(f"Training sequences: {len(sequences)}")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    prepare_dataset()
