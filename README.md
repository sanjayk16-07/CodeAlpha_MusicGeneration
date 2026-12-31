# 🎵 MelodyLab – AI Music Generation

An AI-powered music generation application that uses **Long Short-Term Memory (LSTM)** neural networks to generate original musical sequences automatically.

MelodyLab learns patterns from MIDI music data and uses the trained model to compose new melodies in MIDI format.

## 🚀 Features

- **AI Music Generation:** Generates original melodies using an LSTM neural network.
- **MIDI Processing:** Processes MIDI files to extract musical note sequences.
- **Model Training:** Trains an LSTM model using preprocessed musical data.
- **Custom Generation:** Supports configurable melody length and temperature.
- **MIDI Export:** Saves generated compositions as downloadable MIDI files.
- **Piano Instrument:** Uses Acoustic Grand Piano for generated compositions.

## 🛠️ Technologies Used

- Python
- PyTorch
- LSTM (Long Short-Term Memory)
- PrettyMIDI
- NumPy
- Pickle

## 📂 Project Structure

```text
CodeAlpha_MusicGeneration/
│
├── dataset/
│   └── training_data.pkl
│
├── models/
│   └── music_lstm.pth
│
├── output/
│   └── melodylab_composition.mid
│
├── src/
│   └── model.py
│
├── preprocess.py
├── train.py
├── generate.py
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: The structure above represents the intended project organization. Adjust filenames if your actual project differs.*

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/sanjayk16-07/CodeAlpha_MusicGeneration.git
```

### 2. Navigate to the project directory

```bash
cd CodeAlpha_MusicGeneration
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## 🎼 How to Run

### Step 1: Preprocess the MIDI Dataset

```bash
python preprocess.py
```

This extracts musical note sequences and prepares the training data.

### Step 2: Train the Model

```bash
python train.py
```

The LSTM model learns musical patterns from the processed dataset.

### Step 3: Generate Music

```bash
python generate.py
```

The trained model generates a new musical composition and saves it as a MIDI file inside the output directory.

## 🎹 Generated Output

Example generated file:

`melodylab_composition.mid`

You can open the generated MIDI file using compatible music applications such as:

- MuseScore
- REAPER
- FL Studio
- LMMS

## 🧠 How It Works

1. **Data Preprocessing:** MIDI files are converted into numerical pitch sequences.
2. **Model Training:** An LSTM neural network learns patterns and relationships between musical notes.
3. **Music Generation:** The trained model predicts subsequent notes to create new melodies.
4. **MIDI Export:** Generated notes are converted into MIDI format using PrettyMIDI.

## 🎯 Project Objective

The objective of MelodyLab is to explore the application of deep learning in music composition by using recurrent neural networks to learn musical patterns and generate new melodies automatically.

## 👨‍💻 Author

**Sanjay K**

GitHub: [@sanjayk16-07](https://github.com/sanjayk16-07)

## 📜 License

This project is created for educational purposes as part of the **CodeAlpha Artificial Intelligence Internship**.

---

⭐ If you find this project interesting, consider giving it a star!
