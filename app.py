
import streamlit as st
from pathlib import Path
import sys

# Make the src folder accessible
sys.path.append(str(Path(__file__).parent))

from src.generate import generate_music, save_midi

# Page configuration
st.set_page_config(
    page_title="MelodyLab | AI Music Generator",
    page_icon="🎵",
    layout="centered"
)

# Styling
st.markdown("""
<style>
    .stApp {
        background-color: #101820;
        color: #F5F5F5;
    }

    h1 {
        color: #56C5B5;
        text-align: center;
    }

    .subtitle {
        text-align: center;
        color: #B0BEC5;
        margin-bottom: 30px;
    }

    div.stButton > button {
        background-color: #174E46;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: bold;
    }

    div.stButton > button:hover {
        background-color: #21695E;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.title("🎵 MelodyLab")
st.markdown(
    '<p class="subtitle">Create original melodies with AI</p>',
    unsafe_allow_html=True
)

st.divider()

# Music settings
st.subheader("Music Settings")

note_length = st.slider(
    "Number of notes",
    min_value=50,
    max_value=300,
    value=150,
    step=10
)

temperature = st.slider(
    "Creativity",
    min_value=0.5,
    max_value=1.5,
    value=0.9,
    step=0.1
)

st.caption("Higher creativity allows more variation in generated notes.")

# Generate music
if st.button("🎼 Generate Music", use_container_width=True):

    try:
        with st.spinner("Composing your music..."):

            notes = generate_music(
                length=note_length,
                temperature=temperature
            )

            output_dir = Path("output")
            output_dir.mkdir(exist_ok=True)

            output_file = output_dir / "melodylab_composition.mid"

            save_midi(notes, str(output_file))

        st.success("Your music has been generated!")

        st.write(f"**Total notes:** {len(notes)}")
        st.write(f"**Saved to:** `{output_file}`")

        with open(output_file, "rb") as midi_file:
            st.download_button(
                label="⬇️ Download MIDI",
                data=midi_file,
                file_name="melodylab_composition.mid",
                mime="audio/midi",
                use_container_width=True
            )

    except Exception as error:
        st.error(f"Something went wrong: {error}")

st.divider()

# Existing compositions
st.subheader("Your Music Collection")

output_dir = Path("output")

if output_dir.exists():
    midi_files = list(output_dir.glob("*.mid"))

    if midi_files:
        for midi_file in midi_files:
            st.write(f"🎹 {midi_file.name}")
    else:
        st.info("Your generated music will appear here.")
else:
    st.info("Your generated music will appear here.")

st.caption("MelodyLab | CodeAlpha Internship Project")
