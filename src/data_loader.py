import os
import pandas as pd
import librosa

DATASET_PATH = "data/UrbanSound8K"


def load_metadata():
    """
    Load UrbanSound8K metadata CSV
    """
    metadata_path = os.path.join(DATASET_PATH, "metadata", "UrbanSound8K.csv")

    if not os.path.exists(metadata_path):
        raise FileNotFoundError(
            "\nUrbanSound8K dataset not found.\n\n"
            "Please download it from:\n"
            "https://urbansounddataset.weebly.com/urbansound8k.html\n\n"
            "After downloading, unzip into:\n"
            "urban-sound-classifier/data/UrbanSound8K/\n"
        )

    return pd.read_csv(metadata_path)



def get_audio_path(row):
    """
    Construct audio file path from metadata row
    """
    fold = row["fold"]
    file_name = row["slice_file_name"]
    return os.path.join(DATASET_PATH, "audio", f"fold{fold}", file_name)


def load_audio(file_path, sr=22050):
    """
    Load audio waveform
    """
    audio, sample_rate = librosa.load(file_path, sr=sr)
    return audio, sample_rate


def load_sample(index=0):
    """
    Example: load one sample from dataset
    """
    metadata = load_metadata()
    row = metadata.iloc[index]
    path = get_audio_path(row)
    return load_audio(path), row["class"]
