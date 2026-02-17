import numpy as np
import librosa


# ---------- Basic Features ----------

def extract_basic_features(y, sr):
    """
    Extract handcrafted audio features from waveform
    """

    features = {}

    # MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    features["mfcc_mean"] = np.mean(mfcc, axis=1)
    features["mfcc_std"] = np.std(mfcc, axis=1)

    # Chroma
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    features["chroma_mean"] = np.mean(chroma)

    # Spectral centroid
    spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features["spectral_centroid"] = np.mean(spec_centroid)

    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(y)
    features["zcr"] = np.mean(zcr)

    # RMS energy
    rms = librosa.feature.rms(y=y)
    features["rms"] = np.mean(rms)

    return features


# ---------- Vector version (for ML models) ----------

def features_to_vector(feature_dict):
    """
    Convert feature dictionary to flat numpy vector
    """
    vector = []

    for key in sorted(feature_dict.keys()):
        value = feature_dict[key]
        if isinstance(value, np.ndarray):
            vector.extend(value.tolist())
        else:
            vector.append(value)

    return np.array(vector)


# ---------- Mel Spectrogram (for CNN2D) ----------

def extract_mel_spectrogram(y, sr, n_mels=128):
    """
    Create mel spectrogram image for CNN
    """
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db


# ---------- MFCC Sequence (for CNN1D) ----------

def extract_mfcc_sequence(y, sr, n_mfcc=40):
    """
    MFCC time sequence for 1D CNN
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return mfcc.T
