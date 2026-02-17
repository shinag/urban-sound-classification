import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

from src.data_loader import load_metadata, get_audio_path, load_audio
from src.features import extract_mel_spectrogram


def build_dataset(limit=300):

    metadata = load_metadata()

    X = []
    y = []

    for _, row in metadata.iterrows():
        try:
            path = get_audio_path(row)
            audio, sr = load_audio(path)

            mel = extract_mel_spectrogram(audio, sr)

            # normalize size
            max_len = 128
            if mel.shape[1] < max_len:
                pad = max_len - mel.shape[1]
                mel = np.pad(mel, ((0,0),(0,pad)))
            else:
                mel = mel[:, :max_len]

            mel = mel[..., np.newaxis]  # channel dimension

            X.append(mel)
            y.append(row["classID"])

        except:
            continue

        if limit and len(X) >= limit:
            break

    return np.array(X), np.array(y)


def train(limit=300):

    print("Building MelSpectrogram dataset...")
    X, y = build_dataset(limit)

    y = to_categorical(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = Sequential([
        Conv2D(32, (3,3), activation="relu", input_shape=(X.shape[1], X.shape[2], 1)),
        MaxPooling2D((2,2)),
        Conv2D(64, (3,3), activation="relu"),
        MaxPooling2D((2,2)),
        Conv2D(128, (3,3), activation="relu"),
        MaxPooling2D((2,2)),
        Flatten(),
        Dense(256, activation="relu"),
        Dropout(0.4),
        Dense(y.shape[1], activation="softmax")
    ])

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

    model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=1)

    preds = model.predict(X_test)
    preds = np.argmax(preds, axis=1)
    y_true = np.argmax(y_test, axis=1)

    print("\nAccuracy:", accuracy_score(y_true, preds))
    print(classification_report(y_true, preds))
