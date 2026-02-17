from src.data_loader import load_metadata, get_audio_path, load_audio
from src.features import extract_basic_features, features_to_vector

import pandas as pd
from tqdm import tqdm


def build_dataframe(limit=None):
    metadata = load_metadata()

    X = []
    y = []

    for i, row in tqdm(metadata.iterrows(), total=len(metadata)):
        try:
            path = get_audio_path(row)
            audio, sr = load_audio(path)

            features = extract_basic_features(audio, sr)
            vector = features_to_vector(features)

            X.append(vector)
            y.append(row["class"])

        except Exception:
            continue

        if limit and len(X) >= limit:
            break

    df = pd.DataFrame(X)
    df["label"] = y
    return df


def train(limit=300):
    try:
        from autogluon.tabular import TabularPredictor
    except ImportError:
        print("AutoGluon not installed. Skipping AutoGluon training.")
        return

    print("Building dataset for AutoGluon...")
    df = build_dataframe(limit=limit)

    train_data = df.sample(frac=0.8, random_state=42)
    test_data = df.drop(train_data.index)

    predictor = TabularPredictor(label="label").fit(train_data)

    print("\nEvaluation:")
    print(predictor.evaluate(test_data))
