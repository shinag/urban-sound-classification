import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

from src.data_loader import load_metadata, get_audio_path, load_audio
from src.features import extract_basic_features, features_to_vector

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier



def build_dataset(limit=None):
    """
    Build feature dataset from UrbanSound8K
    limit -> for quick testing (like 200 samples instead of full dataset)
    """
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
            y.append(row["classID"])

        except Exception:
            continue

        if limit and len(X) >= limit:
            break

    return np.array(X), np.array(y)


def train(limit=300, model_name="rf"):
    print("Building dataset...")
    X, y = build_dataset(limit=limit)

    print("Splitting...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    print("Scaling...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("Training model...")

    if model_name == "rf":
        model = RandomForestClassifier(n_estimators=200)

    elif model_name == "svm":
        model = SVC(kernel="rbf")

    elif model_name == "lr":
        model = LogisticRegression(max_iter=2000)

    else:
        raise ValueError("Model must be one of: rf, svm, lr")

    model.fit(X_train, y_train)

    print("Evaluating...")
    preds = model.predict(X_test)

    print("\nAccuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))


if __name__ == "__main__":
    train()
