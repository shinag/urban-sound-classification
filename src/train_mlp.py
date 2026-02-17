import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

from src.train_classical import build_dataset


def train(limit=300):

    print("Building dataset...")
    X, y = build_dataset(limit=limit)

    y = to_categorical(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = Sequential([
        Dense(256, activation="relu", input_shape=(X.shape[1],)),
        Dropout(0.3),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(y.shape[1], activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=1)

    preds = model.predict(X_test)
    preds = np.argmax(preds, axis=1)
    y_true = np.argmax(y_test, axis=1)

    print("\nAccuracy:", accuracy_score(y_true, preds))
    print(classification_report(y_true, preds))
