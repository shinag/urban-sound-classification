from src.data_loader import load_sample
from src.features import extract_basic_features

(audio, sr), label = load_sample(5)

f = extract_basic_features(audio, sr)
print(f)
