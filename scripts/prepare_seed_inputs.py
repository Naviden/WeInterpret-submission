"""Prepare the local inputs for the historical scripts from the distributed JSON lists."""
import json
import pickle
from pathlib import Path

def main():
    root = Path(__file__).resolve().parents[1] / "data" / "seed_words"
    for name, count in (("list_all_words_for_20N", 1037), ("emotion_original_first1000", 1000)):
        words = json.loads((root / (name + ".json")).read_text(encoding="utf-8"))
        if not isinstance(words,list) or len(words)!=count or not all(isinstance(w,str) for w in words):
            raise ValueError(f"Unexpected seed words in {name}")
        payload=pickle.dumps(words,protocol=4)
        p=root/(name+".pkl")
        if not p.exists():p.write_bytes(payload)
        elif p.read_bytes()!=payload:raise FileExistsError(f"Will not overwrite existing {p.name}")
        print(f"{p.name}: {count} words")

if __name__=="__main__":main()
