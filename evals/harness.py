import json


def load_golden(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
