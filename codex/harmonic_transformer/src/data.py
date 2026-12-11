"""Seed scheduling and the trainer's allowlisted data view."""
import hashlib
import json
from pathlib import Path

import numpy as np

P = 31
NAMESPACE = "aiaf-brazil-2026/heritability-transformer/ba61f394-v1"


def seed(*parts):
    message = json.dumps([NAMESPACE, *parts], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(message.encode()).digest()[:8], "little") >> 1


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temporary.replace(path)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def split(key):
    rng = np.random.default_rng(key)
    parts = [[], [], []]
    for residue in range(P):
        groups = [(a, (residue - a) % P) for a in range(P)
                  if a < (residue - a) % P]
        rng.shuffle(groups)
        diagonal = residue * pow(2, -1, P) % P
        # Distribute diagonals across views, including every task environment.
        diagonal_part = residue % 3
        validation_end = 12 - (residue % 2) 
        for part, subset in zip(parts, [groups[:8], groups[8:validation_end], groups[validation_end:]]):
            for a, b in subset:
                part.extend([a * P + b, b * P + a])
        parts[diagonal_part].append(diagonal * P + diagonal)
    return tuple(np.asarray(sorted(part), dtype=np.int64) for part in parts)


def operands(ids):
    return np.stack([ids // P, ids % P], axis=1)


def answers(ids, task="add"):
    pair = operands(ids)
    return (pair[:, 0] + (1 if task == "add" else -1) * pair[:, 1]) % P


def handoff(ids, key, task="add"):
    rng = np.random.default_rng(key)
    y = answers(ids, task)
    return [int(rng.choice(ids[y == residue])) for residue in rng.permutation(P)]


def training_view(path):
    value = load(path)
    if set(value) != {"train", "validation", "handoff", "subtraction_handoff"}:
        raise ValueError("Unexpected fields in trainer data")
    return {key: np.asarray(ids, dtype=np.int64) for key, ids in value.items()}

