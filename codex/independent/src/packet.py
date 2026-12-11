"""A little-endian versioned wire format, including fixed or adaptive input IDs."""
import struct

import numpy as np

from src.data import P, answers

HEADER = struct.Struct("<4sBBf")
LEVELS = (2, 4, 8, 32)


def encode(ids, q, precision, temperature):
    ids = np.asarray(ids, dtype="<u2")
    q = np.asarray(q, dtype=np.float64)
    if (q.shape != (len(ids), P) or len(set(ids.tolist())) != len(ids)
            or precision not in LEVELS or len(ids) > P or not np.isfinite(q).all()
            or (q < 0).any() or (q.sum(1) <= 0).any() or temperature <= 0):
        raise ValueError("Invalid packet")
    q = q / q.sum(1, keepdims=True)
    if precision == 32:
        payload = q.astype("<f4").tobytes()
    else:
        total = (1 << precision) - 1
        ideal = q * total
        levels = np.floor(ideal).astype(np.uint8)
        for i, deficit in enumerate(total - levels.sum(1, dtype=int)):
            remainder_order = np.argsort(-(ideal[i] - levels[i]), kind="stable")
            levels[i, remainder_order[:deficit]] += 1
        bits = (levels.ravel()[:, None] >> np.arange(precision)) & 1
        payload = np.packbits(bits.ravel(), bitorder="little").tobytes()
    return HEADER.pack(b"AH01", len(ids), precision, temperature) + ids.tobytes() + payload


def decode(raw):
    magic, count, precision, temperature = HEADER.unpack_from(raw)
    start = HEADER.size + 2 * count
    if (magic != b"AH01" or precision not in LEVELS or not np.isfinite(temperature)
            or temperature <= 0 or count > P
            or len(raw) != start + (count * P * precision + 7) // 8):
        raise ValueError("Invalid packet framing")
    ids = np.frombuffer(raw, dtype="<u2", count=count, offset=HEADER.size).astype(np.int64)
    if len(set(ids.tolist())) != count or (ids >= P * P).any():
        raise ValueError("Invalid input IDs")
    if precision == 32:
        q = np.frombuffer(raw, dtype="<f4", offset=start).reshape(count, P).copy()
    else:
        packed = np.frombuffer(raw, dtype=np.uint8, offset=start)
        bits = np.unpackbits(packed, bitorder="little")[:count * P * precision]
        q = (bits.reshape(count, P, precision) @ (1 << np.arange(precision))).astype(np.float32)
    if not np.isfinite(q).all() or (q < 0).any() or (q.sum(1) <= 0).any():
        raise ValueError("Invalid probability rows")
    return ids, q / q.sum(1, keepdims=True), temperature


def control(q, ids, kind, key, task="add"):
    argmax = q.argmax(1)
    if kind == "hard":
        return np.eye(P, dtype=np.float32)[argmax]
    result = q.copy()
    if kind == "shuffle":
        rng = np.random.default_rng(key)
        for row, (label, winner) in enumerate(zip(answers(ids, task), argmax)):
            movable = np.asarray(sorted(set(range(P)) - {label, winner}))
            result[row, movable] = q[row, rng.permutation(movable)]
    return result


def entropy(q):
    return -(q * np.log(np.maximum(q, 1e-30))).sum(1)

