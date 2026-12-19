"""TAF feature extraction (single process; use the multiprocessing version of
the original repo if you need to preprocess CW-scale datasets)."""

import numpy as np


def _fast_count_burst(arr):
    diff = np.diff(arr)
    change = np.nonzero(diff)[0]
    starts = np.insert(change + 1, 0, 0)
    ends = np.append(change, len(arr) - 1)
    lengths = ends - starts + 1
    return lengths * np.sign(arr[starts])


def _agg(packets):
    out = np.zeros((3, 2), dtype=np.float32)
    out[0, 0] = np.sum(packets > 0)
    out[0, 1] = np.sum(packets < 0)
    bursts = _fast_count_burst(np.sign(packets))
    out[1, 0] = np.sum(bursts > 0)
    out[1, 1] = np.sum(bursts < 0)
    pos, neg = bursts[bursts > 0], np.abs(bursts[bursts < 0])
    out[2, 0] = pos.mean() if len(pos) else 0.0
    out[2, 1] = neg.mean() if len(neg) else 0.0
    return out


def extract_taf(sequence, interval=40, max_len=2000):
    """One trace -> [3, 2, max_len]; 40 ms windows, 3 statistics x 2 directions."""
    packets = np.trim_zeros(np.asarray(sequence, dtype=np.float64), "fb") * 1000.0
    taf = np.zeros((3, 2, max_len), dtype=np.float32)
    if packets.size == 0:
        return taf
    abs_packets = np.abs(packets)
    start_time = abs_packets[0]
    start = 0
    for i in range(max_len):
        if i == max_len - 1:
            end = abs_packets.shape[0]
        else:
            end = int(np.searchsorted(abs_packets, start_time + (i + 1) * interval))
        if start < end:
            taf[..., i] = _agg(packets[start:end])
        start = end
    return taf


def build_taf(sequences, seq_len=2000, verbose=False):
    n = sequences.shape[0]
    out = np.zeros((n, 3, 2, seq_len), dtype=np.float32)
    for i in range(n):
        out[i] = extract_taf(sequences[i])[..., :seq_len]
        if verbose and (i + 1) % 200 == 0:
            print(f"  taf {i + 1}/{n}")
    return out
