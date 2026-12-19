"""Feature engineering, transcribed from WFlib/tools/data_processor.py.

Semantics kept identical: ``X`` holds signed timestamps (direction * time),
``length_align`` truncates from the right end / pads zeros on the right.
One upstream bug is fixed: the burst assertion compared the Python builtin
``dir`` against 0 (always false); here the direction array is checked.
"""

import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor, as_completed

from ._tqdm import tqdm


def _run_tasks(func, items, num_workers):
    """Run ``func(index, sequence, ...)`` over items, with a serial fallback.

    Some sandboxes forbid the named pipes used by ``ProcessPoolExecutor``; in
    that case we transparently fall back to a serial loop.
    """
    total = len(items)
    results = [None] * total
    if num_workers and num_workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=min(num_workers, total)) as executor:
                futures = {executor.submit(func, *item): idx for idx, item in enumerate(items)}
                for future in tqdm(as_completed(futures), total=total):
                    idx = futures[future]
                    _, results[idx] = future.result()
            return results
        except (PermissionError, OSError) as exc:  # pragma: no cover - platform dependent
            print(f"[warn] process pool unavailable ({exc}); falling back to serial")
    for idx, item in enumerate(tqdm(items, total=total)):
        _, results[idx] = func(*item)
    return results


def length_align(X, seq_len):
    """Align the sequence length: truncate if longer, right-pad zeros if shorter."""
    if seq_len < X.shape[-1]:
        X = X[..., :seq_len]
    if seq_len > X.shape[-1]:
        padding_num = seq_len - X.shape[-1]
        pad_width = [(0, 0) for _ in range(len(X.shape) - 1)] + [(0, padding_num)]
        X = np.pad(X, pad_width=pad_width, mode="constant", constant_values=0)
    return X


def load_data(data_path, feature_type, seq_len, num_tab=1):
    """Load an npz and turn ``X`` into the tensor expected by the models."""
    data = np.load(data_path)
    X = data["X"]
    y = data["y"]

    if feature_type == "DIR":
        X = np.sign(X)
        X = length_align(X, seq_len)
        X = torch.tensor(X[:, np.newaxis], dtype=torch.float32)
    elif feature_type == "DT":
        X = length_align(X, seq_len)
        X = torch.tensor(X[:, np.newaxis], dtype=torch.float32)
    elif feature_type == "DT2":
        X_dir = np.sign(X)
        X_time = np.abs(X)
        X_time = np.diff(X_time)
        X_time[X_time < 0] = 0
        X_dir = length_align(X_dir, seq_len)[:, np.newaxis]
        X_time = length_align(X_time, seq_len)[:, np.newaxis]
        X = np.concatenate([X_dir, X_time], axis=1)
        X = torch.tensor(X, dtype=torch.float32)
    elif feature_type == "TAM":
        X = length_align(X, seq_len)
        X = torch.tensor(X[:, np.newaxis], dtype=torch.float32)
    elif feature_type in ["TAF", "MTAF"]:
        X = length_align(X, seq_len)
        X = torch.tensor(X, dtype=torch.float32)
    elif feature_type == "Origin":
        X = length_align(X, seq_len)
        return X, y
    else:
        raise ValueError(f"Feature type {feature_type} is not matched.")

    if num_tab == 1:
        y = torch.tensor(y, dtype=torch.int64)
    else:
        y = torch.tensor(y, dtype=torch.float32)

    return X, y


def load_iter(X, y, batch_size, is_train=True, num_workers=0, weight_sample=False):
    """Wrap tensors into a DataLoader. ``num_workers`` defaults to 0 (Windows-safe)."""
    if weight_sample:
        class_sample_count = np.unique(y.numpy(), return_counts=True)[1]
        weight = 1.0 / class_sample_count
        samples_weight = weight[y.numpy()]
        samples_weight = torch.from_numpy(samples_weight)
        sampler = torch.utils.data.sampler.WeightedRandomSampler(
            samples_weight, len(samples_weight)
        )
        dataset = torch.utils.data.TensorDataset(X, y)
        return torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers
        )
    dataset = torch.utils.data.TensorDataset(X, y)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        drop_last=is_train,
        num_workers=num_workers,
    )


def extract_temporal_feature(X, feat_length=1000):
    """2 x feat_length histogram of outgoing / incoming packet arrival times."""
    abs_X = np.absolute(X)
    new_X = []
    for idx in tqdm(range(X.shape[0])):
        temporal_array = np.zeros((2, feat_length))
        loading_time = abs_X[idx].max()
        if loading_time == 0:
            new_X.append(temporal_array)
            continue
        interval = 1.0 * loading_time / feat_length
        for packet in X[idx]:
            if packet == 0:
                break
            elif packet > 0:
                order = min(int(packet / interval), feat_length - 1)
                temporal_array[0][order] += 1
            else:
                order = min(int(-packet / interval), feat_length - 1)
                temporal_array[1][order] += 1
        new_X.append(temporal_array)
    return np.array(new_X)


def fast_count_burst(arr):
    """Signed run lengths of ``arr`` (positive run -> +len, negative -> -len)."""
    diff = np.diff(arr)
    change_indices = np.nonzero(diff)[0]
    segment_starts = np.insert(change_indices + 1, 0, 0)
    segment_ends = np.append(change_indices, len(arr) - 1)
    segment_lengths = segment_ends - segment_starts + 1
    segment_signs = np.sign(arr[segment_starts])
    return segment_lengths * segment_signs


def agg_interval(packets):
    """3 x 2 aggregation for one TAF window: counts, bursts, mean burst size."""
    features = []
    features.append([np.sum(packets > 0), np.sum(packets < 0)])

    dirs = np.sign(packets)
    assert not np.any(dirs == 0), "Array contains zero!"
    bursts = fast_count_burst(dirs)
    features.append([np.sum(bursts > 0), np.sum(bursts < 0)])

    pos_bursts = bursts[bursts > 0]
    neg_bursts = np.abs(bursts[bursts < 0])
    vals = []
    vals.append(np.mean(pos_bursts) if len(pos_bursts) else 0)
    vals.append(np.mean(neg_bursts) if len(neg_bursts) else 0)
    features.append(vals)

    return np.array(features, dtype=np.float32)


def agg_interval2(packets):
    """8-dim aggregation for one MTAF window."""
    features = []
    features.append(np.sum(packets > 0))
    features.append(np.sum(packets < 0))

    pos_packets = packets[packets > 0]
    neg_packets = np.abs(packets[packets < 0])
    features.append(np.sum(np.diff(pos_packets)) if len(pos_packets) > 1 else 0)
    features.append(np.sum(np.diff(neg_packets)) if len(neg_packets) > 1 else 0)

    dirs = np.sign(packets)
    assert not np.any(dirs == 0), "Array contains zero!"
    bursts = fast_count_burst(dirs)
    features.append(np.sum(bursts > 0))
    features.append(np.sum(bursts < 0))

    pos_bursts = bursts[bursts > 0]
    neg_bursts = np.abs(bursts[bursts < 0])
    features.append(np.mean(pos_bursts) if len(pos_bursts) else 0)
    features.append(np.mean(neg_bursts) if len(neg_bursts) else 0)

    return np.array(features, dtype=np.float32)


def _window_positions(packets, interval, max_len):
    """Yield (start, end) packet slices for each time window (shared by TAF/MTAF)."""
    abs_packets = np.abs(packets)
    st_time = abs_packets[0]
    st_pos = 0
    for interval_idx in range(max_len):
        ed_time = (interval_idx + 1) * interval
        if interval_idx == max_len - 1:
            ed_pos = abs_packets.shape[0]
        else:
            ed_pos = np.searchsorted(abs_packets, st_time + ed_time)
        assert ed_pos >= st_pos
        yield st_pos, ed_pos
        st_pos = ed_pos


def process_TAF(index, sequence, interval, max_len):
    packets = np.trim_zeros(sequence, "fb")
    if packets.shape[0] == 0:
        return index, np.zeros((3, 2, max_len), dtype=np.float32)
    TAF = np.zeros((3, 2, max_len), dtype=np.float32)
    for interval_idx, (st_pos, ed_pos) in enumerate(
        _window_positions(packets, interval, max_len)
    ):
        if st_pos < ed_pos:
            TAF[..., interval_idx] = agg_interval(packets[st_pos:ed_pos])
    return index, TAF


def extract_TAF(sequences, num_workers=4):
    """TAF: 40 ms windows x (3 statistics x 2 directions) -> (N, 3, 2, 2000)."""
    interval = 40
    max_len = 2000
    sequences = sequences * 1000  # seconds -> milliseconds (no in-place mutation)
    num_sequences = sequences.shape[0]
    TAF = np.zeros((num_sequences, 3, 2, max_len))
    items = [(i, sequences[i], interval, max_len) for i in range(num_sequences)]
    for idx, result in enumerate(_run_tasks(process_TAF, items, num_workers)):
        TAF[idx] = result
    return TAF


def process_MTAF(index, sequence, interval, max_len):
    packets = np.trim_zeros(sequence, "fb")
    if packets.shape[0] == 0:
        return index, np.zeros((8, max_len), dtype=np.float32)
    TAF = np.zeros((8, max_len), dtype=np.float32)
    for interval_idx, (st_pos, ed_pos) in enumerate(
        _window_positions(packets, interval, max_len)
    ):
        if st_pos < ed_pos:
            TAF[..., interval_idx] = agg_interval2(packets[st_pos:ed_pos])
    return index, TAF


def extract_MTAF(sequences, num_workers=4):
    """MTAF: 20 ms windows x 8 statistics -> (N, 8, 8000)."""
    interval = 20
    max_len = 8000
    sequences = sequences * 1000
    num_sequences = sequences.shape[0]
    TAF = np.zeros((num_sequences, 8, max_len))
    items = [(i, sequences[i], interval, max_len) for i in range(num_sequences)]
    for idx, result in enumerate(_run_tasks(process_MTAF, items, num_workers)):
        TAF[idx] = result
    return TAF


def process_TAM(index, sequence, maximum_load_time, max_matrix_len):
    feature = np.zeros((2, max_matrix_len))
    for pack in sequence:
        if pack == 0:
            break
        if pack > 0:
            if pack >= maximum_load_time:
                feature[0, -1] += 1
            else:
                feature[0, int(pack * (max_matrix_len - 1) / maximum_load_time)] += 1
        else:
            pack = np.abs(pack)
            if pack >= maximum_load_time:
                feature[1, -1] += 1
            else:
                feature[1, int(pack * (max_matrix_len - 1) / maximum_load_time)] += 1
    return index, feature


def extract_TAM(sequences, num_workers=4):
    """TAM: 2 x 1800 time-direction count matrix (RF representation)."""
    maximum_load_time = 80
    max_matrix_len = 1800
    num_sequences = sequences.shape[0]
    TAM = np.zeros((num_sequences, 2, max_matrix_len))
    items = [(i, sequences[i], maximum_load_time, max_matrix_len) for i in range(num_sequences)]
    for idx, result in enumerate(_run_tasks(process_TAM, items, num_workers)):
        TAM[idx] = result
    return TAM
