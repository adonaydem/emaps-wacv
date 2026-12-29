import os
from typing import Any, Dict, Optional, Tuple
import math
import numpy as np
import h5py


def read_timestamps_txt(ts_path: str) -> np.ndarray:
    """Reads DSEC-style timestamp text files.

    We assume first column is integer timestamp in microseconds.
    Lines may include other columns -> ignored.
    """

    if not os.path.exists(ts_path):
        raise FileNotFoundError(f"timestamps file not found: {ts_path}")

    ts = []
    with open(ts_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tok = line.split()[0]
            ts.append(int(tok))
    return np.asarray(ts, dtype=np.int64)


def _empty_events_dict() -> Dict[str, np.ndarray]:
    return {
        "x": np.zeros((0,), dtype=np.int16),
        "y": np.zeros((0,), dtype=np.int16),
        "t": np.zeros((0,), dtype=np.int64),
        "p": np.zeros((0,), dtype=np.int8),
    }


class EventSlicer:
    def __init__(self, h5f: h5py.File):
        self.h5f = h5f

        self.events = dict()
        for dset_str in ['p', 'x', 'y', 't']:
            self.events[dset_str] = self.h5f['events/{}'.format(dset_str)]

        self.ms_to_idx = np.asarray(self.h5f['ms_to_idx'], dtype='int64')

        if "t_offset" in list(h5f.keys()):
            self.t_offset = np.int64(h5f['t_offset'][()])
        else:
            self.t_offset = 0
        self.t_final = int(self.events['t'][-1]) + self.t_offset

    def get_start_time_us(self):
        return self.t_offset

    def get_final_time_us(self):
        return self.t_final

    def get_events(self, t_start_us: int, t_end_us: int) -> Dict[str, np.ndarray]:
        """Get events (p, x, y, t) within the specified time window
        Parameters
        ----------
        t_start_us: start time in microseconds
        t_end_us: end time in microseconds
        Returns
        -------
        events: dictionary of (p, x, y, t) or None if the time window cannot be retrieved
        """
        assert t_start_us < t_end_us

        t_start_us -= self.t_offset
        t_end_us -= self.t_offset

        t_start_ms, t_end_ms = self.get_conservative_window_ms(t_start_us, t_end_us)
        t_start_ms_idx = self.ms2idx(t_start_ms)
        t_end_ms_idx = self.ms2idx(t_end_ms)

        if t_start_ms_idx is None or t_end_ms_idx is None:
            return None

        events = dict()
        time_array_conservative = np.asarray(self.events['t'][t_start_ms_idx:t_end_ms_idx])
        idx_start_offset, idx_end_offset = self.get_time_indices_offsets(time_array_conservative, t_start_us, t_end_us)
        t_start_us_idx = t_start_ms_idx + idx_start_offset
        t_end_us_idx = t_start_ms_idx + idx_end_offset
        t = time_array_conservative[idx_start_offset:idx_end_offset].astype(np.int64)
        events['t'] = t + np.int64(self.t_offset)

        for dset_str in ['p', 'x', 'y']:
            events[dset_str] = np.asarray(self.events[dset_str][t_start_us_idx:t_end_us_idx])
            assert events[dset_str].size == events['t'].size
        return events

    @staticmethod
    def get_conservative_window_ms(ts_start_us: int, ts_end_us) -> Tuple[int, int]:
        """Compute a conservative time window of time with millisecond resolution.
        We have a time to index mapping for each millisecond. Hence, we need
        to compute the lower and upper millisecond to retrieve events.
        Parameters
        ----------
        ts_start_us:    start time in microseconds
        ts_end_us:      end time in microseconds
        Returns
        -------
        window_start_ms:    conservative start time in milliseconds
        window_end_ms:      conservative end time in milliseconds
        """
        assert ts_end_us > ts_start_us
        window_start_ms = math.floor(ts_start_us/1000)
        window_end_ms = math.ceil(ts_end_us/1000)
        return window_start_ms, window_end_ms

    @staticmethod
    def get_time_indices_offsets(
            time_array: np.ndarray,
            time_start_us: int,
            time_end_us: int) -> Tuple[int, int]:
        """Compute index offset of start and end timestamps in microseconds
        Parameters
        ----------
        time_array:     timestamps (in us) of the events
        time_start_us:  start timestamp (in us)
        time_end_us:    end timestamp (in us)
        Returns
        -------
        idx_start:  Index within this array corresponding to time_start_us
        idx_end:    Index within this array corresponding to time_end_us
        such that (in non-edge cases)
        time_array[idx_start] >= time_start_us
        time_array[idx_end] >= time_end_us
        time_array[idx_start - 1] < time_start_us
        time_array[idx_end - 1] < time_end_us
        this means that
        time_start_us <= time_array[idx_start:idx_end] < time_end_us
        """

        assert time_array.ndim == 1

        if time_array.size == 0:
            return 0, 0

        idx_start = -1
        if time_array[-1] < time_start_us:
            return time_array.size, time_array.size
        else:
            for idx_from_start in range(0, time_array.size, 1):
                if time_array[idx_from_start] >= time_start_us:
                    idx_start = idx_from_start
                    break
        assert idx_start >= 0

        idx_end = time_array.size
        for idx_from_end in range(time_array.size - 1, -1, -1):
            if time_array[idx_from_end] >= time_end_us:
                idx_end = idx_from_end
            else:
                break

        assert time_array[idx_start] >= time_start_us
        if idx_end < time_array.size:
            assert time_array[idx_end] >= time_end_us
        if idx_start > 0:
            assert time_array[idx_start - 1] < time_start_us
        if idx_end > 0:
            assert time_array[idx_end - 1] < time_end_us
        return idx_start, idx_end

    def ms2idx(self, time_ms: int) -> Optional[int]:
        """Map millisecond timestamp to event index.

        Clamps negative millisecond values to 0 so that early slices whose
        nominal start precedes the first available event still return a
        valid window from the beginning of the stream instead of raising
        an AssertionError.
        Returns None only when the requested millisecond exceeds the
        available ms_to_idx table size.
        """
        if time_ms < 0:
            time_ms = 0
        if time_ms >= self.ms_to_idx.size:
            return None
        return self.ms_to_idx[time_ms]


_H5_CACHE: Dict[str, Tuple[Any, EventSlicer, int, int]] = {}


def _open_h5(events_h5_path: str) -> Tuple[Any, EventSlicer, int, int]:
    if events_h5_path in _H5_CACHE:
        return _H5_CACHE[events_h5_path]

    try:
        import h5py
    except Exception as e:
        raise ImportError("h5py is required for DSEC .h5 runtime slicing. Install with `pip install h5py`.") from e

    try:
        import hdf5plugin
    except Exception:
        pass

    h5f = h5py.File(events_h5_path, "r")
    slicer = EventSlicer(h5f)
    t_min = slicer.get_start_time_us()
    t_max = slicer.get_final_time_us()
    _H5_CACHE[events_h5_path] = (h5f, slicer, t_min, t_max)
    return h5f, slicer, t_min, t_max


def slice_events_window(
    *,
    events_h5_path: str,
    t_end_us: int,
    window_us: int,
    clamp_to_bounds: bool = False,
) -> Dict[str, np.ndarray]:
    """Return events in [t_end_us-window_us, t_end_us)."""

    _h5f, slicer, t_min, t_max = _open_h5(events_h5_path)

    t_end = int(t_end_us)
    t_start = t_end - int(window_us)

    if not clamp_to_bounds:
        if t_start < 0:
            t_start = 0
        ev = slicer.get_events(t_start, t_end)
        return _empty_events_dict() if ev is None else ev

    if t_end < t_min:
        return _empty_events_dict()

    if t_start < t_min:
        t_start = t_min
        t_end = min(t_min + int(window_us), t_max)

    if t_end > t_max:
        t_end = t_max
        t_start = max(t_max - int(window_us), t_min)

    if t_start >= t_end:
        return _empty_events_dict()

    ev = slicer.get_events(t_start, t_end)
    return _empty_events_dict() if ev is None else ev
