"""Inventory of the UAV Attack Dataset: one row per flight.

A flight is either a .ulg log or, where no .ulg exists, a set of per-topic CSVs
named <prefix>_<topic>_<instance>.csv (found via the GPS topic CSV).

Usage:
    python src/data/inventory.py data/raw/uav_attack_dataset

Writes:
    reports/dataset_inventory.csv  - one row per flight (class, airframe, duration, GPS stats)
    reports/dataset_topics.csv     - which PX4 topics exist and in how many flights
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from pyulog import ULog

# GPS topic name differs between PX4 versions
GPS_TOPICS = ("vehicle_gps_position", "sensor_gps")
# sensor groups the detector needs; any one topic of a group is enough
KEY_GROUPS = {
    "imu": ("sensor_combined_0", "vehicle_imu_0", "sensor_accel_0"),
    "baro": ("sensor_baro_0", "vehicle_air_data_0"),
    "mag": ("sensor_mag_0", "vehicle_magnetometer_0"),
    "ekf_pos": ("vehicle_global_position_0", "vehicle_local_position_0"),
    "ekf_innov": ("estimator_innovations_0", "ekf2_innovations_0"),
    "gps_drift": ("ekf_gps_drift_0",),
    "truth": ("vehicle_global_position_groundtruth_0", "vehicle_local_position_groundtruth_0"),
}
GPS_FIELDS = (
    "satellites_used",
    "fix_type",
    "eph",
    "hdop",
    "jamming_indicator",
    "noise_per_ms",
    "s_variance_m_s",
)


def label_from_path(path: Path) -> str:
    # use only the class folder the log sits in (e.g. "GPS Jamming", "Normal"),
    # not the whole path: the top folder "Live GPS Spoofing and Jamming" contains both words
    s = path.parent.name.lower()
    if "spoof" in s:
        return "spoofing"
    if "jam" in s:
        return "jamming"
    if "benign" in s or "normal" in s:
        return "benign"
    if "dos" in s:
        return "dos"
    return "unknown"


def source_and_airframe(path: Path, root: Path) -> tuple[str, str]:
    parts = path.relative_to(root).parts
    top = parts[0].lower()
    source = "live" if "live" in top else "simulated" if "simulated" in top else top
    # for simulated logs the airframe folder is e.g. PX4-QUAD-SITL
    airframe = next((p for p in parts if p.upper().startswith("PX4-")), "-")
    return source, airframe


def inspect(path: Path, root: Path, topic_counter: Counter) -> dict:
    ulog = ULog(str(path))
    duration = (ulog.last_timestamp - ulog.start_timestamp) / 1e6
    source, airframe = source_and_airframe(path, root)

    topics = {f"{d.name}_{d.multi_id}" for d in ulog.data_list}
    topic_counter.update(topics)

    row = {
        "file": str(path.relative_to(root)),
        "format": "ulg",
        "label": label_from_path(path),
        "source": source,
        "airframe": airframe,
        "duration_s": round(duration, 1),
        "n_topics": len(topics),
    }
    add_groups(row, topics)

    gps = next((d for d in ulog.data_list if d.name in GPS_TOPICS and d.multi_id == 0), None)
    if gps is None:
        row["gps_topic"] = "MISSING"
        return row
    row["gps_topic"] = gps.name
    add_gps_stats(row, gps.data, duration)
    return row


def add_groups(row: dict, topics: set) -> None:
    for group, names in KEY_GROUPS.items():
        hit = [n for n in names if n in topics]
        row[f"has_{group}"] = hit[0] if hit else ""


def add_gps_stats(row: dict, data, duration: float) -> None:
    n = len(data["timestamp"])
    row["gps_hz"] = round(n / duration, 1) if duration > 0 else 0
    for field in GPS_FIELDS:
        if field in data:
            v = np.asarray(data[field], dtype=float)
            row[f"{field}_min"] = round(float(np.nanmin(v)), 2)
            row[f"{field}_max"] = round(float(np.nanmax(v)), 2)


def gps_csv_files(root: Path) -> list[tuple[Path, str, str]]:
    """GPS CSVs of flights that have no .ulg next to them: (gps_csv, prefix, gps_topic)."""
    found = []
    for topic in GPS_TOPICS:
        suffix = f"_{topic}_0.csv"
        for f in root.rglob(f"*{suffix}"):
            prefix = f.name[: -len(suffix)]
            if not (f.parent / f"{prefix}.ulg").exists():
                found.append((f, prefix, topic))
    return sorted(found)


def inspect_csv(gps_csv: Path, prefix: str, gps_topic: str, root: Path,
                topic_counter: Counter) -> dict:
    """A flight stored only as per-topic CSVs (<prefix>_<topic>_<instance>.csv)."""
    import pandas as pd

    folder = gps_csv.parent
    topics = {f.name[len(prefix) + 1 : -4] for f in folder.glob(f"{prefix}_*.csv")}
    topic_counter.update(topics)

    gps = pd.read_csv(gps_csv)
    ts = gps["timestamp"].to_numpy(dtype=float)
    duration = (ts.max() - ts.min()) / 1e6  # from GPS timestamps, approximate
    source, airframe = source_and_airframe(gps_csv, root)
    row = {
        "file": str((folder / prefix).relative_to(root)) + "_*.csv",
        "format": "csv",
        "label": label_from_path(gps_csv),
        "source": source,
        "airframe": airframe,
        "duration_s": round(duration, 1),
        "n_topics": len(topics),
        "gps_topic": gps_topic,
    }
    add_groups(row, topics)
    add_gps_stats(row, {c: gps[c].to_numpy() for c in gps.columns}, duration)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="dataset root, e.g. data/raw/uav_attack_dataset")
    ap.add_argument("--out", type=Path, default=Path("reports"))
    args = ap.parse_args()

    logs = sorted(args.root.rglob("*.ulg"))
    csv_flights = gps_csv_files(args.root)
    total = len(logs) + len(csv_flights)
    if total == 0:
        print(f"No flights (.ulg or GPS .csv) under {args.root}", file=sys.stderr)
        return 1

    rows, topic_counter = [], Counter()
    jobs = [("ulg", p) for p in logs] + [("csv", c) for c in csv_flights]
    for i, (kind, item) in enumerate(jobs, 1):
        path = item if kind == "ulg" else item[0]
        print(f"[{i}/{total}] {kind}: {path.relative_to(args.root)}", file=sys.stderr)
        try:
            if kind == "ulg":
                rows.append(inspect(path, args.root, topic_counter))
            else:
                rows.append(inspect_csv(*item, args.root, topic_counter))
        except Exception as e:  # corrupt or truncated log
            rows.append({"file": str(path.relative_to(args.root)), "error": repr(e)})

    args.out.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out / "dataset_inventory.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(args.out / "dataset_topics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["topic", "n_flights"])
        w.writerows(sorted(topic_counter.items(), key=lambda kv: (-kv[1], kv[0])))

    # short summary to the terminal
    print("\n=== Flights ===")
    for r in rows:
        if "error" in r:
            print(f"ERROR  {r['file']}: {r['error']}")
            continue
        print(
            f"{r['label']:9} {r['source']:9} {r['airframe']:14} {r['format']:3} "
            f"{r['duration_s']:>7}s  gps={r.get('gps_topic')}@{r.get('gps_hz', '-')}Hz  "
            f"sats {r.get('satellites_used_min', '-')}-{r.get('satellites_used_max', '-')}  "
            f"jam {r.get('jamming_indicator_min', '-')}-{r.get('jamming_indicator_max', '-')}  "
            f"| {r['file']}"
        )
    print("\n=== Sensor groups per flight (+ present, . missing) ===")
    groups = list(KEY_GROUPS)
    print(f"{'label':9} {'airframe':14} " + " ".join(f"{g:>9}" for g in groups))
    for r in rows:
        if "error" in r:
            continue
        marks = " ".join(f"{('+' if r.get('has_' + g) else '.'):>9}" for g in groups)
        name = r["airframe"] if r["airframe"] != "-" else "live"
        print(f"{r['label']:9} {name:14} {marks}")

    print("\n=== Flights by label / source ===")
    for (label, source), n in sorted(
        Counter((r.get("label"), r.get("source")) for r in rows if "error" not in r).items()
    ):
        print(f"{label:9} {source:9} {n}")
    print(f"\nSaved {args.out / 'dataset_inventory.csv'} and {args.out / 'dataset_topics.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
