"""Dataset configuration and provenance constants for CIC-IDS2017."""

from __future__ import annotations

from dataclasses import dataclass

DATASET_NAME = "CIC-IDS2017"
DATASET_VERSION = "MachineLearningCSV-UNB-2017"
OFFICIAL_SOURCE_PAGE = "https://www.unb.ca/cic/datasets/ids-2017.html"
OFFICIAL_ARCHIVE_URL = (
    "http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/MachineLearningCSV.zip"
)
DEFAULT_RAW_DIR = "datasets/raw/cicids2017/MachineLearningCVE"
DEFAULT_PROCESSED_DIR = "datasets/processed/cicids2017"
DEFAULT_MANIFEST_DIR = "datasets/splits"


@dataclass(frozen=True)
class CaptureFileSpec:
    """Metadata describing one official CIC-IDS2017 CSV file."""

    filename: str
    capture_day: str
    capture_session: str
    expected_traffic: str


# Exact official filenames (including upstream casing/typo quirks:
# lowercase 'w' in Wednesday-workingHours and 'Infilteration' in Thursday afternoon).
CICIDS2017_FILES: tuple[CaptureFileSpec, ...] = (
    CaptureFileSpec(
        filename="Monday-WorkingHours.pcap_ISCX.csv",
        capture_day="Monday",
        capture_session="monday_full",
        expected_traffic="BENIGN only",
    ),
    CaptureFileSpec(
        filename="Tuesday-WorkingHours.pcap_ISCX.csv",
        capture_day="Tuesday",
        capture_session="tuesday_full",
        expected_traffic="BENIGN, FTP-Patator, SSH-Patator",
    ),
    CaptureFileSpec(
        filename="Wednesday-workingHours.pcap_ISCX.csv",
        capture_day="Wednesday",
        capture_session="wednesday_full",
        expected_traffic="BENIGN, DoS (GoldenEye, Hulk, Slowhttptest, slowloris), Heartbleed",
    ),
    CaptureFileSpec(
        filename="Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        capture_day="Thursday",
        capture_session="thursday_morning_webattacks",
        expected_traffic="BENIGN, Web Attack (Brute Force, XSS, Sql Injection)",
    ),
    CaptureFileSpec(
        filename="Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
        capture_day="Thursday",
        capture_session="thursday_afternoon_infiltration",
        expected_traffic="BENIGN, Infiltration",
    ),
    CaptureFileSpec(
        filename="Friday-WorkingHours-Morning.pcap_ISCX.csv",
        capture_day="Friday",
        capture_session="friday_morning_bot",
        expected_traffic="BENIGN, Bot",
    ),
    CaptureFileSpec(
        filename="Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        capture_day="Friday",
        capture_session="friday_afternoon_ddos",
        expected_traffic="BENIGN, DDoS",
    ),
    CaptureFileSpec(
        filename="Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
        capture_day="Friday",
        capture_session="friday_afternoon_portscan",
        expected_traffic="BENIGN, PortScan",
    ),
)

# Minimum canonical columns required for schema validation and core flow features.
REQUIRED_CORE_COLUMNS: tuple[str, ...] = (
    "destination_port",
    "flow_duration",
    "total_fwd_packets",
    "total_backward_packets",
    "total_length_of_fwd_packets",
    "total_length_of_bwd_packets",
    "flow_bytes_s",
    "flow_packets_s",
    "label",
)

# Provenance columns attached during ingestion — excluded from ML feature matrices.
PROVENANCE_COLUMNS: tuple[str, ...] = (
    "event_id",
    "dataset_name",
    "dataset_version",
    "source_file",
    "source_sha256",
    "capture_day",
    "capture_session",
    "row_index",
    "temporal_block_id",
)

TARGET_COLUMN = "label"
BINARY_TARGET_COLUMN = "is_malicious"
