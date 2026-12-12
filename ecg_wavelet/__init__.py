"""ECG arrhythmia wavelet classifier (synthetic-data simulation).

Research / education only: every beat in this project is simulated,
no real patient data is used, and the classifier is not a
diagnostic device.
"""

from .baseline import NearestCentroidClassifier, TemplateCorrelationClassifier
from .data import (
    CLASS_NAMES,
    N_CLASSES,
    SyntheticDataset,
    generate_dataset,
    stratified_split,
)
from .features import StandardScaler, extract_features, feature_names
from .metrics import classification_report_dict
from .model import MLPClassifier
from .wavelet import wavedec, waverec

__all__ = [
    "CLASS_NAMES",
    "N_CLASSES",
    "MLPClassifier",
    "NearestCentroidClassifier",
    "StandardScaler",
    "SyntheticDataset",
    "TemplateCorrelationClassifier",
    "classification_report_dict",
    "extract_features",
    "feature_names",
    "generate_dataset",
    "stratified_split",
    "wavedec",
    "waverec",
]

__version__ = "1.0.0"
