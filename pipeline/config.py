"""
Central configuration for the combined emotional sensing pipeline.
Paths, feature definitions, label thresholds, window specs, and model hyperparameters.
"""

import os
from pathlib import Path

# ─── Paths ──────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent

KEMOPHONE_ROOT = PROJECT_ROOT / 'Full K-EmoPhone Data'
KEMOPHONE_SENSOR = KEMOPHONE_ROOT / 'Sensor'
KEMOPHONE_SUBJ = KEMOPHONE_ROOT / 'SubjData'
KEMOPHONE_ESM = KEMOPHONE_SUBJ / 'EsmResponse.csv'
KEMOPHONE_USERINFO = KEMOPHONE_SUBJ / 'UserInfo.csv'
KEMOPHONE_INTERMEDIATE = KEMOPHONE_ROOT / 'SupplementalCodes' / 'intermediate'

STUDENTLIFE_ROOT = PROJECT_ROOT / 'studentlife' / 'dataset'
STUDENTLIFE_SENSING = STUDENTLIFE_ROOT / 'sensing'
STUDENTLIFE_EMA = STUDENTLIFE_ROOT / 'EMA'
STUDENTLIFE_SURVEY = STUDENTLIFE_ROOT / 'survey'

STUDENTLIFE_APP_USAGE = STUDENTLIFE_ROOT / 'app_usage'
STUDENTLIFE_CALL_LOG = STUDENTLIFE_ROOT / 'call_log'
STUDENTLIFE_SMS = STUDENTLIFE_ROOT / 'sms'
STUDENTLIFE_CALENDAR = STUDENTLIFE_ROOT / 'calendar'
STUDENTLIFE_DINING = STUDENTLIFE_ROOT / 'dinning'  # sic — original dataset typo
STUDENTLIFE_EDUCATION = STUDENTLIFE_ROOT / 'education'
STUDENTLIFE_WIFI_LOCATION = STUDENTLIFE_SENSING / 'wifi_location'

PIPELINE_OUTPUT = PROJECT_ROOT / 'pipeline_output'

# ─── Time Windows (seconds) ─────────────────────────────────────────

WINDOW_DATA = {
    'S30': 30,
    'M01': 60,
    'M05': 60 * 5,
    'M10': 60 * 10,
    'M30': 60 * 30,
    'H01': 60 * 60,
    'H03': 60 * 60 * 3,
    'H06': 60 * 60 * 6,
}

WINDOW_LABEL = {
    'H06': 60 * 60 * 6,
    'H12': 60 * 60 * 12,
    'H24': 60 * 60 * 24,
}

WINDOWS = list(WINDOW_DATA.keys())

# ─── Feature Statistics ──────────────────────────────────────────────
# 8 statistics for numeric features, applied per window
# AVG, STD, SKW, KUR, ASC, BEP, MED, TSC

NUMERIC_STATS = ['AVG', 'STD', 'SKW', 'KUR', 'ASC', 'BEP', 'MED', 'TSC']

# ─── Label Configuration ────────────────────────────────────────────

TARGETS = ['stress', 'valence', 'arousal']

# K-EmoPhone: 7-point Likert scale, binarized at > 0
# StudentLife stress: 5-point reversed (1=most stressed, 5=great)
#   → binarize at ≤ 2 = HIGH stress (1), ≥ 3 = LOW stress (0)
STUDENTLIFE_STRESS_THRESHOLD = 2  # ≤ this value → HIGH stress

# StudentLife mood: happyornot (1=yes, 2=no), sadornot (1=yes, 2=no)
#   → positive valence = happy AND NOT sad

# ─── StudentLife Sensing Config ──────────────────────────────────────

# Mapping of StudentLife sensing dirs to feature prefixes
STUDENTLIFE_SENSORS = {
    'activity': {
        'prefix': 'ACT_INF',
        'type': 'numeric',
        'resample_s': 5.0,
        'columns': ['timestamp', 'activity_inference'],
        'value_col': 'activity_inference',
    },
    'audio': {
        'prefix': 'AUD_INF',
        'type': 'numeric',
        'resample_s': 5.0,
        'columns': ['timestamp', 'audio_inference'],
        'value_col': 'audio_inference',
    },
    'conversation': {
        'prefix': 'CNV',
        'type': 'event',  # start/end events → derive duration & count
        'columns': ['start_timestamp', 'end_timestamp'],
    },
    'gps': {
        'prefix': 'LOC',
        'type': 'gps',
        'columns': ['time', 'provider', 'network_type', 'accuracy',
                     'latitude', 'longitude', 'altitude', 'bearing',
                     'speed', 'travelstate'],
    },
    'phonecharge': {
        'prefix': 'CHG',
        'type': 'interval',
        'columns': ['start', 'end'],
        'state_on': 'CONNECTED',
        'state_off': 'DISCONNECTED',
    },
    'phonelock': {
        'prefix': 'SCR',
        'type': 'interval',
        'columns': ['start', 'end'],
        'state_on': 'OFF',      # locked = screen off
        'state_off': 'UNLOCK',  # unlocked = screen on
    },
    'wifi': {
        'prefix': 'WIF',
        'type': 'wifi',
        'columns': ['time', 'BSSID', 'freq', 'level'],
    },
    'dark': {
        'prefix': 'DRK',
        'type': 'interval',
        'columns': ['start', 'end'],
        'state_on': 'DARK',
        'state_off': 'LIGHT',
    },
    'bluetooth': {
        'prefix': 'BT',
        'type': 'bluetooth',
        'columns': ['time', 'MAC', 'class_id', 'level'],
    },
}

# ─── Shared Feature Prefixes (present in both datasets) ─────────────
# These are the harmonized features used for cross-dataset training

SHARED_FEATURE_PREFIXES = [
    'ACT',      # Activity/motion (ACE_* in K-EmoPhone, ACT_INF in StudentLife)
    'LOC_DST',  # Location distance (haversine)
    'CHG',      # Charge state
    'SCR',      # Screen/lock state
    'CAE',      # Call events
    'MSG',      # Message events
    'WIF_SIM',  # WiFi similarity
    'ESM#',     # Temporal context (DOW, WKD, HRN)
]

# ─── K-EmoPhone Categories (reused from analysis.py) ────────────────

KEMOPHONE_CATEGORIES = {
    'ACT': ['WALKING', 'STILL', 'IN_VEHICLE', 'ON_BICYCLE', 'RUNNING'],
    'APP_PAC': [],
    'APP_CAT': ['PERSONALIZATION', 'COMMUNICATION', 'PHOTOGRAPHY', 'FINANCE',
                'TOOLS', 'PRODUCTIVITY', 'HEALTH_AND_FITNESS', 'MISC',
                'VIDEO_PLAYERS', 'TRAVEL_AND_LOCAL', 'MAPS_AND_NAVIGATION',
                'LIFESTYLE', 'SYSTEM', 'MUSIC_AND_AUDIO', 'HOUSE_AND_HOME',
                'SOCIAL', 'GAME', 'SHOPPING', 'WEATHER', 'FOOD_AND_DRINK',
                'EDUCATION', 'NEWS_AND_MAGAZINES', 'ENTERTAINMENT', 'SPORTS',
                'BOOKS_AND_REFERENCE', 'BUSINESS', 'COMICS', 'LIBRARIES_AND_DEMO',
                'BEAUTY', 'ART_AND_DESIGN', 'AUTO_AND_VEHICLES'],
    'BAT_STA': ['CHARGING', 'DISCHARGING', 'FULL', 'NOT_CHARGING'],
    'CAE': ['CALL', 'IDLE'],
    'CON': ['DISCONNECTED', 'WIFI', 'MOBILE'],
    'LOC_CLS': [],
    'SCR': ['ON', 'OFF', 'UNLOCK'],
    'RNG': ['VIBRATE', 'SILENT', 'NORMAL'],
    'CHG': ['DISCONNECTED', 'CONNECTED'],
    'PWS': ['ACTIVATE', 'DEACTIVATE'],
    'ONF': ['ON', 'OFF'],
}

# ─── Model Hyperparameters ───────────────────────────────────────────

RANDOM_STATE = 42

DL_CONFIG = {
    'batch_size': 64,
    'lr': 1e-3,
    'weight_decay': 1e-2,
    'max_epochs': 100,
    'patience': 15,
    'val_split': 0.15,
    'grad_clip': 1.0,
}

PRETRAIN_CONFIG = {
    'batch_size': 256,
    'lr': 1e-3,
    'weight_decay': 1e-2,
    'max_epochs': 80,
    'patience': 12,
    'val_split': 0.1,
    'mask_ratio': 0.20,
    'temporal_weight': 0.3,
    'grad_clip': 1.0,
}

OPTUNA_TRIALS = 25
LOSO_N_SPLITS = None  # None = full LOSO, int = GroupKFold

# ─── Dataset Identifiers ────────────────────────────────────────────

DATASET_KEMOPHONE = 0
DATASET_STUDENTLIFE = 1
