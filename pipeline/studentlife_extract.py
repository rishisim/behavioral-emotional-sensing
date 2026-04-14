"""
StudentLife feature extraction pipeline.

Reads raw StudentLife sensor CSVs and produces per-EMA-response feature vectors
using the same windowing scheme as K-EmoPhone (8 windows × 8 statistics).

Replicates the logic from K-EmoPhone's analysis.py _extract() function.
"""

import os
import time
import warnings
from datetime import datetime, timedelta, timezone
from math import radians, sin, cos, sqrt, atan2
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cloudpickle
import numpy as np
import pandas as pd
from scipy import stats

from .config import (
    STUDENTLIFE_SENSING,
    STUDENTLIFE_CALL_LOG,
    STUDENTLIFE_SMS,
    STUDENTLIFE_APP_USAGE,
    STUDENTLIFE_CALENDAR,
    STUDENTLIFE_DINING,
    STUDENTLIFE_EDUCATION,
    STUDENTLIFE_WIFI_LOCATION,
    STUDENTLIFE_SURVEY,
    PIPELINE_OUTPUT,
    WINDOW_DATA,
    WINDOW_LABEL,
    RANDOM_STATE,
)
from .studentlife_labels import get_all_label_timestamps


def log(msg):
    from datetime import datetime as dt
    print(f'[{dt.now().strftime("%H:%M:%S")}] {msg}', flush=True)


# ═══════════════════════════════════════════════════════════════════════
# Sensor Loading Functions
# ═══════════════════════════════════════════════════════════════════════

def _load_timeseries_csv(filepath: Path, time_col: str, value_col: str,
                         numeric: bool = True) -> Optional[pd.Series]:
    """Load a simple timestamp+value CSV into a pandas Series indexed by datetime."""
    if not filepath.exists():
        return None
    try:
        df = pd.read_csv(filepath, skipinitialspace=True)
        if time_col not in df.columns or value_col not in df.columns:
            return None
        df = df.dropna(subset=[time_col, value_col])
        df[time_col] = pd.to_datetime(df[time_col], unit='s', utc=True)
        df = df.set_index(time_col)[value_col].sort_index()
        if numeric:
            df = pd.to_numeric(df, errors='coerce').dropna()
        return df if len(df) > 0 else None
    except Exception:
        return None


def _load_interval_csv(filepath: Path) -> Optional[pd.DataFrame]:
    """Load start/end interval CSV (phonecharge, phonelock, dark)."""
    if not filepath.exists():
        return None
    try:
        df = pd.read_csv(filepath, skipinitialspace=True)
        cols = df.columns.tolist()
        if len(cols) < 2:
            return None
        start_col, end_col = cols[0], cols[1]
        df = df.dropna(subset=[start_col, end_col])
        df[start_col] = pd.to_datetime(pd.to_numeric(df[start_col], errors='coerce'), unit='s', utc=True)
        df[end_col] = pd.to_datetime(pd.to_numeric(df[end_col], errors='coerce'), unit='s', utc=True)
        df = df.dropna().sort_values(start_col).reset_index(drop=True)
        return df if len(df) > 0 else None
    except Exception:
        return None


def _interval_to_state_series(df: pd.DataFrame, state_on: str, state_off: str,
                              resample_s: float = 60.0) -> Optional[pd.Series]:
    """Convert interval DataFrame (start, end) to a categorical state time series."""
    if df is None or len(df) == 0:
        return None

    start_col, end_col = df.columns[0], df.columns[1]
    events = []
    for _, row in df.iterrows():
        events.append((row[start_col], state_on))
        events.append((row[end_col], state_off))

    events.sort(key=lambda x: x[0])
    ts = pd.Series([e[1] for e in events],
                   index=pd.DatetimeIndex([e[0] for e in events]))
    ts = ts[~ts.index.duplicated(keep='last')]

    if len(ts) < 2:
        return None

    # Resample with forward fill
    ts = ts.resample(f'{resample_s}s').ffill().dropna()
    return ts if len(ts) > 0 else None


def load_participant_data(pid: str) -> Dict[str, pd.Series]:
    """
    Load all sensor data for a StudentLife participant.

    Returns dict of {feature_key: pd.Series} matching K-EmoPhone naming convention.
    """
    data = {}
    sensing = STUDENTLIFE_SENSING

    # ── Activity inference (numeric, 0-5) ──
    s = _load_timeseries_csv(
        sensing / 'activity' / f'activity_{pid}.csv',
        'timestamp', 'activity inference', numeric=True
    )
    if s is not None:
        # Downsample from ~3s to 5s to reduce memory
        s = s.resample('5s').mean().interpolate(method='linear').dropna()
        data['ACT_INF'] = s

    # ── Audio inference (numeric, 0-2) ──
    s = _load_timeseries_csv(
        sensing / 'audio' / f'audio_{pid}.csv',
        'timestamp', 'audio inference', numeric=True
    )
    if s is not None:
        s = s.resample('5s').mean().interpolate(method='linear').dropna()
        data['AUD_INF'] = s

    # ── Conversation (event-based → duration per window) ──
    conv_path = sensing / 'conversation' / f'conversation_{pid}.csv'
    if conv_path.exists():
        try:
            df = pd.read_csv(conv_path, skipinitialspace=True)
            cols = df.columns.tolist()
            if len(cols) >= 2:
                df = df.dropna()
                df[cols[0]] = pd.to_datetime(pd.to_numeric(df[cols[0]], errors='coerce'), unit='s', utc=True)
                df[cols[1]] = pd.to_datetime(pd.to_numeric(df[cols[1]], errors='coerce'), unit='s', utc=True)
                df = df.dropna().sort_values(cols[0])
                if len(df) > 0:
                    # Create a binary series: 1 during conversation, 0 otherwise
                    events = []
                    for _, row in df.iterrows():
                        events.append((row[cols[0]], 1.0))
                        events.append((row[cols[1]], 0.0))
                    events.sort(key=lambda x: x[0])
                    conv_s = pd.Series([e[1] for e in events],
                                       index=pd.DatetimeIndex([e[0] for e in events]),
                                       dtype=float)
                    conv_s = conv_s[~conv_s.index.duplicated(keep='last')]
                    conv_s = conv_s.resample('30s').mean().ffill().fillna(0)
                    if len(conv_s) > 0:
                        data['CNV'] = conv_s
        except Exception:
            pass

    # ── GPS → Location distance (haversine between consecutive points) ──
    # Note: StudentLife GPS CSVs have a trailing comma, which makes pandas
    # use the time column as the index (row has 11 fields, header has 10).
    # We handle this by reading with index_col=False and explicit columns.
    gps_path = sensing / 'gps' / f'gps_{pid}.csv'
    if gps_path.exists():
        try:
            df = pd.read_csv(gps_path, skipinitialspace=True, index_col=False,
                             names=['time', 'provider', 'network_type', 'accuracy',
                                    'latitude', 'longitude', 'altitude', 'bearing',
                                    'speed', 'travelstate', '_extra'],
                             header=0)
            df = df.drop(columns=['_extra'], errors='ignore')
            df['time'] = pd.to_numeric(df['time'], errors='coerce')
            df['latitude'] = pd.to_numeric(df['latitude'], errors='coerce')
            df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')
            df = df.dropna(subset=['time', 'latitude', 'longitude'])
            # Filter out invalid coordinates
            df = df[(df['latitude'].abs() < 90) & (df['longitude'].abs() < 180)]
            df['time'] = pd.to_datetime(df['time'], unit='s', utc=True)
            df = df.sort_values('time')

            if len(df) > 1:
                lat = df['latitude'].values.astype(float)
                lon = df['longitude'].values.astype(float)

                # Haversine distance between consecutive points
                dists = [0.0]
                for i in range(1, len(lat)):
                    d = _haversine(lat[i-1], lat[i], lon[i-1], lon[i])
                    # Cap at 100km to filter GPS jumps
                    dists.append(min(d, 100000.0))

                time_idx = pd.DatetimeIndex(df['time'].values, tz='UTC')
                loc_s = pd.Series(dists, index=time_idx, dtype=float)
                loc_s = loc_s[~loc_s.index.duplicated(keep='last')]
                if len(loc_s) > 0:
                    data['LOC_DST'] = loc_s

                # GPS speed
                speed = pd.to_numeric(df['speed'], errors='coerce').fillna(0)
                speed_s = pd.Series(speed.values, index=time_idx, dtype=float)
                speed_s = speed_s[~speed_s.index.duplicated(keep='last')]
                if len(speed_s) > 0:
                    data['LOC_SPD'] = speed_s
        except Exception:
            pass

    # ── Phone charge (interval → categorical) ──
    charge_df = _load_interval_csv(sensing / 'phonecharge' / f'phonecharge_{pid}.csv')
    s = _interval_to_state_series(charge_df, 'CONNECTED', 'DISCONNECTED')
    if s is not None:
        data['CHG'] = s

    # ── Phone lock (interval → categorical) ──
    lock_df = _load_interval_csv(sensing / 'phonelock' / f'phonelock_{pid}.csv')
    s = _interval_to_state_series(lock_df, 'OFF', 'UNLOCK')
    if s is not None:
        data['SCR'] = s

    # ── Dark (interval → categorical) ──
    dark_df = _load_interval_csv(sensing / 'dark' / f'dark_{pid}.csv')
    s = _interval_to_state_series(dark_df, 'DARK', 'LIGHT')
    if s is not None:
        data['DRK'] = s

    # ── WiFi (compute RSSI similarity between consecutive scans) ──
    wifi_path = sensing / 'wifi' / f'wifi_{pid}.csv'
    if wifi_path.exists():
        try:
            df = pd.read_csv(wifi_path, skipinitialspace=True)
            df = df.dropna(subset=['time', 'BSSID'])
            df['time'] = pd.to_datetime(pd.to_numeric(df['time'], errors='coerce'), unit='s', utc=True)
            df = df.dropna(subset=['time']).sort_values('time')

            if len(df) > 0:
                # Group by timestamp, compute set of BSSIDs per scan
                scans = df.groupby('time')['BSSID'].apply(set)
                # Jaccard similarity between consecutive scans
                similarities = [0.0]
                scan_times = scans.index.tolist()
                scan_sets = scans.values.tolist()
                for i in range(1, len(scan_sets)):
                    inter = len(scan_sets[i] & scan_sets[i-1])
                    union = len(scan_sets[i] | scan_sets[i-1])
                    similarities.append(inter / union if union > 0 else 0.0)

                wif_s = pd.Series(similarities, index=scan_times, dtype=float)
                wif_s = wif_s[~wif_s.index.duplicated(keep='last')]
                if len(wif_s) > 0:
                    data['WIF_JAC'] = wif_s  # Jaccard similarity, matches K-EmoPhone WIF_JAC
        except Exception:
            pass

    # ── Bluetooth (unique device count per scan) ──
    bt_path = sensing / 'bluetooth' / f'bt_{pid}.csv'
    if bt_path.exists():
        try:
            df = pd.read_csv(bt_path, skipinitialspace=True)
            df = df.dropna(subset=['time', 'MAC'])
            df['time'] = pd.to_datetime(pd.to_numeric(df['time'], errors='coerce'), unit='s', utc=True)
            df = df.dropna(subset=['time'])

            if len(df) > 0:
                bt_count = df.groupby('time')['MAC'].nunique()
                bt_count = bt_count.sort_index()
                if len(bt_count) > 0:
                    data['BT_CNT'] = bt_count.astype(float)
        except Exception:
            pass

    # ── Call log (derive call events) ──
    call_path = STUDENTLIFE_CALL_LOG / f'call_log_{pid}.csv'
    if call_path.exists():
        try:
            df = pd.read_csv(call_path, encoding='utf-8-sig')
            df = df.dropna(subset=['CALLS_date', 'CALLS_duration'])
            df['CALLS_date'] = pd.to_datetime(
                pd.to_numeric(df['CALLS_date'], errors='coerce') / 1000,  # ms → s
                unit='s', utc=True
            )
            df = df.dropna(subset=['CALLS_date']).sort_values('CALLS_date')

            if len(df) > 0:
                # Binary: 1 = call happening at this time, 0 = idle
                call_dur = pd.to_numeric(df['CALLS_duration'], errors='coerce').fillna(0)
                events = []
                for _, row in df.iterrows():
                    events.append((row['CALLS_date'], 'CALL'))
                    end_t = row['CALLS_date'] + timedelta(seconds=float(call_dur.loc[row.name]))
                    events.append((end_t, 'IDLE'))
                events.sort(key=lambda x: x[0])
                call_s = pd.Series([e[1] for e in events],
                                   index=pd.DatetimeIndex([e[0] for e in events]))
                call_s = call_s[~call_s.index.duplicated(keep='last')]
                call_s = call_s.resample('60s').ffill().fillna('IDLE')
                if len(call_s) > 0:
                    data['CAE'] = call_s
        except Exception:
            pass

    # ── SMS (message event count) ──
    sms_path = STUDENTLIFE_SMS / f'sms_{pid}.csv'
    if sms_path.exists():
        try:
            df = pd.read_csv(sms_path, encoding='utf-8-sig')
            df = df.dropna(subset=['MESSAGES_date'])
            df['MESSAGES_date'] = pd.to_datetime(
                pd.to_numeric(df['MESSAGES_date'], errors='coerce') / 1000,
                unit='s', utc=True
            )
            df = df.dropna(subset=['MESSAGES_date']).sort_values('MESSAGES_date')

            if len(df) > 0:
                # Count messages per hour
                msg_count = df.set_index('MESSAGES_date').resample('1h').size()
                msg_count = msg_count.astype(float)
                if len(msg_count) > 0:
                    data['MSG_ALL'] = msg_count
        except Exception:
            pass

    # ── App usage (category time series) ──
    app_df = load_app_usage(pid)
    if app_df is not None and len(app_df) > 0:
        data['_APP_DF'] = app_df  # Store raw DF for windowed feature extraction

    # ── WiFi semantic location ──
    wloc_df = load_wifi_location(pid)
    if wloc_df is not None and len(wloc_df) > 0:
        data['_WLOC_DF'] = wloc_df  # Store raw DF for windowed feature extraction

    return data


def _haversine(lat1, lat2, lon1, lon2) -> float:
    """Haversine distance in meters between two lat/lon points."""
    R = 6371000  # Earth radius in meters
    lat1, lat2, lon1, lon2 = map(radians, [lat1, lat2, lon1, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return R * c


# ═══════════════════════════════════════════════════════════════════════
# App Usage Categorization
# ═══════════════════════════════════════════════════════════════════════

APP_CATEGORY_MAP = {
    # Social media
    'com.facebook': 'SOCIAL', 'com.instagram': 'SOCIAL', 'com.twitter': 'SOCIAL',
    'com.snapchat': 'SOCIAL', 'com.pinterest': 'SOCIAL', 'com.tumblr': 'SOCIAL',
    'com.linkedin': 'SOCIAL', 'com.reddit': 'SOCIAL', 'com.tinder': 'SOCIAL',
    'com.whatsapp': 'SOCIAL', 'org.telegram': 'SOCIAL', 'com.viber': 'SOCIAL',
    'com.skype': 'SOCIAL', 'jp.naver.line': 'SOCIAL', 'com.kakao': 'SOCIAL',
    # Communication
    'com.google.android.gm': 'COMM', 'com.android.email': 'COMM',
    'com.android.mms': 'COMM', 'com.android.dialer': 'COMM',
    'com.android.phone': 'COMM', 'com.android.contacts': 'COMM',
    'com.google.android.apps.messaging': 'COMM',
    'com.google.android.talk': 'COMM', 'com.android.providers.contacts': 'COMM',
    # Entertainment
    'com.google.android.youtube': 'ENTERTAIN', 'com.netflix': 'ENTERTAIN',
    'com.spotify': 'ENTERTAIN', 'com.pandora': 'ENTERTAIN',
    'com.hulu': 'ENTERTAIN', 'com.amazon.avod': 'ENTERTAIN',
    'com.soundcloud': 'ENTERTAIN', 'com.google.android.music': 'ENTERTAIN',
    'com.android.music': 'ENTERTAIN',
    # Productivity
    'com.google.android.apps.docs': 'PRODUCT', 'com.google.android.calendar': 'PRODUCT',
    'com.google.android.apps.maps': 'PRODUCT', 'com.evernote': 'PRODUCT',
    'com.dropbox': 'PRODUCT', 'com.google.android.keep': 'PRODUCT',
    'com.microsoft.office': 'PRODUCT', 'com.android.calculator': 'PRODUCT',
    'com.android.deskclock': 'PRODUCT', 'com.android.calendar': 'PRODUCT',
    # Browser
    'com.android.browser': 'BROWSER', 'com.android.chrome': 'BROWSER',
    'com.google.android.browser': 'BROWSER', 'org.mozilla.firefox': 'BROWSER',
    'com.opera': 'BROWSER',
    # Education
    'com.blackboard': 'EDUCATION', 'com.instructure': 'EDUCATION',
    'com.piazza': 'EDUCATION', 'com.quizlet': 'EDUCATION',
    # News
    'com.nytimes': 'NEWS', 'com.cnn': 'NEWS', 'com.bbc': 'NEWS',
    'com.google.android.apps.magazines': 'NEWS', 'com.weather': 'NEWS',
    # Camera/photo
    'com.android.camera': 'PHOTO', 'com.google.android.GoogleCamera': 'PHOTO',
    'com.android.gallery': 'PHOTO', 'com.google.android.apps.photos': 'PHOTO',
    # System
    'com.android.settings': 'SYSTEM', 'com.android.systemui': 'SYSTEM',
    'com.android.launcher': 'SYSTEM', 'com.android.packageinstaller': 'SYSTEM',
    'com.android.vending': 'SYSTEM', 'com.android.providers': 'SYSTEM',
    'com.google.android.setupwizard': 'SYSTEM', 'com.android.inputmethod': 'SYSTEM',
    'com.google.android.inputmethod': 'SYSTEM',
}

APP_CATEGORIES = ['SOCIAL', 'COMM', 'ENTERTAIN', 'PRODUCT', 'BROWSER',
                  'EDUCATION', 'NEWS', 'PHOTO', 'SYSTEM', 'OTHER']


def _categorize_app(package_name: str) -> str:
    """Categorize an Android app by its package name."""
    if not isinstance(package_name, str):
        return 'OTHER'
    pn = package_name.lower().strip()
    # Check prefix matches (longest first)
    for prefix, cat in APP_CATEGORY_MAP.items():
        if pn.startswith(prefix.lower()):
            return cat
    # Heuristics for common patterns
    if 'game' in pn or 'games' in pn:
        return 'ENTERTAIN'
    if 'mail' in pn or 'email' in pn:
        return 'COMM'
    if 'music' in pn or 'player' in pn or 'video' in pn:
        return 'ENTERTAIN'
    if 'camera' in pn or 'photo' in pn or 'gallery' in pn:
        return 'PHOTO'
    if 'news' in pn or 'weather' in pn:
        return 'NEWS'
    if 'social' in pn or 'chat' in pn or 'messenger' in pn:
        return 'SOCIAL'
    if pn.startswith('com.android.') or pn.startswith('com.google.android.'):
        return 'SYSTEM'
    return 'OTHER'


def load_app_usage(pid: str) -> Optional[pd.DataFrame]:
    """Load app usage data for a participant. Returns DataFrame with timestamp + category."""
    path = STUDENTLIFE_APP_USAGE / f'running_app_{pid}.csv'
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, encoding='utf-8-sig', low_memory=False)
        if 'timestamp' not in df.columns:
            return None
        # Use the top activity package as the foreground app
        pkg_col = 'RUNNING_TASKS_topActivity_mPackage'
        if pkg_col not in df.columns:
            pkg_col = 'RUNNING_TASKS_baseActivity_mPackage'
        if pkg_col not in df.columns:
            return None
        df = df[['timestamp', pkg_col]].dropna()
        df['timestamp'] = pd.to_datetime(pd.to_numeric(df['timestamp'], errors='coerce'),
                                         unit='s', utc=True)
        df = df.dropna().sort_values('timestamp')
        df['category'] = df[pkg_col].apply(_categorize_app)
        df['package'] = df[pkg_col]
        return df[['timestamp', 'package', 'category']] if len(df) > 0 else None
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════
# WiFi Semantic Location
# ═══════════════════════════════════════════════════════════════════════

# Dartmouth campus location type classification
LOCATION_TYPE_KEYWORDS = {
    'DORM': ['wheelock', 'mclaughlin', 'lodge', 'north-park', 'south-park',
             'ripley', 'woodward', 'mid-mass', 'topliff', 'streeter',
             'andres', 'morton', 'latin-way', 'fahey', 'gile',
             'judge', 'butterfield', 'zimmerman', 'channing-cox',
             'lord', 'cohen', 'russell-sage', 'massrow', 'maxwell',
             'richardson', 'smith', 'brace-commons', 'new-hamp'],
    'ACADEMIC': ['kemeny', 'sudikoff', 'murdough', 'moore', 'cummings',
                 'fairchild', 'thornton', 'wilder', 'carson', 'silsby',
                 'rockefeller', 'reed', 'wheeler', 'blunt', 'sanborn',
                 'carpenterhall', 'dartmouth-hall', 'wilson', 'steele',
                 'burke', 'life-science', 'gilman', 'remsen'],
    'LIBRARY': ['baker-berry', 'rauner', 'kresge', 'dana', 'feldberg',
                'paddock', 'bio-med'],
    'SOCIAL': ['collis', 'occom', 'hopkins', 'foc', 'alumni-gym',
               'robinson', 'websterhall', 'hanover-inn', 'nugget',
               'green', 'ledyard', 'mclane'],
    'DINING': ['53-commons', 'food-court', 'novack', 'courtyard-cafe',
               'king-arthur', 'gym-food', 'dhall'],
    'ATHLETIC': ['alumni-gym', 'berry-center', 'leverone', 'thompson',
                 'floren', 'chase', 'memorial-field', 'scully-fahey'],
    'OFF_CAMPUS': ['remote', 'co-op', 'town', 'hospital', 'dhmc'],
}


def _classify_location(location_str: str) -> str:
    """Classify a wifi_location string into a location type."""
    if not isinstance(location_str, str):
        return 'UNKNOWN'
    loc = location_str.lower().strip()
    for loc_type, keywords in LOCATION_TYPE_KEYWORDS.items():
        for kw in keywords:
            if kw in loc:
                return loc_type
    return 'OTHER'


def load_wifi_location(pid: str) -> Optional[pd.DataFrame]:
    """Load semantic WiFi location data."""
    path = STUDENTLIFE_WIFI_LOCATION / f'wifi_location_{pid}.csv'
    if not path.exists():
        return None
    try:
        # Note: StudentLife CSVs have trailing commas, causing column shift.
        # Read with explicit column names and drop the extra column.
        df = pd.read_csv(path, skipinitialspace=True, index_col=False,
                         names=['time', 'location', '_extra'], header=0)
        df = df.drop(columns=['_extra'], errors='ignore')
        df['time'] = pd.to_numeric(df['time'], errors='coerce')
        df = df.dropna(subset=['time'])
        # Location might be in the time column if shift happened; handle both
        if df['location'].isna().all() and df['time'].dtype == object:
            return None
        df['time'] = pd.to_datetime(df['time'], unit='s', utc=True)
        df = df.dropna(subset=['time']).sort_values('time')
        # Fill any remaining NaN locations
        df['location'] = df['location'].fillna('')
        df['loc_type'] = df['location'].apply(_classify_location)
        df['loc_raw'] = df['location']
        return df[['time', 'loc_raw', 'loc_type']] if len(df) > 0 else None
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════
# Contextual Data (Deadlines, Calendar, Dining)
# ═══════════════════════════════════════════════════════════════════════

def load_deadlines() -> Optional[pd.DataFrame]:
    """Load deadline counts per student per day."""
    path = STUDENTLIFE_EDUCATION / 'deadlines.csv'
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        # Melt from wide to long: uid, date, count
        uid_col = df.columns[0]
        date_cols = [c for c in df.columns[1:] if c.strip()]
        melted = df.melt(id_vars=[uid_col], value_vars=date_cols,
                         var_name='date', value_name='deadline_count')
        melted['date'] = pd.to_datetime(melted['date'], errors='coerce')
        melted['deadline_count'] = pd.to_numeric(melted['deadline_count'], errors='coerce').fillna(0)
        melted = melted.dropna(subset=['date'])
        return melted.rename(columns={uid_col: 'uid'})
    except Exception:
        return None


def load_calendar(pid: str) -> Optional[pd.DataFrame]:
    """Load calendar events for a participant."""
    path = STUDENTLIFE_CALENDAR / f'calendar_{pid}.csv'
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, encoding='utf-8-sig')
        if 'DATE' not in df.columns:
            return None
        df['date'] = pd.to_datetime(df['DATE'], errors='coerce')
        df = df.dropna(subset=['date'])
        # Count events per day
        daily = df.groupby('date').size().reset_index(name='event_count')
        return daily
    except Exception:
        return None


def load_dining(pid: str) -> Optional[pd.DataFrame]:
    """Load dining/meal data for a participant."""
    path = STUDENTLIFE_DINING / f'{pid}.txt'
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, header=None, names=['datetime', 'location', 'meal_type'])
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
        df = df.dropna(subset=['datetime']).sort_values('datetime')
        return df if len(df) > 0 else None
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════
# Survey / Trait Features (static per participant)
# ═══════════════════════════════════════════════════════════════════════

# Likert scale mappings
_LIKERT_5 = {
    'disagree strongly': 1, 'disagree a little': 2, 'neither agree nor disagree': 3,
    'agree a little': 4, 'agree strongly': 5,
}
_PHQ_MAP = {
    'not at all': 0, 'several days': 1, 'more than half the days': 2,
    'nearly every day': 3,
}
_PSS_MAP = {
    'never': 0, 'almost never': 1, 'sometime': 2, 'fairly often': 3, 'very often': 4,
}
_LONELINESS_MAP = {
    'never': 1, 'rarely': 2, 'sometimes': 3, 'often': 4,
}
_PANAS_MAP = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}  # Already numeric usually


def _parse_likert(val, mapping):
    """Convert a Likert text response to numeric."""
    if isinstance(val, (int, float)):
        return val
    if isinstance(val, str):
        return mapping.get(val.strip().lower(), np.nan)
    return np.nan


def load_all_surveys() -> Dict[str, Dict[str, float]]:
    """
    Load all 8 surveys and compute composite scores per participant.

    Returns: {pid: {feature_name: value, ...}, ...}
    """
    survey_dir = Path(STUDENTLIFE_SURVEY) if not isinstance(STUDENTLIFE_SURVEY, Path) else STUDENTLIFE_SURVEY
    result = {}

    # ── Big Five ──
    bf_path = survey_dir / 'BigFive.csv'
    if bf_path.exists():
        try:
            df = pd.read_csv(bf_path)
            uid_col = df.columns[0]
            for _, row in df.iterrows():
                pid = str(row[uid_col])
                if pid not in result:
                    result[pid] = {}
                items = []
                for col in df.columns[2:]:  # skip uid, type
                    items.append(_parse_likert(row[col], _LIKERT_5))
                items = [x for x in items if not np.isnan(x)]
                if len(items) >= 40:
                    # BFI-44 scoring (standard key)
                    # Extraversion: 1,6R,11,16,21R,26,31R,36 (1-indexed)
                    # Agreeableness: 2R,7,12R,17,22,27R,32,37R,42
                    # Conscientiousness: 3,8R,13,18R,23R,28,33,38,43R
                    # Neuroticism: 4,9R,14,19,24R,29,34R,39
                    # Openness: 5,10,15R,20,25,30,35R,40,41R,44
                    def _r(v): return 6 - v  # reverse score for 5-point
                    i = items  # 0-indexed
                    try:
                        # Use PIF# naming to match K-EmoPhone convention
                        result[pid]['PIF#BFI_EXT'] = np.nanmean([i[0], _r(i[5]), i[10], i[15], _r(i[20]), i[25], _r(i[30]), i[35]])
                        result[pid]['PIF#BFI_AGR'] = np.nanmean([_r(i[1]), i[6], _r(i[11]), i[16], i[21], _r(i[26]), i[31], _r(i[36]), i[41]])
                        result[pid]['PIF#BFI_CON'] = np.nanmean([i[2], _r(i[7]), i[12], _r(i[17]), _r(i[22]), i[27], i[32], i[37], _r(i[42])])
                        result[pid]['PIF#BFI_NEU'] = np.nanmean([i[3], _r(i[8]), i[13], i[18], _r(i[23]), i[28], _r(i[33]), i[38]])
                        result[pid]['PIF#BFI_OPN'] = np.nanmean([i[4], i[9], _r(i[14]), i[19], i[24], i[29], _r(i[34]), i[39], _r(i[40]), i[43]])
                    except (IndexError, ValueError):
                        pass
        except Exception:
            pass

    # ── PHQ-9 ──
    phq_path = survey_dir / 'PHQ-9.csv'
    if phq_path.exists():
        try:
            df = pd.read_csv(phq_path)
            uid_col = df.columns[0]
            for _, row in df.iterrows():
                pid = str(row[uid_col])
                if pid not in result:
                    result[pid] = {}
                scores = []
                for col in df.columns[2:-1]:  # skip uid, type, Response
                    scores.append(_parse_likert(row[col], _PHQ_MAP))
                scores = [x for x in scores if not np.isnan(x)]
                if scores:
                    result[pid]['PIF#PHQ'] = sum(scores)
        except Exception:
            pass

    # ── Perceived Stress Scale ──
    pss_path = survey_dir / 'PerceivedStressScale.csv'
    if pss_path.exists():
        try:
            df = pd.read_csv(pss_path)
            uid_col = df.columns[0]
            for _, row in df.iterrows():
                pid = str(row[uid_col])
                if pid not in result:
                    result[pid] = {}
                scores = []
                reverse_items = [3, 4, 6, 7]  # 0-indexed: items 4,5,7,8 are reverse-scored
                for i, col in enumerate(df.columns[2:]):
                    s = _parse_likert(row[col], _PSS_MAP)
                    if not np.isnan(s) and i in reverse_items:
                        s = 4 - s
                    scores.append(s)
                scores = [x for x in scores if not np.isnan(x)]
                if scores:
                    result[pid]['PIF#PSS'] = sum(scores)
        except Exception:
            pass

    # ── PANAS ──
    panas_path = survey_dir / 'panas.csv'
    if panas_path.exists():
        try:
            df = pd.read_csv(panas_path)
            uid_col = df.columns[0]
            # Positive: Interested, Strong, Enthusiastic, Proud, Alert, Inspired, Determined, Attentive, Active
            pos_items = ['Interested', 'Strong', 'Enthusiastic', 'Proud', 'Alert',
                         'Inspired', 'Determined ', 'Attentive', 'Active ']
            # Negative: Distressed, Upset, Guilty, Scared, Hostile, Irritable, Nervous, Jittery, Afraid
            neg_items = ['Distressed', 'Upset', 'Guilty', 'Scared', 'Hostile ',
                         'Irritable', 'Nervous', 'Jittery', 'Afraid ']
            for _, row in df.iterrows():
                pid = str(row[uid_col])
                if pid not in result:
                    result[pid] = {}
                pos_scores = [pd.to_numeric(row.get(c, np.nan), errors='coerce') for c in pos_items]
                neg_scores = [pd.to_numeric(row.get(c, np.nan), errors='coerce') for c in neg_items]
                pos_scores = [x for x in pos_scores if not np.isnan(x)]
                neg_scores = [x for x in neg_scores if not np.isnan(x)]
                if pos_scores:
                    result[pid]['PIF#PANAS_P'] = sum(pos_scores)
                if neg_scores:
                    result[pid]['PIF#PANAS_N'] = sum(neg_scores)
        except Exception:
            pass

    # ── Loneliness Scale ──
    lone_path = survey_dir / 'LonelinessScale.csv'
    if lone_path.exists():
        try:
            df = pd.read_csv(lone_path)
            uid_col = df.columns[0]
            # Reverse items: 1,4,5,6,9,10,15,16,19,20 (1-indexed)
            reverse_idx = {0, 3, 4, 5, 8, 9, 14, 15, 18, 19}
            for _, row in df.iterrows():
                pid = str(row[uid_col])
                if pid not in result:
                    result[pid] = {}
                scores = []
                for i, col in enumerate(df.columns[2:]):
                    s = _parse_likert(row[col], _LONELINESS_MAP)
                    if not np.isnan(s) and i in reverse_idx:
                        s = 5 - s
                    scores.append(s)
                scores = [x for x in scores if not np.isnan(x)]
                if scores:
                    result[pid]['PIF#LONE'] = sum(scores)
        except Exception:
            pass

    # ── Flourishing Scale ──
    flour_path = survey_dir / 'FlourishingScale.csv'
    if flour_path.exists():
        try:
            df = pd.read_csv(flour_path)
            uid_col = df.columns[0]
            for _, row in df.iterrows():
                pid = str(row[uid_col])
                if pid not in result:
                    result[pid] = {}
                scores = []
                for col in df.columns[2:]:
                    scores.append(pd.to_numeric(row[col], errors='coerce'))
                scores = [x for x in scores if not np.isnan(x)]
                if scores:
                    result[pid]['PIF#FLOUR'] = sum(scores)
        except Exception:
            pass

    # ── PSQI (Pittsburgh Sleep Quality Index) ──
    psqi_path = survey_dir / 'psqi.csv'
    if psqi_path.exists():
        try:
            df = pd.read_csv(psqi_path)
            uid_col = df.columns[0]
            # Simplified: count "problem" responses
            problem_map = {
                'not during the past month': 0, 'less than once week': 1,
                'once or a twice week': 2, 'three or a more times week': 3,
                'very good': 0, 'fairly good': 1, 'fairly bad': 2, 'very bad': 3,
                'no problem at all': 0, 'only a very slight problem': 1,
                'somewhat of a problem': 2, 'a very big problem': 3,
            }
            for _, row in df.iterrows():
                pid = str(row[uid_col])
                if pid not in result:
                    result[pid] = {}
                scores = []
                for col in df.columns[2:]:
                    val = row[col]
                    if isinstance(val, str):
                        s = problem_map.get(val.strip().lower(), np.nan)
                        if not np.isnan(s):
                            scores.append(s)
                if scores:
                    result[pid]['PIF#PSQI'] = sum(scores)
        except Exception:
            pass

    return result


# ═══════════════════════════════════════════════════════════════════════
# Feature Computation (mirrors K-EmoPhone analysis.py _extract())
# ═══════════════════════════════════════════════════════════════════════

# Categories for StudentLife categorical sensors
STUDENTLIFE_CATEGORIES = {
    'CHG': ['DISCONNECTED', 'CONNECTED'],
    'SCR': ['OFF', 'UNLOCK'],
    'DRK': ['DARK', 'LIGHT'],
    'CAE': ['CALL', 'IDLE'],
}

RESAMPLE_RATES = {
    'ACT_INF': 5.0,
    'AUD_INF': 5.0,
    'CNV': 30.0,
    'LOC_DST': 60.0,
    'LOC_SPD': 60.0,
    'WIF_JAC': 60.0,
    'BT_CNT': 60.0,
    'MSG_ALL': 3600.0,
}


def _compute_numeric_features(v: np.ndarray, prefix: str, window: str) -> dict:
    """Compute 8 numeric statistics for a windowed slice, matching K-EmoPhone."""
    row = {}
    if len(v) == 0:
        return row

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')

        def _safe_histogram(_v):
            for _b in ('doane', 'auto', 1):
                try:
                    return np.histogram(_v, bins=_b, density=False)
                except (ValueError, TypeError):
                    continue
            return np.array([len(_v)]), np.array([0.0, 1.0])

        hist, _ = _safe_histogram(v)
        std = np.sqrt(np.var(v, ddof=1)) if len(v) > 1 else 0
        v_norm = (v - np.mean(v)) / std if std != 0 else np.zeros(len(v))

        row[f'{prefix}#AVG#{window}'] = np.mean(v)
        row[f'{prefix}#STD#{window}'] = std
        row[f'{prefix}#SKW#{window}'] = stats.skew(v, bias=False) if len(v) > 2 else 0
        row[f'{prefix}#KUR#{window}'] = stats.kurtosis(v, bias=False) if len(v) > 3 else 0
        row[f'{prefix}#ASC#{window}'] = np.sum(np.abs(np.diff(v))) if len(v) > 1 else 0
        row[f'{prefix}#BEP#{window}'] = stats.entropy(hist) if len(hist) > 0 else 0
        row[f'{prefix}#MED#{window}'] = np.median(v)
        row[f'{prefix}#TSC#{window}'] = np.sqrt(np.sum(np.power(np.diff(v_norm), 2))) if len(v) > 1 else 0

    return row


def _compute_categorical_features(v: pd.Series, prefix: str, window: str,
                                   cats: List[str]) -> dict:
    """Compute categorical statistics for a windowed slice, matching K-EmoPhone."""
    row = {}
    if len(v) == 0:
        return row

    cnt = v.value_counts()
    val, sup = cnt.index, cnt.values
    hist = {k: c for k, c in zip(val, sup)}

    # Information entropy
    row[f'{prefix}#ETP#{window}'] = stats.entropy(sup / len(v))

    # Absolute sum of changes
    row[f'{prefix}#ASC#{window}'] = np.sum(v.values[1:] != v.values[:-1]) if len(v) > 1 else 0

    # Duration proportions
    if len(cats) == 2:
        c = cats[0]
        row[f'{prefix}#DUR#{window}'] = hist.get(c, 0) / len(v)
    else:
        for c in cats:
            row[f'{prefix}#DUR={c}#{window}'] = hist.get(c, 0) / len(v)

    return row


def extract_features_for_participant(
    pid: str,
    data: Dict[str, pd.Series],
    label_timestamps: np.ndarray,
    label_values: np.ndarray,
    label_name: str,
    deadlines_df: Optional[pd.DataFrame] = None,
    survey_traits: Optional[Dict[str, float]] = None,
    calendar_df: Optional[pd.DataFrame] = None,
    dining_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract features for a single participant at each label timestamp.

    Mirrors K-EmoPhone's _extract() function logic.
    """
    t0 = time.time()
    X_rows = []

    categories = STUDENTLIFE_CATEGORIES
    resample_rates = RESAMPLE_RATES

    # Extract special DataFrames from data dict (not time series)
    app_df = data.pop('_APP_DF', None)
    wloc_df = data.pop('_WLOC_DF', None)

    # Ensure timestamps are pandas Timestamps (not numpy datetime64)
    label_timestamps = pd.to_datetime(label_timestamps, utc=True)

    for idx, timestamp in enumerate(label_timestamps):
        row = {}
        t = timestamp - timedelta(milliseconds=1)

        for d_key, d_val in data.items():
            is_categorical = d_key in categories
            cats = categories.get(d_key, [])
            d_val_sorted = d_val.sort_index()

            # Latest value features
            if not is_categorical:
                try:
                    v = d_val_sorted.loc[:t].iloc[-1]
                    row[f'{d_key}#VAL'] = v if not _safe_na_check(v) else 0.0
                except (KeyError, IndexError):
                    row[f'{d_key}#VAL'] = 0.0
            else:
                try:
                    v = d_val_sorted.loc[:t].iloc[-1]
                    for c in cats:
                        row[f'{d_key}#VAL={c}'] = v == c
                except (KeyError, IndexError):
                    for c in cats:
                        row[f'{d_key}#VAL={c}'] = False

                # Duration since change
                try:
                    v = d_val_sorted.loc[:t]
                    row[f'{d_key}#DSC'] = (t - v.index[-1]).total_seconds() if len(v) else -1.0
                    for c in cats:
                        v_sub = v.loc[lambda x: x == c].index
                        row[f'{d_key}#DSC={c}'] = (t - v_sub[-1]).total_seconds() if len(v_sub) else -1.0
                except (KeyError, IndexError):
                    row[f'{d_key}#DSC'] = -1.0
                    for c in cats:
                        row[f'{d_key}#DSC={c}'] = -1.0

            # Windowed features
            sample_rate = resample_rates.get(d_key, 60.0)
            if not is_categorical:
                d_resampled = d_val_sorted.resample(f'{sample_rate}s').mean().interpolate(method='linear').dropna()
            else:
                d_resampled = d_val_sorted.resample(f'{sample_rate}s').ffill().dropna()

            for w_key, w_seconds in WINDOW_DATA.items():
                try:
                    v = d_resampled.loc[t - timedelta(seconds=w_seconds):t]
                except (KeyError, IndexError):
                    continue

                if len(v) == 0:
                    continue

                if not is_categorical:
                    row.update(_compute_numeric_features(v.values, d_key, w_key))
                else:
                    row.update(_compute_categorical_features(v, d_key, w_key, cats))

        # Temporal context features (same as K-EmoPhone)
        day_of_week = ['MON', 'TUE', 'WED', 'THU', 'FRI', 'SAT', 'SUN'][t.isoweekday() - 1]
        is_weekend = 'Y' if t.isoweekday() > 5 else 'N'
        hour = t.hour

        if 6 <= hour < 9:
            hour_name = 'DAWN'
        elif 9 <= hour < 12:
            hour_name = 'MORNING'
        elif 12 <= hour < 15:
            hour_name = 'AFTERNOON'
        elif 15 <= hour < 18:
            hour_name = 'LATE_AFTERNOON'
        elif 18 <= hour < 21:
            hour_name = 'EVENING'
        elif 21 <= hour < 24:
            hour_name = 'NIGHT'
        else:
            hour_name = 'MIDNIGHT'

        for d in ['MON', 'TUE', 'WED', 'THU', 'FRI', 'SAT', 'SUN']:
            row[f'ESM#DOW={d}'] = d == day_of_week
        for d in ['Y', 'N']:
            row[f'ESM#WKD={d}'] = d == is_weekend
        for d in ['DAWN', 'MORNING', 'AFTERNOON', 'LATE_AFTERNOON', 'EVENING', 'NIGHT', 'MIDNIGHT']:
            row[f'ESM#HRN={d}'] = d == hour_name

        # NOTE: ESM#LIK (previous self-report) features intentionally omitted.
        # Constraint: no self-report history allowed at inference time.

        # ── Behavioral composite features ──
        for w_key, w_seconds in WINDOW_DATA.items():
            w_start = t - timedelta(seconds=w_seconds)

            # Social interaction index: calls + conversations + messages
            social = 0.0
            for sk in ['CAE', 'CNV', 'MSG_ALL']:
                if sk in data and data[sk] is not None:
                    try:
                        seg = data[sk].loc[w_start:t]
                        if sk == 'CAE':
                            social += (seg == 'CALL').sum()
                        elif sk == 'CNV':
                            social += seg.sum()
                        else:
                            social += len(seg)
                    except Exception:
                        pass
            row[f'BHV#SOC#{w_key}'] = social

            # Screen usage intensity: fraction of time screen is unlocked
            if 'SCR' in data and data['SCR'] is not None:
                try:
                    seg = data['SCR'].loc[w_start:t]
                    row[f'BHV#SCR_USE#{w_key}'] = (seg == 'UNLOCK').mean() if len(seg) > 0 else 0.0
                except Exception:
                    row[f'BHV#SCR_USE#{w_key}'] = 0.0
            else:
                row[f'BHV#SCR_USE#{w_key}'] = 0.0

            # Location variability: std of GPS distances (mobility indicator)
            if 'LOC_DST' in data and data['LOC_DST'] is not None:
                try:
                    seg = data['LOC_DST'].loc[w_start:t]
                    row[f'BHV#MOB_STD#{w_key}'] = seg.std() if len(seg) > 2 else 0.0
                    row[f'BHV#MOB_SUM#{w_key}'] = seg.sum() if len(seg) > 0 else 0.0
                except Exception:
                    row[f'BHV#MOB_STD#{w_key}'] = 0.0
                    row[f'BHV#MOB_SUM#{w_key}'] = 0.0
            else:
                row[f'BHV#MOB_STD#{w_key}'] = 0.0
                row[f'BHV#MOB_SUM#{w_key}'] = 0.0

            # WiFi stability: high similarity = stationary, low = moving
            if 'WIF_JAC' in data and data['WIF_JAC'] is not None:
                try:
                    seg = data['WIF_JAC'].loc[w_start:t]
                    row[f'BHV#WIF_STB#{w_key}'] = seg.mean() if len(seg) > 0 else 0.0
                except Exception:
                    row[f'BHV#WIF_STB#{w_key}'] = 0.0
            else:
                row[f'BHV#WIF_STB#{w_key}'] = 0.0

        # ── App usage features (per window) ──
        if app_df is not None and len(app_df) > 0:
            for w_key, w_seconds in WINDOW_DATA.items():
                w_start = t - timedelta(seconds=w_seconds)
                try:
                    mask = (app_df['timestamp'] >= w_start) & (app_df['timestamp'] <= t)
                    seg = app_df.loc[mask]
                except Exception:
                    seg = app_df.iloc[0:0]

                if len(seg) > 0:
                    cats = seg['category'].value_counts()
                    total = len(seg)
                    # Category fractions
                    for ac in APP_CATEGORIES:
                        row[f'APP#F_{ac}#{w_key}'] = cats.get(ac, 0) / total
                    # App switches (consecutive different apps)
                    row[f'APP#SWITCH#{w_key}'] = (seg['package'].values[1:] != seg['package'].values[:-1]).sum() if len(seg) > 1 else 0
                    # Unique apps
                    row[f'APP#UNIQ#{w_key}'] = seg['package'].nunique()
                    # Category entropy
                    cat_probs = cats.values / total
                    row[f'APP#ETP#{w_key}'] = stats.entropy(cat_probs) if len(cat_probs) > 1 else 0.0
                else:
                    for ac in APP_CATEGORIES:
                        row[f'APP#F_{ac}#{w_key}'] = 0.0
                    row[f'APP#SWITCH#{w_key}'] = 0.0
                    row[f'APP#UNIQ#{w_key}'] = 0.0
                    row[f'APP#ETP#{w_key}'] = 0.0

        # ── WiFi semantic location features (per window) ──
        if wloc_df is not None and len(wloc_df) > 0:
            loc_types = ['DORM', 'ACADEMIC', 'LIBRARY', 'SOCIAL', 'DINING',
                         'ATHLETIC', 'OFF_CAMPUS', 'OTHER', 'UNKNOWN']
            for w_key, w_seconds in WINDOW_DATA.items():
                w_start = t - timedelta(seconds=w_seconds)
                try:
                    mask = (wloc_df['time'] >= w_start) & (wloc_df['time'] <= t)
                    seg = wloc_df.loc[mask]
                except Exception:
                    seg = wloc_df.iloc[0:0]

                if len(seg) > 0:
                    type_counts = seg['loc_type'].value_counts()
                    total = len(seg)
                    # Dwell fraction per location type
                    for lt in loc_types:
                        row[f'WLOC#F_{lt}#{w_key}'] = type_counts.get(lt, 0) / total
                    # Location transitions
                    row[f'WLOC#TRANS#{w_key}'] = (seg['loc_raw'].values[1:] != seg['loc_raw'].values[:-1]).sum() if len(seg) > 1 else 0
                    # Unique locations
                    row[f'WLOC#UNIQ#{w_key}'] = seg['loc_raw'].nunique()
                    # Location entropy
                    loc_probs = type_counts.values / total
                    row[f'WLOC#ETP#{w_key}'] = stats.entropy(loc_probs) if len(loc_probs) > 1 else 0.0
                else:
                    for lt in loc_types:
                        row[f'WLOC#F_{lt}#{w_key}'] = 0.0
                    row[f'WLOC#TRANS#{w_key}'] = 0.0
                    row[f'WLOC#UNIQ#{w_key}'] = 0.0
                    row[f'WLOC#ETP#{w_key}'] = 0.0

        # ── Deadline context features ──
        if deadlines_df is not None and len(deadlines_df) > 0:
            t_date = t.normalize()  # midnight of current day
            try:
                pid_dl = deadlines_df[deadlines_df['uid'] == pid]
                # Deadlines today
                today_dl = pid_dl[pid_dl['date'] == t_date]['deadline_count'].sum()
                row['CTX#DL_TODAY'] = float(today_dl)
                # Deadlines in next 1, 3, 7 days
                for days, key in [(1, '1D'), (3, '3D'), (7, '7D')]:
                    future_mask = (pid_dl['date'] > t_date) & (pid_dl['date'] <= t_date + timedelta(days=days))
                    row[f'CTX#DL_{key}'] = float(pid_dl.loc[future_mask, 'deadline_count'].sum())
            except Exception:
                row['CTX#DL_TODAY'] = 0.0
                row['CTX#DL_1D'] = 0.0
                row['CTX#DL_3D'] = 0.0
                row['CTX#DL_7D'] = 0.0
        else:
            row['CTX#DL_TODAY'] = 0.0
            row['CTX#DL_1D'] = 0.0
            row['CTX#DL_3D'] = 0.0
            row['CTX#DL_7D'] = 0.0

        # ── Calendar context features ──
        if calendar_df is not None and len(calendar_df) > 0:
            t_date_cal = t.normalize()
            try:
                today_events = calendar_df[calendar_df['date'] == t_date_cal]['event_count'].sum()
                row['CTX#CAL_TODAY'] = float(today_events)
                # Events in next 3 days
                future_mask = (calendar_df['date'] > t_date_cal) & (calendar_df['date'] <= t_date_cal + timedelta(days=3))
                row['CTX#CAL_3D'] = float(calendar_df.loc[future_mask, 'event_count'].sum())
            except Exception:
                row['CTX#CAL_TODAY'] = 0.0
                row['CTX#CAL_3D'] = 0.0
        else:
            row['CTX#CAL_TODAY'] = 0.0
            row['CTX#CAL_3D'] = 0.0

        # ── Dining features ──
        if dining_df is not None and len(dining_df) > 0:
            try:
                t_date_din = t.normalize()
                today_meals = dining_df[(dining_df['datetime'] >= t_date_din) & (dining_df['datetime'] <= t)]
                row['CTX#MEALS_TODAY'] = float(len(today_meals))
                # Hours since last meal
                past_meals = dining_df[dining_df['datetime'] <= t]
                if len(past_meals) > 0:
                    last_meal_time = past_meals['datetime'].iloc[-1]
                    row['CTX#SINCE_MEAL'] = (t - last_meal_time).total_seconds() / 3600.0
                else:
                    row['CTX#SINCE_MEAL'] = 24.0  # default: long time
                # Meal regularity: std of meal times over past 7 days
                week_meals = dining_df[(dining_df['datetime'] >= t - timedelta(days=7)) & (dining_df['datetime'] <= t)]
                if len(week_meals) >= 3:
                    meal_hours = week_meals['datetime'].dt.hour + week_meals['datetime'].dt.minute / 60.0
                    row['CTX#MEAL_REG'] = meal_hours.std()
                else:
                    row['CTX#MEAL_REG'] = 0.0
            except Exception:
                row['CTX#MEALS_TODAY'] = 0.0
                row['CTX#SINCE_MEAL'] = 24.0
                row['CTX#MEAL_REG'] = 0.0
        else:
            row['CTX#MEALS_TODAY'] = 0.0
            row['CTX#SINCE_MEAL'] = 24.0
            row['CTX#MEAL_REG'] = 0.0

        # ── Survey trait features (static, same for all samples) ──
        if survey_traits:
            for trait_key, trait_val in survey_traits.items():
                row[trait_key] = trait_val

        # Clean NaN/inf
        row = {k: 0.0 if _safe_na_check(v) else v for k, v in row.items()}
        X_rows.append(row)

    elapsed = time.time() - t0
    log(f"  {pid}: extracted {len(X_rows)} samples in {elapsed:.1f}s")

    X = pd.DataFrame(X_rows)
    y = label_values
    groups = np.repeat(f'S_{pid}', len(y))  # Prefix S_ to distinguish from K-EmoPhone

    return X, y, groups, label_timestamps


def _safe_na_check(v):
    try:
        return v is None or np.isnan(v) or np.isinf(v)
    except (TypeError, ValueError):
        return v is None


# ═══════════════════════════════════════════════════════════════════════
# Main Extraction Pipeline
# ═══════════════════════════════════════════════════════════════════════

def extract_all(target: str = 'stress') -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run full feature extraction for a given target across all StudentLife participants.

    Args:
        target: one of 'stress', 'valence', 'arousal'

    Returns:
        (X, y, groups, timestamps)
    """
    log(f"Starting StudentLife extraction for target: {target}")

    # Get label timestamps
    all_labels = get_all_label_timestamps()
    label_df = all_labels[target]
    label_col = f'{target}_bin'

    pids = sorted(label_df['pid'].unique())
    log(f"  {len(pids)} participants with {target} labels")

    # Load global contextual data (shared across participants)
    deadlines_df = load_deadlines()
    survey_data = load_all_surveys()
    if deadlines_df is not None:
        log(f"  Loaded deadlines: {len(deadlines_df)} entries")
    log(f"  Loaded surveys for {len(survey_data)} participants")

    all_X, all_y, all_groups, all_timestamps = [], [], [], []

    for pid in pids:
        pid_labels = label_df[label_df['pid'] == pid].sort_values('timestamp')

        if len(pid_labels) < 3:
            log(f"  {pid}: skipping (only {len(pid_labels)} labels)")
            continue

        # Load sensor data (includes app usage and wifi location)
        sensor_data = load_participant_data(pid)
        if not sensor_data:
            log(f"  {pid}: skipping (no sensor data)")
            continue

        # Load per-participant contextual data
        calendar_df = load_calendar(pid)
        dining_df = load_dining(pid)
        pid_surveys = survey_data.get(pid, {})

        timestamps = pid_labels['timestamp'].values.astype('datetime64[ns]')
        timestamps = pd.to_datetime(timestamps, utc=True)
        values = pid_labels[label_col].values.astype(int)

        X, y, groups, ts = extract_features_for_participant(
            pid, sensor_data, timestamps, values, target,
            deadlines_df=deadlines_df,
            survey_traits=pid_surveys,
            calendar_df=calendar_df,
            dining_df=dining_df,
        )

        if len(X) > 0:
            all_X.append(X)
            all_y.append(y)
            all_groups.append(groups)
            all_timestamps.append(ts)

    if not all_X:
        raise RuntimeError(f"No features extracted for target: {target}")

    X = pd.concat(all_X, axis=0, ignore_index=True)
    y = np.concatenate(all_y)
    groups = np.concatenate(all_groups)
    timestamps = np.concatenate(all_timestamps)

    # Fill NaN and cast types
    C, DTYPE = X.columns, X.dtypes
    X = X.fillna({
        **{c: False for c in C[(DTYPE == object) | (DTYPE == bool)]},
        **{c: 0.0 for c in C[(DTYPE != object) & (DTYPE != bool)]},
    }).astype({
        **{c: 'bool' for c in C[(DTYPE == object) | (DTYPE == bool)]},
        **{c: 'float32' for c in C[(DTYPE != object) & (DTYPE != bool)]},
    })

    log(f"  Total: {len(y)} samples, {len(X.columns)} features, "
        f"{len(np.unique(groups))} participants")
    log(f"  Class balance: {np.mean(y):.3f} (fraction positive)")

    return X, y, groups, timestamps


def run_extraction():
    """Extract features for all targets and save to pipeline_output/."""
    os.makedirs(PIPELINE_OUTPUT, exist_ok=True)

    for target in ['stress', 'valence', 'arousal']:
        out_path = PIPELINE_OUTPUT / f'studentlife_{target}.pkl'
        if out_path.exists():
            log(f"Checkpoint found: {out_path}. Skipping.")
            continue

        X, y, groups, timestamps = extract_all(target)

        with open(out_path, 'wb') as f:
            cloudpickle.dump((X, y, groups, timestamps), f)
        log(f"Saved: {out_path} ({os.path.getsize(out_path) / 1024:.0f} KB)")


if __name__ == '__main__':
    run_extraction()
