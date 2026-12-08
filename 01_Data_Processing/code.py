import zipfile
import pandas as pd
import numpy as np

# 1. Official Group Short-Code Mapping Dictionary
LABEL_MAP = {
    'Class': ['SITTING', 'AT_SCHOOL', 'IN_CLASS', 'PHONE_ON_TABLE'],
    'Study_Home': ['SITTING', 'AT_HOME', 'STUDYING', 'COMPUTER_WORK', 'SURFING_THE_INTERNET', 'PHONE_ON_TABLE'],
    'Study_School': ['SITTING', 'AT_SCHOOL', 'STUDYING', 'COMPUTER_WORK', 'SURFING_THE_INTERNET', 'PHONE_ON_TABLE'],
    'Sleep': ['SLEEPING', 'AT_HOME', 'PHONE_AWAY_FROM_ME'],
    'Walk_Pocket': ['WALKING', 'PHONE_IN_POCKET'],
    'Walk_Hand': ['WALKING', 'PHONE_IN_HAND'],
    'Run': ['RUNNING', 'PHONE_IN_POCKET'],
    'Drive': ['SITTING', 'IN_A_CAR', 'PHONE_IN_BAG'],
    'Sitting': ['SITTING'],
    'Walking': ['WALKING'],
    'In Class': ['SITTING', 'AT_SCHOOL', 'IN_CLASS']
}

ALL_LABELS = [
    'SITTING', 'WALKING', 'RUNNING', 'SLEEPING', 'AT_HOME', 'AT_SCHOOL',
    'IN_A_CAR', 'IN_CLASS', 'STUDYING', 'COMPUTER_WORK', 'SURFING_THE_INTERNET',
    'PHONE_IN_POCKET', 'PHONE_IN_HAND', 'PHONE_IN_BAG', 'PHONE_ON_TABLE', 'PHONE_AWAY_FROM_ME'
]

def safe_read_csv_from_zip(z, csv_name):
    """Safely reads a CSV from inside a ZIP archive without crashing."""
    matches = [f for f in z.namelist() if f.endswith('/' + csv_name) or f == csv_name]
    if not matches:
        return pd.DataFrame()
    with z.open(matches[0]) as f:
        try:
            return pd.read_csv(f)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

def window_3d_sensor(z, csv_name, prefix):
    """Computes 3D magnitude and windows x, y, z into 20-second mean & std."""
    df = safe_read_csv_from_zip(z, csv_name)
    cols = [
        f'{prefix}:magnitude_stats:mean', f'{prefix}:magnitude_stats:std',
        f'{prefix}:3d:mean_x', f'{prefix}:3d:std_x',
        f'{prefix}:3d:mean_y', f'{prefix}:3d:std_y',
        f'{prefix}:3d:mean_z', f'{prefix}:3d:std_z'
    ]
    if df.empty or not {'time', 'x', 'y', 'z'}.issubset(df.columns):
        return pd.DataFrame(columns=cols)
        
    df['datetime'] = pd.to_datetime(df['time'], unit='ns')
    df = df.set_index('datetime')
    df['mag'] = np.sqrt(df['x']**2 + df['y']**2 + df['z']**2)
    
    res = df.resample('20s').agg({
        'mag': ['mean', 'std'],
        'x': ['mean', 'std'],
        'y': ['mean', 'std'],
        'z': ['mean', 'std']
    })
    res.columns = cols
    return res

def window_specific_cols(z, csv_name, prefix, target_cols):
    """Windows specific numeric columns (like location, battery, brightness, mic)."""
    df = safe_read_csv_from_zip(z, csv_name)
    expected_out_cols = [f'{prefix}:{col}_{stat}' for col in target_cols for stat in ['mean', 'std']]
    if df.empty or 'time' not in df.columns:
        return pd.DataFrame(columns=expected_out_cols)
        
    df['datetime'] = pd.to_datetime(df['time'], unit='ns')
    df = df.set_index('datetime')
    for col in target_cols:
        if col not in df.columns:
            df[col] = np.nan
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    res = df[target_cols].resample('20s').agg(['mean', 'std'])
    res.columns = expected_out_cols
    return res.ffill().bfill()

def window_network(z):
    """Converts Network.csv text states into numeric Wi-Fi/Cellular flags."""
    df = safe_read_csv_from_zip(z, 'Network.csv')
    expected_cols = ['network:is_wifi', 'network:is_cellular', 'network:is_connected']
    if df.empty or 'time' not in df.columns:
        return pd.DataFrame(columns=expected_cols)
        
    df['datetime'] = pd.to_datetime(df['time'], unit='ns')
    df = df.set_index('datetime')
    df['is_wifi'] = (df['type'].astype(str).str.lower() == 'wifi').astype(float)
    df['is_cellular'] = (df['type'].astype(str).str.lower() == 'cellular').astype(float)
    df['is_connected'] = df['isConnected'].fillna(False).astype(float)
    
    res = df[['is_wifi', 'is_cellular', 'is_connected']].resample('20s').mean()
    res.columns = expected_cols
    return res.ffill().bfill()

def process_zip_to_csv(zip_path, output_csv, fallback_code=None):
    with zipfile.ZipFile(zip_path, 'r') as z:
        # 1. Process Motion Sensors
        acc = window_3d_sensor(z, 'Accelerometer.csv', 'raw_acc')
        gyro = window_3d_sensor(z, 'Gyroscope.csv', 'proc_gyro')
        mag = window_3d_sensor(z, 'Magnetometer.csv', 'raw_magnet')
        
        # 2. Process Environmental Sensors
        loc = window_specific_cols(z, 'Location.csv', 'location', 
                                   ['latitude', 'longitude', 'altitude', 'speed', 'bearing', 'horizontalAccuracy', 'verticalAccuracy'])
        bat = window_specific_cols(z, 'Battery.csv', 'battery', ['batteryLevel'])
        bri = window_specific_cols(z, 'Brightness.csv', 'brightness', ['brightness'])
        mic = window_specific_cols(z, 'Microphone.csv', 'audio', ['dBFS'])
        net = window_network(z)
        
        # 3. Align everything onto the Accelerometer timeline
        base_idx = acc.index
        dfs = [acc]
        for other in [gyro, mag, loc, bat, bri, mic, net]:
            if other.empty:
                dfs.append(pd.DataFrame(np.nan, index=base_idx, columns=other.columns))
            else:
                dfs.append(other.reindex(base_idx).ffill().bfill())
                
        session_df = pd.concat(dfs, axis=1)
        
        # 4. Read Annotation & Apply Labels
        ann = safe_read_csv_from_zip(z, 'Annotation.csv')
        active_code = fallback_code
        if not ann.empty and 'text' in ann.columns:
            active_code = str(ann['text'].iloc[0]).strip()
            print(f"Successfully detected annotation inside ZIP: '{active_code}'")
            
        for label in ALL_LABELS:
            session_df[f'label:{label}'] = 0
            
        if active_code in LABEL_MAP:
            for mapped_label in LABEL_MAP[active_code]:
                session_df[f'label:{mapped_label}'] = 1
        else:
            print(f"Warning: Short code '{active_code}' not found in LABEL_MAP!")
            
        session_df = session_df.dropna(how='all', subset=[c for c in session_df.columns if 'raw_acc' in c])
        session_df = session_df.reset_index()
        session_df.to_csv(output_csv, index=False)
        print(f"Success! Created clean file: '{output_csv}' with {len(session_df)} rows and {len(session_df.columns)} columns.")

# --- RUN IT ON Members ZIP ---
process_zip_to_csv('Ahmad-Walk_Pocket2.zip', 'Ahmad-Walk_Pocket2' \
''
'.csv')
