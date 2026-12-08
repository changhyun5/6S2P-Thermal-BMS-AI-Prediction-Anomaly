"""6S2P battery project: deterministic data cleaning before model training.
Place this script in PythonProject30 and run it in PyCharm.
The two CSV files are read from their individual logs subfolders.
Optional: python 01_preprocessing.py --input-dir PROJECT_ROOT --output-dir PATH
Dependencies: pandas, numpy. Original files are never overwritten.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
FILES = {
    1: Path('logs') / '6S2P_discharge_test_20261130_085700_770131' / '1st_integrated_6S2P.csv',
    2: Path('logs') / '6S2P_discharge_test_20261130_133556_458244' / '2nd_integrated_6S2P.csv',
}
V_COLS = [f'Group_{i:02d}_V' for i in range(1, 7)]
T_COLS = [f'IR_ID{i:02d}_max_C' for i in range(1, 13)]
BMS_COLS = ['Total_V', 'Current_A'] + V_COLS
DROP_COLS = ['SOC_%', 'BMS_Max_T_C', 'BMS_Min_T_C', 'BMS_NTC_Received_At']
SAMPLE_INTERVAL = 3.0
MIN_INTERVAL = 2.0
MAX_INTERVAL = 4.5
PACK_DIFF_LIMIT_V = 0.30  # data quality check, not battery protection limit


def process_cycle(path, cycle):
    df = pd.read_csv(path, encoding='utf-8-sig')
    raw_count = len(df)
    required = ['Timestamp', 'Mode', 'Image_File', 'BIN_File',
                'BMS_OK', 'ROI_OK', 'BMS_Group_Count', 'ROI_Count'] + BMS_COLS + T_COLS
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'{path.name}: missing columns: {sorted(missing)}')

    # 1. Preserve original row identity, sort, and check timestamps.
    df['Raw_Row'] = np.arange(len(df))  # zero-based original CSV data row
    df['Cycle_ID'] = cycle
    df['Source_File'] = path.name
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    if df['Timestamp'].isna().any():
        raise ValueError(f'{path.name}: invalid timestamp(s); inspect original CSV')
    df = df.sort_values('Timestamp', kind='stable').reset_index(drop=True)
    duplicate = df['Timestamp'].duplicated(keep=False)
    # Conflicting duplicate timestamps are flagged, not silently averaged.
    df['Duplicate_Timestamp'] = duplicate
    df['Delta_Time_s'] = df['Timestamp'].diff().dt.total_seconds()

    # 2. Drop unreliable SOC and NTC channels; keep acquisition metadata.
    df = df.drop(columns=DROP_COLS, errors='ignore')
    for col in BMS_COLS + T_COLS:
        df[col] = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan)

    # 3. Quality flags: use only the required BMS and ROI channels.
    bms_received = (df[BMS_COLS].notna().all(axis=1)
                    & df['BMS_Group_Count'].eq(6))
    roi_received = (df[T_COLS].notna().all(axis=1)
                    & df['ROI_Count'].eq(12) & df['ROI_OK'].eq(1))
    df['Group_Sum_V'] = df[V_COLS].sum(axis=1, min_count=6)
    df['Pack_Sum_Error_V'] = (df['Total_V'] - df['Group_Sum_V']).abs()
    # Only the first received row after a missing interval or startup is
    # screened for the exact initialization signature observed in this project.
    first_after_gap = bms_received & ~bms_received.shift(1, fill_value=False)
    init_pattern = (df[V_COLS].eq(3.0).all(axis=1)
                    & df['Total_V'].eq(18.0) & df['Current_A'].eq(0.0))
    startup_suspect = first_after_gap & init_pattern
    pack_mismatch = bms_received & df['Pack_Sum_Error_V'].gt(PACK_DIFF_LIMIT_V)
    # Check for clearly invalid zero/negative voltage values, not safety limits.
    voltage_invalid = bms_received & (df[V_COLS].le(0).any(axis=1) | df['Total_V'].le(0))
    df['BMS_Valid'] = (bms_received & ~startup_suspect & ~pack_mismatch & ~voltage_invalid)
    df['ROI_Valid'] = roi_received
    df['Fusion_Valid'] = df['BMS_Valid'] & df['ROI_Valid'] & ~duplicate
    df['IR_Only_Valid'] = df['ROI_Valid'] & ~duplicate
    reasons = pd.Series('', index=df.index, dtype='object')
    for mask, label in [(~bms_received, 'BMS_missing'), (~roi_received, 'ROI_missing'),
                        (startup_suspect, 'BMS_startup_suspect'),
                        (pack_mismatch, 'pack_voltage_mismatch'),
                        (voltage_invalid, 'invalid_voltage'), (duplicate, 'duplicate_timestamp')]:
        reasons.loc[mask] = reasons.loc[mask].map(lambda s: s + ';' if s else '') + label
    df['Exclusion_Reason'] = reasons

    # 4. Segment IDs BEFORE filtering. No window may cross a missing row,
    # a time gap, or a cycle boundary. IR-only segments are kept separately.
    time_break = ~df['Delta_Time_s'].between(MIN_INTERVAL, MAX_INTERVAL)
    for valid_col, seg_col, prefix in [('Fusion_Valid', 'Segment_ID', 'F'),
                                       ('IR_Only_Valid', 'IR_Segment_ID', 'IR')]:
        valid = df[valid_col]
        starts = valid & (time_break | ~valid.shift(1, fill_value=False))
        numbers = starts.cumsum()
        df[seg_col] = [f'C{cycle:02d}_{prefix}{n:03d}' if ok else ''
                       for n, ok in zip(numbers, valid)]

    # 5. Deterministic same-timestamp features (no future data used).
    for i in range(1, 7):
        df[f'Pair_{i:02d}_Delta_T_C'] = df[T_COLS[2*i-2]] - df[T_COLS[2*i-1]]
    df['Current_Squared_A2'] = df['Current_A'].where(df['BMS_Valid']) ** 2
    df['Max_V'] = df[V_COLS].max(axis=1, skipna=False).where(df['BMS_Valid'])
    df['Min_V'] = df[V_COLS].min(axis=1, skipna=False).where(df['BMS_Valid'])
    df['Diff_mV'] = ((df['Max_V'] - df['Min_V']) * 1000).round(3)

    summary = {'Cycle_ID': cycle, 'Raw_Rows': raw_count,
               'BMS_Missing_Rows': int((~bms_received).sum()),
               'BMS_Startup_Suspect_Rows': int(startup_suspect.sum()),
               'Pack_Mismatch_Rows': int(pack_mismatch.sum()),
               'Invalid_Voltage_Rows': int(voltage_invalid.sum()),
               'ROI_Missing_Rows': int((~roi_received).sum()),
               'Duplicate_Timestamp_Rows': int(duplicate.sum()),
               'Fusion_Valid_Rows': int(df['Fusion_Valid'].sum()),
               'Excluded_Fusion_Rows': int((~df['Fusion_Valid']).sum()),
               'IR_Only_Valid_Rows': int(df['IR_Only_Valid'].sum()),
               'Fusion_Segments': int(df.loc[df['Fusion_Valid'], 'Segment_ID'].nunique()),
               'Mean_Interval_s': df['Delta_Time_s'].mean(),
               'Max_Interval_s': df['Delta_Time_s'].max()}
    return df, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', type=Path, default=BASE_DIR,
                        help='Project root containing the logs folder (default: script folder)')
    parser.add_argument('--output-dir', type=Path, default=None)
    args = parser.parse_args()
    out = args.output_dir or args.input_dir / 'processed_data'
    # Check both source files before writing any results.
    for relative_path in FILES.values():
        source = args.input_dir / relative_path
        if not source.is_file():
            raise FileNotFoundError(f'CSV not found: {source}\nPlace this script in PythonProject30 or set --input-dir to the project root.')
    out.mkdir(parents=True, exist_ok=True)
    frames, summaries = [], []
    for cycle, name in FILES.items():
        path = args.input_dir / name
        if not path.is_file():
            raise FileNotFoundError(f'CSV not found: {path}')
        print(f'[Input] {path.resolve()}')
        df, summary = process_cycle(path, cycle)
        frames.append(df)
        summaries.append(summary)
        valid = df.loc[df['Fusion_Valid']].copy()
        valid.to_csv(out / f'cycle_{cycle:02d}_clean.csv', index=False, encoding='utf-8-sig')
        print(f"[Cycle {cycle}] raw={len(df):,} / valid={len(valid):,} / excluded={len(df)-len(valid):,}")
        print(valid.groupby('Segment_ID').agg(Rows=('Timestamp', 'size'),
                                               Start=('Timestamp', 'min'),
                                               End=('Timestamp', 'max')).to_string())
    all_data = pd.concat(frames, ignore_index=True)
    fusion = all_data.loc[all_data['Fusion_Valid']].copy()
    excluded = all_data.loc[~all_data['Fusion_Valid']].copy()
    all_data.to_csv(out / 'all_cycles_quality_checked.csv', index=False, encoding='utf-8-sig')
    fusion.to_csv(out / 'fusion_ready.csv', index=False, encoding='utf-8-sig')
    excluded.to_csv(out / 'excluded_fusion_rows.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(summaries).to_csv(out / 'preprocessing_summary.csv', index=False, encoding='utf-8-sig')

    # Verify numerical completeness and segment integrity of the model-ready data.
    assert np.isfinite(fusion[BMS_COLS + T_COLS].to_numpy()).all()
    for _, seg in fusion.groupby(['Cycle_ID', 'Segment_ID']):
        delta = seg['Timestamp'].diff().dt.total_seconds().dropna()
        assert delta.between(MIN_INTERVAL, MAX_INTERVAL).all()
    print('\n=== Preprocessing complete ===')
    print(f'Raw: {len(all_data):,} | Fusion valid: {len(fusion):,} | Excluded: {len(excluded):,}')
    print(f'IR-only valid: {int(all_data["IR_Only_Valid"].sum()):,}')
    print(f'Saved to: {out.resolve()}')
    print('No scaling, interpolation, or model training performed.')


if __name__ == '__main__':
    main()
