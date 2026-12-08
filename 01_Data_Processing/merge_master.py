import glob
import pandas as pd

def consolidate_group_dataset():
    # 1. Locate all cleaned activity CSV files in the project directory
    csv_files = glob.glob('Marwa-*.csv') + glob.glob('Harneet_*.csv') + glob.glob('Zainab_*.csv') +glob.glob('Ahmad-*.csv') + glob.glob('Ahmed_*.csv') + glob.glob('*_Cleaned_20s.csv')
    csv_files = list(set(csv_files))
    
    print(f"Located {len(csv_files)} individual activity CSV files for master consolidation:")
    for file_path in sorted(csv_files):
        print(f"  - {file_path}")

    if not csv_files:
        print("Error: No matching CSV files were found in the current directory.")
        return

    # 2. Read and vertically concatenate all datasets
    dataframe_list = []
    for file_path in csv_files:
        temp_df = pd.read_csv(file_path)
        print(f"Processed {file_path}: {temp_df.shape[0]} rows, {temp_df.shape[1]} columns")
        dataframe_list.append(temp_df)
        
    master_df = pd.concat(dataframe_list, ignore_index=True)
    
    # 3. Handle missing sensor values by replacing NaN with 0
    master_df = master_df.fillna(0)
    
    # 4. Export the final master private dataset
    output_filename = 'Final_Group_Private_Dataset.csv'
    master_df.to_csv(output_filename, index=False)
    
    print("\n" + "="*50)
    print(f"Consolidation Complete: {output_filename}")
    print(f"  Total Master Dataset Rows: {master_df.shape[0]}")
    print(f"  Total Master Dataset Features: {master_df.shape[1]}")
    print("="*50)
    
    # Summary of active instance counts per label category
    print("\nActive Activity Label Distribution in Master Dataset:")
    for column_name in master_df.columns:
        if column_name.startswith('label:'):
            active_windows = master_df[column_name].sum()
            if active_windows > 0:
                print(f"  {column_name}: {active_windows} windows")

if __name__ == '__main__':
    consolidate_group_dataset()

