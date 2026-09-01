import os
import shutil

meta_dir = os.path.dirname(os.path.abspath(__file__))

# List all .csv files (excluding those already ending with _qwen2.csv)
all_csv_files = [f for f in os.listdir(meta_dir) if f.endswith('.csv') and not f.endswith('_qwen2.csv')]

print(f"Found {len(all_csv_files)} CSV files to create _qwen2 versions for:")

for csv_file in sorted(all_csv_files):
    illusion_name = csv_file.replace('.csv', '')
    qwen2_file = f"{illusion_name}_qwen2.csv"
    
    source_path = os.path.join(meta_dir, csv_file)
    target_path = os.path.join(meta_dir, qwen2_file)
    
    # Check if _qwen2 version already exists
    if os.path.exists(target_path):
        print(f"  [SKIP] {qwen2_file} already exists")
    else:
        shutil.copy2(source_path, target_path)
        print(f"  [CREATE] {qwen2_file}")

print("\nDone!")
