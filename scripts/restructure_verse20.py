"""
Restructure Verse20 dataset to match Verse19 format
Moves files into x-ray/ and ct-scan/ subdirectories
"""
import os
import shutil
from pathlib import Path

def restructure_verse20():
    """Restructure verse20 to match verse19 format"""
    
    verse20_root = r"c:\Users\jeevan\OneDrive\Desktop\X_Ray_To_3d_Bone_Reconstruction\datasets\Verse\verse20"
    
    splits = ['train', 'val', 'test']
    
    total_processed = 0
    
    for split in splits:
        split_dir = os.path.join(verse20_root, split)
        
        if not os.path.exists(split_dir):
            print(f"⚠️  {split}/ not found, skipping...")
            continue
        
        print(f"\n📁 Processing {split}/")
        
        # Get all patient directories
        patient_dirs = sorted([d for d in os.listdir(split_dir) 
                              if d.startswith('p_') and os.path.isdir(os.path.join(split_dir, d))])
        
        for patient_id in patient_dirs:
            patient_path = os.path.join(split_dir, patient_id)
            
            # Check if already restructured
            xray_dir = os.path.join(patient_path, 'x-ray')
            ctscan_dir = os.path.join(patient_path, 'ct-scan')
            
            if os.path.exists(xray_dir) and os.path.exists(ctscan_dir):
                print(f"  ✓ {patient_id} already restructured")
                continue
            
            # Get all files in patient directory
            files = os.listdir(patient_path)
            
            # Separate files by type
            ap_files = [f for f in files if '_ap.png' in f]
            lat_files = [f for f in files if '_lat.png' in f]
            nii_files = [f for f in files if f.endswith('.nii.gz') or f.endswith('.nii')]
            
            if not ap_files or not nii_files:
                print(f"  ⚠️  {patient_id} missing required files (AP or CT)")
                continue
            
            # Create subdirectories
            os.makedirs(xray_dir, exist_ok=True)
            os.makedirs(ctscan_dir, exist_ok=True)
            
            # Helper function to clean filename
            def clean_filename(filename):
                # Extract vertebra number and suffix
                # From: sub-verse815_vert-18_ap.png -> vertebra-18_ap.png
                # From: sub-verse815_vert-18-seg-vert_msk.nii.gz -> vertebra-18_msk.nii.gz
                if 'vert-' in filename:
                    parts = filename.split('vert-')
                    if len(parts) > 1:
                        # Get vertebra number and rest
                        rest = parts[1]
                        if '_' in rest:
                            vert_num = rest.split('_')[0]
                            suffix = '_'.join(rest.split('_')[1:])
                            # Remove -seg-vert from suffix
                            suffix = suffix.replace('-seg-vert', '')
                            return f"vertebra-{vert_num}_{suffix}"
                return filename
            
            # Move and rename AP files
            for f in ap_files:
                src = os.path.join(patient_path, f)
                new_name = clean_filename(f)
                dst = os.path.join(xray_dir, new_name)
                shutil.move(src, dst)
            
            # Move and rename lateral files
            for f in lat_files:
                src = os.path.join(patient_path, f)
                new_name = clean_filename(f)
                dst = os.path.join(xray_dir, new_name)
                shutil.move(src, dst)
            
            # Move and rename CT files
            for f in nii_files:
                src = os.path.join(patient_path, f)
                new_name = clean_filename(f)
                dst = os.path.join(ctscan_dir, new_name)
                shutil.move(src, dst)
            
            print(f"  ✓ {patient_id} restructured")
            total_processed += 1
    
    print(f"\n✅ Done! Restructured {total_processed} patients")
    print(f"\nNew structure:")
    print(f"  verse20/")
    print(f"    train/val/test/")
    print(f"      p_XXXX/")
    print(f"        x-ray/")
    print(f"          *_ap.png")
    print(f"          *_lat.png")
    print(f"        ct-scan/")
    print(f"          *.nii.gz")

if __name__ == "__main__":
    print("="*70)
    print("Verse20 Dataset Restructuring Script")
    print("="*70)
    print("\nThis will reorganize verse20 to match verse19 structure:")
    print("  - Create x-ray/ and ct-scan/ subdirectories")
    print("  - Move PNG files to x-ray/")
    print("  - Move NIfTI files to ct-scan/")
    print("\n⚠️  WARNING: This will modify your dataset structure!")
    
    response = input("\nProceed? (yes/no): ").strip().lower()
    
    if response == 'yes':
        restructure_verse20()
    else:
        print("\n❌ Cancelled")
