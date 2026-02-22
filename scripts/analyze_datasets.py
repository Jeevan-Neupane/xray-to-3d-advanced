"""
Analyze all datasets and show X-ray sizes, CT shapes, and voxel spacing
"""
import os
from PIL import Image
import nibabel as nib

# Dataset paths
DATASETS = {
    "Femur": r"c:\Users\jeevan\OneDrive\Desktop\X_Ray_To_3d_Bone_Reconstruction\datasets\Total Segmentator\Femur",
    "Hip": r"c:\Users\jeevan\OneDrive\Desktop\X_Ray_To_3d_Bone_Reconstruction\datasets\Total Segmentator\Hip",
    "Rib": r"c:\Users\jeevan\OneDrive\Desktop\X_Ray_To_3d_Bone_Reconstruction\datasets\Total Segmentator\Rib",
    "Verse19": r"c:\Users\jeevan\OneDrive\Desktop\X_Ray_To_3d_Bone_Reconstruction\datasets\Verse\verse19",
    "Verse20": r"c:\Users\jeevan\OneDrive\Desktop\X_Ray_To_3d_Bone_Reconstruction\datasets\Verse\verse20",
    "CTPelvic": r"c:\Users\jeevan\OneDrive\Desktop\X_Ray_To_3d_Bone_Reconstruction\datasets\ctpelvik",
}

def analyze_dataset(root_path, dataset_name):
    """Analyze a single dataset"""
    
    if not os.path.exists(root_path):
        print(f"  ⚠️  Dataset not found: {root_path}")
        return None
    
    unique_img_sizes = set()
    unique_ct_shapes = set()
    unique_voxel_spacing = set()
    
    patient_count = 0
    xray_count = 0
    ct_count = 0
    
    # Check all splits
    for split in ['train', 'val', 'test']:
        split_path = os.path.join(root_path, split)
        if not os.path.exists(split_path):
            split_path = root_path  # Try root directly
        
        if not os.path.exists(split_path):
            continue
        
        # Get patient directories
        try:
            patients = [d for d in os.listdir(split_path) 
                       if d.startswith('p_') and os.path.isdir(os.path.join(split_path, d))]
        except:
            continue
        
        for patient in patients:
            patient_path = os.path.join(split_path, patient)
            patient_count += 1
            
            # X-ray images
            xray_path = os.path.join(patient_path, "x-ray")
            if os.path.exists(xray_path):
                for img_name in os.listdir(xray_path):
                    if img_name.endswith('.png') or img_name.endswith('.jpg'):
                        img_path = os.path.join(xray_path, img_name)
                        try:
                            with Image.open(img_path) as img:
                                unique_img_sizes.add(img.size)
                                xray_count += 1
                        except:
                            pass
            
            # CT scans
            ct_path = os.path.join(patient_path, "ct-scan")
            if os.path.exists(ct_path):
                for file in os.listdir(ct_path):
                    if file.endswith(".nii") or file.endswith(".nii.gz"):
                        try:
                            nii = nib.load(os.path.join(ct_path, file))
                            unique_ct_shapes.add(nii.shape)
                            unique_voxel_spacing.add(tuple(nii.header.get_zooms()))
                            ct_count += 1
                        except:
                            pass
    
    return {
        'name': dataset_name,
        'patients': patient_count,
        'xrays': xray_count,
        'cts': ct_count,
        'img_sizes': sorted(unique_img_sizes),
        'ct_shapes': sorted(unique_ct_shapes),
        'voxel_spacing': sorted(unique_voxel_spacing)
    }

def main():
    print("="*80)
    print("Dataset Analysis - X-Ray to 3D Bone Reconstruction")
    print("="*80)
    
    all_results = []
    
    for dataset_name, dataset_path in DATASETS.items():
        print(f"\n📊 Analyzing {dataset_name}...")
        result = analyze_dataset(dataset_path, dataset_name)
        
        if result and result['patients'] > 0:
            all_results.append(result)
            print(f"  ✓ Found {result['patients']} patients, {result['xrays']} X-rays, {result['cts']} CT scans")
        else:
            print(f"  ⚠️  No data found")
    
    # Print detailed results
    print("\n" + "="*80)
    print("DETAILED RESULTS")
    print("="*80)
    
    for result in all_results:
        print(f"\n{'─'*80}")
        print(f"📁 {result['name']}")
        print(f"{'─'*80}")
        print(f"Patients: {result['patients']}")
        print(f"X-rays:   {result['xrays']}")
        print(f"CT scans: {result['cts']}")
        
        print(f"\n  X-ray Image Sizes (W×H):")
        if result['img_sizes']:
            for size in result['img_sizes']:
                print(f"    {size[0]} × {size[1]}")
        else:
            print("    None found")
        
        print(f"\n  CT Volume Shapes (D×H×W):")
        if result['ct_shapes']:
            for shape in result['ct_shapes']:
                print(f"    {shape[0]} × {shape[1]} × {shape[2]}")
        else:
            print("    None found")
        
        print(f"\n  Voxel Spacing (mm):")
        if result['voxel_spacing']:
            for spacing in result['voxel_spacing']:
                print(f"    {spacing[0]:.3f} × {spacing[1]:.3f} × {spacing[2]:.3f}")
        else:
            print("    None found")
    
    # Summary table
    print("\n" + "="*80)
    print("SUMMARY TABLE")
    print("="*80)
    print(f"{'Dataset':<15} {'Patients':<10} {'X-rays':<10} {'CT Scans':<10}")
    print("─"*80)
    
    total_patients = 0
    total_xrays = 0
    total_cts = 0
    
    for result in all_results:
        print(f"{result['name']:<15} {result['patients']:<10} {result['xrays']:<10} {result['cts']:<10}")
        total_patients += result['patients']
        total_xrays += result['xrays']
        total_cts += result['cts']
    
    print("─"*80)
    print(f"{'TOTAL':<15} {total_patients:<10} {total_xrays:<10} {total_cts:<10}")
    print("="*80)

if __name__ == "__main__":
    main()
