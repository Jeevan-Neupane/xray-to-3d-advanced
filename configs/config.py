import os
import torch

# Base configuration class
class BaseConfig:
    """Base configuration with common settings"""
    
    # Model type
    MODEL_TYPE = "swinx2s"  # Options: "swinx2s", "transvert"
    
    # Common paths
    PROJECT_ROOT = r"c:\Users\jeevan\OneDrive\Desktop\X_Ray_To_3d_Bone_Reconstruction"
    SAVE_DIR = os.path.join(PROJECT_ROOT, "saved_models")
    
    # Training hyperparameters
    BATCH_SIZE = 1
    NUM_EPOCHS = 20
    LEARNING_RATE = 1e-4
    GRAD_CLIP = 1.0
    PATIENCE = 10
    
    # Loss weights
    BCE_WEIGHT = 0.5
    DICE_WEIGHT = 0.5
    
    # Data split
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.2
    RANDOM_SEED = 42
    
    # Device
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP = torch.cuda.is_available()
    
    # Logging
    USE_WANDB = True
    WANDB_PROJECT = "X-Ray-To-3D"
    
    # Target settings
    TARGET_KEY = "vol"
    BINARY_THRESH = 0.5
    
    @classmethod
    def create_dirs(cls):
        os.makedirs(cls.SAVE_DIR, exist_ok=True)
    
    @classmethod
    def print_config(cls):
        """Print configuration summary"""
        print(f"\n{'='*70}")
        print(f"⚙️  Configuration: {cls.__name__}")
        print(f"{'='*70}")
        print(f"Model Type:      {cls.MODEL_TYPE}")
        print(f"Dataset:         {cls.DATASET_NAME}")
        print(f"Data Root:       {cls.DATA_ROOT}")
        print(f"Save Directory:  {cls.SAVE_DIR}")
        print(f"Image Size:      {cls.IMG_SIZE}")
        print(f"Batch Size:      {cls.BATCH_SIZE}")
        print(f"Epochs:          {cls.NUM_EPOCHS}")
        print(f"Learning Rate:   {cls.LEARNING_RATE}")
        print(f"Device:          {cls.DEVICE.upper()}")
        if torch.cuda.is_available():
            print(f"GPU:             {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory:      {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        print(f"{'='*70}\n")


# ============================================================================
# SwinX2S Configurations
# ============================================================================

class SwinX2S_Femur(BaseConfig):
    """SwinX2S configuration for Femur dataset
    Original: 85×85×85, X-ray: 128×128
    Optimized for fast training with small volumes
    Model: Swin-X2S-Tiny (32.51M params)
    """
    MODEL_TYPE = "swinx2s"
    DATASET_NAME = "femur"
    DATA_ROOT = os.path.join(BaseConfig.PROJECT_ROOT, "datasets", "Total Segmentator", "Femur")
    
    # Swin-X2S-Tiny configuration
    IMG_SIZE = [96, 96, 128]
    BATCH_SIZE = 4
    IN_CHANNELS = 1
    OUT_CHANNELS = 1
    FEATURE_SIZE = 32  # Hidden dimension
    DEPTHS = (2, 2, 6, 2)  # Block numbers
    NUM_HEADS = (1, 2, 4, 8)  # Head numbers
    WINDOW_SIZE = (6, 6)
    NORM_NAME = "batch"
    FUSION_DEPTHS = (2, 2, 2, 2, 2, 2)
    SPATIAL_DIMS = 3


class SwinX2S_Hip(BaseConfig):
    """SwinX2S configuration for Hip dataset
    Original: 191-192³, X-ray: 288×288
    Balanced configuration for medium-sized volumes
    Model: Swin-X2S-Small (129.97M params)
    """
    MODEL_TYPE = "swinx2s"
    DATASET_NAME = "hip"
    DATA_ROOT = os.path.join(BaseConfig.PROJECT_ROOT, "datasets", "Total Segmentator", "Hip")
    
    # Swin-X2S-Small configuration
    IMG_SIZE = [128, 128, 160]
    BATCH_SIZE = 2
    IN_CHANNELS = 1
    OUT_CHANNELS = 1
    FEATURE_SIZE = 64  # Hidden dimension
    DEPTHS = (2, 2, 6, 2)  # Block numbers
    NUM_HEADS = (2, 4, 8, 16)  # Head numbers
    WINDOW_SIZE = (8, 8)
    NORM_NAME = "batch"
    FUSION_DEPTHS = (2, 2, 2, 2, 2, 2)
    SPATIAL_DIMS = 3


class SwinX2S_Rib(BaseConfig):
    """SwinX2S configuration for Rib dataset
    Original: 213×213×213, X-ray: 320×320
    Higher resolution for detailed rib structures
    Model: Swin-X2S-Base (313.68M params)
    """
    MODEL_TYPE = "swinx2s"
    DATASET_NAME = "rib"
    DATA_ROOT = os.path.join(BaseConfig.PROJECT_ROOT, "datasets", "Total Segmentator", "Rib")
    
    # Swin-X2S-Base configuration
    IMG_SIZE = [128, 128, 160]
    BATCH_SIZE = 1  # Large model needs smaller batch
    IN_CHANNELS = 1
    OUT_CHANNELS = 1
    FEATURE_SIZE = 96  # Hidden dimension
    DEPTHS = (2, 2, 18, 2)  # Block numbers
    NUM_HEADS = (3, 6, 12, 24)  # Head numbers
    WINDOW_SIZE = (8, 8)
    NORM_NAME = "batch"
    FUSION_DEPTHS = (2, 2, 2, 2, 2, 2)
    SPATIAL_DIMS = 3


class SwinX2S_Verse19(BaseConfig):
    """SwinX2S configuration for Verse19 dataset
    Original: 96×96×31-48 (variable, anisotropic), X-ray: 96×96
    Largest dataset (1168 patients) with variable dimensions
    """
    MODEL_TYPE = "swinx2s"
    DATASET_NAME = "verse19"
    DATA_ROOT = os.path.join(BaseConfig.PROJECT_ROOT, "datasets", "Verse", "verse19")
    
    # Optimized for variable small volumes
    IMG_SIZE = [64, 96, 96]  # Adjusted for typical vertebra size
    BATCH_SIZE = 2
    IN_CHANNELS = 1
    OUT_CHANNELS = 1
    FEATURE_SIZE = 48
    DEPTHS = (2, 2, 2, 2)
    NUM_HEADS = (2, 4, 6, 8)
    WINDOW_SIZE = (6, 6)  # Smaller window for 96×96
    NORM_NAME = "batch"
    FUSION_DEPTHS = (2, 2, 2, 2, 2, 2)
    SPATIAL_DIMS = 3


class SwinX2S_Verse20(BaseConfig):
    """SwinX2S configuration for Verse20 dataset
    Original: 104-147³ (variable, anisotropic), X-ray: 96×96
    Small validation dataset (133 patients)
    """
    MODEL_TYPE = "swinx2s"
    DATASET_NAME = "verse20"
    DATA_ROOT = os.path.join(BaseConfig.PROJECT_ROOT, "datasets", "Verse", "verse20")
    
    # Similar to Verse19 for consistency
    IMG_SIZE = [64, 96, 96]  # Match Verse19
    BATCH_SIZE = 2
    IN_CHANNELS = 1
    OUT_CHANNELS = 1
    FEATURE_SIZE = 48
    DEPTHS = (2, 2, 2, 2)
    NUM_HEADS = (2, 4, 6, 8)
    WINDOW_SIZE = (6, 6)  # Smaller window for 96×96
    NORM_NAME = "batch"
    FUSION_DEPTHS = (2, 2, 2, 2, 2, 2)
    SPATIAL_DIMS = 3


class SwinX2S_CTPelvic(BaseConfig):
    """SwinX2S configuration for CTPelvic dataset
    Original: 294-546³ (highly variable), X-ray: 288×288
    Largest volumes - requires memory optimization
    """
    MODEL_TYPE = "swinx2s"
    DATASET_NAME = "ctpelvic"
    DATA_ROOT = os.path.join(BaseConfig.PROJECT_ROOT, "datasets", "ctpelvik")
    
    # Reduced size for memory efficiency
    IMG_SIZE = [48, 96, 96]  # Smaller to handle large originals
    BATCH_SIZE = 1  # Must use batch size 1
    IN_CHANNELS = 1
    OUT_CHANNELS = 1
    FEATURE_SIZE = 32  # Reduced capacity
    DEPTHS = (2, 2, 2, 2)
    NUM_HEADS = (2, 4, 6, 8)
    WINDOW_SIZE = (6, 6)  # Smaller window
    NORM_NAME = "batch"
    FUSION_DEPTHS = (2, 2, 2, 2, 2, 2)
    SPATIAL_DIMS = 3


# ============================================================================
# TransVert Configurations
# ============================================================================

class TransVert_Femur(BaseConfig):
    """TransVert configuration for Femur dataset
    Original: 85×85×85, X-ray: 128×128
    """
    MODEL_TYPE = "transvert"
    DATASET_NAME = "femur"
    DATA_ROOT = os.path.join(BaseConfig.PROJECT_ROOT, "datasets", "Total Segmentator", "Femur")
    
    IMG_SIZE = [128, 128]  # Match original X-ray size
    BATCH_SIZE = 4  # Can handle more
    IN_CHANNELS = 1
    OUT_CHANNELS = 1
    MID_CHANNELS = 32
    INTERMEDIATE_DEPTH = 16


class TransVert_Hip(BaseConfig):
    """TransVert configuration for Hip dataset
    Original: 191-192³, X-ray: 288×288
    """
    MODEL_TYPE = "transvert"
    DATASET_NAME = "hip"
    DATA_ROOT = os.path.join(BaseConfig.PROJECT_ROOT, "datasets", "Total Segmentator", "Hip")
    
    IMG_SIZE = [288, 288]  # Match original X-ray size
    BATCH_SIZE = 2
    IN_CHANNELS = 1
    OUT_CHANNELS = 1
    MID_CHANNELS = 32
    INTERMEDIATE_DEPTH = 24  # Larger for 192³ volumes


class TransVert_Rib(BaseConfig):
    """TransVert configuration for Rib dataset
    Original: 213×213×213, X-ray: 320×320
    """
    MODEL_TYPE = "transvert"
    DATASET_NAME = "rib"
    DATA_ROOT = os.path.join(BaseConfig.PROJECT_ROOT, "datasets", "Total Segmentator", "Rib")
    
    IMG_SIZE = [320, 320]  # Match original X-ray size
    BATCH_SIZE = 2
    IN_CHANNELS = 1
    OUT_CHANNELS = 1
    MID_CHANNELS = 48  # Increased capacity
    INTERMEDIATE_DEPTH = 27  # Larger for 213³ volumes


class TransVert_Verse19(BaseConfig):
    """TransVert configuration for Verse19 dataset
    Original: 96×96×31-48, X-ray: 96×96
    """
    MODEL_TYPE = "transvert"
    DATASET_NAME = "verse19"
    DATA_ROOT = os.path.join(BaseConfig.PROJECT_ROOT, "datasets", "Verse", "verse19")
    
    IMG_SIZE = [96, 96]  # Match original X-ray size
    BATCH_SIZE = 4  # Small images, can batch more
    IN_CHANNELS = 1
    OUT_CHANNELS = 1
    MID_CHANNELS = 32
    INTERMEDIATE_DEPTH = 12  # Smaller for vertebrae


class TransVert_Verse20(BaseConfig):
    """TransVert configuration for Verse20 dataset
    Original: 104-147³, X-ray: 96×96
    """
    MODEL_TYPE = "transvert"
    DATASET_NAME = "verse20"
    DATA_ROOT = os.path.join(BaseConfig.PROJECT_ROOT, "datasets", "Verse", "verse20")
    
    IMG_SIZE = [96, 96]  # Match original X-ray size
    BATCH_SIZE = 4
    IN_CHANNELS = 1
    OUT_CHANNELS = 1
    MID_CHANNELS = 32
    INTERMEDIATE_DEPTH = 16  # Slightly larger than Verse19


class TransVert_CTPelvic(BaseConfig):
    """TransVert configuration for CTPelvic dataset
    Original: 294-546³, X-ray: 288×288
    """
    MODEL_TYPE = "transvert"
    DATASET_NAME = "ctpelvic"
    DATA_ROOT = os.path.join(BaseConfig.PROJECT_ROOT, "datasets", "ctpelvik")
    
    IMG_SIZE = [288, 288]  # Match original X-ray size
    BATCH_SIZE = 1  # Large volumes
    IN_CHANNELS = 1
    OUT_CHANNELS = 1
    MID_CHANNELS = 24  # Reduced for memory
    INTERMEDIATE_DEPTH = 32  # Large for big volumes


# ============================================================================
# Config Registry
# ============================================================================

CONFIG_REGISTRY = {
    # SwinX2S configs
    "swinx2s_femur": SwinX2S_Femur,
    "swinx2s_hip": SwinX2S_Hip,
    "swinx2s_rib": SwinX2S_Rib,
    "swinx2s_verse19": SwinX2S_Verse19,
    "swinx2s_verse20": SwinX2S_Verse20,
    "swinx2s_ctpelvic": SwinX2S_CTPelvic,
    
    # TransVert configs
    "transvert_femur": TransVert_Femur,
    "transvert_hip": TransVert_Hip,
    "transvert_rib": TransVert_Rib,
    "transvert_verse19": TransVert_Verse19,
    "transvert_verse20": TransVert_Verse20,
    "transvert_ctpelvic": TransVert_CTPelvic,
}


def get_config(config_name: str):
    """Get configuration by name"""
    if config_name not in CONFIG_REGISTRY:
        available = ", ".join(CONFIG_REGISTRY.keys())
        raise ValueError(f"Config '{config_name}' not found. Available: {available}")
    return CONFIG_REGISTRY[config_name]


def list_configs():
    """List all available configurations"""
    print("\n" + "="*70)
    print("📋 Available Configurations")
    print("="*70)
    
    print("\n🔹 SwinX2S Configs:")
    for name in CONFIG_REGISTRY:
        if name.startswith("swinx2s"):
            print(f"  - {name}")
    
    print("\n🔹 TransVert Configs:")
    for name in CONFIG_REGISTRY:
        if name.startswith("transvert"):
            print(f"  - {name}")
    
    print("\n" + "="*70)
    print("Usage: python train.py --config <config_name>")
    print("="*70 + "\n")