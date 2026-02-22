import os
import torch
import torch.optim as optim
from torch.utils.data import random_split, DataLoader
import wandb

from configs.args_parser import parse_args, apply_args_to_config
from configs.config import get_config

# Import training jobs if running in batch mode
try:
    from training_jobs import TRAINING_JOBS
    BATCH_MODE_AVAILABLE = True
except ImportError:
    BATCH_MODE_AVAILABLE = False
from utils.dataset import BoneDataset, collate_bone
from utils.losses import DiceBCELoss
from utils.trainer import train_one_epoch, validate_one_epoch
from utils.checkpoint import save_checkpoint
from models.swinx2s import SwinX2S
from models.transvert_model import TransVert


def create_model(config, device):
    """Create model based on config."""
    if config.MODEL_TYPE == 'swinx2s':
        print(f"🏗️  Creating SwinX2S model...")
        model = SwinX2S(
            img_size=config.IMG_SIZE,
            in_channels=config.IN_CHANNELS,
            out_channels=config.OUT_CHANNELS,
            feature_size=config.FEATURE_SIZE,
            depths=config.DEPTHS,
            num_heads=config.NUM_HEADS,
            window_size=config.WINDOW_SIZE,
            norm_name=config.NORM_NAME,
            fusion_depths=config.FUSION_DEPTHS,
            spatial_dims=config.SPATIAL_DIMS,
        ).to(device)
        
    elif config.MODEL_TYPE == 'transvert':
        print(f"🏗️  Creating TransVert model...")
        model = TransVert(
            in_channels=config.IN_CHANNELS,
            mid_channels=config.MID_CHANNELS,
            out_channels=config.OUT_CHANNELS,
            intermediate_depth=config.INTERMEDIATE_DEPTH,
        ).to(device)
        
    else:
        raise ValueError(f"Unknown model type: {config.MODEL_TYPE}")
    
    return model


def train_single_config(config_name, epochs=None):
    """Train a single configuration"""
    # Get config
    config_class = get_config(config_name)
    
    # Override epochs if provided
    if epochs is not None:
        config_class.NUM_EPOCHS = epochs
    
    config = config_class
    
    # Setup device
    device = torch.device(config.DEVICE)
    use_amp = config.USE_AMP
    
    # Print configuration
    config.print_config()
    
    # Create directories
    config.create_dirs()
    os.makedirs(config.SAVE_DIR, exist_ok=True)
    
    # Check if data directory exists
    if not os.path.exists(config.DATA_ROOT):
        print(f"❌ Error: Data directory '{config.DATA_ROOT}' does not exist!")
        print(f"   Please check your dataset path")
        return False
    
    # Dataset
    try:
        # Handle different IMG_SIZE formats for different models
        if config.MODEL_TYPE == 'swinx2s':
            img_size_2d = config.IMG_SIZE[1:]
            img_size_3d = tuple(config.IMG_SIZE)
        else:  # transvert
            img_size_2d = tuple(config.IMG_SIZE)
            img_size_3d = (config.INTERMEDIATE_DEPTH * 4, config.IMG_SIZE[0], config.IMG_SIZE[1])
        
        dataset = BoneDataset(
            root_dir=config.DATA_ROOT,
            img_size_2d=img_size_2d,
            img_size_3d=img_size_3d,
            return_volume=True
        )
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        print(f"   Please check your data directory: {config.DATA_ROOT}")
        return
    
    if len(dataset) == 0:
        print(f"❌ Error: Dataset is empty!")
        print(f"   Please check your data directory: {config.DATA_ROOT}")
        return False
    
    # Split
    total_size = len(dataset)
    train_size = int(config.TRAIN_RATIO * total_size)
    val_size = int(config.VAL_RATIO * total_size)
    test_size = total_size - train_size - val_size
    
    if train_size == 0 or val_size == 0:
        print(f"❌ Error: Train or validation set is empty!")
        print(f"   Total samples: {total_size}")
        print(f"   Try adjusting train/val ratio or add more data")
        return False
    
    print(f"📊 Dataset Split:")
    print(f"   Total:  {total_size}")
    print(f"   Train:  {train_size} ({config.TRAIN_RATIO*100:.0f}%)")
    print(f"   Val:    {val_size} ({config.VAL_RATIO*100:.0f}%)")
    print(f"   Test:   {test_size}\n")
    
    generator = torch.Generator().manual_seed(config.RANDOM_SEED)
    train_set, val_set, test_set = random_split(
        dataset, [train_size, val_size, test_size], generator=generator
    )
    
    # Loaders
    train_loader = DataLoader(
        train_set, batch_size=config.BATCH_SIZE, shuffle=True,
        num_workers=2, pin_memory=(device.type=='cuda'), 
        collate_fn=collate_bone
    )
    val_loader = DataLoader(
        val_set, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=(device.type=='cuda'), 
        collate_fn=collate_bone
    )
    
    # Create model
    model = create_model(config, device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"🔧 Model: {num_params:,} parameters ({num_params/1e6:.2f}M)\n")
    
    # Loss & Optimizer
    criterion = DiceBCELoss(
        bce_weight=config.BCE_WEIGHT,
        dice_weight=config.DICE_WEIGHT
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    
    # Wandb
    if config.USE_WANDB:
        # Create descriptive run name: dataset/model/size/epochs/lr/bs
        model_size = getattr(config, 'MODEL_SIZE', 'small').upper()
        lr_str = f"{config.LEARNING_RATE:.0e}".replace('e-0', 'e-')  # Format: 1e-4
        
        if config.MODEL_TYPE == 'swinx2s':
            run_name = f"{config.DATASET_NAME}/SwinX2S-{model_size}/ep{config.NUM_EPOCHS}_lr{lr_str}_bs{config.BATCH_SIZE}"
        else:
            run_name = f"{config.DATASET_NAME}/TransVert/ep{config.NUM_EPOCHS}_lr{lr_str}_bs{config.BATCH_SIZE}"
        
        wandb.init(
            project="xray-to-3d-bone",  # Single project for all runs
            name=run_name,
            config={
                'model': config.MODEL_TYPE,
                'model_size': model_size,
                'dataset': config.DATASET_NAME,
                'batch_size': config.BATCH_SIZE,
                'epochs': config.NUM_EPOCHS,
                'learning_rate': config.LEARNING_RATE,
                'train_ratio': config.TRAIN_RATIO,
                'val_ratio': config.VAL_RATIO,
                'device': device.type,
                'use_amp': use_amp,
            },
            tags=[config.DATASET_NAME, config.MODEL_TYPE, model_size]
        )
    
    # Training loop
    best_val_loss = float("inf")
    early_stop_counter = 0
    
    print("🚀 Starting training...\n")
    
    for epoch in range(config.NUM_EPOCHS):
        # Train
        avg_train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, 
            device, config, epoch, config.NUM_EPOCHS, config.USE_WANDB
        )
        
        # Validate
        avg_val_loss, avg_val_dice = validate_one_epoch(
            model, val_loader, criterion, device, config, 
            epoch, config.NUM_EPOCHS, config.USE_WANDB
        )
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss)
        
        # Save checkpoint
        is_best = avg_val_loss < best_val_loss
        if is_best:
            best_val_loss = avg_val_loss
            early_stop_counter = 0
            save_path = os.path.join(config.SAVE_DIR, f"{config.MODEL_TYPE}_{config.DATASET_NAME}_best.pth")
            save_checkpoint(model, optimizer, scheduler, epoch+1, avg_val_loss, 
                          save_path, is_best=True)
        else:
            early_stop_counter += 1
        
        # Logging
        cur_lr = optimizer.param_groups[0]["lr"]
        if config.USE_WANDB:
            wandb.log({
                "epoch": epoch + 1,
                "train/loss": avg_train_loss,
                "val/loss": avg_val_loss,
                "val/dice": avg_val_dice,
                "learning_rate": cur_lr
            })
        
        print(f"[Epoch {epoch+1}/{config.NUM_EPOCHS}] "
              f"Train: {avg_train_loss:.4f} | "
              f"Val: {avg_val_loss:.4f} | "
              f"Dice: {avg_val_dice:.4f} | "
              f"LR: {cur_lr:.2e}")
        
        # Early stopping
        if early_stop_counter >= config.PATIENCE:
            print(f"\n⏹️ Early stopping at epoch {epoch+1}")
            break
    
    if config.USE_WANDB:
        wandb.finish()
    
    print("\n✅ Training complete!")
    print(f"💾 Best model saved to: {os.path.join(config.SAVE_DIR, f'{config.MODEL_TYPE}_{config.DATASET_NAME}_best.pth')}\n")
    return True


def batch_train():
    """Train multiple configurations in batch"""
    from datetime import datetime
    
    print("="*80)
    print("🎯 Batch Training Mode")
    print("="*80)
    print(f"\nTotal jobs: {len(TRAINING_JOBS)}")
    print("\nJobs to run:")
    for i, (config, epochs, desc) in enumerate(TRAINING_JOBS, 1):
        print(f"  {i}. {desc} ({config}, {epochs} epochs)")
    
    print("\n" + "="*80)
    response = input("\nProceed with all training jobs? (yes/no): ").strip().lower()
    
    if response != 'yes':
        print("\n❌ Cancelled")
        return
    
    # Track results
    results = []
    start_time = datetime.now()
    
    # Run all jobs
    for i, (config_name, epochs, desc) in enumerate(TRAINING_JOBS, 1):
        print(f"\n\n{'#'*80}")
        print(f"# Job {i}/{len(TRAINING_JOBS)}: {desc}")
        print(f"{'#'*80}\n")
        
        success = train_single_config(config_name, epochs)
        results.append((desc, success))
        
        if not success:
            print("\n⚠️  Job failed. Continue with next job? (yes/no): ", end="")
            response = input().strip().lower()
            if response != 'yes':
                print("\n⏹️  Stopping batch training")
                break
    
    # Print summary
    end_time = datetime.now()
    duration = end_time - start_time
    
    print("\n\n" + "="*80)
    print("📊 BATCH TRAINING SUMMARY")
    print("="*80)
    print(f"Start time:  {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"End time:    {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Duration:    {duration}")
    print(f"\nResults:")
    
    success_count = 0
    for desc, success in results:
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"  {status}: {desc}")
        if success:
            success_count += 1
    
    print(f"\nTotal: {success_count}/{len(results)} jobs completed successfully")
    print("="*80 + "\n")


def main():
    """Main entry point - supports both single and batch training"""
    import sys
    
    # Check if batch mode requested
    if '--batch' in sys.argv or (len(sys.argv) == 1 and BATCH_MODE_AVAILABLE):
        if not BATCH_MODE_AVAILABLE:
            print("❌ Error: training_jobs.py not found!")
            print("   Create training_jobs.py with TRAINING_JOBS list for batch mode")
            print("   Or use: python train.py --config <config_name>")
            return
        batch_train()
    else:
        # Single training mode
        args = parse_args()
        config_class = get_config(args.config)
        config = apply_args_to_config(config_class, args)
        train_single_config(args.config, config.NUM_EPOCHS)


if __name__ == "__main__":
    main()