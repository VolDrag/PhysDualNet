# PhysDualNet: Physics-Informed Dual-Stream Network for Underwater Monocular Depth Estimation

This project implements a physics-informed dual-stream network with combined attenuation prior for underwater monocular depth estimation.

## Project Structure

- `USOD10k/` - Dataset directory (download separately - see below)
- `best_model_dual_stream.pth` - Pre-trained model weights
- `usod_dataloader_amp_skeleton.py` - Data loader implementation
- `training_log_dual_stream.csv` - Training logs
- `training_curve.py` - Script for visualizing training curves
- `visualize_results.py` - Results visualization script
- `physics_prior_precompute.py` - Physics prior computation
- `check_log.py` - Log checking utility

## Dataset

This project uses the **USOD10K dataset**. The dataset is NOT included in this repository due to its large size.

### Download Dataset

1. Clone the official dataset repository:
   ```bash
   git clone https://github.com/LinHong-HIT/USOD10K.git
   ```

2. Extract and organize the dataset:
   ```bash
   mv USOD10K/USOD10k USOD10k
   ```

   Your directory structure should look like:
   ```
   PhysDualNet/
   ├── USOD10k/
   │   ├── TR/    (Training data)
   │   ├── VAL/   (Validation data)
   │   └── TE/    (Test data)
   └── ...
   ```

## Requirements

See setup instructions for environment and dependencies.

## Usage

### Training
```bash
python usod_dataloader_amp_skeleton.py
```

### Evaluation
```bash
python check_log.py        # Validate training log
python visualize_results.py # Visualize results
python training_curve.py    # Plot training curves
```

## References

- USOD10K Dataset: https://github.com/LinHong-HIT/USOD10K

## License

[Specify license]
