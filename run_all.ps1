# E2: Baseline 2 (ResNet-18, ERM, No Aug) - Rất nhanh, chỉ mất khoảng 1.5 - 2 tiếng cho cả 5 epochs
python src/train.py --exp_name E2_resnet18_erm_noaug --arch resnet18 --alg erm --aug none --epochs 5 --batch_size 64 --num_workers 2 --data_dir ./data --output_dir ./outputs

# E3: Ablation Geometric Aug
python src/train.py --exp_name E3_densenet_erm_geo --arch densenet121 --alg erm --aug geo --epochs 5 --batch_size 64 --num_workers 2 --data_dir ./data --output_dir ./outputs

# E4: Ablation Color Jitter Aug
python src/train.py --exp_name E4_densenet_erm_color --arch densenet121 --alg erm --aug color --epochs 5 --batch_size 64 --num_workers 2 --data_dir ./data --output_dir ./outputs

# E5: Full Augmentation (Geo + Color)
python src/train.py --exp_name E5_densenet_erm_full --arch densenet121 --alg erm --aug full --epochs 5 --batch_size 64 --num_workers 2 --data_dir ./data --output_dir ./outputs

# E6: Group DRO + Full Augmentation
python src/train.py --exp_name E6_densenet_groupdro_full --arch densenet121 --alg groupdro --aug full --epochs 5 --batch_size 64 --num_workers 2 --data_dir ./data --output_dir ./outputs