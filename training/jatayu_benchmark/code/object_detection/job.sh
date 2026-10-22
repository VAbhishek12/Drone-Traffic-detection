#!/bin/bash
#SBATCH -A your_account
#SBATCH --qos=medium
#SBATCH -n 12
#SBATCH --gres=gpu:1
#SBATCH --mem-per-cpu=2048
#SBATCH --time=1-00:00:00
#SBATCH --mail-type=END

module load cuda/12.4

echo "Running on host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate base

python /data/Dataset1/yolov8n.py