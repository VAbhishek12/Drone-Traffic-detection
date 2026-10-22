#!/bin/bash
#SBATCH -A your_account

#SBATCH -p u22                 
#SBATCH -n 8
#SBATCH --gres=gpu:1           
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

echo "SLURM_JOB_ID = $SLURM_JOB_ID"
echo "SLURM_NODELIST = <redacted>
echo "SLURM_JOB_GPUS = $SLURM_JOB_GPUS"

nvidia-smi   


source ~/miniconda3/etc/profile.d/conda.sh
conda activate base

python /data/DRASHTI_HAOBB/YOLO26sRe.py