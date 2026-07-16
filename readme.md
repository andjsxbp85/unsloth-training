# Install cuda toolkit
## Karena tidak memiliki /usr/local/cuda dan kemungkinan tidak punya akses root, instal toolkit di dalam environment Conda:
# Menghindari error nvcc compiler not found dan install dependency pending terkait cuda lainya
conda install -c nvidia cuda-toolkit=12.8 -y

## Set CUDA Home ke env conda
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

## Verifikasi
echo "$CUDA_HOME"
which nvcc
nvcc --version

# Install Flash Attention dan dependency nya
python -m pip install -U setuptools wheel packaging ninja psutil
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
## Kalau muncul error incompatible verison untuk dependency tertentu, semisal setuptools, turunkan verison
python -m pip install --force-reinstall setuptools==81.0.0

# Install Flash Attention
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

MAX_JOBS=4 python -m pip install flash-attn --no-build-isolation

## Verifikasi
python - <<'PY'
import torch
import setuptools
import flash_attn

print("Torch           :", torch.__version__)
print("Torch CUDA      :", torch.version.cuda)
print("Setuptools      :", setuptools.__version__)
print("Flash Attention :", flash_attn.__version__)
print("GPU             :", torch.cuda.get_device_name(0))
PY

# Instalasi Flash Linear Attention
pip install -r requirements.txt
## lanjut install causal-conv1d -> tidak dimasukkan ke requirements.txt agar tidak terganggu dengan torch version
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

MAX_JOBS=4 \
python -m pip install causal-conv1d==1.6.2.post1 \
  --no-build-isolation

# Prepare dataset
python scripts/prepare_sr_datasets_from_minio.py

conda activate train-model-env

pip install --upgrade pip
pip install --upgrade --force-reinstall --no-cache-dir -r requirements.txt


wget https://dl.min.io/client/mc/release/linux-amd64/mc -O mc
chmod +x mc

hf auth login
hf auth whoami

export HF_TOKEN=""
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"

# export env persiapan training
source minio.env
./scripts/01_download_dataset_from_minio.sh


# Cek config file dan model base ada
python - <<'PY'
from huggingface_hub import HfApi

repo_id = "aitf-ub-2026/ub-sr-02-qwen3.5-9b-cpt-final"

api = HfApi()
files = api.list_repo_files(repo_id=repo_id)

print("Total files:", len(files))
print("\n".join(files[:200]))

print()
print("config.json ada:", "config.json" in files)
print("tokenizer.json ada:", "tokenizer.json" in files)
print("tokenizer_config.json ada:", "tokenizer_config.json" in files)
PY

# Download model
mkdir -p /home/jovyan/work/anjas/models
hf download aitf-ub-2026/ub-sr-02-qwen3.5-9b-cpt-final \
  --local-dir /home/jovyan/work/anjas/models/ub-sr-02-qwen3.5-9b-cpt-final

# Test model siap ditrain
MODEL_DIR="/home/jovyan/work/anjas/models/ub-sr-02-qwen3.5-9b-cpt-final"

ls -lah "$MODEL_DIR"

test -f "$MODEL_DIR/config.json" && echo "OK config.json ada" || echo "ERROR config.json tidak ada"
test -f "$MODEL_DIR/tokenizer_config.json" && echo "OK tokenizer_config.json ada" || echo "ERROR tokenizer_config.json tidak ada"
test -f "$MODEL_DIR/tokenizer.json" && echo "OK tokenizer.json ada" || echo "ERROR tokenizer.json tidak ada"

find "$MODEL_DIR" -maxdepth 1 -type f | sort

# export env training
```
export WANDB_API_KEY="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"
export WANDB_PROJECT="UB-SR-2026"
export WANDB_ENTITY=""
export WANDB_MODE="online"
export WANDB_WATCH="false"
export WANDB_LOG_MODEL="false"
```

export WANDB_PROJECT="ub-sr-qwen35-sft"
export WANDB_MODE="online"
export WANDB_WATCH="false"
export WANDB_LOG_MODEL="false"

# Untuk a100
nohup python scripts/train_sft_unsloth.py \
  --model_name_or_path models/ub-sr-02-qwen3.5-9b-cpt-final \
  --train_file data/merged/all-sr-sft-train-dataset.jsonl \
  --eval_file data/merged/all-sr-sft-validate-dataset.jsonl \
  --output_dir outputs/ub-sr-02-qwen35-9b-cpt-final-sft-lora \
  --max_seq_length 16384 \
  --num_train_epochs 2 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 2e-4 \
  --lora_r 32 \
  --lora_alpha 64 \
  --logging_steps 5 \
  --save_steps 100 \
  --eval_steps 100 \
  --save_total_limit 3 \
  --wandb_project ub-sr-qwen35-sft \
  --wandb_run_name qwen35-9b-cpt-sft-r32-seq8192 \
  > logs/train_sft.log 2>&1 &

# untuk h200 - flash attention
# learning rate 1e-4
cd "/home/jovyan/work/anjas/Training All/sft_qwen35_sr"
export WANDB_API_KEY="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"
export WANDB_PROJECT="UB-SR-2026"
nohup python scripts/train_sft_unsloth.py \
  --model-path models/ub-sr-02-qwen3.5-9b-cpt-final \
  --train-file data/merged/all-sr-sft-train-dataset.jsonl \
  --valid-file data/merged/all-sr-sft-validate-dataset.jsonl \
  --output-dir outputs/ub-sr-02-qwen35-9b-cpt-final-sft-lora \
  --max-seq-length 16384 \
  --lora-r 32 \
  --lora-alpha 64 \
  --per-device-train-batch-size 4 \
  --per-device-eval-batch-size 4 \
  --gradient-accumulation-steps 4 \
  --learning-rate 1e-4 \
  --epochs 1 \
  --logging-steps 10 \
  --eval-steps 700 \
  --save-steps 700 \
  --save-total-limit 4 \
  --wandb-project all-sr-sft \
  --wandb-run-name all-sr-qwen35-9b-cpt-sft-fa2-r32-seq8192-e1-fast \
  > logs/train_all_sr_qwen35_sft_fa2_r32_seq8192_e1_fast.log 2>&1 &

tail -f logs/train_all_sr_qwen35_sft_fa2_r32_seq8192_e1_fast.log

# Merge Model
python scripts/merge_lora_to_base.py \
  --base_model /home/jovyan/work/anjas/models/ub-sr-02-qwen3.5-9b-cpt-final \
  --lora_adapter outputs/all-sr-qwen35-9b-cpt-sft-fa2-r32-seq4096-e1-fast/checkpoint-1400 \
  --output_dir outputs/all-sr-qwen35-9b-cpt-sft-fa2-r32-seq4096-e1-fast/merged \
  --dtype bfloat16

python merge_lora_qwen_vlm.py \
  --base_model /home/jovyan/work/anjas/models/ub-sr-02-qwen3.5-9b-cpt-final \
  --lora_adapter outputs/all-sr-qwen35-9b-cpt-sft-fa2-r32-seq4096-e1-fast/checkpoint-2100 \
  --output_dir outputs/all-sr-qwen35-9b-cpt-sft-fa2-r32-seq4096-e1-fast/merged-2100 \
  --dtype bfloat16 \
  --device_map auto \
  --attn_implementation sdpa \
  --safe_merge

# Create Repo on HF
hf repo create aitf-ub-2026/ub-sr-all \
  --type model \
  --public

# Upload ke HF
cd "/home/jovyan/work/anjas/Training All/sft_qwen35_sr"

hf upload aitf-ub-2026/ub-sr-all \
  /home/jovyan/work/anjas/models/all-sr-qwen35-9b-cpt-sft-merged-3396/merged-vl \
  . \
  --repo-type model \
  --commit-message "Upload merged checkpoint terakhir"


# Cek proses id yang menyala
ps -ef | grep train_sft_unsloth.py | grep -v grep
# atau
pgrep -af "train_sft_unsloth.py|unsloth|SFTTrainer"
pgrep -af "train_sft_unsloth.py|python.*train_sft"
# kill proses
kill 12345
kill -9 12345

# atau kill semua training proses
pkill -f train_sft_unsloth.py

# cek proses gpu lain
ps -eo pid,ppid,stat,user,cmd | grep -Ei "python|torch|cuda|vllm|unsloth|train|SFTTrainer" | grep -v grep
pkill -f "vllm.entrypoints.openai.api_server"
pkill -f "VLLM::EngineCore"
pkill -f train_sft_unsloth.py