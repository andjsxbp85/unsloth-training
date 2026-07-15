# Summary Perbaikan Training H200

## Masalah

Training Qwen3.5 9B SFT di H200 awalnya lambat, sekitar 30 jam ETA, walaupun GPU 100% util. Penyebab utamanya:

- Model memakai banyak layer `linear_attention`, bukan hanya full attention.
- `flash-linear-attention` dan `causal-conv1d` belum tersedia, sehingga Unsloth/FLA fallback ke implementasi Torch.
- Setelah FLA aktif, H200/Hopper + Triton 3.6 memerlukan `tilelang` untuk menghindari error kernel backward `chunk_bwd_dqkwg`.

## Paket Yang Diinstall

- `flash-linear-attention==0.5.1`
- `fla-core==0.5.1`
- `causal-conv1d==1.6.2.post1`
- `tilelang==0.1.12`
- Dependency tambahan dari `tilelang`: `apache-tvm-ffi`, `torch-c-dlpack-ext`, `cloudpickle`, `ml-dtypes`, `z3-solver`

Env tetap memakai:

- `torch==2.10.0+cu128`
- `triton==3.6.0`
- CUDA toolkit `12.8`

## Command Perbaikan

Install FLA:

```bash
python -m pip install -U "flash-linear-attention[cuda]"
```

Build dan install `causal-conv1d` memakai env aktif, bukan isolated build env:

```bash
CUDA_HOME=/opt/conda/envs/train-model-env MAX_JOBS=8 \
  python -m pip install -U --no-build-isolation causal-conv1d
```

Install `tilelang` untuk workaround Hopper + Triton:

```bash
python -m pip install -U tilelang
```

Verifikasi import:

```bash
python -c "import fla, causal_conv1d, causal_conv1d_cuda, tilelang, flash_attn; print('kernels ok')"
```

## Catatan Penting

- Jangan upgrade Torch di env ini. Unsloth yang terpasang mensyaratkan `torch<2.11.0`.
- Warning `Skipping import of cpp extensions due to incompatible torch version...` berasal dari `torchao`, bukan penyebab crash FLA.
- Error `Triton >= 3.4.0 on Hopper GPUs produces incorrect results... Please install tilelang` selesai dengan instalasi `tilelang`.

## Hasil

Setelah restart training, ETA turun dari sekitar 30 jam menjadi sekitar 9 jam. Step pertama lebih lama karena compile kernel TileLang, lalu throughput stabil di sekitar 9-10 detik per step.
