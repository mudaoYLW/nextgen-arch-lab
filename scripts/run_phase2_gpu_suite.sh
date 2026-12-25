#!/usr/bin/env bash
# Reproducible Phase 2 (Route A) Multi-Seed GPU Benchmark Suite:
#   Stage 2A: Fair Domain 5 Re-Audit (fixed M0-Full/NoPE, exact per-token M1-GDN, fixed M2-Titans, exact 30% S5)
#   Stage 2B: Official Zoology MQAR (V=8192, shared vocab) + Stateful Key-Overwrite MQAR (V=4096, random filler)
#   Stage 2C: Real English WikiText-103 Causal LM (GPT-2 BPE) PPL + 512..4096 Passkey Retrieval + VRAM/Speed Profile
#
# Usage:
#   bash scripts/run_phase2_gpu_suite.sh [OUT_DIR] [STAGE]
#   STAGE: all | 2a | 2b | 2c (default: all)
set -euo pipefail

OUT_DIR="${1:-results/public_bench}"
STAGE="${2:-all}"
SEEDS="${SEEDS:-42,123,777}"
EXTRA_FLAGS="${EXTRA_FLAGS:-}"
mkdir -p "${OUT_DIR}"

echo "=== Phase 2 GPU Suite | OUT_DIR=${OUT_DIR} | STAGE=${STAGE} | SEEDS=${SEEDS} ==="
python3 -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
python3 -c "from ruleshift.public_bench import has_official_fla; print('Official fla GatedDeltaNet available:', has_official_fla())"

if [[ "${STAGE}" == "all" || "${STAGE}" == "2a" ]]; then
  echo ">>> [Stage 2A-1] Fair Domain 5 Re-Audit (1m, 3 seeds, aux_lm_weight=0.1)..."
  PYTHONPATH=src python3 scripts/run_a10_stream_benchmark.py \
    --scale 1m \
    --models M0-Full,M0-Full-NoPE-Matched,M0-Window,M1-GDN,M2-Titans,A10-Full \
    --steps 3000 --batch-size 32 --seq-len 512 --aux-lm-weight 0.1 \
    --extrap 2048,4096 --seeds "${SEEDS}" ${EXTRA_FLAGS} \
    --out "${OUT_DIR}/domain5_fair_reaudit_1m_3seed.json"

  echo ">>> [Stage 2A-2] Domain 5 A10 Constrained-Eviction Stress Test (epi_bank_size=128 < S3@4096 facts)..."
  PYTHONPATH=src python3 scripts/run_a10_stream_benchmark.py \
    --scale 1m \
    --models A10-Full \
    --steps 3000 --batch-size 32 --seq-len 512 --aux-lm-weight 0.1 \
    --epi-bank-size 128 --extrap 2048,4096 --seeds "${SEEDS}" ${EXTRA_FLAGS} \
    --out "${OUT_DIR}/domain5_a10_evict128_1m_3seed.json"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "2b" ]]; then
  echo ">>> [Stage 2B-1] Official Zoology MQAR (V=8192, shared vocab, Zoology LR sweep + 3 seeds)..."
  PYTHONPATH=src python3 scripts/run_public_mqar.py \
    --mode mqar \
    --models transformer_rope,transformer_nope,transformer_swa,gdn_exact,gdn_fla,gdn_hybrid,tri_memory,tri_memory_wy \
    --d-model 128 --n-layers 4 --n-heads 4 --window-size 64 --chunk-size 32 --epi-bank-size 256 \
    --vocab-size 8192 --seq-len 256 --num-kv-pairs 32 --extrap 512:64,1024:64 \
    --steps 2500 --batch-size 64 --lr-sweep 1e-3,3e-3,1e-2 --sweep-steps 800 \
    --seeds "${SEEDS}" ${EXTRA_FLAGS} \
    --out "${OUT_DIR}/public_mqar_v8192_3seed.json"

  echo ">>> [Stage 2B-2] Stateful Key-Overwrite MQAR (V=4096, random shared-vocab filler, kv=48 > d_h=32, eviction M=32)..."
  PYTHONPATH=src python3 scripts/run_public_mqar.py \
    --mode overwrite \
    --models transformer_rope,transformer_nope,transformer_swa,gdn_exact,gdn_fla,gdn_hybrid,tri_memory,tri_memory_wy,tri_memory_wy@M=32 \
    --d-model 128 --n-layers 4 --n-heads 4 --window-size 64 --chunk-size 32 --epi-bank-size 256 \
    --vocab-size 4096 --seq-len 512 --num-kv-pairs 48 --random-filler --extrap 1024:64 \
    --steps 2500 --batch-size 64 --lr-sweep 1e-3,3e-3,1e-2 --sweep-steps 800 \
    --seeds "${SEEDS}" ${EXTRA_FLAGS} \
    --out "${OUT_DIR}/public_overwrite_v4096_3seed.json"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "2c" ]]; then
  echo ">>> [Stage 2C] Real English WikiText-103 Causal LM (GPT-2 BPE) + Passkey (512..4096) + VRAM/Speed Profile..."
  PYTHONPATH=src python3 scripts/run_public_text_lm.py \
    --models transformer_rope,transformer_nope,transformer_swa,gdn_exact,gdn_fla,gdn_hybrid,tri_memory,tri_memory_wy \
    --d-model 384 --n-layers 6 --n-heads 6 --window-size 64 --chunk-size 32 --epi-bank-size 256 \
    --seq-len 512 --steps 1500 --passkey-sft-steps 300 --batch-size 32 --lr 6e-4 \
    --passkey-lengths 512,1024,2048,4096 --profile-lengths 512,1024,2048,4096,8192 \
    --seeds "${SEEDS}" ${EXTRA_FLAGS} \
    --out "${OUT_DIR}/public_wikitext103_3seed.json"
fi

echo "=== Phase 2 GPU Suite COMPLETE ==="
