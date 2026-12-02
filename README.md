# <img src="./prism.png" height="35" align="bottom" /> PRISM: Purified Representation and Integrated Semantic Modeling
A novel generative sequential recommendation framework that addresses tokenization quality and information loss through purified semantic quantization and integrated semantic modeling.

## Quick Start

All scripts below can be invoked directly from the repository root (`<project_root>`). Adjust `--device` / `GPU_ID` or set `--model_source huggingface` if downloading `sentence-t5-base` from Hugging Face instead of ModelScope.

### 1. Data Preprocessing

Process raw Amazon review data with 5-core filtering and generate semantic/tag embeddings and popularity scores:

```bash
cd data
python process_amazon.py \
    --dataset Beauty \
    --review_path ../dataset/Amazon-Beauty/reviews_Beauty.json.gz \
    --meta_path ../dataset/Amazon-Beauty/meta_Beauty.json.gz \
    --output_dir ../dataset/Amazon-Beauty/processed/beauty-prism-sentenceT5base \
    --min_interactions 5 \
    --embed_mode prism \
    --embed_model sentence-t5 \
    --model_source modelscope \
    --device auto
```

Or use the provided scripts (also available for `sports`, `toys`, and `cds`):
```bash
bash scripts/data/process_beauty_data.sh
```

### 2. Train LightGCN Collaborative Embeddings (Required for Stage 1)

Train LightGCN on the 5-core interaction graph to obtain `lightgcn/item_embeddings_collab.npy`:

```bash
bash scripts/lightGCN/train_lightGCN_beauty.sh
```

Replace `beauty` with `sports`, `toys`, or `cds` for the other datasets.

### 3. Training PRISM

#### (1) Stage 1: Purified Semantic Quantizer

Use the dataset-specific scripts (each configures the curriculum, ACD gate supervision, and dataset-appropriate layer balance/anchoring weights):

```bash
bash scripts/prism/train_prism_beauty.sh
# Other datasets:
# bash scripts/prism/train_prism_sports.sh
# bash scripts/prism/train_prism_toys.sh
# bash scripts/prism/train_prism_cds.sh
```

#### (2) Stage 2: Integrated Semantic Recommender

Train the generative recommender (uses `eval_every_n_epochs=2`, `early_stopping_patience=15`, `num_epochs=200`, `weight_decay=0.0` by default):

```bash
CONFIG=beauty DEVICE=cuda:0 bash scripts/prism/train_recommender.sh
# Other datasets:
# CONFIG=sports DEVICE=cuda:0 bash scripts/prism/train_recommender.sh
# CONFIG=toys   DEVICE=cuda:0 bash scripts/prism/train_recommender.sh
# CONFIG=cds    DEVICE=cuda:0 bash scripts/prism/train_recommender.sh
```

Or run the Python module directly with all PRISM modules enabled:

```bash
python -m src.recommender.prism.train \
    --config beauty \
    --device cuda:0 \
    --model_type t5-tiny-2 \
    --lr_scheduler warmup_cosine \
    --use_codebook_prediction \
    --codebook_prediction_weight 0.0005 \
    --use_tag_prediction \
    --tag_prediction_weight 0.0005 \
    --predict_tags_first \
    --use_multimodal_fusion \
    --fusion_gate_type moe \
    --use_layer_specific_fusion \
    --moe_num_experts 3 \
    --moe_expert_hidden_dim 256 \
    --moe_top_k 2 \
    --moe_load_balance_weight 0.001 \
    --moe_use_improved_projection \
    --moe_codebook_dim 32 \
    --use_item_layer_emb \
    --use_temporal_decay \
    --use_trie_constraints \
    --use_adaptive_temperature \
    --tau_alpha 0.5 \
    --tau_min 0.7 \
    --tau_max 0.8 \
    --tau_start_layer 1
```

Pass `--semantic_mapping_path <path/to/semantic_id_mappings.json>` if using a custom Stage 1 output directory.

### 4. Running Baselines

Example: Training TIGER baseline

#### (1) Train TIGER Tokenizer
```bash
cd src/sid_tokenizer/rq-base
python train_tokenizer.py \
    --data_path ../../../dataset/Amazon-Beauty/processed/beauty-tiger-sentenceT5base/Beauty \
    --output_dir ../../../scripts/output/tiger_tokenizer/beauty \
    --mode tiger \
    --n_layers 3 \
    --n_embed 256 \
    --latent_dim 32 \
    --epochs 500 \
    --batch_size 512 \
    --use_ema \
    --device cuda
```

Or use script: `bash scripts/TIGER/train_tiger_beauty.sh`

#### (2) Train TIGER Recommender
```bash
cd <project_root>
python -m src.recommender.TIGER.train \
    --config beauty \
    --device cuda:0 \
    --model_type t5-tiny-2
```

Or use script: `bash scripts/TIGER/train_recommender.sh`

**Other baselines**: Replace `TIGER` with `EAGER`, `LETTER`, or `ActionPiece` in the paths above.

## Project Structure

```
├── data/                    # Data preprocessing scripts
├── dataset/                 # Raw and processed datasets
├── src/
│   ├── sid_tokenizer/      # Tokenizer implementations
│   │   ├── prism/          # PRISM tokenizer
│   │   ├── rq-base/        # Baseline tokenizers (TIGER, etc.)
│   │   └── ...
│   └── recommender/        # Recommender implementations
│       ├── prism/          # PRISM recommender
│       └── ...
└── scripts/                # Training scripts
    ├── prism/
    ├── lightGCN/
    ├── data/
    ├── TIGER/
    └── ...
```
