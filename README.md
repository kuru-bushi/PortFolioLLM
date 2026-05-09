# LLM Fine-tuning & Evaluation Pipeline

LoRA / QLoRA による LLM の追加学習と、MMLU・ROUGE/BLEU による定量評価を行うためのパイプラインです。

## 対応モデル

| モデル | HF ID 例 | 備考 |
|--------|----------|------|
| GPT-2 | `gpt2`, `gpt2-medium` | 認証不要。開発・テストに最適 |
| GPT-Neo | `EleutherAI/gpt-neo-1.3B` | 認証不要 |
| Llama 2 | `meta-llama/Llama-2-7b-hf` | **要 HF 認証 + EULA 承諾** ↓ |
| Llama 3 | `meta-llama/Meta-Llama-3-8B` | **要 HF 認証 + EULA 承諾** ↓ |

> **Llama を使う場合の前準備**
> 1. [meta-llama/Llama-2-7b-hf](https://huggingface.co/meta-llama/Llama-2-7b-hf) の "Access request" を承諾
> 2. `huggingface-cli login` でトークンを設定

## 機能

- **データダウンロード** — MMLU 57 分野 + CNN/DailyMail をプロジェクト内 `data/raw/` に保存
- **LoRA / QLoRA 追加学習** — PEFT + TRL SFTTrainer 使用
- **継続学習（チェックポイント再開）** — `--resume` でいつでも再開可能
- **推論** — バッチ推論・JSONL 出力
- **評価**
  - MMLU: log-likelihood スコアリング（選択肢トークンの対数確率で採点）
  - ROUGE-1/2/L・BLEU: テキスト生成品質の評価
  - 複数モデルを一括比較する比較表を出力

## セットアップ

```bash
# Python 3.10 以上を推奨
pip install -r requirements.txt

# QLoRA を使う場合（Linux + CUDA 必須）:
# pip install bitsandbytes>=0.43.1
```

## ディレクトリ構成

```
.
├── config/config.yaml          # 全設定ファイル
├── scripts/
│   ├── download_data.py        # データダウンロード
│   ├── train.py                # 追加学習
│   ├── inference.py            # 推論
│   ├── evaluate.py             # 評価（MMLU + ROUGE/BLEU）
│   └── pipeline.py             # Pythonオーケストレータ
├── run_pipeline.sh             # シェルスクリプトパイプライン
├── src/
│   ├── config.py               # YAML 設定ローダ
│   ├── data/downloader.py      # ダウンロードロジック
│   ├── models/loader.py        # モデル読み込み
│   ├── training/trainer.py     # LoRA 追加学習
│   ├── inference/predictor.py  # バッチ推論
│   └── evaluation/
│       ├── mmlu_eval.py        # MMLU 評価（loglikelihood）
│       └── metrics.py          # ROUGE / BLEU
├── data/
│   ├── raw/                    # ダウンロード済みデータ・モデルキャッシュ
│   └── processed/              # 前処理済みデータ（任意）
├── checkpoints/                # 学習チェックポイント
└── results/                    # 評価結果 JSON
```

## クイックスタート

### 1. 設定を確認する

`config/config.yaml` を開き、使用するモデル名などを確認します。

```yaml
model:
  name: "gpt2"          # まず GPT-2 で動作確認を推奨
  cache_dir: "data/raw/models"
```

### 2. データをダウンロードする

```bash
python scripts/download_data.py --config config/config.yaml
```

- `data/raw/mmlu/<subject>/{dev,validation,test}.jsonl` に保存されます
- `generation_dataset: "cnn_dailymail"` の場合は `data/raw/generation/cnn_dailymail.jsonl` も保存されます

### 3. ベースラインを評価する

```bash
python scripts/evaluate.py --config config/config.yaml
```

`results/results_YYYYMMDD_HHMMSS.json` に結果が保存されます。

### 4. 追加学習する

学習データ（JSONL）を用意します。

```jsonl
{"text": "In 1969, humans first landed on the Moon during the Apollo 11 mission."}
{"input": "What is the capital of France?", "output": "Paris."}
```

```bash
python scripts/train.py \
  --config config/config.yaml \
  --dataset data/my_finetune_data.jsonl
```

アダプタは `checkpoints/final_adapter/` に保存されます。

### 5. 追加学習済みモデルを評価する

```bash
python scripts/evaluate.py \
  --config config/config.yaml \
  --models gpt2 "gpt2:checkpoints/final_adapter"
```

ベースモデルと追加学習済みモデルの比較表が表示されます。

---

## 継続学習（チェックポイント再開）

> **注意**: ここでの「継続学習」は **チェックポイントからの学習再開** を指します。
> カタストロフィック・フォゲッティングを防ぐ手法（EWC、リプレイバッファなど）は
> 含まれていません。それが必要な場合はお知らせください。

途中で停止した学習を再開するには:

```bash
# 方法 1: コマンドライン引数
python scripts/train.py \
  --config config/config.yaml \
  --dataset data/my_data.jsonl \
  --resume checkpoints/checkpoint-500

# 方法 2: config.yaml に記載
# training:
#   resume_from_checkpoint: "checkpoints/checkpoint-500"
```

---

## PEFT 手法の比較（BitFit / IA³ / LoRA）

同じデータセットで3手法を学習し、速度・パラメータ数・パープレキシティを比較します。

```bash
python scripts/train_peft_compare.py \
  --config config/config.yaml \
  --dataset data/my_finetune_data.jsonl \
  --methods bitfit ia3 lora
```

```
出力例:
  PEFT METHOD COMPARISON
Method      Params(%)      Time(s)    Loss      PPL
----------  ------------  ----------  --------  --------
BITFIT      0.073%         102.3       2.4521    18.32
IA3         0.018%         195.1       2.3814    17.89
LORA        1.200%         483.2       2.2107    16.54
```

---

## 継続学習: Replay Buffer

タスク A → タスク B の順に学習し、Naive（再学習のみ）と Replay Buffer を比較します。

```bash
python scripts/train_continual_replay.py \
  --config config/config.yaml \
  --task-a data/task_a.jsonl \
  --task-b data/task_b.jsonl \
  --buffer-ratio 0.2
```

```
出力例:
  CONTINUAL LEARNING — REPLAY BUFFER RESULTS
Strategy              PPL-A(→A)    PPL-A(→B)    PPL-B(→B)
--------------------  ------------  ------------  ------------
Naive                 16.54         31.82         14.21   ← Task A を忘れている
Replay Buffer         16.54         17.93         14.88   ← 両タスクを維持
```

---

## 継続学習: EWC（Elastic Weight Consolidation）

Naive / Replay Buffer / EWC の3手法を一括比較します。

```bash
python scripts/train_continual_ewc.py \
  --config config/config.yaml \
  --task-a data/task_a.jsonl \
  --task-b data/task_b.jsonl \
  --lambda-ewc 1000
```

```
出力例:
  CONTINUAL LEARNING — EWC vs NAIVE vs REPLAY
  Reference — PPL on Task A right after Task A training: 16.54

Strategy             PPL-A(→B)    PPL-B(→B)    Time(s)
--------------------  ------------  ------------  ----------
Naive                 31.82         14.21         483.1
Replay Buffer         17.93         14.88         512.4
EWC                   18.41         14.62         531.7
```

| オプション | 説明 | デフォルト |
|------------|------|-----------|
| `--lambda-ewc` | EWC 正則化強度（大きいほど Task A を忘れにくい） | `1000` |
| `--buffer-ratio` | Task A のうち Replay Buffer に保持する割合 | `0.2` |
| `--fisher-samples` | Fisher 行列推定に使うサンプル数 | `200` |

---

## 推論のみ実行する

```bash
python scripts/inference.py \
  --config config/config.yaml \
  --input data/my_inputs.jsonl \
  --output results/predictions.jsonl \
  --adapter checkpoints/final_adapter   # LoRA アダプタを使う場合
```

入力 JSONL フォーマット: `{"input": "質問や文章"}`

出力 JSONL フォーマット: `{"input": "...", "output": "生成結果"}`

---

## 全ステップをまとめて実行する

```bash
# シェルスクリプト版
bash run_pipeline.sh \
  --config config/config.yaml \
  --dataset data/my_data.jsonl

# Python版（クロスプラットフォーム）
python scripts/pipeline.py \
  --config config/config.yaml \
  --dataset data/my_data.jsonl

# 継続学習 + 比較評価
bash run_pipeline.sh \
  --dataset data/my_data.jsonl \
  --resume checkpoints/checkpoint-500 \
  --models gpt2 "gpt2:checkpoints/final_adapter"

# 学習済みのチェックポイントがある場合はダウンロードと学習をスキップ
bash run_pipeline.sh \
  --skip-download --skip-train \
  --models gpt2 "gpt2:checkpoints/final_adapter"
```

---

## 評価の詳細

### MMLU

- **方法**: log-likelihood スコアリング
  - 各選択肢（A/B/C/D）のトークン列に対して対数確率の和を計算し、最大値を選択
  - greedy decode + 正規表現パースより 10〜30 pp 高い精度が出る
- **データ**: 57 分野の多肢選択問題（5-shot 設定）
- **クイック評価**: `mmlu_max_samples: 100` で各分野 100 問に制限

### ROUGE / BLEU

- **対象**: テキスト生成タスク（要約など）
- **データ**: `generation_dataset: "cnn_dailymail"` または独自 JSONL
  - 独自データのフォーマット: `{"input": "入力テキスト", "reference": "参照テキスト"}`
- `evaluation.run_generation: true` で有効化（デフォルト: false）

### 評価結果の形式

```json
{
  "gpt2 (base)": {
    "mmlu": {
      "overall_accuracy": 0.2453,
      "total_correct": 2453,
      "total_samples": 10000,
      "by_subject": [
        {"subject": "abstract_algebra", "correct": 23, "total": 100, "accuracy": 0.23}
      ]
    },
    "generation": {
      "rouge": {"rouge1": 0.34, "rouge2": 0.12, "rougeL": 0.28},
      "bleu": 8.42
    }
  },
  "gpt2 + checkpoints/final_adapter": { "..." }
}
```

---

## 設定リファレンス

`config/config.yaml` の主要なキー:

| キー | 説明 | デフォルト |
|------|------|-----------|
| `model.name` | ベースモデル名 | `gpt2` |
| `training.method` | `lora` または `qlora` | `lora` |
| `training.resume_from_checkpoint` | 再開チェックポイントのパス | `null` |
| `training.lora_r` | LoRA のランク | `16` |
| `training.num_train_epochs` | エポック数 | `3` |
| `data.mmlu_subjects` | 評価する分野 (`"all"` または リスト) | `"all"` |
| `evaluation.mmlu_max_samples` | 分野あたりの最大サンプル数 | `100` |
| `evaluation.run_generation` | ROUGE/BLEU 評価を実行するか | `false` |

---

## トラブルシューティング

**Llama モデルのロードで 401 / 403 エラー**
```bash
huggingface-cli login
# モデルページで Access Request を承諾済みか確認
```

**CUDA out of memory**
- `per_device_train_batch_size` を下げる
- `gradient_accumulation_steps` を上げてバッチサイズを維持する
- `method: "qlora"` に変更して 4-bit 量子化を使う（Linux のみ）

**QLoRA が動かない**
- `bitsandbytes` は Linux + CUDA のみ対応。macOS では使用不可。
