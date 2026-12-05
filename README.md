# AgriSLM

**Agricultural question answering with small language models: domain adaptation, attention experiments, and Android export.**

AgriSLM investigates how to balance agricultural answer quality with limited compute and mobile memory. It combines data preparation, QLoRA-style supervised fine-tuning, reference-based evaluation, a grouped-query attention (GQA) to multi-query attention (MQA) experiment, and a LiteRT-LM export workflow.


**Status:** Research/prototype repository. Source and saved artifacts were reviewed on **5 December 2026**. Historical benchmarks were not regenerated during this documentation review. Training, conversion and Android execution require their respective environments and checkpoints.

## Contents

- [Project overview](#project-overview)
- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [Technology stack](#technology-stack)
- [Data pipeline](#data-pipeline)
- [Agricultural fine-tuning](#agricultural-fine-tuning)
- [Evaluation and results](#evaluation-and-results)
- [Attention experiment results](#attention-experiment-results)
- [Android export](#android-export)
- [Reproduce the work](#reproduce-the-work)
- [Artifacts and large files](#artifacts-and-large-files)
- [Known limitations and next steps](#known-limitations-and-next-steps)
- [License and attribution](#license-and-attribution)

## Project overview

| Workflow | Model and purpose | Available evidence |
| --- | --- | --- |
| Agricultural adaptation | Fine-tune Qwen3-4B on agricultural QA | Two training scripts, adapter metadata/tokenizers, logs and evaluation notebooks |
| Attention compression | Convert Qwen3-4B from eight KV heads to one and attempt quality recovery | Conversion/uptraining notebook, reported timings, distilled-model predictions and metrics |
| Mobile export | Convert a separate agriculture-fine-tuned Qwen3-1.7B checkpoint for LiteRT-LM | Export notebook and Android debug APK |

The reported fine-tuned Qwen3-4B improves ROUGE-1 from **0.3285 to 0.5106** on a 200-question English sample. The MQA experiment reduces theoretical KV-cache storage by **87.5%** at fixed settings, but agricultural answer quality falls substantially. The reported mobile direction therefore retains GQA in the smaller fine-tuned Qwen3-1.7B.

The repository does not contain a web API, retrieval-augmented generation pipeline, vector database, image-based crop diagnosis pipeline or Android application source. The APK is an available artifact; its presence alone does not verify offline behavior or device performance.

## Architecture

```mermaid
flowchart TD
    A[Four agricultural QA datasets] --> B[Normalize, clean and filter]
    B --> C[Global exact-question deduplication]
    C --> D[Deterministic train/test split]
    D --> E[Smaller training Parquet]
    E --> F[Qwen3-4B: 4-bit base plus LoRA]
    F --> G[Stage 1 adapter]
    G --> H[Stage 2 continued fine-tuning]
    H --> I[Generated answers]
    I --> J[ROUGE and BERTScore against references]
    K[Separate Qwen3-4B GQA model] --> L[Average 8 KV heads into 1]
    L --> M[MQA LoRA uptraining on Alpaca]
    M --> N[Merge adapter and test generation]
    O[Separate merged agricultural Qwen3-1.7B checkpoint] --> P[LiteRT Torch conversion]
    P --> Q[Quantized TFLite]
    Q --> R[Tokenizer and metadata packaging]
    R --> S[LiteRT-LM bundle for Android]
```

**Checkpoint compatibility matters:** the 4B training scripts do not produce the 1.7B checkpoint expected by the mobile builder. The matching 1.7B training/merge lineage must be supplied separately. Distilled-MQA results are saved, but a complete distillation training loop is not present in the attention notebook.

## Repository layout

| Path | Contents |
| --- | --- |
| [Data/preprocessing.ipynb](Data/preprocessing.ipynb) | Source ingestion, cleaning, deduplication, split and export |
| [Data/paraquet/](Data/paraquet/) | Smaller training Parquet and test Parquet |
| [models/Qwen3_4B/epoch_1/](models/Qwen3_4B/epoch_1/) | Initial training script, loss log and adapter/tokenizer metadata |
| [models/Qwen3_4B/epoch_2/](models/Qwen3_4B/epoch_2/) | Continued training script, loss log and adapter/tokenizer metadata |
| [Evals/](Evals/) | 200-question reference sample and model evaluation notebooks |
| [experiments/](experiments/) | GQA-to-MQA conversion and LoRA recovery notebook |
| [Reports/](Reports/) | Presentation, distilled-MQA predictions, per-example metrics and summary |
| [deployement/litert_out/](deployement/litert_out/) | LiteRT-LM export notebook |
| [deployement/app-debug.apk](deployement/app-debug.apk) | Prebuilt Android debug package |

The spellings `paraquet`, `deployement` and `argriculture_slm_finetuning_evaluation.ipynb` match the actual paths. Adapter metadata and tokenizer files do not replace the excluded adapter weights.

## Technology stack

| Layer | Tools | Responsibility |
| --- | --- | --- |
| Data | Python, Datasets, Pandas, Parquet | Ingestion, filtering and structured exports |
| Deduplication | SQLite | Disk-backed tracking of normalized questions |
| Training | PyTorch, Transformers, Unsloth, TRL, PEFT | Quantized loading and supervised adapter training |
| Memory/distribution | bitsandbytes, gradient checkpointing, torchrun/DDP | Reduce training memory and distribute training across GPUs |
| Evaluation | rouge-score, bert-score | Reference similarity and aggregate metrics |
| Export | LiteRT Torch, safetensors, LiteRT-LM builder | Convert merged weights and package runtime artifacts |

SQLite is part of offline preprocessing, not a user-conversation database.

## Data pipeline

### Sources and schema

The preprocessing notebook records these historical source sizes:

| Dataset identifier | Reported raw rows |
| --- | ---: |
| `DigiGreen/farmerchat-queries-large` | 1,446,866 |
| `talhakk/agriculture-qa` | 25,410 |
| `KisanVaani/agriculture-qa-english-only` | 22,615 |
| `flamiinngo/agronomy-qa-agriculture` | 1,914 |
| **Total** | **1,496,805** |

Source fields are normalized to `question`, `answer`, `source`, `region` and `crop_tag`. Crop tags start as null. FarmerChat's country field maps India to `india` and other values to `general`; other sources use India-related keyword heuristics. These labels do not establish regional suitability.

### Processing stages

1. Process sources in chunks, including 50,000-row FarmerChat chunks, and save Parquet intermediates.
2. Remove control characters and selected encoding artifacts; normalize whitespace.
3. Remove short/empty examples and selected placeholder responses.
4. Normalize questions by lowercasing, removing punctuation and collapsing whitespace.
5. Deduplicate within and across chunks using SQLite-backed normalized-question tracking.
6. Apply quality filters; the notebook summary records an answer range of 3?300 words.
7. Assign normalized questions to an approximately 90/10 split using a deterministic MD5-derived value. The hash provides stable partitioning.
8. Create system/user/assistant chat records and export training/test data.
9. Sample the smaller training set proportionally by source and region, targeting 50,000 examples with seed 42.

Group allocations are rounded independently, so the sampling target alone does not establish an exact output count. Fuzzy deduplication was explored but excluded from the reported final pipeline due to computational cost.

| Recorded stage | Examples |
| --- | ---: |
| After source cleaning | 1,495,977 |
| After exact deduplication | 991,891 |
| After quality filtering | 444,577 |
| Training split | 399,940 |
| Test split | 44,637 |

The notebook reports zero normalized-question overlap across train/test. Exact matching does not rule out paraphrases or semantic leakage. These are recorded run statistics, not newly recomputed corpus counts. Both training scripts consume `mini_train.parquet`, not the entire raw corpus.

## Agricultural fine-tuning

The [first-stage script](models/Qwen3_4B/epoch_1/train.py) loads `unsloth/Qwen3-4B-Instruct-2507` in four-bit form and adds LoRA adapters. The [second-stage script](models/Qwen3_4B/epoch_2/train_epoch2.py) loads that adapter and continues at a lower learning rate.

LoRA learns a low-rank update while base weights remain frozen:

```text
W_effective = W_base + (alpha / rank) * B * A
```

Four-bit base loading plus adapter training is QLoRA-style fine-tuning; it does not mean every tensor or operation uses four bits.

| Setting | Stage 1 | Stage 2 |
| --- | --- | --- |
| Duration | 1 epoch | 1 additional epoch |
| LoRA rank / alpha | 16 / 16 | Inherited |
| Target modules | q, k, v, o, gate, up and down projections | Existing adapter |
| LoRA dropout | 0 | Inherited |
| Maximum sequence length | 2,048 | 2,048 |
| Per-device batch | 8 | 8 |
| Gradient accumulation | 4 | 4 |
| Learning rate | `2e-4` | `1e-4` |
| Warmup steps | 5 | 10 |
| Optimizer | `adamw_8bit` | `adamw_8bit` |
| Weight decay / schedule | 0.01 / linear | 0.01 / linear |
| Seed | 3407 | 42 |
| Precision | BF16 if supported, otherwise FP16 | Same |
| Packing | Disabled | Disabled |

The initial setup enables Unsloth gradient checkpointing. With two GPUs, the nominal effective batch is **8 ? 4 ? 2 = 64 examples** per optimizer update, excluding final partial-batch effects.

### Prompt and loss

Both scripts rebuild chat messages using this system prompt:

> You are an agricultural extension assistant helping farmers in Kenya with practical, region-specific farming advice.

The tokenizer uses the `qwen-2.5` chat template. `train_on_responses_only` masks prompt labels so the supervised loss applies to assistant answer tokens; prompt tokens still provide context.

The evaluation notebook uses a generic agricultural-advisor prompt instead. The training scripts do not select prompts dynamically from region metadata. Align these settings before making stronger regional or checkpoint-comparison claims.

### Multi-GPU behavior and continuation

The documented launch uses one process and model replica per GPU through `torchrun` and DDP. This is different from sharding one model with `device_map="auto"`. Stage two explicitly maps each process to its local GPU; only rank zero writes the final adapter/tokenizer.

Stage two reloads learned adapter weights but creates a fresh optimizer and scheduler. It is continued fine-tuning, not full-state resumption with `resume_from_checkpoint`. The saved logs contain 782 loss entries per stage, ending at epoch 1 for each independent run. Training loss does not establish held-out answer quality.

## Evaluation and results

### Workflow and metrics

The [saved evaluation sample](Evals/eval_sample_200.json) contains **200 records, all with `region="general"` and `source="unknown"`**. It does not support source-specific or India-versus-Kenya comparisons.

Evaluation notebooks format prompts, generate with a 256-new-token budget, decode the continuation, and append question/reference/generated-answer records to JSONL. Completed questions are skipped on resume. Use a separate prediction file for every checkpoint/prompt/configuration; resume checks do not validate a complete experiment identity. Align decoding settings explicitly across models.

| Metric | Measures |
| --- | --- |
| ROUGE-1 F1 | Unigram overlap |
| ROUGE-2 F1 | Bigram overlap |
| ROUGE-L F1 | Longest-common-subsequence similarity |
| BERTScore F1 | Contextual embedding similarity |

ROUGE uses stemming. BERTScore uses `lang="en"` and `rescale_with_baseline=True`, so negative rescaled values are possible. These are similarity metrics, not measures of agricultural correctness or safety.

### Reported agricultural benchmark

The original coursework reported these scores on the 200-question English sample. The 1.7B results are retained for comparison; included agricultural training scripts target 4B.

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 |
| --- | ---: | ---: | ---: | ---: |
| Base Qwen3-1.7B | 0.2935 | 0.0782 | 0.1759 | 0.1523 |
| Base Qwen3-4B | 0.3285 | 0.0718 | 0.1546 | 0.2305 |
| SmolLM3-3B | 0.3401 | 0.0749 | 0.1584 | 0.0470 |
| Falcon3-3B-Instruct | 0.3895 | 0.1120 | 0.2017 | 0.1569 |
| Fine-tuned Qwen3-1.7B | 0.5080 | 0.2146 | 0.2975 | 0.3402 |
| Fine-tuned Qwen3-4B | 0.5106 | 0.2168 | 0.3089 | 0.3500 |
| Distilled Qwen3-4B MQA | 0.1467 | 0.0185 | 0.0897 | -0.2036 |

The 4B ROUGE-1 change is **0.1821 absolute**, approximately **55.4% relative**. It is not a 55% improvement in accuracy. Similar fine-tuned 1.7B/4B scores motivate testing the smaller model on mobile, but confidence intervals and expert judgments are absent.

Saved MQA evidence includes [200 predictions](Reports/preds_distilled_sample_metrics_summary_0/preds_distilled_sample.jsonl), [per-example metrics](Reports/preds_distilled_sample_metrics_summary_0/preds_distilled_sample_metrics.csv), and the [summary](Reports/preds_distilled_sample_metrics_summary_0/preds_distilled_sample_metrics_summary.json). The four metric-column averages were checked against the summary during this review and matched. This verifies saved-artifact consistency, not fresh inference or recomputation of the metrics from text.

## Attention experiment results

### GQA-to-MQA conversion

The [attention notebook](experiments/qwen3_4B_mqa_attention_experiment.ipynb) averages eight key heads and eight value heads into one shared KV head in each of 36 layers, retaining all 32 query heads. It replaces the projections and updates attention attributes and model configuration.

```text
Original K/V projection: [1024, 2560]
Reshape by head:        [8, 128, 2560]
Mean over KV heads:     [128, 2560]
```

Pooling is not function-preserving: distinct heads can encode different relationships, and averaging changes their interaction with query projections.

### Cache reduction

Approximate KV-cache tensor storage is:

```text
2 ? layers ? batch ? sequence_length ? KV_heads ? head_dimension ? bytes_per_element
```

Eight KV heads becoming one reduces this storage to **12.5%** of the original at otherwise identical settings. This **87.5% reduction applies to the KV cache**, not total model/process memory. Four-bit weights do not imply a four-bit cache.

### Recovery training and timing

The notebook applies LoRA to q/k/v/o projections only: rank 16, alpha 32, dropout 0.05. It uses 1,200 `yahma/alpaca-cleaned` examples, 250 steps, batch 1, accumulation 8, learning rate `2e-4`, warmup 20 and token limit 384, then merges the adapter. Unlike agricultural training, it labels the formatted sequence without response-only masking.

The report records 10.76 million trainable parameters and approximately 18.5 minutes of uptraining. Its sample timings for 256 generated tokens are:

| MQA stage | Time | Throughput | Reported sample quality |
| --- | ---: | ---: | --- |
| Direct conversion | 28.24 s | 9.1 tokens/s | Incoherent multilingual text and code fragments |
| After LoRA uptraining and merge | 17.83 s | 14.4 tokens/s | Grammatical English with weak factual precision |
| After distillation | 21.35 s | 12.0 tokens/s | Structured English with technical inaccuracies |

The approximately 58% throughput gain compares uptrained MQA with direct-conversion MQA, not GQA with MQA. These are limited sample timings, not a controlled hardware or Android benchmark.

Distilled MQA scores approximately 55% below base Qwen3-4B on ROUGE-1. Head averaging and limited general-domain recovery are plausible contributors, but their effects were not isolated. The notebook includes conversion and LoRA recovery; the full teacher/student distillation training implementation is absent.

Source for reported timings and conclusions: slides 13?18 of [SLM for Agricultural ? With MQA Experiment](Reports/SLM%20for%20Agricultural%20-%20With%20MQA%20Experiment.pptx%20%281%29.pptx).

## Android export

The [export notebook](deployement/litert_out/qwen3_agri_litertlm_sagemaker_v2%20%281%29.ipynb) explicitly calls `qwen3.build_1_7b_model`. It requires a **complete compatible merged Qwen3-1.7B checkpoint**, not a LoRA-only directory or the 4B training output.

The workflow checks configuration and tied embeddings, builds the model, exports TFLite, and bundles the model with its Hugging Face tokenizer and metadata.

| Export setting | Value |
| --- | --- |
| Builder | Qwen3-1.7B |
| Total context / KV cache | 2,048 tokens, input plus output |
| Prefill sequence length | 512 |
| KV layout | Transposed: batch, heads, sequence, head dimension |
| Quantization attempts | `dynamic_int4_block32`, `dynamic_int4_block128`, then `dynamic_int8` |
| Output bundle | `qwen3_agri.litertlm` |
| Stop markers | `<|im_end|>`, `<|endoftext|>` |

The first successful recipe wins. Inspect the log before claiming an output is INT4 because INT8 is a fallback. The notebook attempts to embed the chat template when supported by the metadata schema and emits a warning otherwise.

The transposed cache layout addresses a documented runtime dimension mismatch. Metadata context capacity must agree with the compiled graph; the 512-token prefill setting is not a claim of unlimited prompt handling or verified runtime chunking.

Resource diagnostics warn below roughly 22 GB available RAM or 15 GB free disk. These are notebook estimates, not universal minimum requirements. PyTorch and torchao are pinned in setup cells, but the complete conversion stack is not locked.

A debug APK is included. Android source, a verified installation/model-loading guide, and target-device latency, RAM, battery and thermal measurements are not included in the reviewed tree.

## Reproduce the work

### 1. Prepare an environment for the selected workflow

| Workflow | Environment |
| --- | --- |
| Preprocessing | Notebook environment with Datasets, Pandas, pyarrow and packages listed in its setup cells |
| Training | Linux CUDA, PyTorch, Unsloth, Transformers, Datasets, TRL, PEFT, Accelerate, bitsandbytes |
| Evaluation | Model runtime plus rouge-score, bert-score and pandas |
| Attention experiment | CUDA-backed Jupyter and notebook training dependencies |
| Export | Separate Linux/SageMaker environment with LiteRT Torch and LiteRT-LM builder |

There is no tested dependency lockfile covering every workflow. Record package versions and model/tokenizer revisions when reproducing runs; arbitrary newest package versions may not match notebook APIs.

### 2. Prepare data

Use `Data/paraquet/mini_train.parquet` for the documented training input. To rebuild the corpus, adapt the preprocessing notebook to your paths and dataset snapshots.

That notebook contains repeated exploratory cells, Colab paths, setup-order dependencies and a saved early `NameError`. Consolidate it before unattended execution. Some cells recreate intermediate state.

### 3. Run agricultural training

Replace the Kaggle defaults in the stage-two script with paths matching your working directory. For the commands below:

```python
ADAPTER_DIR = "qwen3_4b_agri_lora"
LORA_SAVE_DIR = "qwen3_4b_agri_lora_epoch2"
```

From the repository root, run in a Linux shell:

```bash
cd Data/paraquet
NCCL_P2P_DISABLE=1 torchrun --nproc_per_node=2 ../../models/Qwen3_4B/epoch_1/train.py
NCCL_P2P_DISABLE=1 torchrun --nproc_per_node=2 ../../models/Qwen3_4B/epoch_2/train_epoch2.py
```

Dataset and relative output paths resolve against the working directory. With this setup, adapters are written under `Data/paraquet/`. Stage two must read stage one's actual output and save elsewhere. Each GPU must fit a complete quantized model replica plus training overhead; DDP does not shard weights.

### 4. Evaluate a specific checkpoint

Open [the fine-tuned evaluation notebook](Evals/argriculture_slm_finetuning_evaluation.ipynb) and update:

- `INPUT_FILE`: saved reference sample.
- `MODEL_PATH`: intended adapter/checkpoint; the default name selects stage one.
- `OUTPUT_FILE`: a fresh prediction file for this run.
- `SYSTEM_PROMPT` and generation settings: the comparison protocol.
- Metrics input: the prediction file generated above.

Baseline notebooks cover [Qwen3-4B](Evals/qwen3_4B_base_model_evaluation.ipynb), [SmolLM3-3B](Evals/SmolLM3_3B.ipynb), and [Falcon3-3B-Instruct](Evals/Falcon3_3B_Instruct_.ipynb). Confirm identical evaluation questions and account for failed/missing generations before comparison.

### 5. Run the attention experiment

Adapt the attention notebook's environment/path cells and follow loading, conversion, save/reload, uptraining and merged-generation steps. It saves to `qwen3_4b_mqa_model/`. Repeated exploratory generation cells can use different model objects, so check which model each output represents.

### 6. Export the mobile model

Obtain the compatible merged 1.7B checkpoint, including config, safetensors and tokenizer files. Set `MODEL_DIR` explicitly in the export notebook, for example to your local `deployement/qwen3_agri_merged/` directory. Restart the kernel after installation and run diagnostics before conversion.

Verify the successful recipe, tokenizer/template packaging and context metadata. Test the bundle on the intended Android runtime and phone before reporting deployment performance.

### Troubleshooting

| Symptom | First check |
| --- | --- |
| Training Parquet not found | Working directory or explicit `DATA_FILE` |
| Stage two cannot load adapter | Kaggle path defaults and actual stage-one weight output |
| Adapter config exists but loading fails | Excluded adapter weights and matching base model |
| CUDA out of memory | Per-device batch, sequence length and full-replica memory |
| Evaluation unexpectedly skips questions | Existing prediction file from a different run |
| Converter rejects checkpoint | Complete merged 1.7B weights matching the builder |
| Export raises Dynamo/attribute errors | Kernel restart and notebook dependency diagnostics |
| Runtime reports a tiny context limit | Transposed KV layout and graph/metadata agreement |

## Artifacts and large files

The [.gitignore](.gitignore) excludes the full `Data/paraquet/train.parquet`, both model-directory `adapter_model.safetensors` files, `deployement/qwen3_agri_merged/`, and generated `deployement/litert_out/` files while retaining the export notebook.

Keep or regenerate matching data and checkpoints before running dependent workflows. Generated trainer outputs, checkpoint directories, adapter weights and the adapter directories produced in `Data/paraquet/` are ignored. Local `.env` files are also excluded, with `.env.example` permitted. Check generated artifacts before staging them.

## Known limitations and next steps

| Limitation | Next step |
| --- | --- |
| Training/evaluation prompt mismatch | Centralize configuration and rerun aligned comparisons |
| Evaluation metadata entirely general/unknown | Preserve provenance and create crop/region/source subsets |
| Small similarity benchmark | Add expert ratings, error analysis and uncertainty estimates |
| Exact deduplication only | Audit semantic train/test leakage |
| Missing full 1.7B/distillation training lineage | Save scripts, checkpoint revisions, manifests and predictions |
| Exploratory notebooks and partial version pins | Create repeatable entry points and lock tested dependencies |
| MQA quality loss | Test controlled domain-aligned recovery and pooling variants |
| No verified phone benchmark | Measure startup, first-token latency, tokens/s, RAM and thermal/battery behavior |

The source and saved artifacts do not establish production reliability, farmer adoption, expert-validated agricultural advice or universal offline phone compatibility. No GPU training, fresh model evaluation, export or APK execution was performed during this documentation review.

## License and attribution

The repository contains an [MIT License](LICENSE), with copyright credited to Rohan Babhale. The maintainer attribution above is preserved from the existing README. Upstream datasets, pretrained models and bundled third-party components retain their own terms and attribution requirements.
