# Non-LLM Transformer forecasting experiment

This is an isolated experiment under `experiments/non_llm_transformer`. It
does not change the root CMake project, GPT model configuration, PTB dataset,
or GPT experiment logs. It reuses the shared tensor, linear, and
Pre-LayerNorm causal Transformer block implementations.

## Dataset and task

Use the public ETTh1 hourly dataset from the authors' ETT dataset repository:

```bash
mkdir -p experiments/non_llm_transformer/data
curl -L \
  https://raw.githubusercontent.com/zhouhaoyi/ETDataset/master/ETT-small/ETTh1.csv \
  -o experiments/non_llm_transformer/data/ETTh1.csv
```

The CSV has a date column and seven numeric features (`HUFL`, `HULL`, `MUFL`,
`MULL`, `LUFL`, `LULL`, `OT`). The task uses the prior 96 hours of all seven
features to predict the next 24 hourly `OT` values. Rows are split
chronologically 70%/15%/15%; normalization statistics are calculated from the
training rows only.

## Architecture and formats

The small forecasting model projects the seven input features to
`d_model=32`, adds fixed sinusoidal positions, applies one causal
Pre-LayerNorm Transformer block (four heads, `d_ff=64`), then predicts 24
values from the final context position, as residual corrections to the last
observed `OT` value. It is not a language model: there are
no token IDs, vocabulary, embeddings, or language-model head.

The three formats are:

- FP16: Universal's `sw::universal::half` (`FP16_Type` from
  `include/numeric_types.h`), with subnormal support.
- Posit16: Universal `posit<16,1>`.
- BPosit16: Universal's standard `bposit<16,6,5>`.

Model, gradient, and Adam arithmetic use the selected format. CSV parsing,
training-set normalization, and reported MAE/RMSE use double precision.

## CPU experiment

The pilot defaults to one epoch, 64 training windows, and 32 windows each for
validation and test. Each format is trained from the same seed and window
order once with one CPU thread and once with four threads. Results go into a
timestamped directory under this experiment's `results` folder; each run saves
epoch losses and test predictions. The comparison reports train time, MAE,
RMSE, a last-value persistence baseline, and whether same-format test
predictions match across thread counts.
This capped pilot checks the pipeline and gives preliminary timings; increase
the window caps or use the full split before drawing model-quality conclusions.

Build and run from the repository root in MSYS2 UCRT64:

```bash
cmake -S experiments/non_llm_transformer \
  -B experiments/non_llm_transformer/build
cmake --build experiments/non_llm_transformer/build \
  --target non_llm_transformer
./experiments/non_llm_transformer/build/non_llm_transformer.exe
```

For a quick smoke run comparable to the verified pilot:

```bash
./experiments/non_llm_transformer/build/non_llm_transformer.exe \
  --epochs 1 --max-train-windows 8 --max-eval-windows 4 \
  --batch-size 2 --threads 4
```

To print the existing linear/attention operation profile during training:

```bash
TRANS_POSIT_PROFILE=1 \
  ./experiments/non_llm_transformer/build/non_llm_transformer.exe
```

To use all windows, pass `--max-train-windows 0 --max-eval-windows 0`.
Run benchmarks sequentially so concurrent experiments do not contend for CPU.
There is no GPU implementation in this experiment yet; GPU performance claims
require HIP kernels and measurements on AMD hardware.

Dataset source: [zhouhaoyi/ETDataset](https://github.com/zhouhaoyi/ETDataset).
