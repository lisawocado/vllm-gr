# MiniOneRec accuracy recipe

Runs the public MiniOneRec Office and Industrial checkpoints on vLLM-GR's Constraint Table
path, over both Amazon test splits.

## Requirements

- A CPU is enough for `prepare.py` and `check_prompts.py`.
- vLLM-GR installed from this checkout, with the vLLM version that
  `vllm_gr/platforms/compat.py` pins.
- Disk for one checkpoint folder (`Office_ckpt` holds a `model.safetensors` of about
  3.6 GB), plus the MiniOneRec checkout. `prepare.py` links the checkpoint files rather
  than copying them.
- For the prompt check: a second environment with MiniOneRec's pins
  (no vLLM), because `check_prompts.py` imports MiniOneRec's own `data.py`. MiniOneRec's
  pinned libraries are older than vLLM-GR's, so use a separate Python 3.12 environment:

```bash
uv venv --python 3.12 /path/to/venv-ref
uv pip install --python /path/to/venv-ref/bin/python \
  torch==2.6.0 transformers==4.57.1 tokenizers==0.22.1 accelerate==1.10.1 \
  bitsandbytes==0.48.1 numpy==1.26.3 pandas==2.2.2 fire==0.7.1 tqdm==4.67.1
```

The pins live in `upstream.py`:

- MiniOneRec `0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1`
  (<https://github.com/AkaliKong/MiniOneRec>)
- Hugging Face `kkknight/MiniOneRec` revision
  `365a03fc6601ed36abd69cc9a0a59025a3d31cdc`

Categories are `Office_Products` (checkpoint folder `Office_ckpt`) and
`Industrial_and_Scientific` (`Industrial_ckpt`). `upstream.py` also pins the SHA-256 of
each `model.safetensors`, and lists the files a checkpoint folder needs to load; the
folders' training leftovers (RNG states, scheduler, trainer state, a DeepSpeed script)
are not downloaded.

## convert_catalog.py

Convert a MiniOneRec item info file into the SID catalog JSON that the
`tools/constraints/` scripts compile into Constraint Tables.

This is separate from `benchmarks/open_one_rec/tools/convert_catalog.py`, which reads
OpenOneRec's integer SID keys. MiniOneRec's info files already hold `<a_i><b_j><c_k>`
SIDs, one item per line as `SID<TAB>title<TAB>item_id`. Items that share a SID are
written to the catalog once.

From the repository root:

```bash
python -m benchmarks.minionerec.convert_catalog \
  --info /path/to/MiniOneRec/data/Amazon/info/Office_Products_5_2016-10-2018-11.txt \
  --output-dir /path/to/output
```

The output directory gets four files:

- `catalog.json`: unique `["<a_i>", "<b_j>", "<c_k>"]` lists, sorted by SID.
- `constraint_triples.json`: the triples document built from the catalog.
- `sid_to_items.json`: `{sid: [item_id, ...]}` in info-file order.
- `catalog_report.json`: item and SID counts and the SHA-256 of the info file.

HR is at SID level: some SIDs map to two or three items, listed in
`sid_to_items.json`. A malformed or blank line, or an empty file, stops the run with
an error naming the file and line.

## Prepare

`prepare.py` needs no GPU. It exits unless the MiniOneRec checkout is at the pin with no
changed tracked file and `model.safetensors` has the pinned SHA-256. It then links the
checkpoint files into the work folder, converts the item info file into the catalog,
checks every SID token is one vocabulary entry, builds the Constraint Table and writes the
prompt token ids of every test row.

```bash
python -m benchmarks.minionerec.prepare \
  --minionerec-dir /path/to/MiniOneRec --hf-dir /path/to/hf \
  --category Office_Products --work /path/to/work/Office_Products
```

`--hf-dir` is the folder that holds `Office_ckpt` or `Industrial_ckpt`. All four flags are
required.

The work folder gets:

- `model/`: links to the checkpoint files and a real `config.json`. The upstream
  `config.json` has `"use_cache": null`, which vLLM refuses when it loads the model;
  the work folder's copy sets it to `true` and changes nothing else. The download is not
  modified, and no file is replaced: `prepare.py` exits if `model/` is a link or holds
  anything it did not write for this checkpoint.
- `catalog/`: the files of [convert_catalog.py](#convert_catalogpy).
- `constraint_table.safetensors`: the Constraint Table.
- `prompts.json`: `{"category", "rows": [{"row", "prompt_ids", "target"}, ...]}` for every
  test row, in CSV order. `prompts.py` ports MiniOneRec's prompt template and tokenization.
- `prepare.json`: the pins, row count, `window` (inclusive `[min_id, max_id]` of the SID
  token ids), whether `use_cache` was patched, the catalog report and the SHA-256 digests
  of the table, the tokenizer, `prompts.json`, the weights and the prepared copy of
  `model/config.json` after any `use_cache` change.

## Prompt check

The recipe builds its prompts itself, so check them against the ones MiniOneRec's
`evaluate.py` feeds the model. `check_prompts.py` imports MiniOneRec's own `data.py`
(`EvalSidDataset`), so run it with MiniOneRec's python, from the vLLM-GR repository root:

```bash
/path/to/venv-ref/bin/python -m benchmarks.minionerec.check_prompts \
  --minionerec-dir /path/to/MiniOneRec --category Office_Products \
  --prompts /path/to/work/Office_Products/prompts.json \
  --tokenizer /path/to/work/Office_Products/model
```

It compares all rows and prints `OK: N of N prompts identical`, or the number of
differing prompts and up to five rows, and exits 1.

## Run

```bash
python -m benchmarks.minionerec.run --work /path/to/work/Office_Products --out-dir /path/to/out
```

`run.py` reads the work folder that `prepare` wrote and calls `GRLLM.beam_search`
on the Constraint Table path (beam width 50, three steps). It needs a CUDA GPU with
compute capability 8.0 or higher. It owns every engine setting. Flags: `--work` and
`--out-dir` (required); `--limit N` runs the first N rows; `--batch-size` (default 8,
1 to 8); `--enforce-eager`; `--max-model-len` (default 1024); `--gpu-memory-utilization`
(default 0.8).

Before starting the engine, `run.py` checks the prepared configuration against the
digest in `prepare.json`. Rerun `prepare.py` for older work folders without this
digest. If the configuration has changed, prepare a fresh work folder.

It writes `predictions.json` and `run_meta.json`. In `predictions.json`, `output` and
`predict` are as in MiniOneRec's `evaluate.py` output, and each row also has `row`, `ids`,
`scores`, `invalid`, `unique` and `reordered`. The beams of a row are ranked by score
(`cum_logprob`), highest first, keeping the engine's order for equal scores; `reordered`
says whether that ranking differs from the order the engine returned them in.

`run_meta.json` has the versions, GPU and driver, engine settings, UTC times, timings,
`rows_reordered`, and the graph evidence. `graph_mode` is `eager`, `graphs enabled, replay
not observed`, or `graphs, replay observed`; `graph_replay.replay_observed` says the last one
as true or false. Replay counts as observed only when the engine's Beam graph dispatch
counters (`get_gr_beam_graph_runtime_stats`) grew during the measured batches;
`graph_replay.dispatch_deltas` lists the counters that changed.
