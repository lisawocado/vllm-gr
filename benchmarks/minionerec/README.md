# MiniOneRec accuracy recipe

This folder measures HR@K and NDCG@K of the public MiniOneRec Office and
Industrial checkpoints on vLLM-GR's Constraint Table path, and compares them with
MiniOneRec's own `evaluate.py` on the same rows.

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

`ranking_metrics.py` is a port of MiniOneRec's `calc.py`: HR@K and NDCG@K for
K in 1, 3, 5, 10, 20, 50.

## Compare

```bash
python -m benchmarks.minionerec.compare \
  --minionerec-dir "$WORKDIR/MiniOneRec" \
  --candidate "$WORKDIR/out/$CATEGORY/full/predictions.json" \
  --reference "$WORKDIR/out/$CATEGORY/reference/reference.json" \
  --catalog "$WORKDIR/work/$CATEGORY/catalog/catalog.json" \
  --category "$CATEGORY" --out-dir "$WORKDIR/out/$CATEGORY/full"
```

`compare.py` pairs rows by `row` or by position if labels are absent. It rejects
mismatched targets and requires each `predict` to be a list of strings. It reads
`user_id` from the category's test CSV under `--minionerec-dir`, checks the ordered
IDs against the SHA-256 in `upstream.py` and looks up the user for each paired row.
This also works with saved predictions. A `--limit` run compares only the selected
rows against the reference, without a [verdict](#verdict).

For each metric, the report gives the mean paired difference (candidate minus
reference) and a 95% percentile bootstrap interval. Each of 10,000 resamples draws
as many users as appear in the paired rows, with replacement. Each selected user
contributes all their paired rows together, including repeated draws of that user.
Dividing the sum of the differences by the number of interactions in the draw
keeps the same weighting as the reported mean. The seeds are 0-5 for HR at
K = 1, 3, 5, 10, 20, 50 and 6-11 for NDCG, even if shorter lists omit larger K.

## Verdict

`noninferior_at_10` is true when vLLM-GR is no worse than `evaluate.py` at K=10 by more
than the margin: the lower 95% bounds of the HR@10 and NDCG@10 differences must both be
above `-margin` (0.5 points). Otherwise the report says "not shown".
It is `null`, "not evaluated" with the reason, for a partial test split, a row with
fewer than 10 beams, or a beam score that is NaN or infinite, on either side. A file
without `scores`, like `evaluate.py`'s, has nothing to check there. The verdict is also
`null` when a file without `row` labels, again like `evaluate.py`'s, does not hold the
pinned split's histories and targets in order (a SHA-256 in `upstream.py`): users can
share a target, so matching targets do not show that two rows are the same user's. If no
row on one side reaches 10 beams, there is no K=10 to compare: `compare.py` stops with
an error and writes no report.

`evaluate.py` is constrained to the catalog, so the report also withholds the verdict
when any of the first 10 reference predictions in a paired row, after cleaning, is not a
catalog SID. A damaged prediction can replace a reference hit and make the candidate
look better. For a reference that ran without the constraint, pass
`--unconstrained-reference`: SIDs outside the catalog are then scored as misses, and
only an empty prediction withholds the verdict.

- The rule and its margin are fixed in `compare.py`. A run that misses them is reported
  as "not shown", never judged again with another margin.
- K=10 is the largest K that the MiniOneRec paper reports. The report still gives every
  K with its interval.
- 0.5 points is about 3% of the HR@10 these checkpoints reach on these splits.
- The verdict is one-sided on purpose: the two sides score beams by different rules,
  so a difference in either direction is expected
  and reported, and vLLM-GR scoring higher is not a claim of better accuracy.
