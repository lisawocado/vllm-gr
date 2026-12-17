# MiniOneRec

MiniOneRec is a Qwen2-based recommendation model that generates the semantic ID
(SID) of the next item a user may want. Its public checkpoints, `Office_ckpt` and
`Industrial_ckpt` in the Hugging Face repository
[`kkknight/MiniOneRec`](https://huggingface.co/kkknight/MiniOneRec), are trained
on the Office Products and Industrial and Scientific categories of Amazon
Reviews 2018. vLLM-GR runs them offline on
[CUDA](../getting_started/installation/gpu.md) through Beam search and the
[constraint table](../configuration/constraint_tables.md), without model code
changes. Ascend NPU has not been run for this model: the Ascend V2 model runner
currently accepts Qwen3 models only.

## Inputs and outputs

The input is a token-id prompt: a fixed instruction followed by the user's
chronological history, written as the SIDs of the items the user interacted
with. The [recipe](../../benchmarks/minionerec/README.md) builds these prompts
with a port of MiniOneRec's `data.py` and checks them against MiniOneRec's own
on every test row; reuse it for your own data rather than writing the prompt by
hand.

The output is a ranked list of SIDs of three tokens each, such as
`<a_12><b_103><c_7>`, with no begin or end sentinel. A SID is not a business
item ID, and some SIDs map to two or three items: resolve them with the
`sid_to_items.json` that the recipe's catalog converter writes.

## Download the model

Download one checkpoint folder at the revision that `upstream.py` pins.
Its `config.json` has `"use_cache": null`, which vLLM 0.34 refuses when it
loads the model. The recipe's prepare step therefore serves a work folder that
links the checkpoint files and sets `use_cache` to `true` in its own copy of
`config.json`; the download itself is not changed. See
[Prepare](../../benchmarks/minionerec/README.md#prepare).

## Model configuration

The settings live in the recipe's `run.py` and follow the
[Beam settings](../configuration/README.md#beam-settings) and the
[constraint table configuration](../configuration/constraint_tables.md#configure-the-engine):

| Setting | Value |
| --- | --- |
| Beam width and candidate width | 50 at each of 3 steps |
| `max_decode_steps` | 3 |
| `constraint_mode` | `table`, built from the category's item info file |
| `BeamSearchParams` | `max_tokens=3`, `begin_token=None`, `end_token=None`, `length_penalty=0.0` |

## Offline inference

Call `GRLLM.beam_search()` with token-id prompts. The recipe's
[Run](../../benchmarks/minionerec/README.md#run) step is a complete example: it
submits the prompts in batches of up to 8 and writes the beams, ranked by
score, to `predictions.json`.

## Online serving

The HTTP path has not been run for this model. For the interface in general,
see the [HTTP Completions API](../serving/completions.md).

## Evaluation

The [recipe](../../benchmarks/minionerec/README.md) runs MiniOneRec's own
`evaluate.py` and vLLM-GR on the same Amazon test rows and compares HR@K and
NDCG@K, with a paired 95% interval for each difference. Its
[verdict](../../benchmarks/minionerec/README.md#verdict) asks whether vLLM-GR is
no worse than `evaluate.py` at K=10 by more than 0.5 points.
A [nightly GPU test](../../benchmarks/minionerec/README.md#ci-accuracy-gate)
holds vLLM-GR's HR@10 and NDCG@10 on both splits to the same margin.

Measured on December 17, 2026 on one NVIDIA A100-SXM4-40GB with vLLM 0.34.0,
CUDA graphs on (replay observed), over the full test splits. Differences are
in percentage points, vLLM-GR minus `evaluate.py`, with paired 95% intervals:

| Split | Rows | Metric | vLLM-GR | `evaluate.py` | Difference |
| --- | --- | --- | --- | --- | --- |
| Office | 4,866 | HR@10 | 0.1679 | 0.1587 | +0.92 [+0.37, +1.48] |
| Office | 4,866 | NDCG@10 | 0.1301 | 0.1247 | +0.54 [+0.25, +0.83] |
| Industrial | 4,533 | HR@10 | 0.1591 | 0.1582 | +0.09 [-0.40, +0.57] |
| Industrial | 4,533 | NDCG@10 | 0.1167 | 0.1176 | -0.09 [-0.34, +0.16] |

vLLM-GR is no worse than `evaluate.py` at K=10 on both splits. The recipe's
report gives every K. On Office vLLM-GR is higher at every K, and only the
HR@3 and HR@5 intervals include zero. On Industrial every interval includes
zero except at K=20, where vLLM-GR is lower: HR@20 -0.60 [-1.17, -0.04] and
NDCG@20 -0.25 [-0.50, -0.01]. Both sides return only SIDs from the catalog,
with 50 distinct beams on every row. Eager mode changes the top-10 set on about
one row in five but moves HR@10 and NDCG@10 by at most 0.04 points.

For context only, the MiniOneRec paper (arXiv 2510.24431, Table 1) reports
HR@10 0.1634 and NDCG@10 0.1242 for Office, and 0.1586 and 0.1167 for
Industrial, without saying which backbone size produced them. The recipe
therefore compares with `evaluate.py` on the same checkpoints and rows.

Speed is reported apart from accuracy. On the same GPU, with a batch size of 8
on both sides and model load included, the whole vLLM-GR command took 189 s
(Office) and 158 s (Industrial), and `evaluate.py` took 776 s and 725 s.

Neither side removes items the user has already seen. On these splits the
target's SID is already in the user's history in 154 of 4,866 Office rows
(3.16%) and 215 of 4,533 Industrial rows (4.74%), and both sides count a hit
there like any other.

The two sides rank beams by different scores, so their top-10 lists differ
even when the metrics agree. See
[Why the rankings differ](../../benchmarks/minionerec/README.md#why-the-rankings-differ).
