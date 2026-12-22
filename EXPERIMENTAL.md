# Trying overlapping ordinary and Beam requests

Experimental branch for [#1269](https://github.com/vllm-project/vllm-gr/issues/1269),
based on main at `4aaaaeca`. A waiting Beam batch pauses the running ordinary
requests. They keep their KV and continue when the batch finishes. See
[the design notes](docs/design/feature/async_scheduling.md#overlapping-ordinary-and-beam-requests).

## Install

Follow the [CUDA guide](docs/getting_started/installation/gpu.md) from this branch:

```bash
git clone -b interleave-greedy-beam https://github.com/lisawocado/vllm-gr.git
cd vllm-gr
python -m pip install 'https://wheels.vllm.ai/86057816a993ee69884bd171e6dc5def9497b5ac/vllm-0.36.0rc0-cp311-abi3-manylinux_2_28_x86_64.whl#sha256=743da6043c5500f4833b239bca3b1dbed42ed4617b69c72778b6880d2eabde78'
VLLM_GR_TARGET_DEVICE=cuda python -m pip install -e .
```

If current main already runs in your environment from a source checkout,
switching that checkout to this branch is enough.

## Start

This config fits about 2,500 input tokens, 500 output tokens and width 50.
Change the values to match your load.

```yaml
# overlap.yaml
max-model-len: 4096
max-num-batched-tokens: 24576  # Cover the summed prompt tokens of your largest prompt list.
max-num-seqs: 64               # Ordinary requests in flight plus the prompts of one Beam list.
attention-config:
  backend: CUSTOM
gr:
  greedy_steps_between_beams: 2  # 0, the default, turns this off.
  beam_width: [50, 50, 50]
  candidate_width: [50, 50, 50]
  max_decode_steps: 3
  beam_batch_sizes: [1, 2, 3, 4, 5, 6, 7, 8]
```

```bash
python -m vllm_gr.entrypoints.cli.main serve MODEL --gr --config overlap.yaml
```

Ordinary and Beam requests can then overlap on `/v1/completions`. If several
Beam prompts are ready together, send them as one request with a list of
prompts, so they share their steps. Every list length you use must be in
`beam_batch_sizes`, and 8 is the maximum. All prompts in a list share the same
Beam settings.

## Known limits

- `greedy_steps_between_beams` is fixed and does not follow the queues. Many
  Beam requests slow down ordinary ones.
- A Beam batch needs one free slot per prompt and enough free KV. Until then,
  running ordinary requests continue and new ones wait.
- When KV is nearly full, the cached prefix of a finished request can be evicted
  before its Beam requests start, and they compute it again.
- Streaming-input requests are still rejected next to Beam requests.
- Tested on one NVIDIA L4 with OneRec-1.7B. MLU is untested, and Ascend rejects
  the setting.
