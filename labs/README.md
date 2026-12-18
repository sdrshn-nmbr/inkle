# Can the draft tell NumPy from JAX?

Predict which change will move the score for `.arange` relative to `.load` more. Change `jnp` to `np`, or change `jnp` to `pl`. Keep everything except the draft's previous-token input fixed.

From a fresh checkout, run this with [uv](https://docs.astral.sh/uv/). The first run caches about 233 MB of model data plus the locked Python environment. No accelerator or account is needed.

```bash
git clone --depth 1 --branch wip/inference-dspark-lab https://github.com/sdrshn-nmbr/inkle.git inkle-lab
cd inkle-lab
uv run --frozen python dspark_lab.py
```

**Read the first two examples.** Inkling tokenizes `jnp` as `j` followed by `np`. The Markov head only sees the last token. Changing `jnp` to `np` moves the margin by exactly zero. Changing it to `pl` cuts the margin from +5.10 to +0.89. The head still favors `.arange` in both cases. A large change can leave the winner alone.

Try a case where the sign changes. The correction for `0` over `1` goes from +3.30 after `a[` to −0.47 after `a(`. If the rest of the draft adds a margin of +1 in both cases, which token wins this two-way contest?

```bash
uv run --frozen python dspark_lab.py --pair 'a[' 'a(' 0 1
```

## Rebuild the correction

In [the serving loop](../engine/sglang-jax/python/sgl_jax/srt/models/dspark.py#L739), each of seven steps adds a vector of corrections to its base scores. The winner supplies the previous token for the next step. Read [corrections](../dspark_lab.py) and implement it yourself with one lookup from each matrix and a sum of 256 products. For previous token `p` and candidate `c`, the result is `W1[p] · W2[c]`. To compare two candidates, subtract their corrections. To isolate the effect of replacing `p`, subtract the two margins. The fixed base scores cancel.

The lab reads both matrices from the [released DSpark checkpoint](https://huggingface.co/RadixArk/Inkling-Small-DSpark/tree/736501c3901cfc6bbb53ba382781eb0e5d9ad66a) and the [matching Inkling-Small tokenizer](https://huggingface.co/thinkingmachines/Inkling-Small-NVFP4/tree/b6a99534467840620d411e4cd4ad5819b2610d9c). It rejects any example where joining text changes the token boundary. The independent float32 calculation agreed with Inkle's BF16 JAX head across four inputs and all 201,024 output rows each, including padding. Largest absolute difference on CPU was 0.03125.

### Does the effect survive outside handpicked pairs?

For every adjacent pair in five source files, score the token that actually comes next. Compare with the exact average over shuffles of previous tokens within that file. The stricter control only exchanges previous tokens of the same broad kind, preserving whitespace, identifiers, decimal numbers and other tokens as separate groups. Within each group the average dot product over shuffles equals the dot product of the two average vectors. The [test](../test_dspark_lab.py) checks that shortcut against every permutation of a small example.

| Source | Adjacent pairs | Actual mean | Matched shuffle | Difference |
| --- | ---: | ---: | ---: | ---: |
| Inkle cache update | 2,835 | 3.87 | 0.59 | +3.27 |
| Inkle paged attention | 19,103 | 3.49 | 0.60 | +2.89 |
| Inkle draft | 6,386 | 3.90 | 0.73 | +3.17 |
| Palinkle repair verifier | 1,290 | 4.74 | 0.66 | +4.08 |
| Palinkle megakernel contract | 2,350 | 4.13 | 0.42 | +3.71 |

The average lift was **3.09 logit units** over 31,964 pairs, weighted by pair count. [Full results and file hashes](results.json) include the unrestricted shuffle. To reproduce the last two rows, place [Palinkle at this revision](https://github.com/sdrshn-nmbr/palinkle/tree/bfba63d3f68b93ed3c2237078896655164e13a22) beside Inkle and run the following.

```bash
uv run --frozen python dspark_lab.py --file ../palinkle/src/opjax/pallas/g42_verifier.py --file ../palinkle/src/opjax/pallas/megakernel_contract.py
```

This measures local association on source text. A shuffle can still create impossible token boundaries. Other candidates' scores can rise too. Neither the full draft nor the target generated these files in this experiment. **Acceptance and speed remain open.**

## Follow one bit through the cache

The next exercise uses the same method. Predict what changes, then inspect the result. In [merge_kv](../engine/sglang-jax/python/sgl_jax/srt/mem_cache/memory_pool.py#L56) a key and value each span 128 BF16 elements per head. Starting at the first key, how many bytes away is its value? How far to the next head, token or page?

```bash
uv run --frozen python kv_layout_lab.py --hlo merge.hlo
```

[The layout code](../kv_layout_lab.py) moves the key/value selector from the outermost axis to just above the column bits. The answer in bytes is 256 for value, 512 for head, 4,096 for token and 524,288 for page. The script prints strides in elements. It sends one bit of each source address at a time through the actual compiled packer so BF16 never rounds away the identity of a large index. All 524,288 addresses matched for two contiguous pages of 128 tokens and eight heads.

Find `concatenate` in the compiler output in `merge.hlo` and follow it into the entry computation. On this CPU, copies and conversions occurred inside one loop fusion. Counting source-level reshapes would miss that. Try `--heads 4` and predict which strides halve. These are logical addresses before the slot scatter. Page-table indirection, TPU memory placement and DMA timing need their own measurements.

## Turn the exercises into a serving decision

Use the 2025 CS336 assignments and Spring 2026 CS221M notebooks as techniques. The serving experiments below are adaptations.

| Question | Build on this stack | Evidence to keep |
| --- | --- | --- |
| What can one token change? | [CS336 basics](https://github.com/stanford-cs336/assignment1-basics/tree/430e2c844e29f8aad8f9330e8706db9cb508241f) on embeddings, linear layers and decoding plus [CS221M 3](https://github.com/rkapur102/cs221m-course/blob/main/03_behavioral_analysis.ipynb) on minimal pairs and [6](https://github.com/rkapur102/cs221m-course/blob/main/06_interventions.ipynb) on swapping activations. Start with the head above. | The zero control, a sign change and the full vocabulary comparison. |
| Does that change survive verification? | Use [4](https://github.com/rkapur102/cs221m-course/blob/main/04_probes.ipynb) to predict rejections from the confidence head. Apply [7](https://github.com/rkapur102/cs221m-course/blob/main/07_causal_mediation_analysis.ipynb) and [9](https://github.com/rkapur102/cs221m-course/blob/main/09_counterfactual_design.ipynb) to swap one previous embedding, then separately replay the remaining steps with the changed winner. | On held-out requests, compare identical-token swaps, changed-token swaps and a zeroed correction. Record the first changed proposal and the first target mismatch separately. |
| Is the cost in the layout or the schedule? | Adapt [CS336 systems](https://github.com/stanford-cs336/assignment2-systems/tree/e495ed740080661ab084914674d3e10048778889) profiling, tiled attention and overlap to the JAX packer and Pallas attention kernel. Compare the layout prediction with TPU lowering, then change overlap with layout fixed. | Require matching greedy outputs and cache contents. Measure device time, dispatch gaps, bytes moved and tail latency separately. |
| When is drafting worth paying for? | Borrow the fixed-compute approach from [scaling](https://github.com/stanford-cs336/assignment3-scaling/tree/09d205bde59e5c533368c0209dc86a4d5e4323ea). Give plain decode and draft runs equal chip time at 1, 10 and 48 requests. Predict the crossover on held-out prompt families. | Count committed tokens per request including the anchor. At fixed concurrency, drafting wins when tokens per request per round exceed round time divided by plain step time under matched conditions. Keep repetitive tails separate. |
| Can Palinkle learn the faster implementation? | Use [data](https://github.com/stanford-cs336/assignment4-data/tree/5a5f890cd9b72733e6273a596c40b696df3aa9df) exact and near deduplication before splitting repair trajectories. Apply [alignment](https://github.com/stanford-cs336/assignment5-alignment/tree/eb2c562e05802d3c9ee4c4ec2eec43b104d77e9e) supervised training and group-relative rewards to verifier feedback. | Use [Palinkle's current 50-workload evaluation](https://github.com/sdrshn-nmbr/palinkle/blob/bfba63d3f68b93ed3c2237078896655164e13a22/README.md#next-step). Keep reference solutions out of training, require correctness and real TPU lowering first, then compare speed at the same call limit. |

The next hardware run should pair plain decode, normal DSpark and DSpark with the Markov correction disabled on identical prompts and hardware. Keep the target verifier and tokenizer fixed. Report native tokens per second, time to first token and p95 inter-token delay. A faster draft with a shorter accepted prefix can lose the whole comparison.
