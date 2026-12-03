# HCU patches against NVIDIA main

Validated on 2026-12-03 against these pinned revisions:

- Megatron Bridge: `6d9fdede29f6baad1a37b3502d35deac2770b5ee`
- Megatron-LM: `d6679f488a4091ed5fd2622cc3aadf08bb402569`
- Original HCU `dev`: `c0780f9b313f95a6cdf1277d7e141c4c260639ea`

Outside `examples_hcu`, this branch matches the NVIDIA revision exactly,
including the Megatron-LM gitlink. Patches remain unapplied in the committed
source tree; the training launch scripts apply them at runtime.

## Patch compatibility

| Patch | Independent apply/reverse | Combined application |
| --- | --- | --- |
| `bridge_common_utils.patch` | Passed | Passed |
| `bridge_local_hf_path.patch` | Passed | Passed |
| `conversion_manual_executor.patch` | Passed | Passed |
| `megatron_hip_dsa.patch` | Passed | Passed |
| `megatron_hip_mhc.patch` | Passed | Passed |
| `profiler_annotate.patch` | Passed | Passed |

All six patches have refreshed base hashes, contexts and line numbers. The
manual conversion patch was rebased around upstream quantized-export support
and vocabulary padding; both upstream behaviors remain present alongside the
HCU MoE dispatcher overrides and manual launcher.

The original DeepSeek-V4 Flash, GLM-5.3 Flash and Qwen3.8-27B model patches also
apply successfully after the common patches. Their contents are unchanged.

Checks performed in an isolated checkout:

- Actual `git apply --check`, application, reverse checks and reverse application
  for every common patch, both independently and in filename order.
- Actual `patch_apply.sh` and `patch_revert.sh` execution, including applying
  twice to check idempotence and reverting all patches to a clean tree.
- Python syntax compilation of every patched Python file, including model
  patches, and `bash -n` for all 12 HCU scripts and patched `convert.sh`.
- 10 focused conversion checks: launcher-to-worker argument forwarding,
  quantized export together with MoE overrides, vocabulary padding in builder
  and provider paths, manual rendezvous validation, dry runs and exit failures.
- 71 upstream argument/launcher tests passed. Two Linux container-path tests
  were excluded on Windows. Worker/utility tests requiring PyTorch could not
  run in this local environment.

Full `pre-commit run --all-files` was executed. It reports existing lint and
formatting issues in `data_preparation/prepare_pile10k.py` and
`data_preparation/prepare_wikitext103.py`; those files remain unchanged from
the original HCU branch.

## Cluster verification

On a fresh Linux checkout with the matching HCU runtime installed:

```bash
git submodule update --init --recursive
for p in examples_hcu/commom_patch/*.patch; do
    bash examples_hcu/commom_patch/patch_apply.sh "$p"
done
```

Then use one of the existing model launch scripts. A second application of
the common patches is safe. Revert in reverse order when returning to the
unpatched source tree; revert the selected model patch first if it was applied.

These checks establish patch compatibility and launcher behavior. HCU kernels,
multi-node conversion and training accuracy/performance still require cluster
tests with the actual dependencies and hardware.
