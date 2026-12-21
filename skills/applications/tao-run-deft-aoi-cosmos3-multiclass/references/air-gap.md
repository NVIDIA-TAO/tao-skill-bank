# Air-Gapped Cosmos3 DEFT AOI

Enable air-gap mode when `AIR_GAPPED=1` is present, the user explicitly asks
for offline/air-gapped execution, or the harness reports restricted
networking. Resolve this before dependency checks; never probe the network to
infer the mode.

Air-gap mode is valid only when every selected platform input is already
visible from the compute frame:

- the model skill's resolved Framework image for preparation and model actions,
  plus the data-services image and the mining encoder;
- the selected Cosmos3 native Omni source, the packaged Qwen3-VL architecture
  mapping, and either a verified prepared PTM or enough local cache/storage to
  run `prepare_cosmos3_vlm_checkpoint.py` without network access;
- Proxy, Benchmark, Mining JSON and all referenced images;
- selected platform native CLI and GPU runtime;
- host Python with `numpy`, `pyarrow` and `yaml`.

Pass helper `--backend cosmos-framework`; its `--runtime-image` and
`--runtime-image-digest` use the same immutable Framework image that runs Train,
Evaluate, and Inference.

In air-gap mode:

- initialize state with `--network-mode airgap` and its activation source;
  after initialization run local external commands through
  `"$PYTHON" scripts/deft_exec.py`, which injects offline variables and enforces
  `--pull=never` for direct Docker/Podman runs;
- do not run image pulls, package installs, Hugging Face downloads, S3 staging,
  or credential login. This explicitly prohibits `pip`, `pip3`, `uv`, `conda`,
  `apt` and package-manager commands, even as a probe or retry.
- use `bash scripts/deft_python.sh` to select an already-provisioned interpreter; if
  no candidate provides `numpy`, `pyarrow` and `yaml`, report those imports and stop;
- keep `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` set for checkpoint
  preparation, Framework, and mining runs;
- leave both `HF_TOKEN` and its legacy alias `HUGGING_FACE_HUB_TOKEN` unset
  when local assets are sufficient; clearing only one still leaves a usable
  token in the environment for `huggingface_hub` to pick up;
- use storage tier A and verify every mount/path before the launch review;
- stop on a missing asset instead of substituting a model, image, evaluator, or
  reduced workflow.

The same user gate, job-record ordering, four verbs, state contract, frozen
Benchmark hash, and multi-class annotation contract still apply.
Never read `references/network-bootstrap.md` in this mode.
