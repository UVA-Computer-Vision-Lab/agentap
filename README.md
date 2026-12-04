<div align="center">
<img src=".github/assets/title.png" alt="Tracking Any Point with Agentic Visual Reasoning" width="100%">

<p>
  <a href="https://xuweiyichen.github.io/">Xuweiyi Chen</a><sup>*‡<img src=".github/assets/uva.svg" alt="University of Virginia" height="11"></sup> &nbsp;·&nbsp; <a href="https://yaojin17.github.io/">Jin Yao</a><sup>*<img src=".github/assets/uva.svg" alt="University of Virginia" height="11"></sup> &nbsp;·&nbsp; <a href="https://linzhanmou.com/">Linzhan Mou</a><sup>*<img src=".github/assets/princeton.svg" alt="Princeton University" height="9"></sup> &nbsp;·&nbsp; Lei Gong<sup>*<img src=".github/assets/uva.svg" alt="University of Virginia" height="11"></sup> <br>
  <a href="https://lsn33096.github.io/">Di Liu</a><sup><img src=".github/assets/meta.svg" alt="Meta" height="7"></sup> &nbsp;·&nbsp; <a href="https://holmes969.github.io/">Cheng Zhang</a><sup><img src=".github/assets/meta.svg" alt="Meta" height="7"></sup> &nbsp;·&nbsp; <a href="https://mars-tin.github.io/">Ziqiao Ma</a><sup><img src=".github/assets/umich.svg" alt="University of Michigan" height="9"></sup> &nbsp;·&nbsp; <a href="https://sihanxu.me/">Sihan Xu</a><sup><img src=".github/assets/umich.svg" alt="University of Michigan" height="9"></sup> &nbsp;·&nbsp; <a href="https://adamharley.com/">Adam W. Harley</a><sup><img src=".github/assets/meta.svg" alt="Meta" height="7"></sup> <br>
  <a href="https://jasonqsy.github.io/">Shengyi Qian</a><sup>†<img src=".github/assets/meta.svg" alt="Meta" height="7"></sup> &nbsp;·&nbsp; <a href="https://www.cs.virginia.edu/~zc3bp/">Zezhou Cheng</a><sup>†<img src=".github/assets/uva.svg" alt="University of Virginia" height="11"></sup>
</p>

<p><img src=".github/assets/uva.svg" alt="University of Virginia" height="15"> University of Virginia &nbsp;·&nbsp; <img src=".github/assets/meta.svg" alt="Meta" height="10"> Meta &nbsp;·&nbsp; <img src=".github/assets/princeton.svg" alt="Princeton University" height="12"> Princeton University &nbsp;·&nbsp; <img src=".github/assets/umich.svg" alt="University of Michigan" height="12"> University of Michigan</p>

<p><sup>*</sup>Equal contribution &nbsp;·&nbsp; <sup>‡</sup>Project lead &nbsp;·&nbsp; <sup>†</sup>Equal advising</p>

<p>
  <a href="https://agentap.cs.virginia.edu/"><strong>Project Page</strong></a>
  &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2611.34943"><strong>Paper</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/uva-cv-lab/TrackingBench"><strong>TrackingBench</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/uva-cv-lab/EgoTAP-4D"><strong>EgoTAP-4D</strong></a>
  &nbsp;·&nbsp;
  <a href="https://agentap.cs.virginia.edu/demo/"><strong>Demo</strong></a>
  &nbsp;·&nbsp;
  <a href="https://agentap.cs.virginia.edu/leaderboard/"><strong>Leaderboard</strong></a>
</p>

<img src=".github/assets/earth.gif" alt="Four points on the Americas as the Earth turns: AllTracker (middle) keeps them on the edge while they are hidden and then loses them; AgenTAP (right) calls them hidden and finds them again" width="100%">
</div>

## Updates

- **2026-12-04:** the [paper](https://arxiv.org/abs/2611.34943) is on arXiv.
- **2026-12-03:** the code is released: the TrackingBench evaluation framework and the AgenTAP agent.

## Overview

A general-purpose vision-language model (VLM) can surpass expert vision models in point localization and visibility prediction through agentic visual reasoning, without correspondence-specific fine-tuning. We introduce **AgenTAP**, an agent that directly predicts point coordinates and visibility and actively checks its own answers. Starting from its own estimate, the VLM autonomously chooses what to inspect and uses the resulting evidence to verify point identity and refine its predictions.

![TrackingBench queries from six domains, played from the reference frame to the target frame with the ground-truth track](assets/tracks.gif)

## Release

- [x] [TrackingBench dataset](https://huggingface.co/datasets/uva-cv-lab/TrackingBench) on Hugging Face
- [x] [TrackingBench evaluation framework](trackingbench/)
- [x] [AgenTAP agent](agentap/), with the [expert candidates](https://huggingface.co/datasets/uva-cv-lab/AgenTAP-candidates)
- [ ] EgoTAP-4D construction pipeline

## Getting started

```bash
git clone https://github.com/UVA-Computer-Vision-Lab/agentap.git
cd agentap
pip install -e .

trackingbench download
export OPENAI_API_KEY=...
trackingbench run --model configs/models/gpt-6-astra.yaml --out runs/gpt-6-astra
```

To score the output of your own method:

```bash
trackingbench evaluate predictions.jsonl
```

See [trackingbench/README.md](trackingbench/README.md) for the data format, the model configs, the metrics, and how to
build the images of the three TAPVid-3D sources.

To run the agent, with the expert candidates (`agentap`) or with the image tool alone (`tools`):

```bash
agentap download                   # the expert candidates
bash agentap/harness/build_sif.sh  # the agent's container (needs Apptainer)
agentap run --agent configs/agents/gpt-6-astra.yaml --protocol agentap --out runs/gpt-6-astra-agentap
```

[agentap/README.md](agentap/README.md) covers the agent CLIs it needs (Codex, Claude Code), the configs, the sandbox
and the full-video protocol.

## Citation

```bibtex
@article{chen2026tracking,
  title   = {Tracking Any Point with Agentic Visual Reasoning},
  author  = {Chen, Xuweiyi and Yao, Jin and Mou, Linzhan and Gong, Lei and Liu, Di and Zhang, Cheng and Ma, Ziqiao and Xu, Sihan and Harley, Adam W. and Qian, Shengyi and Cheng, Zezhou},
  journal = {arXiv preprint arXiv:2611.34943},
  year    = {2026}
}
```

TrackingBench is built from 13 existing benchmarks. Please cite them too. The
[dataset card](https://huggingface.co/datasets/uva-cv-lab/TrackingBench#sources-and-citation) lists them.

## License

The code is under the [MIT license](LICENSE). The TrackingBench data follows the terms of its source datasets.
