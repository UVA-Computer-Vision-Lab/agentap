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
  <a href="https://agentap.cs.virginia.edu/leaderboard/"><strong>Leaderboard</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/uva-cv-lab/EgoTAP-4D"><strong>EgoTAP-4D Dataset</strong></a>
  &nbsp;·&nbsp;
  <a href="https://agentap.cs.virginia.edu/demo/"><strong>Demo</strong></a>
</p>

<img src=".github/assets/earth.gif" alt="Four points on the Americas as the Earth turns: AllTracker (middle) keeps them on the edge while they are hidden and then loses them; AgenTAP (right) calls them hidden and finds them again" width="100%">
</div>

## Updates

- **[2026-12-04]** Our [paper](https://arxiv.org/abs/2611.34943) is live on arXiv. 📄
- **[2026-12-03]** The [TrackingBench dataset](https://huggingface.co/datasets/uva-cv-lab/TrackingBench) and its [evaluation framework](trackingbench/) are released. 🚀
- **[2026-12-03]** The [AgenTAP agent](agentap/) and its [expert candidates](https://huggingface.co/datasets/uva-cv-lab/AgenTAP-candidates) are released. 🚀

## Overview

**AgenTAP** is a VLM agent that predicts where a point is and whether it is visible, then checks its own answer with an image tool, without correspondence-specific fine-tuning. **TrackingBench** evaluates it on 2,000 point-correspondence queries from 272 real videos. **EgoTAP-4D** is a dataset of 3D point trajectories in long egocentric videos, built with AgenTAP.

![TrackingBench results: average Jaccard of 22 VLMs asked directly, their average Jaccard against occlusion accuracy, and the gain of each model with AgenTAP over the best expert vision model](assets/trackingbench.gif)

## Getting started

```bash
git clone https://github.com/UVA-Computer-Vision-Lab/agentap.git
cd agentap
pip install -e .

trackingbench download
export OPENAI_API_KEY=...
trackingbench run --model configs/models/gpt-6-astra.yaml --out runs/gpt-6-astra --skip-missing-images
```

The images of three TAPVid-3D sources cannot be redistributed, so 595 of the 2,000 queries ship without them.
`--skip-missing-images` runs the other queries and scores those 595 as unanswered. For full results, build the images
first and drop the flag.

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
agentap run --agent configs/agents/gpt-6-astra.yaml --protocol agentap --out runs/gpt-6-astra-agentap --skip-missing-images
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
