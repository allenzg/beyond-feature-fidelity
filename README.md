<div align="center">

<img src="docs/assets/banner.svg" alt="Beyond Feature Fidelity: Recovery and Readout Adaptation in Multimodal Large Language Models" width="100%">

# 🔮 Beyond Feature Fidelity

### Recovery and Readout Adaptation in Multimodal Large Language Models

*Better features — better predictions? A controlled study of what recovery and readout adaptation each contribute.*

Zhiliang Zhu<sup>1</sup> · Jiazheng Huang<sup>2</sup> · Chubin Peng<sup>3</sup> · Zijie Yang<sup>4</sup> · Puyue Wang<sup>5</sup> · Yuquan Xue<sup>6</sup> · Dawei Zhao<sup>1,‡</sup>

<sup>1</sup>Harbin Engineering University · <sup>2</sup>South China Normal University · <sup>3</sup>Heilongjiang University of Science and Technology<br>
<sup>4</sup>Sun Yat-sen University · <sup>5</sup>University of Auckland · <sup>6</sup>Nanyang Technological University

<sub>‡ Corresponding author</sub>

<br>

[![Project Website](https://img.shields.io/badge/Project-Website-583C8C?style=for-the-badge&logo=googlechrome&logoColor=white)](https://allenzg.github.io/beyond-feature-fidelity/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-6F4FB0?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](docs/paper.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-Coming%20Soon-3B2763?style=for-the-badge&logo=arxiv&logoColor=white)](#-news--release-schedule)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-C4B0FF?style=for-the-badge&logoColor=black)](https://huggingface.co/allenzhengzz/beyond-feature-fidelity)
[![License](https://img.shields.io/badge/License-Apache--2.0-8F72D1?style=for-the-badge)](LICENSE)

<br>

<img src="docs/assets/logos/heu.png" height="44" alt="HEU">&nbsp;&nbsp;&nbsp;
<img src="docs/assets/logos/scnu.png" height="44" alt="SCNU">&nbsp;&nbsp;&nbsp;
<img src="docs/assets/logos/usth.png" height="44" alt="USTH">&nbsp;&nbsp;&nbsp;
<img src="docs/assets/logos/sysu.png" height="44" alt="SYSU">&nbsp;&nbsp;&nbsp;
<img src="docs/assets/logos/uoa.png" height="44" alt="University of Auckland">&nbsp;&nbsp;&nbsp;
<img src="docs/assets/logos/ntu.png" height="36" alt="NTU Singapore">

</div>

* * *

## 🧭 Overview

Feature recovery pulls corrupted visual features back toward their clean counterparts — but a multimodal model only benefits if its **readout** can use them. We separate the two with a controlled **2 × 2 design**: raw vs. recovered features, read by a frozen clean-trained readout vs. an adapted one, on a shared DINOv3 encoder feeding frozen language models.

<table>
<tr>
<td align="center" width="25%"><b>Downstream MLLMs</b><br><h3>4</h3><sub>LLaVA-1.5 · Qwen2.5-VL<br>Qwen3.5 · OneVision-2</sub></td>
<td align="center" width="25%"><b>Benchmarks</b><br><h3>9</h3><sub>GQA · TextVQA · TallyQA · POPE · VQAv2<br>VizWiz · MMStar · BLINK · NaturalBench</sub></td>
<td align="center" width="25%"><b>Recovery, frozen readout</b><br><h3>6 / 36</h3><sub>model–benchmark pairs improve</sub></td>
<td align="center" width="25%"><b>Readout adapted to recovered</b><br><h3>33 / 36</h3><sub>model–benchmark pairs improve</sub></td>
</tr>
</table>

<p align="center">
  <img src="docs/assets/fig-overview.jpg" width="100%" alt="Controlled evaluation of representation recovery and readout adaptation">
  <br><sub><b>Figure 1.</b> (a) A clean-trained readout P<sub>1</sub> is aligned to LLaVA's native visual path. (b) Corrupted DINOv3 features are recovered and read by the frozen P<sub>1</sub>. (c) The readout is re-aligned to the recovered representation while the recovery module stays frozen.</sub>
</p>

## 📢 News & Release Schedule

- **2026-11** — 📄 Preprint released; [project website](https://allenzg.github.io/beyond-feature-fidelity/) online.
- **2026-11** — 💻 Training / evaluation code and configs for all four model families released.
- **2026-11** — 🤗 LLaVA-1.5 checkpoints (recovery module + P1 / M6 / M7 readouts) released on [Hugging Face](https://huggingface.co/allenzhengzz/beyond-feature-fidelity).
- **2026-11** — 📜 Submitted to arXiv · *identifier pending*

> 🚀 **Coming soon:** the arXiv link and an updated BibTeX entry.

## ✨ Highlights

- 🧬 **Fidelity ≠ utility.** Recovery raises feature similarity, yet under a clean-trained readout it improves only **6 / 36** model–benchmark pairs.
- 🔧 **The readout decides.** Adapting the readout to the *same* recovered features improves **33 / 36** pairs (LLaVA-1.5 GQA: 58.82 → 59.67).
- ⚖️ **Recovery is often optional.** Adapting directly to raw features matches or beats recovery-then-adapt in **26 / 36** pairs.
- 🧪 **Not just distribution matching.** A clean-only continuation control reaches 59.35, short of the 59.67 from mixed clean + corrupted adaptation.
- 📏 **Three measurements.** We recommend reporting feature fidelity, fixed-readout utility and adapted-readout utility separately.

## 🔲 The Controlled 2 × 2 Design

| | 🧊 **Frozen readout** (clean-trained P1) | 🔧 **Adapted readout** |
|:--|:--:|:--:|
| **Raw features** | 🔵 `M1` · 58.99 | 🟢 `M7` · **59.74** |
| **Recovered features** | 🟠 `M4` · 58.82 <sub>(−0.17 vs. M1)</sub> | 🟣 `M6` · 59.67 <sub>(+0.85 vs. M4)</sub> |

<sub>GQA accuracy (%), LLaVA-1.5. `M4 − M1` isolates recovery under a fixed readout; `M6 − M4` isolates the readout change on fixed recovered tokens; `M6 − M7` asks whether recovery still helps after adaptation.</sub>

<p align="center">
  <img src="docs/assets/fig-framework.jpg" width="100%" alt="Three-stage controlled framework">
  <br><sub><b>Figure 2.</b> The three-stage framework: clean interface alignment, feature recovery, and readout adaptation.</sub>
</p>

## 🏆 Evaluation at a Glance

Scores (%) for the four conditions; **bold** = best condition per benchmark. An interactive version with dot plots and effect maps lives on the [project website](https://allenzg.github.io/beyond-feature-fidelity/#results).

<details open>
<summary><b>LLaVA-1.5</b></summary>

| Condition | GQA | TextVQA | TallyQA | POPE | VQAv2 | VizWiz | MMStar | BLINK | NaturalBench |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 🔵 Raw-Frozen (`M1`) | 58.99 | 9.96 | 54.00 | 82.42 | 65.45 | 17.83 | 27.53 | 36.12 | 46.86 |
| 🟠 Recovered-Frozen (`M4`) | 58.82 | 9.57 | 49.01 | 80.91 | 64.62 | 17.29 | 27.38 | **36.14** | 45.69 |
| 🟢 Raw-Adapted (`M7`) | **59.74** | **10.11** | **55.29** | **82.47** | **66.71** | **18.38** | **28.16** | 35.77 | **47.42** |
| 🟣 Recovered-Adapted (`M6`) | 59.67 | 9.97 | 54.74 | 82.18 | 66.53 | 18.28 | 27.71 | 35.12 | 46.92 |

</details>

<details>
<summary><b>Qwen2.5-VL</b></summary>

| Condition | GQA | TextVQA | TallyQA | POPE | VQAv2 | VizWiz | MMStar | BLINK | NaturalBench |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 🔵 Raw-Frozen (`M1`) | 48.34 | 7.62 | 53.97 | 75.24 | 60.83 | 17.23 | 34.22 | 38.52 | 48.45 |
| 🟠 Recovered-Frozen (`M4`) | 47.48 | 6.82 | 48.62 | 74.73 | 57.50 | 13.72 | 33.84 | 37.82 | 46.59 |
| 🟢 Raw-Adapted (`M7`) | 49.66 | **8.70** | 55.38 | 75.87 | **63.40** | **20.06** | **35.53** | 38.79 | **49.61** |
| 🟣 Recovered-Adapted (`M6`) | **49.84** | 8.17 | **55.82** | **76.17** | 62.97 | 18.43 | 35.24 | **39.05** | 49.28 |

</details>

<details>
<summary><b>Qwen3.5</b></summary>

| Condition | GQA | TextVQA | TallyQA | POPE | VQAv2 | VizWiz | MMStar | BLINK | NaturalBench |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 🔵 Raw-Frozen (`M1`) | 54.10 | 10.87 | 60.29 | 83.18 | 68.63 | 20.24 | 39.49 | 41.47 | 62.79 |
| 🟠 Recovered-Frozen (`M4`) | 53.79 | 9.98 | 58.29 | 82.87 | 68.05 | 17.88 | 36.91 | 41.14 | 61.47 |
| 🟢 Raw-Adapted (`M7`) | 54.72 | 11.17 | **60.84** | 83.14 | **69.59** | **21.46** | **40.44** | **42.22** | **63.30** |
| 🟣 Recovered-Adapted (`M6`) | **54.78** | **11.23** | 60.76 | **83.42** | 69.37 | 20.75 | 39.64 | 41.07 | 63.18 |

</details>

<details>
<summary><b>OneVision-2</b></summary>

| Condition | GQA | TextVQA | TallyQA | POPE | VQAv2 | VizWiz | MMStar | BLINK | NaturalBench |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 🔵 Raw-Frozen (`M1`) | 19.76 | 10.11 | 32.77 | 77.16 | 23.36 | 11.30 | 34.44 | 24.88 | 46.77 |
| 🟠 Recovered-Frozen (`M4`) | 21.05 | 10.19 | 33.99 | 77.01 | 24.57 | 10.74 | 33.42 | 25.58 | 44.50 |
| 🟢 Raw-Adapted (`M7`) | 20.93 | **10.44** | 35.64 | **77.84** | 26.05 | **12.32** | **35.80** | **26.55** | **47.71** |
| 🟣 Recovered-Adapted (`M6`) | **21.09** | 10.38 | **36.67** | 77.73 | **26.19** | 11.54 | 35.78 | 25.43 | 47.16 |

</details>

<sub>Machine-readable copy: <a href="docs/results.json"><code>docs/results.json</code></a>. Counts compare point estimates, not statistical significance.</sub>

<p align="center">
  <img src="docs/assets/fig1_dug_teaser.png" width="92%" alt="Fidelity versus utility">
  <br><sub><b>Figure 3.</b> (a) Recovery raises feature similarity. (b) GQA utility moves with the readout, not with recovery. (c) A larger fidelity gain does not give higher accuracy.</sub>
</p>

## 🚀 Quick Start

Run a feature-level check on CPU with the released LLaVA-1.5 weights (Python 3.12):

```bash
git clone https://github.com/allenzg/beyond-feature-fidelity
cd beyond-feature-fidelity
python -m pip install 'torch>=2.6' huggingface_hub

# ≈274 MB: recovery module + P1 / M6 / M7 readouts
hf download allenzhengzz/beyond-feature-fidelity --local-dir ../huggingface

python check_features.py --weights ../huggingface --family llava15 --condition m6   # → (1, 8, 4096)
python scripts/iclr_v2/test_eval_gqa.py
```

The example applies the released recovery module and readout to eight synthetic 1,024-dimensional DINOv3 tokens. `--condition` selects a cell of the 2 × 2 design:

| Flag | Condition | Recovery | Readout |
|:--|:--|:--:|:--|
| `m1` | 🔵 Raw-Frozen | – | clean-trained P1 |
| `m4` | 🟠 Recovered-Frozen | ✓ | clean-trained P1 |
| `m7` | 🟢 Raw-Adapted | – | adapted to raw features |
| `m6` | 🟣 Recovered-Adapted | ✓ | adapted to recovered features |

Configurations for Qwen2.5-VL, Qwen3.5 and OneVision-2 are included for researchers who provide their own checkpoints.

## 🛠️ Training & Evaluation

```bash
python -m pip install -r requirements.txt

# data + caches
python -m scripts.iclr_v2.build_gqa_official_manifests --help
python -m scripts.iclr_v2.build_dino_cache --help
python -m scripts.iclr_v2.extract_native_tokens --help

# train a readout (here: M6, recovered-adapted)
python -m scripts.iclr_controls.train_projector_control \
  --config configs/iclr_v2/llava15/llava15_m6_v2.json --seed 123

# GQA predictions + scoring
python -m scripts.iclr_v2.generate_gqa_predictions --model-family llava15 \
  --config configs/iclr_v2/llava15/llava15_m6_v2.json \
  --output-jsonl predictions.jsonl --summary-json summary.json
```

<details>
<summary><b>Details</b></summary>

- Run scripts from the checkout root. The JSON configs under `configs/iclr_v2` define target caches, split IDs, initialization weights and the training schedule for each family. Copy the model repository's `data/` and `outputs/` folders into the checkout to keep the original relative paths.
- The full image pipeline also needs locally obtained image data and base models. Use the original GQA balanced question files and images with the manifest builder, build DINOv3 features with `build_dino_cache.py`, and build target tokens with `extract_native_tokens.py`.
- The prediction launcher reads local backbone snapshots under `models/` and accepts model paths on the command line. The GPU pipeline needs a Transformers build that exposes `Qwen3_5ForConditionalGeneration` and the selected family's native model support. Feature-level checks need PyTorch only.
- The included evaluation launcher covers GQA. The nine-benchmark table is transcribed from the manuscript.

</details>

## 👥 Authors

| Author | Affiliation | Role |
|:--|:--|:--|
| Zhiliang Zhu | Harbin Engineering University | First author |
| Jiazheng Huang | South China Normal University | Author |
| Chubin Peng | Heilongjiang University of Science and Technology | Author |
| Zijie Yang | Sun Yat-sen University | Author |
| Puyue Wang | University of Auckland | Author |
| Yuquan Xue | Nanyang Technological University | Author |
| Dawei Zhao | Harbin Engineering University | Corresponding author ‡ |

## 📁 About This Repository

| Resource | Link |
|:--|:--|
| 🌐 Project website | [allenzg.github.io/beyond-feature-fidelity](https://allenzg.github.io/beyond-feature-fidelity/) |
| 📄 Paper (PDF) | [`docs/paper.pdf`](docs/paper.pdf) |
| 🤗 Model weights | [allenzhengzz/beyond-feature-fidelity](https://huggingface.co/allenzhengzz/beyond-feature-fidelity) |
| 📦 Checkpoint guide | [`docs/weights.md`](docs/weights.md) |
| 🔬 Native CLIP follow-up | [`supplementary/native-clip`](supplementary/native-clip/README.md) |
| 📊 Main-table scores | [`docs/results.json`](docs/results.json) |

```text
beyond-feature-fidelity/
├── check_features.py           # CPU sanity check with released weights
├── configs/iclr_v2/            # per-family configs (llava15, qwen25, qwen35, onevision2)
├── scripts/
│   ├── iclr_controls/          # readout (projector) training
│   └── iclr_v2/                # caches, recovery training, GQA prediction + scoring
├── supplementary/native-clip/  # native CLIP follow-up (2,400 GQA images)
└── docs/                       # project website (GitHub Pages), paper, results.json
```

## 📝 Citation

```bibtex
@misc{zhu2026beyond,
  title  = {Beyond Feature Fidelity: Recovery and Readout Adaptation in Multimodal Large Language Models},
  author = {Zhiliang Zhu and Jiazheng Huang and Chubin Peng and Zijie Yang and Puyue Wang and Yuquan Xue and Dawei Zhao},
  year   = {2026},
  url    = {https://allenzg.github.io/beyond-feature-fidelity/}
}
```

## 📬 Contact

Questions and issues are welcome via [GitHub Issues](https://github.com/allenzg/beyond-feature-fidelity/issues), or by email: [`zhuzhiliang@hrbeu.edu.cn`](mailto:zhuzhiliang@hrbeu.edu.cn) · [`hjz839140159@gmail.com`](mailto:hjz839140159@gmail.com)

## 📄 License

Code and weights: [Apache-2.0](LICENSE) · Paper: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
