# Decision-aware pruning for efficient typed decision models

Sivangi Chatterjee, Amit Ramasubramanian, Tien Dee Lin · ESE 6800

[**Open in Google Colab**](https://colab.research.google.com/github/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/blob/reproducible-submission/submission/reproduce.ipynb) and choose **Runtime → Run all**. Colab downloads the small submission folder. The default CPU run rebuilds the main comparisons below from saved predictions and timings. Optional GPU settings run fresh inference for pruning with compensation and question packing.

## What this project does

OmniJev-0.8B is a typed decision model. It adds a LoRA adapter and small decision heads to the Qwen3.5-0.8B vision-language backbone, and it returns a probability for every allowed answer in one forward pass instead of generating text. Each request runs in two stages. The shared input (the image and the question) goes through all 24 decoder layers once as a prefix, and each answer option is then scored in a short branch that continues from the prefix state. In our first profile on an L4 GPU, the prefix and the branches each took about 40% of request time and the vision encoder about 6%. FastJEV, the closest prior work, skips six layers (15 to 20) while scoring answer options and leaves the prefix at full depth. We asked whether we could skip layers in both stages, choosing them by how much skipping them changes the model's answers, and get a larger speedup than FastJEV without losing accuracy. We also measured how much time is saved when several questions about the same image share its computation.

We first tried weight pruning with Wanda, including a decision-aware version that weighted the activation statistics toward answer-option tokens and near-tie decisions. At 2:4 sparsity every Wanda variant lost about 20 points of AI2D accuracy, and PyTorch's 2:4 sparse kernels ran about four times slower than dense kernels at batch size 1 on an L4, so we switched to skipping whole layers. To rank layers, we skipped each of layers 8 to 22 on its own over 600 AI2D and 600 POPE practice questions and counted how many predicted answers changed from the dense model. The eight layers that changed the fewest answers were 15 to 22. The ranked-eight model skips them in both the prefix and the branches, and two ridge-regression maps fit on 64 AI2D and 64 POPE training questions estimate what those layers would have added to the hidden state, one map for prefix tokens and one for answer-option tokens. Each model's POPE yes/no cutoff is set on separate calibration data. On the held-out test of 1,884 AI2D and 7,756 POPE questions (T4, FP16), the ranked eight with compensation ran 1.26X faster than dense OmniJev, compared with 1.08X for FastJEV 6. Its accuracy differed from FastJEV 6 by +1.80 points on AI2D and −0.22 points on calibrated POPE, within the one-point loss margin set for this comparison. For requests, answering up to 16 yes/no questions about one POPE photo in a single pass gave a median 6.92X speedup for the full model with all 640 answers unchanged. Reusing a saved image state across separate requests gave 1.04X on AI2D and 1.20X on POPE and changed none of the 1,200 answers we checked.

## What you will reproduce

OmniJev answers multiple-choice questions about AI2D diagrams and yes/no questions about POPE photos. Full (dense) OmniJev runs all 24 layers. The FastJEV 6 baseline skips six layers when scoring answer options.

| Experiment | Result to look for |
| --- | --- |
| Skip layers for one question | On the held-out T4 test, the ranked eight with compensation achieved **1.26X** speedup over the full model. Against FastJEV 6, accuracy changed by **+1.80 points on AI2D** and **−0.22 points on calibrated POPE**. The ranked-six primary comparison fell short on AI2D. |
| Pack questions about one photo | From 1 to 16 questions per request, the median paired speedup was **6.92X** for the full model and **6.41X** with six layers skipped in both stages. Each configuration matched all **640** of its own single-question answers. |
| Reuse an image across requests | For the full model, slide 16 reports **1.53X on AI2D and 1.95X on POPE** for single-pass reuse. The archived T4 follow-up gives **1.53X and 1.96X** when the notebook weights first and repeat request times. Exact reuse gives **1.04X and 1.20X**. |

## Run locally

Use Python **3.10–3.13**. Download and unzip this branch or clone it with the commands below. Work inside `submission/`. You can copy this folder to another computer. After installation, the default notebook runs offline.

```sh
git clone --depth 1 --single-branch --branch reproducible-submission https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models.git omnijev-repro
cd omnijev-repro/submission
```

**macOS or Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab reproduce.ipynb
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab reproduce.ipynb
```

In JupyterLab choose **Run → Run All Cells**. For an HTML report, use the same environment’s Python with `-m nbconvert --to html --template classic --execute reproduce.ipynb --ExecutePreprocessor.timeout=-1 --output results.html`.

## Run new predictions on a GPU

The main presentation timings used a **16 GB NVIDIA Tesla T4**, FP16 and the recurrent gated delta kernel. The held-out compensation test ran on a Modal T4. To match that GPU configuration on your own Colab account:

1. Open the notebook in Colab. Choose **Runtime → Change runtime type → Python 3 → T4 GPU**. Under **Runtime Version**, select **2026.07** (Python 3.12), then **Save**.
2. Click **Connect** at the top right and wait for the runtime to connect. T4 availability depends on your account. The GPU run prints the device name before installing its libraries.
3. In the first code cell, set one experiment below to `"smoke"` and leave the other at `"off"`. Choose **Runtime → Run all**. For the full experiment, change the same setting to `"full"` and run all cells again.

If the listed Colab version has rotated out, use a runtime with Python 3.11 or 3.12 available. The notebook also checks for these interpreters when the kernel itself uses a newer Python. A local GPU run requires Linux x86-64 and an NVIDIA driver compatible with CUDA 12.6. [Colab runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html)

| Setting | `"smoke"` | `"full"` |
| --- | --- | --- |
| `PRUNING_RUN` | Fit the two compensation maps on the original 64 training questions per task. Evaluate eight held-out questions per task and model. | Evaluate dense OmniJev, FastJEV 6 and ranked eight on 1,884 AI2D and 7,756 POPE questions. Allow hours on one GPU. |
| `PACKING_RUN` | Warm up on one photo, then time two questions on each of two photos. | Repeat the question-packing experiment with three warm-up photos, 40 measured photos, five pack sizes and three model settings. |

The first GPU run downloads public model weights (about 1.9 GB), the required datasets and an isolated CUDA Python environment. Allow additional disk space for PyTorch and its CUDA libraries. Each run prints its output path and saves predictions, timings and environment information there. In Colab, open the **Files** sidebar and expand the downloaded submission folder to find `submission/runs/`. Download the outputs you plan to keep before disconnecting. Set `ESE6800_CACHE` to choose the cache directory or `ESE6800_GPU_PYTHON` to select another installed Python interpreter.

The pruning rerun uses the original test split, frozen POPE offsets and timing questions. It interleaves the three headline configurations. The archived timing run interleaved six. Fresh predictions are compared by question ID. Use the same GPU for speed comparisons, and expect some variation in wall-clock timing. The notebook analyzes cross-request image reuse from saved measurements.

**Verification.** The default notebook ran end to end on macOS with Python 3.10 and 3.13, including an offline run from a clean clone. The Linux GPU dependencies resolved for Python 3.11 and 3.12, the pinned model files passed their checksums, and sample AI2D and POPE inputs loaded. Installing the CUDA stack and running fresh predictions and timings on a T4 remain unverified for this package.

## Where the data came from

The [integrated source commit is 3b368a2](https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/tree/3b368a2729cc5671414bef2bc04ba05a44dbdd9c). The bundled files preserve the question IDs and measurements used for each comparison.

| Included files | Original experiments and logs |
| --- | --- |
| `data/pruning/` | [Layer selection](https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/tree/3b368a2/experiments/layer_selection), [layer-count sweep and original-six test](https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/tree/3b368a2/experiments/layer_curve), [held-out compensation test](https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/tree/3b368a2/iteration_results/iter9_test) |
| `data/requests/` | [Question packing](https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/tree/3b368a2/experiments/c1_packing), [image reuse across requests](https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/tree/3b368a2/iteration_results/c2_followup) |

The public model and datasets used for fresh inference are available here. [OmniJev-0.8B adapter](https://huggingface.co/tinnel123/OmniJev-0.8B) · [Qwen3.5-0.8B backbone](https://huggingface.co/Qwen/Qwen3.5-0.8B) · [FastJEV](https://github.com/JieMaMagic/FastJEV/tree/638f4eb09eb8f44a7f1e8fcadc666e2ab945c205) · [AI2D](https://huggingface.co/datasets/lmms-lab/ai2d) · [POPE](https://huggingface.co/datasets/lmms-lab/POPE)

### Supporting presentation results

Slide 21 compares the original six skipped layers on **T4 and L4** using 40 timed questions per task on each GPU. The **Wanda sparse-kernel benchmark on slide 19 used an L4**. The links below lead to the original experiments. [Input processing profile](https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/blob/3b368a2/omnijev_colab_runner%281%29.ipynb) · [Original and ranked six-layer lists on T4](https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/blob/3b368a2/experiments/layer_selection/held_out_results.csv) · [Wanda weight pruning and earlier L4 timings](https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/blob/3b368a2/iter5_probe_wanda_colab%282%29.ipynb)
