# Biomech Coach

> **Beta release** — Biomech Coach is under active development.

Biomech Coach is a local movement-analysis agent that you can extend with your
own movements and research papers. All models run on your machine, so videos,
results and chats stay on it.

From a video recorded with one camera, it estimates the person's 3D pose,
measures joint angles, heights and timing, and detects the repetitions and phases
of a movement (squat and jump are included). A local language model then writes
coaching notes from these measurements, adds research context cited from your
paper library, and answers follow-up questions in a chat.

The system combines pretrained computer vision models with open-weight language
models, without additional fine-tuning. Retrieval-augmented generation (RAG)
supplies relevant evidence from a curated local research library, with verified
citations.

How it works:

1. **Track your movement.** The app detects the person using YOLOv8, estimates 2D
   body landmarks with ViTPose and reconstructs the motion in 3D using WHAM.
2. **Measure your technique.** It calculates joint angles, body positions and
   movement timing, identifying repetitions and their key phases.
3. **Understand your performance.** View measurement comparisons, charts and key
   moments, with personalized coaching observations based on your results.
4. **Explore the science.** Get relevant research findings and coaching guidance
   from the local paper library, with verified citations.
5. **Ask questions.** Use the built-in chat to explore your measurements,
   understand biomechanical concepts and discuss ways to improve your technique.

All results are estimates from video. They are not force, clinical or injury-risk
measurements.

## Demo

https://github.com/user-attachments/assets/f3fa449f-b8f8-4eae-9d42-24407d64a63b


## Contents

- [Requirements](#requirements)
- [Install](#install)
- [Run the app](#run-the-app)
- [Settings](#settings)
- [Research library](#research-library)
- [Add a movement](#add-a-movement)
- [Evaluation](#evaluation)
- [Project layout](#project-layout)
- [License](#license)

## Requirements

- Linux with an NVIDIA GPU and CUDA 12.8. To use another setup, adapt the PyTorch
  packages in `requirements.txt`.
- Python 3.11 (conda is used below)
- [Ollama](https://ollama.com/download)
- A free account at [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de) and
  [smplify.is.tue.mpg.de](https://smplify.is.tue.mpg.de) for the SMPL body model

## Install

Run all commands from the project root.

**1. Python environment**

```bash
conda create -n biomech-engine python=3.11
conda activate biomech-engine
python -m pip install -r requirements.txt
```

**2. WHAM and the pose models**

```bash
git clone https://github.com/yohanshin/WHAM.git third_party/WHAM
cd third_party/WHAM && bash fetch_demo_data.sh && cd ../..
```

The script asks for your SMPL login and downloads the WHAM checkpoints and body
models. Copy them, and the ViTPose model
[usyd-community/vitpose-plus-large](https://huggingface.co/usyd-community/vitpose-plus-large),
into `checkpoints/` like this:

```text
checkpoints/
├── huggingface/vitpose-plus-large/     config.json, preprocessor_config.json, model.safetensors
└── wham/
    ├── yolov8x.pt
    ├── hmr2a.ckpt
    ├── wham_vit_bedlam_w_3dpw.pth.tar
    └── body_models/
        ├── smpl/SMPL_NEUTRAL.pkl
        ├── smpl_mean_params.npz
        ├── J_regressor_wham.npy
        ├── J_regressor_h36m.npy
        └── J_regressor_feet.npy
```

If a file is missing, the app lists it when you analyze a video.

**3. Language models**

Start Ollama, then pull the chat model and the research model:

```bash
ollama pull qwen3:8b
ollama pull hf.co/bartowski/Llama-3.1_OpenScholar-8B-GGUF:Q4_K_M
```

The paper-search, reranker and checker models download automatically the first
time they are used.

**4. Research library**

Download the papers listed in `data/knowledge/sources.json` and build the
search index (about 270 MB of PDFs and a 250 MB index):

```bash
PYTHONPATH=src python -m agent.knowledge.library --download   # download the PDFs and verify their checksums
PYTHONPATH=src python -m agent.knowledge.library              # extract the text and create data/knowledge/review/
PYTHONPATH=src python -m agent.knowledge.indexing             # build data/knowledge/index.sqlite
```

Indexing uses the GPU and downloads the search model the first time. If a
download fails or its checksum no longer matches, get the PDF from the paper's
`url` in `sources.json`, save it at its `download.file` path, and run the first
command again.

The research context in the coaching notes and the chat's cited answers need
this library.

## Run the app

```bash
PYTHONPATH=src python -m streamlit run src/ui/app.py
```

Open http://127.0.0.1:8501, then:

1. Upload an MP4 or MOV video and enter the person's height.
2. Choose **General**, **Squat** or **Jump**. For a squat or a jump, select the
   part of the video that contains the movement.
3. Click **Analyze video**.

The app shows the detected repetitions, measurement tables, key-moment images,
coaching notes with research context, and a chat for follow-up questions.
Results are saved in `data/outputs/`.

## Settings

Defaults are in `src/settings.py`:

- **Models:** `agent_model` (chat), `research_model`, `knowledge_model` (paper
  search). Pull a new Ollama model before using it, and rebuild the index if you
  change `knowledge_model`.
- **Search:** how many pages a search returns (`retrieval_results`,
  `research_search_pages`).
- **Paper categories:** `paper_categories`, see [Paper categories](#paper-categories).

The default language models were selected to fit the available hardware. Larger
or more capable local models can be tested, depending on available GPU memory
and computational resources.

## Research library

The papers are listed in `data/knowledge/sources.json`. Their PDFs, text and
search index are built locally, see [Install](#install) step 4.

### Add a paper

1. Put the PDF in `data/knowledge/raw/`.
2. Add an entry to `data/knowledge/sources.json`, using an existing entry as a
   template. Fill in the citation, the PDF path and its SHA-256
   (`sha256sum file.pdf`), and the license with where you verified it. Two fields
   decide when the paper is used:
   - `category`: one of the [paper categories](#paper-categories).
   - `topics`: short keywords such as `jump`, `squat`, `asymmetry`. If the paper
     is about one movement, include its name (from `SUPPORTED_MOVEMENTS` in
     `src/settings.py`). A paper tagged `squat` is then not used for a jump's
     research context.
3. Extract the text:

   ```bash
   PYTHONPATH=src python -m agent.knowledge.library
   ```

4. Open `data/knowledge/review/index.html` to look at pages flagged for review,
   such as figures or credited material. Record any pages to exclude or approve
   in `data/knowledge/review/decisions.json`.
5. Check the text and rebuild the index:

   ```bash
   PYTHONPATH=src python -m agent.knowledge.library --check
   PYTHONPATH=src python -m agent.knowledge.indexing
   ```

Rebuild the index whenever you add or remove papers or change review decisions.

### Paper categories

Each paper has one category for its topic (the kind of study goes in `type`).
Categories are defined in `paper_categories` in `src/settings.py`:

| Category | Contents | Used for research context |
|---|---|---|
| `biomechanics_basics` | Textbooks on anatomy, joint angles and kinematics | yes |
| `movement_research` | Studies of specific movements: jumps, squats, left-right differences | yes |
| `training_and_coaching` | Training, coaching feedback, training load and recovery | yes |
| `methods_and_statistics` | Modelling software, statistics and measurement reliability | no |
| `motion_capture` | Motion-capture software, its accuracy, and markerless capture | no |

The research context under the coaching notes searches only categories with
`research=True`; chat questions search every paper. To add a category, add a line
to `paper_categories` and use its name in `sources.json`. Changing categories
needs only an app restart, not a new index.

## Add a movement

Generic measurements (angles, heights, pelvis movement) work for any video. A
movement adds repetition detection, phases and its own metrics. Squat and jump
are the examples to follow.

**1. Write a detector** in `src/biomech_engine/biomechanics/movements/`, like
`squat.py` or `jump.py`. It takes the same arguments as `detect_squats` and
returns:

- a list with one entry per repetition: `phases` (phase name → frame index),
  `confidence` and `metrics` (its own measurements);
- the frame indices of attempts that started but did not finish.

Shared helpers, such as floor contact, are in `movements/common.py`.

**2. Register it**

- `MOVEMENTS` in `movements/__init__.py`: the report type, the detector, and
  whether short pose gaps are filled before detection.
- `SUPPORTED_MOVEMENTS` in `src/settings.py`: the name shown in the app.

**3. Describe it** in `src/biomech_engine/biomechanics/definitions.py`, keyed by
the report type:

| Setting | What it defines |
|---|---|
| `MOVEMENT_TYPES` | Display name, and why an unfinished attempt was left out |
| `PHASE_DEFINITIONS` | Each phase: name, definition, and `key_moment: True` to show its frame as an image |
| `INTERVAL_DEFINITIONS` | Spans between phases, such as descent or flight. A `preparation` interval is required |
| `SECTION_ORDER` | Order of phases and intervals in the tables |
| `POST_EVENT_SAMPLES` | Optional posture sample shortly after a phase, such as after landing |
| `METRIC_DEFINITIONS` | One entry per metric the detector returns (see below) |

Each entry in `METRIC_DEFINITIONS` has:

| Field | Required | Purpose |
|---|---|---|
| `display_name`, `unit`, `definition` | yes | Shown in tables, coaching notes and chat. Units: `m`, `s`, `ms`, `deg` |
| `group` | yes | Table section. It must also be listed in `METRIC_GROUPS` |
| `highlight` | no | Marks the main metrics, best two per movement. They are shown as summary figures at the top of the results and as the first coaching card |
| `comparison_note` | no | How to read higher and lower values, for example "a smaller bend means a straighter knee" |
| `scope` | no | What the metric spans (`quantity`, `start`, `end`), so the chat can tell apart similar metrics |
| `peak_during` | no | The interval a peak metric is taken from |

Posture at each phase, interval measurements and timing are computed from these
definitions. The tables, coaching notes and chat read everything from the
report, so a new movement needs no changes to the app or the agent.

## Evaluation

The evaluations check chat answers and research citations against saved
measurements and the local library. They do not measure pose-estimation accuracy.

### Test the chat with your own videos

The 42 example questions in `data/evaluation/chat_cases.json` cover jump, squat
and general analysis. The original videos and reports are private local files
and are not included in Git.

1. Analyze your own videos using the app and locate each saved
   `data/outputs/<analysis>/biomechanics.json`.
2. Set the suite's `report` path to your default report. A question can specify
   its own `report` path to test another video.
3. Adapt the example questions and expected values to your reports, or replace
   the `cases` list with your own tests.

For example, the following two cases test a measured quantity and a literature
question. Adjust the paths and the expected flight time to match your analysis.

```json
[
  {
    "id": "my-flight-time",
    "question": "What was the flight time of Jump 1?",
    "route": "lookup",
    "include": [["0.497"]],
    "cite": false
  },
  {
    "id": "my-squat-depth",
    "report": "data/outputs/my_squat/biomechanics.json",
    "question": "How do research papers define squat depth?",
    "route": "research",
    "cite": true,
    "cite_any": ["28-squat-terminology", "38-squat-biomechanics"]
  }
]
```

The optional checks are:

| Field | What it checks |
|---|---|
| `include` | At least one string from each inner list appears in the answer |
| `match` / `not_match` | Required or forbidden regular expressions |
| `cite` / `cite_any` | Whether citations are required or forbidden, and which papers may satisfy the requirement |
| `route` | Expected chat route (e.g. `lookup`, `interpret`, `research` or `clarify`) |
| `previous_questions` | Earlier questions to ask before evaluating a follow-up |
| `general` | Set to `true` to test whole-recording measurements without repetition detection |

Use the source IDs in `data/knowledge/sources.json` for `cite_any`.
Run the cases you have adapted, or run the entire suite once all report paths
and expected values are ready:

```bash
PYTHONPATH=src python -m agent.evaluation.chat --case my-flight-time --label my-test
PYTHONPATH=src python -m agent.evaluation.chat --label my-suite
```

### Test the research context

The examples in `data/evaluation/research_cases.json` specify coaching
observations and papers expected to support them. Adapt these when adding
movements or changing the paper library.

```bash
PYTHONPATH=src python -m agent.evaluation.research --runs 1
```

Both runners support `--case <id>` to select individual cases and `--runs N` to
repeat them. Results include generated answers, verification details and timing
in `data/evaluation/results/` (not tracked in Git). These checks help identify
regressions, but passing them does not guarantee every answer is correct.

## Project layout

```text
src/
├── settings.py            defaults: movements, models, paper categories
├── biomech_engine/        video → pose → measurements → report
│   ├── pose/              ViTPose and WHAM
│   └── biomechanics/      measurements, movement detectors, definitions, report
├── agent/
│   ├── coaching/          coaching notes, chat routing and answer checks
│   ├── research/          cited research context
│   ├── knowledge/         paper library and search index
│   └── evaluation/        test runners
└── ui/                    Streamlit app
data/
├── inputs/, outputs/      videos and saved results
├── knowledge/             paper catalogue, PDFs, text and index
└── evaluation/            test cases and results
```

## License

Biomech Coach's original source code is licensed under the [MIT License](LICENSE).
Third-party software, models and research papers are subject to their own
licenses.

| Component | Upstream license or terms |
| --- | --- |
| WHAM | [MIT (source code)](https://github.com/yohanshin/WHAM/blob/main/LICENSE) |
| HMR 2.0 (4D-Humans) | [MIT (source code)](https://github.com/shubham-goel/4D-Humans/blob/main/LICENSE.md) |
| SMPL | [Non-commercial model license](https://smpl.is.tue.mpg.de/modellicense.html) |
| ViTPose++ Large | [Apache 2.0](https://huggingface.co/usyd-community/vitpose-plus-large) |
| Ultralytics YOLOv8 | [AGPL-3.0 or Enterprise License](https://www.ultralytics.com/license) |
| Qwen3 8B | [Apache 2.0](https://huggingface.co/Qwen/Qwen3-8B) |
| OpenScholar 8B | [Apache 2.0 as declared by OpenScholar](https://huggingface.co/OpenSciLM/Llama-3.1_OpenScholar-8B), with underlying [Llama 3.1 Community License](https://huggingface.co/meta-llama/Llama-3.1-8B) |
| OpenScholar Reranker | [Upstream model card](https://huggingface.co/OpenSciLM/OpenScholar_Reranker) (MIT in metadata, Apache 2.0 in the description) |
| ColQwen2.5 | [MIT adapters and Qwen Research License for the base model](https://huggingface.co/vidore/colqwen2.5-v0.2) |
| MiniCheck FLAN-T5 Large | [MIT model](https://huggingface.co/lytang/MiniCheck-Flan-T5-Large), [Apache 2.0 code](https://github.com/Liyan06/MiniCheck/blob/main/LICENSE) |

Downloaded checkpoints may have additional terms. The SMPL license restricts
commercial use, and using YOLOv8 in a combined or derivative work may require
AGPL-3.0 compliance or a separate commercial license. Review upstream terms
before distributing or using the complete application commercially.

Individual research paper licenses are recorded in
[data/knowledge/sources.json](data/knowledge/sources.json).
