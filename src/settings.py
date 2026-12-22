from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path


APP_VERSION = "0.1.0"
SUPPORTED_MOVEMENTS = ("general", "squat", "jump")


@dataclass(frozen=True)
class PaperCategory:
    """A research-library category: what its papers are about, whether the research context uses them and
    whether the chat searches them again for training-advice questions."""

    description: str
    research: bool
    advice: bool = False


@dataclass
class BiomechanicsConfig:
    """Settings for generic measurements and selected movement analysis."""

    # Movement selection
    movement: str = "jump" #general, jump, squat
    start_s: float = 0.0
    end_s: float | None = None

    # Smoothing
    smoothing_method: str = "savitzky_golay"
    smoothing_window_seconds: float = 1 / 6
    smoothing_polynomial_order: int = 2

    def validate(self, duration_s: float) -> None:
        """Check the selected movement and interval against the video duration."""
        if self.movement not in SUPPORTED_MOVEMENTS:
            raise ValueError(f"movement must be one of {', '.join(SUPPORTED_MOVEMENTS)}")
        if not isfinite(self.start_s) or not 0 <= self.start_s < duration_s:
            raise ValueError("start_s must be within the video duration")
        if self.end_s is not None:
            if not isfinite(self.end_s) or not self.start_s < self.end_s <= duration_s:
                raise ValueError("end_s must be after start_s and within the video duration")


@dataclass
class PipelineConfig:
    """Default settings for the pose pipeline and local agent."""

    # Paths
    project_root: Path = Path(__file__).resolve().parents[1]
    wham_root: Path = project_root / "third_party" / "WHAM"
    checkpoint_root: Path = project_root / "checkpoints"
    input_video: Path = project_root / "data" / "inputs" / "multiple_squats.mov"
    output_dir: Path | None = None

    # Pipeline
    person_height_m: float | None = 1.77
    render: bool = False
    render_3d: bool = False
    device: str = "cuda"

    # Biomechanics
    biomechanics: BiomechanicsConfig = field(default_factory=BiomechanicsConfig)

    # Inference
    detection_confidence: float = 0.5
    contact_threshold: float = 0.7
    minimum_frames: int = 30

    # Chat model (Ollama): coaching notes, follow-up chat and rewording the research context
    ollama_host: str = "http://127.0.0.1:11434"
    agent_model: str = "qwen3:8b"
    agent_seed: int = 42

    # Coaching thresholds (provisional)
    high_knee_lift_m: float = 0.10  # Minimum lift of each knee for a high-knee jump
    high_knee_bend_deg: float = 90.0  # Minimum peak bend of each knee for a high-knee jump
    side_difference_m: float = 0.05  # Tolerance for side-to-side distances
    side_difference_deg: float = 5.0  # Tolerance for side-to-side angles

    # Paper search: ColQwen page-image model and how many pages a search returns
    knowledge_model: str = "vidore/colqwen2.5-v0.2"
    retrieval_candidates: int = 30
    retrieval_results: int = 5
    retrieval_per_source: int = 2

    # Research context models: pull research_model with Ollama; the others download on first use
    research_model: str = "hf.co/bartowski/Llama-3.1_OpenScholar-8B-GGUF:Q4_K_M"  # writes the cited findings
    reranker_model: str = "OpenScholar/OpenScholar_Reranker"  # picks the passages
    reranker_tokenizer: str = "BAAI/bge-reranker-large"  # the reranker has no tokenizer of its own
    checker_model: str = "flan-t5-large"  # MiniCheck model that checks each sentence against its source

    # Research context limits
    research_search_pages: int = 10  # pages per search (chat uses retrieval_results)
    research_answer_tokens: int = 1200
    research_context_tokens: int = 16384

    # Paper categories for sources.json; research=True ones are searched for the research context
    paper_categories: dict[str, PaperCategory] = field(default_factory=lambda: {
        "biomechanics_basics": PaperCategory("Textbooks on anatomy, joint angles and kinematics", research=True),
        "movement_research": PaperCategory("Studies of specific movements: jumps, squats, left-right differences", research=True),
        "training_and_coaching": PaperCategory("Training, coaching feedback, training load and recovery", research=True, advice=True),
        "methods_and_statistics": PaperCategory("Modelling software, statistics and measurement reliability", research=False),
        "motion_capture": PaperCategory("Motion-capture software, its accuracy, and reviews of markerless capture", research=False),
    })

    @property
    def research_categories(self) -> tuple[str, ...]:
        """Categories searched for the research context (research=True in paper_categories)."""
        return tuple(name for name, category in self.paper_categories.items() if category.research)

    @property
    def advice_categories(self) -> tuple[str, ...]:
        """Categories the chat also searches for training-advice questions (advice=True in paper_categories)."""
        return tuple(name for name, category in self.paper_categories.items() if category.advice)


config = PipelineConfig()
