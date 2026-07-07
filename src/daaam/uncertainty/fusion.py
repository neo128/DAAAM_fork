"""Stage-aware multi-view caption fusion (UQ-DAAAM Sec. 4.3, Appendix H).

Consolidates the per-view captions of an object into a single description using
a constrained LLM aggregation step:
  - captions are ordered by acquisition stage (initial first, refinement last);
  - refinement captions are privileged when they conflict with initial ones;
  - unresolved disagreement among initial views is preserved with cautious
    language ("white or gray") rather than collapsed;
  - the LLM may only use information present in at least one source caption.
"""

from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field

from daaam.query_manager.mmllm import Agent
from daaam.utils.logging import PipelineLogger, get_default_logger


DEFAULT_PROMPT_PATH = "config/prompt_templates/caption_fusion_system.txt"


class FusedCaption(BaseModel):
	"""Structured output of the caption fusion LLM call."""
	fused_caption: str = Field(..., description="Consolidated object description.")
	facts_used: List[str] = Field(default_factory=list, description="Facts kept from source captions.")
	facts_omitted: List[str] = Field(default_factory=list, description="Facts dropped during fusion.")


class CaptionFuser:
	"""LLM-based multi-view caption fuser."""

	def __init__(
		self,
		model_name: str = "qwen3.7-plus",
		prompt_path: Optional[str] = None,
		root_dir: Optional[Path] = None,
		logger: Optional[PipelineLogger] = None,
	):
		self.logger = logger or get_default_logger()
		self.model_name = model_name
		prompt_path = prompt_path or DEFAULT_PROMPT_PATH
		p = Path(prompt_path)
		if not p.is_absolute() and root_dir is not None:
			p = Path(root_dir) / prompt_path
		try:
			self.system_prompt = p.read_text()
		except Exception as e:
			self.logger.warning(f"Could not read fusion prompt at {p}: {e}; using built-in default")
			self.system_prompt = _BUILTIN_PROMPT
		self._agent: Optional[Agent] = None

	@property
	def agent(self) -> Agent:
		if self._agent is None:
			self._agent = Agent(model_name=self.model_name, structure=FusedCaption)
		return self._agent

	def fuse(self, captions: List[str], stages: Optional[List[str]] = None) -> FusedCaption:
		"""Fuse ordered multi-view captions into a single object description.

		Args:
			captions: per-view captions (already ordered initial-first).
			stages: optional per-view stage labels ("initial"/"refinement").

		Returns:
			FusedCaption. Falls back to the last caption if the LLM call fails or
			only a single caption is available.
		"""
		captions = [c for c in (captions or []) if c and c.strip()]
		if not captions:
			return FusedCaption(fused_caption="unknown", facts_used=[], facts_omitted=[])
		if len(captions) == 1:
			return FusedCaption(fused_caption=captions[0], facts_used=[captions[0]], facts_omitted=[])

		if stages is None:
			stages = ["initial"] * len(captions)

		lines = []
		for i, (cap, stage) in enumerate(zip(captions, stages)):
			tag = "refinement" if str(stage).lower().startswith("refin") else "initial"
			lines.append(f"[view {i + 1}, {tag}] {cap}")
		user_block = "\n".join(lines)
		prompt = f"{self.system_prompt}\n\nCaptions (in acquisition order):\n{user_block}"

		try:
			result = self.agent.query(prompt)
			if isinstance(result, FusedCaption):
				return result
			# defensive: some providers may return dict-like
			return FusedCaption(**result)  # type: ignore[arg-type]
		except Exception as e:
			self.logger.error(f"Caption fusion failed ({e}); falling back to last caption")
			return FusedCaption(
				fused_caption=captions[-1],
				facts_used=[captions[-1]],
				facts_omitted=captions[:-1],
			)


_BUILTIN_PROMPT = (
	"You consolidate multiple viewpoint captions of the SAME object into one concise "
	"description. Use only facts present in at least one caption; never invent details. "
	"Prefer 'refinement' captions over 'initial' ones on conflict; when only initial "
	"views disagree, preserve the ambiguity with cautious language (e.g. 'white or gray'). "
	"Return JSON with fields fused_caption, facts_used, facts_omitted."
)
