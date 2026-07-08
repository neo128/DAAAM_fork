"""Stage-aware multi-view caption fusion (UQ-DAAAM Sec. 4.3, Appendix H).

Consolidates the per-view captions of an object into a single description using
a constrained LLM aggregation step:
  - captions are ordered by acquisition stage (initial first, refinement last);
  - refinement captions are privileged when they conflict with initial ones;
  - unresolved disagreement among initial views is preserved with cautious
    language ("white or gray") rather than collapsed;
  - the LLM may only use information present in at least one source caption.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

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
		# Use plain text output + manual JSON parsing rather than
		# with_structured_output, which is unreliable on some OpenAI-compatible
		# gateways (e.g. DashScope may return a list or chat-message wrapper).
		if self._agent is None:
			self._agent = Agent(model_name=self.model_name)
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
		prompt = (
			f"{self.system_prompt}\n\nCaptions (in acquisition order):\n{user_block}\n\n"
			"Respond with ONLY a single JSON object (no markdown, no prose) with keys "
			"\"fused_caption\" (string), \"facts_used\" (list of strings), "
			"\"facts_omitted\" (list of strings)."
		)

		fallback = FusedCaption(
			fused_caption=captions[-1],
			facts_used=[captions[-1]],
			facts_omitted=captions[:-1],
		)
		try:
			raw = self.agent.query(prompt)
			return self._parse_response(raw, fallback)
		except Exception as e:
			self.logger.error(f"Caption fusion failed ({e}); falling back to last caption")
			return fallback

	def _parse_response(self, raw, fallback: "FusedCaption") -> "FusedCaption":
		"""Robustly parse an LLM response into a FusedCaption.

		Handles plain JSON, markdown-fenced JSON, a JSON list (takes first dict),
		or a chat-message-wrapped payload; falls back to ``fallback`` otherwise.
		"""
		from daaam.utils.language import parse_json

		obj = raw
		if isinstance(raw, str):
			obj = parse_json(raw)
		if isinstance(obj, list):
			obj = next((x for x in obj if isinstance(x, dict) and "fused_caption" in x), None) \
				or (obj[0] if obj and isinstance(obj[0], dict) else None)
		if isinstance(obj, dict) and obj.get("fused_caption"):
			return FusedCaption(
				fused_caption=str(obj.get("fused_caption")),
				facts_used=[str(x) for x in (obj.get("facts_used") or [])],
				facts_omitted=[str(x) for x in (obj.get("facts_omitted") or [])],
			)
		# last resort: if we at least got some text, use it as the fused caption
		if isinstance(raw, str) and raw.strip():
			return FusedCaption(fused_caption=raw.strip()[:300], facts_used=[], facts_omitted=[])
		return fallback

	def fuse_batch(
		self,
		items: List[Tuple[List[str], Optional[List[str]]]],
		max_parallel: int = 8,
	) -> List[FusedCaption]:
		"""Fuse many objects' caption sets concurrently (I/O-bound LLM calls).

		Args:
			items: list of (captions, stages) tuples, one per object.
			max_parallel: max concurrent LLM requests.

		Returns:
			List of FusedCaption in the same order as ``items``.
		"""
		if not items:
			return []
		results: List[Optional[FusedCaption]] = [None] * len(items)

		def _work(idx: int):
			caps, stages = items[idx]
			return idx, self.fuse(caps, stages)

		with ThreadPoolExecutor(max_workers=max(1, max_parallel)) as ex:
			for idx, res in ex.map(_work, range(len(items))):
				results[idx] = res
		return results  # type: ignore[return-value]


_BUILTIN_PROMPT = (
	"You consolidate multiple viewpoint captions of the SAME object into one concise "
	"description. Use only facts present in at least one caption; never invent details. "
	"Prefer 'refinement' captions over 'initial' ones on conflict; when only initial "
	"views disagree, preserve the ambiguity with cautious language (e.g. 'white or gray'). "
	"Return JSON with fields fused_caption, facts_used, facts_omitted."
)
