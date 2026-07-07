import requests
import base64
from io import BytesIO
from PIL import Image
from typing import List, Union, Optional, Dict, Any, Tuple, Literal
import subprocess
import time
import os
import sys
from pathlib import Path
import signal
import numpy as np
from urllib.parse import urlparse
import shlex
import threading
import gradio as gr
import torch
import io
from openai import OpenAI
import multiprocessing as mp
import requests
import json

# avoid CUDA issues
if mp.get_start_method(allow_none=True) != 'spawn':
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        # If already set, ignore the error
        pass

from daaam.query_manager.mmllm import Agent

from dam import DescribeAnythingModel, disable_torch_init

import sys
from pathlib import Path


class DAMAgentPanoptic:
    """
    A high-performance DAM agent that directly uses the model for panoptic queries
    without server overhead. Handles RGB images and separate masks efficiently.
    """
    
    def __init__(
        self,
        model_path = "nvidia/DAM-3B",
        conv_mode = "v1",
        prompt_mode="focal_prompt",
        **kwargs
    ):
        """
        Initialize the direct DAM agent for panoptic queries.
        
        Args:
            model_path: Path to the model checkpoint or model name (huggingface)
            conv_mode: Conversation mode (e.g., "v1")
            prompt_mode: Prompt mode (e.g., "focal_prompt")
            **kwargs: Additional arguments for model loading
        """
        self.model_path = model_path
        self.conv_mode = conv_mode
        self.prompt_mode = prompt_mode
        
        try:
            
            disable_torch_init()
            self.dam_model = DescribeAnythingModel(
                model_path=model_path,
                conv_mode=conv_mode,
                prompt_mode=f"full+{prompt_mode.replace('_prompt', '_crop')}" if "prompt" in prompt_mode else prompt_mode,
                **kwargs
            )
            print(f"DAM model {self.dam_model.model_name} loaded successfully.")
            
        except ImportError as e:
            raise ImportError(f"Could not import DAM model directly. Make sure the describe-anything package is available: {e}")
    
    def query_panoptic(
        self, 
        image: Image.Image, 
        masks: List[Image.Image], 
        query: str = "Describe the masked region in detail.",
        batch_size: Optional[int] = None,
        temperature: float = 0.2,
        top_p: float = 0.9,
        num_beams: int = 1,
        max_new_tokens: int = 512
    ) -> List[str]:
        """
        Query the DAM model directly with RGB image and separate masks for panoptic segmentation.
        
        Args:
            image: RGB PIL Image as the base image
            masks: List of grayscale mask PIL Images
            query: Query text for description
            batch_size: Optional batch size for processing masks
            temperature: Sampling temperature
            top_p: Nucleus sampling probability
            num_beams: Number of beams for beam search
            max_new_tokens: Maximum number of tokens to generate
            
        Returns:
            List of description strings, one for each mask
        """
        if not masks:
            return []
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        processed_masks = []
        for mask in masks:
            if mask.mode != 'L':
                mask = mask.convert('L')
            processed_masks.append(mask)
        
        if "<image>" not in query:
            query = f"<image>\n{query}"
        
        descriptions = self.dam_model.get_panoptic_descriptions(
            image_pil=image,
            mask_pils=processed_masks,
            query=query,
            streaming=False,
            temperature=temperature,
            top_p=top_p,
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size
        )
        
        for i, desc in enumerate(descriptions):
            print(f"[DAM Panoptic Agent Response - Mask {i}]: {desc}")
        
        return descriptions
    
    def query_single(
        self,
        image: Image.Image,
        mask: Image.Image,
        query: str = "Describe the masked region in detail.",
        temperature: float = 0.2,
        top_p: float = 0.9,
        num_beams: int = 1,
        max_new_tokens: int = 512
    ) -> str:
        """
        Query a single mask on an image.
        
        Args:
            image: RGB PIL Image
            mask: Grayscale mask PIL Image
            query: Query text for description
            temperature: Sampling temperature
            top_p: Nucleus sampling probability
            num_beams: Number of beams for beam search
            max_new_tokens: Maximum number of tokens to generate
            
        Returns:
            Description string
        """
        descriptions = self.query_panoptic(
            image=image,
            masks=[mask],
            query=query,
            temperature=temperature,
            top_p=top_p,
            num_beams=num_beams,
            max_new_tokens=max_new_tokens
        )
        return descriptions[0] if descriptions else ""

    def _find_generate_owner(self):
        """Return the object whose ``generate`` DAM actually invokes.

        For VILA/LLaVA models this is ``self.dam_model.model`` (LlavaLlamaModel),
        which forwards generation kwargs to its inner ``.llm`` and returns the
        result. Falls back to ``self.dam_model`` itself.
        """
        m = getattr(self.dam_model, "model", None)
        if m is not None and hasattr(m, "generate"):
            return m
        if hasattr(self.dam_model, "generate"):
            return self.dam_model
        return None

    def _find_transition_scorer(self, gen_owner):
        """Find an object exposing ``compute_transition_scores``.

        LlavaLlamaModel does not implement it, but its inner ``.llm``
        (LlamaForCausalLM / GenerationMixin) does. Search the generate owner and
        its common inner-LM attributes.
        """
        if gen_owner is None:
            return None
        candidates = [gen_owner]
        for name in ("llm", "language_model", "model", "lm"):
            sub = getattr(gen_owner, name, None)
            if sub is not None:
                candidates.append(sub)
        for c in candidates:
            if hasattr(c, "compute_transition_scores"):
                return c
        return None

    def query_multi_image_multi_mask_with_logprobs(
        self,
        image_mask_pairs: List[Tuple[Image.Image, List[Image.Image]]],
        query: str = "Describe what you see in this region.",
        batch_size: Optional[int] = None,
        auto_batch: bool = True,
        temperature: float = 0.2,
        top_p: float = 0.9,
        num_beams: int = 1,
        max_new_tokens: int = 512,
    ) -> Tuple[List[List[str]], List[List[Optional[float]]]]:
        """Like ``query_multi_image_multi_mask`` but also returns per-caption
        mean per-token log-probabilities (UQ-DAAAM incoherence signal).

        Mechanism: temporarily wraps the underlying HF model's ``generate`` to
        request generation scores (``output_scores=True``) and computes the mean
        log-probability of the selected tokens via ``compute_transition_scores``.
        This is decode-path agnostic, so it works with DAM's custom multi-image
        prompting. If scores cannot be captured (unsupported model, mismatched
        counts, or any error), the corresponding log-probs are returned as None,
        which downstream code treats as gamma = 1 (no incoherence weighting).

        Returns:
            (descriptions, logprobs) with matching List[List[...]] structure.
        """
        gen_owner = self._find_generate_owner()
        scorer = self._find_transition_scorer(gen_owner)
        captured: List[Optional[float]] = []
        orig_generate = None

        if gen_owner is not None and scorer is not None:
            orig_generate = gen_owner.generate

            def patched_generate(*args, **kwargs):
                kwargs["output_scores"] = True
                kwargs["return_dict_in_generate"] = True
                out = orig_generate(*args, **kwargs)

                sequences = getattr(out, "sequences", None)
                if sequences is None:
                    # generate did not honor return_dict_in_generate; pass through.
                    captured.append(None)
                    return out

                # number of sequences produced by this (batched) generate call
                n_rows = int(sequences.shape[0]) if hasattr(sequences, "shape") else 1
                try:
                    scores = getattr(out, "scores", None)
                    if not scores:
                        captured.extend([None] * n_rows)
                    else:
                        trans = scorer.compute_transition_scores(
                            sequences, scores, normalize_logits=True
                        )
                        for row in trans:
                            finite = row[torch.isfinite(row)]
                            captured.append(float(finite.mean().item()) if finite.numel() > 0 else None)
                except Exception as e:
                    print(f"[DAM logprob] Failed to compute transition scores: {e}", flush=True)
                    captured.extend([None] * n_rows)

                # CRITICAL: return the sequences tensor so DAM's downstream
                # tokenizer.batch_decode(output_ids) continues to work unchanged.
                return sequences

            gen_owner.generate = patched_generate

        try:
            descriptions = self.query_multi_image_multi_mask(
                image_mask_pairs=image_mask_pairs,
                query=query,
                batch_size=batch_size,
                auto_batch=auto_batch,
                temperature=temperature,
                top_p=top_p,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
            )
        finally:
            if gen_owner is not None and orig_generate is not None:
                gen_owner.generate = orig_generate

        # Build logprob structure mirroring descriptions.
        total = sum(len(d) for d in descriptions)
        logprobs: List[List[Optional[float]]] = [[None] * len(d) for d in descriptions]
        hooked = gen_owner is not None and scorer is not None
        if hooked and len(captured) == total and total > 0:
            it = iter(captured)
            for i, d in enumerate(descriptions):
                for j in range(len(d)):
                    logprobs[i][j] = next(it)
        elif not hooked:
            print("[DAM logprob] No compatible HF model found; falling back to gamma=1", flush=True)
        else:
            print(
                f"[DAM logprob] Captured {len(captured)} scores for {total} captions; "
                f"falling back to gamma=1",
                flush=True,
            )
        return descriptions, logprobs

    def query_multi_image_multi_mask(
        self,
        image_mask_pairs: List[Tuple[Image.Image, List[Image.Image]]],
        query: str = "Describe what you see in this region.",
        batch_size: Optional[int] = None,
        auto_batch: bool = True,
        temperature: float = 0.2,
        top_p: float = 0.9,
        num_beams: int = 1,
        max_new_tokens: int = 512
    ) -> List[List[str]]:
        """
        Query multiple images with multiple masks efficiently using DAM.
        
        Args:
            image_mask_pairs: List of tuples (image, list_of_masks) where each image is RGB PIL Image
                             and masks are grayscale PIL Images
            query: Query text for description
            batch_size: Optional batch size for processing
            auto_batch: Whether to use intelligent batching for same-sized images
            temperature: Sampling temperature
            top_p: Nucleus sampling probability
            num_beams: Number of beams for beam search
            max_new_tokens: Maximum number of tokens to generate
            
        Returns:
            List of lists of description strings. Outer list corresponds to images,
            inner lists correspond to masks for each image.
        """
        if not image_mask_pairs:
            return []
        
        processed_pairs = []
        for image, masks in image_mask_pairs:
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            processed_masks = []
            for mask in masks:
                if mask.mode != 'L':
                    mask = mask.convert('L')
                processed_masks.append(mask)
            
            processed_pairs.append((image, processed_masks))
        
        if "<image>" not in query:
            query = f"<image>\n{query}"
        
        # custom multi-image multi-mask dam prompting
        descriptions = self.dam_model.get_multi_image_descriptions(
            image_mask_pairs=processed_pairs,
            query=query,
            streaming=False,
            batch_size=batch_size,
            auto_batch=auto_batch,
            temperature=temperature,
            top_p=top_p,
            num_beams=num_beams,
            max_new_tokens=max_new_tokens
        )
        
        # debug prints
        total_masks = sum(len(masks) for _, masks in processed_pairs)
        print(f"[DAM Multi-Image Agent] Processed {len(processed_pairs)} images with {total_masks} total masks")
        for img_idx, image_descriptions in enumerate(descriptions):
            for mask_idx, desc in enumerate(image_descriptions):
                print(f"[DAM Multi-Image Agent Response - Image {img_idx}, Mask {mask_idx}]: {desc}")
        
        return descriptions