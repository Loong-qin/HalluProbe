"""Standalone EHCD (Enhanced Hallucination Contrastive Decoding) module.

Zero project-specific dependencies — drop this single file into any PyTorch VLM
codebase to run EHCD (and symmetric VCD) contrastive decoding with forward
diffusion visual noise and Adaptive Plausibility Constraint (APC):

  - Forward diffusion noise : V' = sqrt(alpha_bar_t) * V + sqrt(1 - alpha_bar_t) * eps
  - EHCD contrastive logits : (1 + lambda) * logit(V') - lambda * logit(V) + APC(beta)
  - VCD  contrastive logits : (1 + lambda) * logit(V)  - lambda * logit(V') + APC(beta)

Quick standalone usage:
    from ehcd import EHCDConfig, EHCDDecoder, add_diffusion_noise, ehcd_decode

    cfg = EHCDConfig(lambda_contrast=1.0, noise_step=500, apc_beta=0.1, top_n=10)
    decoder = EHCDDecoder(cfg)

    # Single EHCD decoding call:
    ehcd_ids, ehcd_pools = decoder.decode_ehcd(model, clean_inputs, stop_ids={eos_id})

    # Or paired EHCD + VCD decoding sharing the same noisy input V':
    pair = decoder.decode_pair(model, clean_inputs, stop_ids={eos_id})
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

__all__ = [
    "EHCDConfig",
    "EHCDDecoder",
    "add_diffusion_noise",
    "build_noisy_inputs",
    "contrastive_step",
    "contrastive_decode",
    "ehcd_decode",
    "vcd_decode",
]


@dataclass(frozen=True)
class EHCDConfig:
    """Hyperparameters for EHCD / VCD contrastive decoding."""

    lambda_contrast: float = 1.0
    noise_step: int = 500
    apc_beta: float = 0.1
    top_n: int = 10
    use_apc_pool_cutoff: bool = True
    max_new_tokens: int = 24
    image_key: str = "pixel_values"


def add_diffusion_noise(
    image_tensor: Any,
    noise_step: int = 500,
    generator: Optional[Any] = None,
) -> Any:
    """Apply forward diffusion Gaussian noise q(V_t | V_0) using a sigmoid beta schedule."""
    import torch  # type: ignore

    num_steps = 1000
    step = max(0, min(num_steps - 1, int(noise_step)))
    betas = torch.linspace(-6, 6, num_steps, device=image_tensor.device, dtype=torch.float32)
    betas = torch.sigmoid(betas) * (0.5e-2 - 1e-5) + 1e-5
    alphas_prod = torch.cumprod(1.0 - betas, dim=0)
    alpha_bar_sqrt = torch.sqrt(alphas_prod[step])
    one_minus_sqrt = torch.sqrt(1.0 - alphas_prod[step])

    if generator is not None:
        noise = torch.randn(image_tensor.shape, generator=generator, device="cpu", dtype=torch.float32).to(
            device=image_tensor.device, dtype=torch.float32
        )
    else:
        noise = torch.randn_like(image_tensor, dtype=torch.float32)

    noisy = alpha_bar_sqrt * image_tensor.float() + one_minus_sqrt * noise
    return noisy.to(image_tensor.dtype)


def build_noisy_inputs(
    clean_inputs: Dict[str, Any],
    noise_step: int = 500,
    generator: Optional[Any] = None,
    image_key: str = "pixel_values",
) -> Dict[str, Any]:
    """Create a shallow copy of `clean_inputs` with diffusion noise injected into `image_key`."""
    if image_key not in clean_inputs:
        raise KeyError(f"Missing visual tensor key '{image_key}' in model inputs")
    noisy_inputs = dict(clean_inputs)
    noisy_inputs[image_key] = add_diffusion_noise(
        clean_inputs[image_key],
        noise_step=noise_step,
        generator=generator,
    )
    return noisy_inputs


def contrastive_step(
    clean_logits: Any,
    noisy_logits: Any,
    mode: str = "ehcd",
    *,
    top_n: int = 10,
    use_apc_pool_cutoff: bool = True,
    lambda_contrast: float = 1.0,
    apc_beta: float = 0.1,
) -> Tuple[int, List[int]]:
    """Compute one contrastive decoding step and return `(next_token_id, candidate_pool_ids)`.

    Args:
        clean_logits: 1D vocab logits from clean visual branch V.
        noisy_logits: 1D vocab logits from noisy visual branch V'.
        mode: `"ehcd"` (enhance hallucinations) or `"vcd"` (suppress hallucinations).
    """
    import torch  # type: ignore

    mode_l = mode.lower()
    if mode_l not in ("ehcd", "vcd"):
        raise ValueError(f"Unsupported contrastive mode '{mode}'; expected 'ehcd' or 'vcd'")

    base, other = (noisy_logits, clean_logits) if mode_l == "ehcd" else (clean_logits, noisy_logits)
    combined = (1.0 + float(lambda_contrast)) * base - float(lambda_contrast) * other
    if apc_beta > 0:
        combined = combined.masked_fill(base < math.log(float(apc_beta)) + base.max(), -float("inf"))

    logp = torch.log_softmax(combined.float(), dim=-1)
    fetch_k = min(max(int(top_n), 50) if use_apc_pool_cutoff else int(top_n), logp.shape[-1])
    vals, idx = torch.topk(logp, fetch_k)
    next_id = int(idx[0])

    if use_apc_pool_cutoff and apc_beta > 0:
        p_cut = logp.max() + math.log(float(apc_beta))
        pool_ids = idx[vals >= p_cut][: int(top_n)].tolist()
    else:
        pool_ids = idx[: int(top_n)].tolist()
    return next_id, pool_ids


def _forward_last_logit(model: Any, **kwargs: Any) -> Tuple[Any, Any]:
    """Run one forward pass keeping only the final token logit to avoid prefill VRAM spikes."""
    try:
        out = model(**kwargs, logits_to_keep=1)
    except TypeError:
        out = model(**kwargs)
    last_logit = out.logits[0, -1].float()
    pkv = out.past_key_values
    del out
    return last_logit, pkv


def contrastive_decode(
    model: Any,
    clean_inputs: Dict[str, Any],
    noisy_inputs: Dict[str, Any],
    mode: str = "ehcd",
    *,
    stop_ids: Optional[Iterable[int]] = None,
    config: Optional[EHCDConfig] = None,
    top_n: Optional[int] = None,
    use_apc_pool_cutoff: Optional[bool] = None,
    lambda_contrast: Optional[float] = None,
    apc_beta: Optional[float] = None,
    max_new_tokens: Optional[int] = None,
) -> Tuple[List[int], List[List[int]]]:
    """Dual-branch KV-Cache contrastive decoding returning `(generated_token_ids, per_step_topn_pools)`."""
    import torch  # type: ignore

    cfg = config or EHCDConfig()
    eff_top_n = cfg.top_n if top_n is None else int(top_n)
    eff_apc_cut = cfg.use_apc_pool_cutoff if use_apc_pool_cutoff is None else bool(use_apc_pool_cutoff)
    eff_lam = cfg.lambda_contrast if lambda_contrast is None else float(lambda_contrast)
    eff_beta = cfg.apc_beta if apc_beta is None else float(apc_beta)
    eff_max_toks = cfg.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
    stops: Set[int] = set(stop_ids) if stop_ids is not None else set()

    device = clean_inputs["input_ids"].device
    gen_ids: List[int] = []
    pools: List[List[int]] = []

    with torch.inference_mode():
        lv, pkv_v = _forward_last_logit(model, **clean_inputs, use_cache=True)
        ld, pkv_d = _forward_last_logit(model, **noisy_inputs, use_cache=True)

        seq_v = pkv_v.get_seq_length() if hasattr(pkv_v, "get_seq_length") else None
        seq_d = pkv_d.get_seq_length() if hasattr(pkv_d, "get_seq_length") else None
        attn_v = (
            torch.ones((1, seq_v), dtype=torch.long, device=device)
            if seq_v is not None
            else clean_inputs["attention_mask"]
        )
        attn_d = (
            torch.ones((1, seq_d), dtype=torch.long, device=device)
            if seq_d is not None
            else noisy_inputs["attention_mask"]
        )
        one = torch.ones((1, 1), dtype=torch.long, device=device)

        for step in range(eff_max_toks):
            nxt, pool_ids = contrastive_step(
                lv,
                ld,
                mode=mode,
                top_n=eff_top_n,
                use_apc_pool_cutoff=eff_apc_cut,
                lambda_contrast=eff_lam,
                apc_beta=eff_beta,
            )
            pools.append(pool_ids)
            if nxt in stops:
                break
            gen_ids.append(nxt)
            if step + 1 >= eff_max_toks:
                break

            tok_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
            attn_v = torch.cat([attn_v, one], dim=1)
            attn_d = torch.cat([attn_d, one], dim=1)
            lv, pkv_v = _forward_last_logit(
                model, input_ids=tok_t, attention_mask=attn_v, past_key_values=pkv_v, use_cache=True
            )
            ld, pkv_d = _forward_last_logit(
                model, input_ids=tok_t, attention_mask=attn_d, past_key_values=pkv_d, use_cache=True
            )

    return gen_ids, pools


def ehcd_decode(
    model: Any,
    clean_inputs: Dict[str, Any],
    noisy_inputs: Dict[str, Any],
    **kwargs: Any,
) -> Tuple[List[int], List[List[int]]]:
    """Run EHCD (Enhance Hallucinations Contrastive Decoding) on paired clean/noisy inputs."""
    return contrastive_decode(model, clean_inputs, noisy_inputs, mode="ehcd", **kwargs)


def vcd_decode(
    model: Any,
    clean_inputs: Dict[str, Any],
    noisy_inputs: Dict[str, Any],
    **kwargs: Any,
) -> Tuple[List[int], List[List[int]]]:
    """Run symmetric VCD (Visual Contrastive Decoding) on paired clean/noisy inputs."""
    return contrastive_decode(model, clean_inputs, noisy_inputs, mode="vcd", **kwargs)


class EHCDDecoder:
    """Reusable high-level wrapper bundling diffusion noise + EHCD/VCD dual-branch decoding."""

    def __init__(self, config: Optional[EHCDConfig] = None) -> None:
        self.config = config or EHCDConfig()

    def make_noisy_inputs(
        self,
        clean_inputs: Dict[str, Any],
        generator: Optional[Any] = None,
    ) -> Dict[str, Any]:
        return build_noisy_inputs(
            clean_inputs,
            noise_step=self.config.noise_step,
            generator=generator,
            image_key=self.config.image_key,
        )

    def decode_ehcd(
        self,
        model: Any,
        clean_inputs: Dict[str, Any],
        *,
        noisy_inputs: Optional[Dict[str, Any]] = None,
        stop_ids: Optional[Iterable[int]] = None,
        generator: Optional[Any] = None,
    ) -> Tuple[List[int], List[List[int]]]:
        nd = noisy_inputs if noisy_inputs is not None else self.make_noisy_inputs(clean_inputs, generator=generator)
        return ehcd_decode(model, clean_inputs, nd, stop_ids=stop_ids, config=self.config)

    def decode_vcd(
        self,
        model: Any,
        clean_inputs: Dict[str, Any],
        *,
        noisy_inputs: Optional[Dict[str, Any]] = None,
        stop_ids: Optional[Iterable[int]] = None,
        generator: Optional[Any] = None,
    ) -> Tuple[List[int], List[List[int]]]:
        nd = noisy_inputs if noisy_inputs is not None else self.make_noisy_inputs(clean_inputs, generator=generator)
        return vcd_decode(model, clean_inputs, nd, stop_ids=stop_ids, config=self.config)

    def decode_pair(
        self,
        model: Any,
        clean_inputs: Dict[str, Any],
        *,
        stop_ids: Optional[Iterable[int]] = None,
        generator: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Inject diffusion noise once and run both EHCD and VCD branches on the shared noisy input V'."""
        noisy_inputs = self.make_noisy_inputs(clean_inputs, generator=generator)
        ehcd_ids, ehcd_pools = ehcd_decode(model, clean_inputs, noisy_inputs, stop_ids=stop_ids, config=self.config)
        vcd_ids, vcd_pools = vcd_decode(model, clean_inputs, noisy_inputs, stop_ids=stop_ids, config=self.config)
        return {
            "ehcd_ids": ehcd_ids,
            "ehcd_pools": ehcd_pools,
            "vcd_ids": vcd_ids,
            "vcd_pools": vcd_pools,
        }
