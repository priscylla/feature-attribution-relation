# ADR-010: Attribution libraries, unified interface and primary attribution target

- Status: Accepted (guidelines); method-level configuration **pending approval** before M5
- Date: 2026-12-17
- Decided by: project lead

## Decision
1. **Established libraries; no re-implementation of attribution algorithms.**

   | Method | Library |
   |---|---|
   | Saliency, Input × Gradient, Integrated Gradients, SmoothGrad (`NoiseTunnel` over Saliency), GradientSHAP, DeepLIFT, Guided Backpropagation, Occlusion | Captum |
   | LIME | `lime` |
   | KernelSHAP | `shap` (`KernelExplainer`) |

2. **Unified attribution interface** (M5): one method-agnostic interface, with one adapter per library (Captum, LIME, SHAP). Adapters register by name (as datasets and transformers do), take a model state, an explanation subset and a method configuration, and return attributions in a common format. Library-specific details stay inside the adapters.
3. **Full signed attribution vectors are preserved**: one value per (model state, instance, method, effective feature). Absolute values, ranks and top-k sets are derived later (M6), never stored instead of the signed values.
4. **Reproducibility:**
   - Exact library versions are pinned (`pyproject.toml` plus `uv.lock`) when the libraries are added in M5.
   - Every method configuration (target, baselines, background, perturbation and sampling parameters, seeds) is a hashed config that is part of the attribution artifact ID (ADR-001, ADR-009), and is documented.
   - Library versions are recorded in every marker.
5. **Primary attribution target: the positive-class logit** of the model's single output, for **all** methods, including LIME and KernelSHAP (which then explain the logit as a regression function).
   - Predicted probabilities are recorded separately in the prediction records for RQ3.
   - **Probability-based attribution** (attributing p1 = σ(logit)) is a planned **sensitivity analysis**, not the primary analysis.
6. **Not yet implemented.** Before M5, methodological alternatives will be presented for approval for:
   - attribution targets (including predicted class vs positive class and the sign conventions they imply);
   - baselines (Integrated Gradients, DeepLIFT, Occlusion);
   - background samples (GradientSHAP, KernelSHAP; source, size, selection);
   - perturbations (SmoothGrad noise, Occlusion window and baseline, LIME sampling and kernel);
   - sampling budgets (IG steps, SmoothGrad samples, KernelSHAP/LIME sample counts);
   - numerical validation (completeness/convergence checks, linear-model equivalences, seed stability).

## Consequences for M3 (model design for attribution compatibility)
These constraints follow from the chosen libraries and will be part of the M3 decision package:
- **Single-logit output:** one output unit, trained with BCE-with-logits. The positive-class logit is then the model's output itself, the same object for every method, and p1 = σ(logit).
- **Activations as distinct module instances:** DeepLIFT and Guided Backpropagation in Captum act through module hooks on nonlinearities. Each nonlinearity must therefore be its own `nn.Module` instance, never reused across layers and never called functionally (`torch.relu`/`F.relu` inside `forward` would bypass the hooks).
- **No in-place operations** (e.g. `ReLU(inplace=True)`), which interfere with backward hooks.
- **Nonlinearities supported by the methods:** ReLU is supported by every gradient method, including Guided Backpropagation (defined for ReLU). Other activations (e.g. GELU, SiLU) are not handled by Captum's DeepLIFT rules or by Guided Backpropagation in the same way, so they would restrict the method set.
- **Deterministic evaluation mode:** dropout and normalisation layers behave deterministically in `eval()`. Batch-dependent layers (BatchNorm in training mode) must never be active during attribution.
- **Differentiable end to end** from the preprocessed input features to the logit. Preprocessing stays outside the model, so attributions refer to the standardised features (ADR-002).
- **A batch-callable logit function** (NumPy in, NumPy out) for LIME and KernelSHAP, wrapping the same model in `eval()` mode on the same device.
- **Linear baseline model, if approved in M3:** a single linear layer gives closed-form checks (e.g. Input × Gradient = w ⊙ x; Integrated Gradients with a zero baseline = w ⊙ x) usable for numerical validation.

## Amendment (2026-12-17): revised method set (project lead)

**Occlusion is replaced by Feature Ablation, and Guided Backpropagation by DeepSHAP.** All ten methods are intended for the **primary** analysis, giving 45 unique pairwise comparisons.

| Method | Library (class) |
|---|---|
| Saliency | Captum (`Saliency`) |
| Input × Gradient | Captum (`InputXGradient`) |
| Integrated Gradients | Captum (`IntegratedGradients`) |
| SmoothGrad | Captum (`NoiseTunnel` over `Saliency`) |
| GradientSHAP | Captum (`GradientShap`) |
| DeepLIFT | Captum (`DeepLift`) |
| Feature Ablation | Captum (`FeatureAblation`) |
| DeepSHAP | SHAP (`shap.DeepExplainer`), subject to compatibility and numerical validation |
| KernelSHAP | SHAP (`shap.KernelExplainer`) |
| LIME | LIME (`lime_tabular.LimeTabularExplainer`) |

- **Library changes:** if `shap.DeepExplainer` (or any other library) shows implementation problems, alternatives are presented for approval before a library or method is changed.
- **Shared background:** GradientSHAP, DeepSHAP and KernelSHAP use a consistent training-derived background sample wherever the method definitions permit; unavoidable differences are documented.
- **Remaining configuration:** the method-level configuration (targets, baselines, background, perturbations, budgets, numerical validation, seeds, versions, storage) is proposed in [docs/proposals/m5-attribution.md](../proposals/m5-attribution.md) and needs approval before implementation.
- **M3 model-design constraints:** they remain valid. Guided Backpropagation no longer requires ReLU-specific hooks, but DeepLIFT and DeepSHAP still require distinct, non-in-place ReLU modules.
