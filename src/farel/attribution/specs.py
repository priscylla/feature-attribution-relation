"""Attribution configurations (M5, ADR-013). Every field is part of an artifact's identity."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from farel.config.base import FrozenConfig

# --------------------------------------------------------------------------- families (ADR-013)

FAMILIES = {
    "saliency": "gradient_sensitivity",
    "smoothgrad": "gradient_sensitivity",
    "input_x_gradient": "reference_based_contribution",
    "integrated_gradients": "reference_based_contribution",
    "deeplift": "reference_based_contribution",
    "gradient_shap": "shapley_estimator",
    "deep_shap": "shapley_estimator",
    "kernel_shap": "shapley_estimator",
    "feature_ablation": "other_model_agnostic",
    "lime": "other_model_agnostic",
}
STOCHASTIC = ("smoothgrad", "gradient_shap", "kernel_shap", "lime")
# Methods with a theoretical completeness / additivity property (diagnostics applied).
COMPLETENESS = {
    "integrated_gradients": "sum(attr) = z(x) - z(reference)",
    "deeplift": "sum(attr) = z(x) - z(reference) (summation-to-delta)",
    "deep_shap": "sum(attr) = z(x) - mean_b z(b) (additivity over the background)",
    "kernel_shap": "sum(attr) = z(x) - mean_b z(b) (efficiency, enforced by the estimator)",
}
# GradientSHAP satisfies completeness only in expectation: its gap is recorded descriptively.


class BackgroundConfig(FrozenConfig):
    """Shared training-derived background (GradientSHAP, DeepSHAP, KernelSHAP)."""

    size: int = Field(default=100, ge=1)
    source: Literal["train"] = "train"
    sampling: Literal["uniform_without_replacement"] = "uniform_without_replacement"
    seed: int = Field(default=0, ge=0)


class SaliencySpec(FrozenConfig):
    method: Literal["saliency"] = "saliency"


class InputXGradientSpec(FrozenConfig):
    method: Literal["input_x_gradient"] = "input_x_gradient"


class IntegratedGradientsSpec(FrozenConfig):
    method: Literal["integrated_gradients"] = "integrated_gradients"
    n_steps: int = Field(default=50, ge=2)
    # Deterministic escalation (ADR-013 amendment 1): instances still failing completeness
    # are re-integrated from scratch at each level in turn (50 -> 200 -> 1,000).
    escalation_steps: tuple[int, ...] = (200, 1000)
    integration: Literal["gausslegendre"] = "gausslegendre"
    abs_tolerance: float = Field(default=1e-3, gt=0)
    rel_tolerance: float = Field(default=0.01, gt=0)


class SmoothGradSpec(FrozenConfig):
    method: Literal["smoothgrad"] = "smoothgrad"
    noise_sd: float = Field(default=0.5, gt=0, description="Gaussian SD in standardised units")
    n_samples: int = Field(default=50, ge=1)


class GradientShapSpec(FrozenConfig):
    method: Literal["gradient_shap"] = "gradient_shap"
    n_samples: int = Field(default=1000, ge=1)
    noise_sd: float = Field(default=0.0, ge=0)


class DeepLiftSpec(FrozenConfig):
    method: Literal["deeplift"] = "deeplift"
    rule: Literal["rescale"] = "rescale"


class FeatureAblationSpec(FrozenConfig):
    method: Literal["feature_ablation"] = "feature_ablation"


class DeepShapSpec(FrozenConfig):
    method: Literal["deep_shap"] = "deep_shap"


class KernelShapSpec(FrozenConfig):
    """KernelSHAP; ``n_samples=None`` means ``sample_multiplier`` x SHAP's default 2d + 2048."""

    method: Literal["kernel_shap"] = "kernel_shap"
    n_samples: int | None = Field(default=None, ge=1)
    sample_multiplier: int = Field(default=1, ge=1, description="Budget escalation level")
    link: Literal["identity"] = "identity"
    l1_reg: Literal[False] = False  # automatic feature selection disabled

    def resolved_samples(self, n_features: int) -> int:
        if self.n_samples is not None:
            return self.n_samples
        return self.sample_multiplier * (2 * n_features + 2048)


class LimeSpec(FrozenConfig):
    """LIME tabular, regression mode on the target.

    No discretisation, no automatic feature selection, all features. Perturbations are
    Gaussian around the instance with training SDs; kernel exp(-d^2 / w^2) (square-root
    weighted, LIME default) with w = ``kernel_width_factor`` * sqrt(d) on standardised
    distances; surrogate: scikit-learn Ridge(alpha=``ridge_alpha``) with intercept.
    """

    method: Literal["lime"] = "lime"
    n_samples: int = Field(default=5000, ge=10)
    discretize_continuous: Literal[False] = False
    feature_selection: Literal["none"] = "none"
    sample_around_instance: Literal[True] = True
    kernel_width_factor: float = Field(default=0.75, gt=0)
    ridge_alpha: float = Field(default=1.0, gt=0)


MethodSpec = Annotated[
    SaliencySpec | InputXGradientSpec | IntegratedGradientsSpec | SmoothGradSpec
    | GradientShapSpec | DeepLiftSpec | FeatureAblationSpec | DeepShapSpec | KernelShapSpec
    | LimeSpec,
    Field(discriminator="method"),
]

DEFAULT_METHODS: tuple = (
    SaliencySpec(), InputXGradientSpec(), IntegratedGradientsSpec(), SmoothGradSpec(),
    GradientShapSpec(), DeepLiftSpec(), FeatureAblationSpec(), DeepShapSpec(),
    KernelShapSpec(), LimeSpec(),
)


class StabilityCriterion(FrozenConfig):
    """Pre-registered within-method Monte Carlo stability criterion (ADR-013).

    For a stochastic method and one model state, each explanation-subset instance is
    attributed twice with independent random streams; the per-instance statistic is
    Spearman's rho between the two signed attribution vectors (average ranks for ties).
    Exactly identical vectors (including two zero vectors) score 1 ("identical"); a
    constant but non-identical vector makes rho undefined and is scored as a failure
    (-1). The run passes when the median over instances is >= ``threshold``.
    """

    threshold: float = Field(default=0.95, gt=0, le=1)
    checkpoint: Literal["primary"] = "primary"
    escalation_factor: int = Field(default=4, ge=2)
    max_escalations: int = Field(default=2, ge=0)


class AttributionSettings(FrozenConfig):
    """Experiment-level attribution configuration."""

    target: Literal["logit", "probability"] = "logit"
    precision: Literal["float64"] = "float64"
    background: BackgroundConfig = BackgroundConfig()
    methods: tuple[MethodSpec, ...] = DEFAULT_METHODS
    stability: StabilityCriterion = StabilityCriterion()
    float64_tolerance: float = Field(default=1e-4, gt=0,
                                     description="Max |z64 - z32| / max(1, |z32|) per checkpoint")
    seed: int = Field(default=0, ge=0, description="Root seed of the common random numbers")
