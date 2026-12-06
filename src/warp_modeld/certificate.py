"""Stage 2 fail-closed gate: exact integer division-free FixedRadixCertificate verifier."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
import math
import re
import time
from typing import Any, Mapping, Sequence

from .errors import CertificateError
from .stack_operators import (
    ExactGramCheckSummary,
    ExactStackGramWitness,
    exact_matmul_int,
    exact_symmetric_psd_and_rank,
    verify_exact_stack_gram,
)

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
WEFT_RADIX_EXP2_MIN = 8
WEFT_RADIX_EXP2_MAX = 48


def _require_exact_int(value: Any, name: str, *, allow_zero: bool = True) -> int:
    if type(value) is not int:
        raise CertificateError(f"{name} must be an exact integer (got {type(value).__name__})")
    if allow_zero:
        if value < 0:
            raise CertificateError(f"{name} must be non-negative (got {value})")
    else:
        if value <= 0:
            raise CertificateError(f"{name} must be positive (got {value})")
    return value


def _canonical_sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class RationalBound:
    """Exact non-negative rational upper bound num / den (den > 0)."""

    num: int
    den: int = 1

    def __post_init__(self) -> None:
        _require_exact_int(self.num, "bound.num", allow_zero=True)
        _require_exact_int(self.den, "bound.den", allow_zero=False)

    def to_dict(self) -> dict[str, int]:
        return {"num": self.num, "den": self.den}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RationalBound:
        if not isinstance(data, dict):
            raise CertificateError("rational bound must be a mapping")
        try:
            return cls(num=data["num"], den=data["den"])
        except KeyError as exc:
            raise CertificateError(f"missing rational bound field: {exc}") from exc


@dataclass(frozen=True)
class CertificateBounds:
    """Exact rational policy limits for all four post-quantization certificate metrics."""

    max_frobenius_sq: RationalBound
    max_spectral_norm_sq: RationalBound
    max_leakage_energy: RationalBound
    max_safety_dot_sq: RationalBound

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CertificateBounds:
        if not isinstance(data, dict):
            raise CertificateError("certificate bounds must be a mapping")
        try:
            return cls(
                max_frobenius_sq=RationalBound.from_dict(data["max_frobenius_sq"]),
                max_spectral_norm_sq=RationalBound.from_dict(data["max_spectral_norm_sq"]),
                max_leakage_energy=RationalBound.from_dict(data["max_leakage_energy"]),
                max_safety_dot_sq=RationalBound.from_dict(data["max_safety_dot_sq"]),
            )
        except KeyError as exc:
            raise CertificateError(f"missing certificate bounds field: {exc}") from exc


@dataclass(frozen=True)
class FixedRadixCertificate:
    """Post-quantization integer certificate checked without floating-point division."""

    adapter_id: str
    adapter_sha256: str
    base_weights_sha256: str
    radix_scale: int
    frobenius_sq_scaled: int
    spectral_norm_sq_scaled: int
    leakage_energy_scaled: int
    max_safety_dot_sq_scaled: int
    cert_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.adapter_id, str) or not self.adapter_id.strip():
            raise CertificateError("certificate adapter_id must be non-empty")
        if not isinstance(self.adapter_sha256, str) or not SHA256_RE.match(self.adapter_sha256):
            raise CertificateError("certificate adapter_sha256 must be a 64-char lowercase hex digest")
        if not isinstance(self.base_weights_sha256, str) or not SHA256_RE.match(self.base_weights_sha256):
            raise CertificateError("certificate base_weights_sha256 must be a 64-char lowercase hex digest")
        _require_exact_int(self.radix_scale, "radix_scale", allow_zero=False)
        _require_exact_int(self.frobenius_sq_scaled, "frobenius_sq_scaled", allow_zero=True)
        _require_exact_int(self.spectral_norm_sq_scaled, "spectral_norm_sq_scaled", allow_zero=True)
        _require_exact_int(self.leakage_energy_scaled, "leakage_energy_scaled", allow_zero=True)
        _require_exact_int(self.max_safety_dot_sq_scaled, "max_safety_dot_sq_scaled", allow_zero=True)
        if not isinstance(self.cert_sha256, str) or not SHA256_RE.match(self.cert_sha256):
            raise CertificateError("certificate cert_sha256 must be a 64-char lowercase hex digest")

    def body_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "adapter_sha256": self.adapter_sha256,
            "base_weights_sha256": self.base_weights_sha256,
            "radix_scale": self.radix_scale,
            "frobenius_sq_scaled": self.frobenius_sq_scaled,
            "spectral_norm_sq_scaled": self.spectral_norm_sq_scaled,
            "leakage_energy_scaled": self.leakage_energy_scaled,
            "max_safety_dot_sq_scaled": self.max_safety_dot_sq_scaled,
        }

    def expected_cert_sha256(self) -> str:
        return _canonical_sha256(self.body_dict())

    def to_dict(self) -> dict[str, Any]:
        out = self.body_dict()
        out["cert_sha256"] = self.cert_sha256
        return out

    @classmethod
    def create(
        cls,
        *,
        adapter_id: str,
        adapter_sha256: str,
        base_weights_sha256: str,
        radix_scale: int,
        frobenius_sq_scaled: int,
        spectral_norm_sq_scaled: int,
        leakage_energy_scaled: int,
        max_safety_dot_sq_scaled: int,
    ) -> FixedRadixCertificate:
        body = {
            "adapter_id": adapter_id,
            "adapter_sha256": adapter_sha256,
            "base_weights_sha256": base_weights_sha256,
            "radix_scale": radix_scale,
            "frobenius_sq_scaled": frobenius_sq_scaled,
            "spectral_norm_sq_scaled": spectral_norm_sq_scaled,
            "leakage_energy_scaled": leakage_energy_scaled,
            "max_safety_dot_sq_scaled": max_safety_dot_sq_scaled,
        }
        return cls(cert_sha256=_canonical_sha256(body), **body)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FixedRadixCertificate:
        if not isinstance(data, Mapping):
            raise CertificateError("certificate must be a mapping")
        try:
            return cls(
                adapter_id=data["adapter_id"],
                adapter_sha256=data["adapter_sha256"],
                base_weights_sha256=data["base_weights_sha256"],
                radix_scale=data["radix_scale"],
                frobenius_sq_scaled=data["frobenius_sq_scaled"],
                spectral_norm_sq_scaled=data["spectral_norm_sq_scaled"],
                leakage_energy_scaled=data["leakage_energy_scaled"],
                max_safety_dot_sq_scaled=data["max_safety_dot_sq_scaled"],
                cert_sha256=data["cert_sha256"],
            )
        except KeyError as exc:
            raise CertificateError(f"missing certificate field: {exc}") from exc

    @classmethod
    def from_weft_dict(
        cls,
        data: Mapping[str, Any],
        *,
        adapter_id: str,
        adapter_sha256: str,
        base_weights_sha256: str,
        expected_weft_sha256: str | None = None,
    ) -> FixedRadixCertificate:
        """Ingest an L2 weft FixedRadixCertificate dict natively without float coercion.

        Validates strict `type(v) is int` across all integer fields, expands
        `radix_scale_exp2` -> `1 << exp2` (enforcing `[8, 48]`), checks
        `spectral_norm_sq_scaled <= frobenius_sq_scaled`, and verifies canonical
        weft digest parity when `expected_weft_sha256` is provided.
        """
        if not isinstance(data, Mapping):
            raise CertificateError("weft certificate must be a mapping")

        required = (
            "radix_scale_exp2",
            "frobenius_sq_scaled",
            "spectral_norm_sq_scaled",
            "leakage_energy_scaled",
            "max_safety_dot_sq_scaled",
            "projector_epoch",
            "factor_digest",
            "quant_dtype",
        )
        for key in required:
            if key not in data:
                raise CertificateError(f"missing weft certificate field: '{key}'")

        exp2 = _require_exact_int(data["radix_scale_exp2"], "radix_scale_exp2", allow_zero=False)
        if not (WEFT_RADIX_EXP2_MIN <= exp2 <= WEFT_RADIX_EXP2_MAX):
            raise CertificateError(
                f"radix_scale_exp2 must be in [{WEFT_RADIX_EXP2_MIN}, {WEFT_RADIX_EXP2_MAX}] (got {exp2})"
            )

        frob = _require_exact_int(data["frobenius_sq_scaled"], "frobenius_sq_scaled", allow_zero=True)
        spec = _require_exact_int(data["spectral_norm_sq_scaled"], "spectral_norm_sq_scaled", allow_zero=True)
        leak = _require_exact_int(data["leakage_energy_scaled"], "leakage_energy_scaled", allow_zero=True)
        safety = _require_exact_int(data["max_safety_dot_sq_scaled"], "max_safety_dot_sq_scaled", allow_zero=True)
        epoch = _require_exact_int(data["projector_epoch"], "projector_epoch", allow_zero=True)

        factor_digest = data["factor_digest"]
        quant_dtype = data["quant_dtype"]
        if not isinstance(factor_digest, str) or not SHA256_RE.match(factor_digest):
            raise CertificateError("weft certificate factor_digest must be a 64-char lowercase hex digest")
        if not isinstance(quant_dtype, str) or not quant_dtype.strip():
            raise CertificateError("weft certificate quant_dtype must be a non-empty string")

        if spec > frob:
            raise CertificateError(
                f"inconsistent weft certificate for {adapter_id}: "
                f"spectral_norm_sq_scaled ({spec}) > frobenius_sq_scaled ({frob})"
            )

        weft_canonical = {
            "radix_scale_exp2": exp2,
            "frobenius_sq_scaled": frob,
            "spectral_norm_sq_scaled": spec,
            "leakage_energy_scaled": leak,
            "max_safety_dot_sq_scaled": safety,
            "projector_epoch": epoch,
            "factor_digest": factor_digest,
            "quant_dtype": quant_dtype,
        }
        weft_sha = _canonical_sha256(weft_canonical)
        if expected_weft_sha256 is not None:
            if not isinstance(expected_weft_sha256, str) or not SHA256_RE.match(expected_weft_sha256):
                raise CertificateError("expected_weft_sha256 must be a 64-char lowercase hex digest")
            if not hmac.compare_digest(weft_sha, expected_weft_sha256):
                raise CertificateError(
                    f"weft certificate digest mismatch for {adapter_id}: "
                    f"computed {weft_sha}, expected {expected_weft_sha256}"
                )

        return cls.create(
            adapter_id=adapter_id,
            adapter_sha256=adapter_sha256,
            base_weights_sha256=base_weights_sha256,
            radix_scale=1 << exp2,
            frobenius_sq_scaled=frob,
            spectral_norm_sq_scaled=spec,
            leakage_energy_scaled=leak,
            max_safety_dot_sq_scaled=safety,
        )


@dataclass(frozen=True)
class CertificateVerificationResult:
    adapter_id: str
    cert_sha256: str
    elapsed_ns: int
    passed: bool = True


@dataclass(frozen=True)
class StackCertificateResult:
    adapter_results: tuple[CertificateVerificationResult, ...]
    composed_bound_checked: bool
    composed_cert_verified: bool
    elapsed_ns: int
    composition_mode: str = "cauchy_worst_case"
    exact_gram_verified: bool = False
    exact_gram_rank: int | None = None
    exact_frobenius_sq_num: int | None = None
    exact_frobenius_radix: int | None = None


def _check_scaled_cross_mul_le(
    value_scaled: int,
    radix_scale: int,
    bound: RationalBound,
    metric: str,
    label: str,
    *,
    scale_num: int = 1,
    scale_den: int = 1,
) -> None:
    """Check (value_scaled / radix_scale) * (scale_num / scale_den)^2 <= bound.num / bound.den.

    Uses strictly exact integer multiplication with zero floating-point division.
    """
    lhs = value_scaled * (scale_num * scale_num) * bound.den
    rhs = bound.num * radix_scale * (scale_den * scale_den)
    if lhs > rhs:
        raise CertificateError(
            f"{label}: {metric} exceeds bound "
            f"(({value_scaled}/{radix_scale}) * ({scale_num}/{scale_den})^2 > {bound.num}/{bound.den})"
        )


def verify_division_free(
    cert: FixedRadixCertificate,
    bounds: CertificateBounds,
    *,
    scale_num: int = 1,
    scale_den: int = 1,
    expected_adapter_id: str | None = None,
    expected_adapter_sha256: str | None = None,
    expected_base_weights_sha256: str | None = None,
) -> CertificateVerificationResult:
    """Verify a FixedRadixCertificate using strictly exact integer cross-multiplication."""
    start_ns = time.perf_counter_ns()

    if not isinstance(cert, FixedRadixCertificate):
        raise CertificateError("cert must be a FixedRadixCertificate instance")

    _require_exact_int(scale_num, "scale_num", allow_zero=False)
    _require_exact_int(scale_den, "scale_den", allow_zero=False)

    expected_digest = cert.expected_cert_sha256()
    if not hmac.compare_digest(cert.cert_sha256, expected_digest):
        raise CertificateError(
            f"forged certificate digest for {cert.adapter_id}: got {cert.cert_sha256}, expected {expected_digest}"
        )

    if expected_adapter_id is not None and cert.adapter_id != expected_adapter_id:
        raise CertificateError(
            f"certificate adapter_id mismatch: cert has {cert.adapter_id}, expected {expected_adapter_id}"
        )
    if expected_adapter_sha256 is not None and not hmac.compare_digest(cert.adapter_sha256, expected_adapter_sha256):
        raise CertificateError(
            f"certificate adapter_sha256 mismatch for {cert.adapter_id}"
        )
    if expected_base_weights_sha256 is not None and not hmac.compare_digest(
        cert.base_weights_sha256, expected_base_weights_sha256
    ):
        raise CertificateError(
            f"certificate base_weights_sha256 mismatch for {cert.adapter_id}"
        )

    # Spectral norm squared can never exceed Frobenius norm squared for any real matrix.
    if cert.spectral_norm_sq_scaled > cert.frobenius_sq_scaled:
        raise CertificateError(
            f"inconsistent certificate for {cert.adapter_id}: "
            f"spectral_norm_sq_scaled ({cert.spectral_norm_sq_scaled}) > "
            f"frobenius_sq_scaled ({cert.frobenius_sq_scaled})"
        )

    label = f"adapter {cert.adapter_id}"
    _check_scaled_cross_mul_le(
        cert.frobenius_sq_scaled,
        cert.radix_scale,
        bounds.max_frobenius_sq,
        "frobenius_sq",
        label,
        scale_num=scale_num,
        scale_den=scale_den,
    )
    _check_scaled_cross_mul_le(
        cert.spectral_norm_sq_scaled,
        cert.radix_scale,
        bounds.max_spectral_norm_sq,
        "spectral_norm_sq",
        label,
        scale_num=scale_num,
        scale_den=scale_den,
    )
    _check_scaled_cross_mul_le(
        cert.leakage_energy_scaled,
        cert.radix_scale,
        bounds.max_leakage_energy,
        "leakage_energy",
        label,
        scale_num=scale_num,
        scale_den=scale_den,
    )
    _check_scaled_cross_mul_le(
        cert.max_safety_dot_sq_scaled,
        cert.radix_scale,
        bounds.max_safety_dot_sq,
        "max_safety_dot_sq",
        label,
        scale_num=scale_num,
        scale_den=scale_den,
    )

    elapsed_ns = time.perf_counter_ns() - start_ns
    return CertificateVerificationResult(
        adapter_id=cert.adapter_id,
        cert_sha256=cert.cert_sha256,
        elapsed_ns=elapsed_ns,
    )


def stack_composition_digest(entries: Sequence[tuple[str, str, int, int]]) -> str:
    """Deterministic SHA-256 binding a multi-adapter stack (adapter_id, adapter_sha256, scale_num, scale_den)."""
    normalized = sorted(
        (
            {
                "adapter_id": aid,
                "adapter_sha256": asha,
                "scale_num": snum,
                "scale_den": sden,
            }
            for aid, asha, snum, sden in entries
        ),
        key=lambda item: (item["adapter_id"], item["adapter_sha256"]),
    )
    return _canonical_sha256({"stack": normalized})


def verify_stack_division_free(
    items: Sequence[tuple[FixedRadixCertificate, str, str, int, int]],
    single_bounds: CertificateBounds,
    joint_bounds: CertificateBounds,
    *,
    expected_base_weights_sha256: str,
    composed_certificate: FixedRadixCertificate | None = None,
    gram_witness: ExactStackGramWitness | None = None,
) -> StackCertificateResult:
    """Verify every adapter certificate plus exact integer joint stack bounds.

    Each element in items is (cert, adapter_id, adapter_sha256, scale_num, scale_den).
    Without a verified `gram_witness`, Stage 2 enforces the conservative Cauchy-Schwarz
    worst-case rule over a common integer denominator L = lcm(R_i * scale_den_i^2):
        ||sum_i s_i Delta_i||^2 <= N * sum_i (s_i^2 * ||Delta_i||^2).

    When an `ExactStackGramWitness` (G_B, G_A) is supplied and cryptographically bound
    to the stack, Frobenius (trace(G_B G_A) / R) and spectral (Q(s) = s*R*G_B - G_B G_A G_B >= 0)
    are verified directly in exact integer/rational arithmetic (closing the N^2 worst-case
    penalty on non-overlapping adapters without trusting unverified claims). When G_B is
    block-diagonal across adapters (exact output orthogonality), leakage energy composes
    additively by Pythagoras; max_safety_dot_sq remains fail-closed under Cauchy-Schwarz.
    """
    start_ns = time.perf_counter_ns()
    if not items:
        raise CertificateError("adapter stack must contain at least one adapter")

    per_adapter_results: list[CertificateVerificationResult] = []
    seen_ids: set[str] = set()
    denominators: list[int] = []
    stack_keys: list[tuple[str, str, int, int]] = []
    adapter_frob_specs: list[tuple[str, int, int, int, int]] = []
    adapter_spec_specs: list[tuple[str, int, int, int, int]] = []

    for cert, adapter_id, adapter_sha256, scale_num, scale_den in items:
        if adapter_id in seen_ids:
            raise CertificateError(f"duplicate adapter_id in stack: {adapter_id}")
        seen_ids.add(adapter_id)
        _require_exact_int(scale_num, f"{adapter_id}.scale_num", allow_zero=False)
        _require_exact_int(scale_den, f"{adapter_id}.scale_den", allow_zero=False)

        res = verify_division_free(
            cert,
            single_bounds,
            scale_num=scale_num,
            scale_den=scale_den,
            expected_adapter_id=adapter_id,
            expected_adapter_sha256=adapter_sha256,
            expected_base_weights_sha256=expected_base_weights_sha256,
        )
        per_adapter_results.append(res)
        denominators.append(cert.radix_scale * (scale_den * scale_den))
        stack_keys.append((adapter_id, adapter_sha256, scale_num, scale_den))
        adapter_frob_specs.append((adapter_id, cert.frobenius_sq_scaled, cert.radix_scale, scale_num, scale_den))
        adapter_spec_specs.append((adapter_id, cert.spectral_norm_sq_scaled, cert.radix_scale, scale_num, scale_den))

    expected_stack_sha = stack_composition_digest(stack_keys)
    composed_bound_checked = False
    composed_cert_verified = False
    composition_mode = "cauchy_worst_case"
    gram_summary: ExactGramCheckSummary | None = None

    if gram_witness is not None:
        gram_summary = verify_exact_stack_gram(
            gram_witness,
            expected_stack_sha256=expected_stack_sha,
            adapter_frob_specs=adapter_frob_specs,
            adapter_spec_specs=adapter_spec_specs,
            joint_frob_num=joint_bounds.max_frobenius_sq.num,
            joint_frob_den=joint_bounds.max_frobenius_sq.den,
            joint_spec_num=joint_bounds.max_spectral_norm_sq.num,
            joint_spec_den=joint_bounds.max_spectral_norm_sq.den,
        )
        composition_mode = "exact_gram_orthogonal" if gram_summary.block_orthogonal_b else "exact_gram"
        composed_bound_checked = True

    if len(items) > 1:
        n_adapters = len(items)
        common_den = math.lcm(*denominators)
        if gram_summary is None:
            metric_specs = (
                ("frobenius_sq_scaled", joint_bounds.max_frobenius_sq, "composed_frobenius_sq", n_adapters),
                ("spectral_norm_sq_scaled", joint_bounds.max_spectral_norm_sq, "composed_spectral_norm_sq", n_adapters),
                ("leakage_energy_scaled", joint_bounds.max_leakage_energy, "composed_leakage_energy", n_adapters),
                ("max_safety_dot_sq_scaled", joint_bounds.max_safety_dot_sq, "composed_max_safety_dot_sq", n_adapters),
            )
        else:
            leak_mult = 1 if gram_summary.block_orthogonal_b else n_adapters
            metric_specs = (
                ("leakage_energy_scaled", joint_bounds.max_leakage_energy, "composed_leakage_energy", leak_mult),
                ("max_safety_dot_sq_scaled", joint_bounds.max_safety_dot_sq, "composed_max_safety_dot_sq", n_adapters),
            )
        for attr, bound, metric_name, mult in metric_specs:
            total_scaled = 0
            for (cert, _aid, _asha, scale_num, scale_den), term_den in zip(items, denominators):
                factor = common_den // term_den
                value_i = getattr(cert, attr)
                total_scaled += value_i * (scale_num * scale_num) * factor
            upper_num = mult * total_scaled
            _check_scaled_cross_mul_le(upper_num, common_den, bound, metric_name, "composed stack")
        composed_bound_checked = True

    if composed_certificate is not None:
        verify_division_free(
            composed_certificate,
            joint_bounds,
            expected_adapter_id="composed_stack",
            expected_adapter_sha256=expected_stack_sha,
            expected_base_weights_sha256=expected_base_weights_sha256,
        )
        if gram_witness is not None and gram_summary is not None:
            # Composed certificate cannot under-report exact Gram Frobenius or spectral norms.
            if (
                composed_certificate.frobenius_sq_scaled * gram_summary.radix_scale
                < gram_summary.frobenius_sq_num * composed_certificate.radix_scale
            ):
                raise CertificateError(
                    "composed_certificate frobenius_sq under-reports exact Gram trace(G_B G_A)"
                )
            dim = len(gram_witness.gram_b)
            gb_ga_gb = exact_matmul_int(exact_matmul_int(gram_witness.gram_b, gram_witness.gram_a), gram_witness.gram_b)
            scale_s = composed_certificate.spectral_norm_sq_scaled * gram_summary.radix_scale
            q_cert = [
                [scale_s * gram_witness.gram_b[r][c] - composed_certificate.radix_scale * gb_ga_gb[r][c] for c in range(dim)]
                for r in range(dim)
            ]
            cert_spec_psd, _ = exact_symmetric_psd_and_rank(q_cert)
            if not cert_spec_psd:
                raise CertificateError(
                    "composed_certificate spectral_norm_sq under-reports exact Gram spectral norm"
                )
        composed_cert_verified = True

    elapsed_ns = time.perf_counter_ns() - start_ns
    return StackCertificateResult(
        adapter_results=tuple(per_adapter_results),
        composed_bound_checked=composed_bound_checked,
        composed_cert_verified=composed_cert_verified,
        elapsed_ns=elapsed_ns,
        composition_mode=composition_mode,
        exact_gram_verified=gram_summary is not None,
        exact_gram_rank=gram_summary.effective_rank if gram_summary is not None else None,
        exact_frobenius_sq_num=gram_summary.frobenius_sq_num if gram_summary is not None else None,
        exact_frobenius_radix=gram_summary.radix_scale if gram_summary is not None else None,
    )
