"""Exact integer/rational multi-adapter stack composition and stability operators.

Provides zero-float, division-free / exact-Q verification primitives for Stage 2:
1. Exact stacked factor-Gram verification (trace(G_B G_A) Frobenius norm squared
   and exact symmetric congruence PSD test for Q(s) = s * R * G_B - G_B G_A G_B),
   eliminating the conservative N^2 Cauchy-Schwarz penalty on non-overlapping
   adapters without relaxing fail-closed soundness.
2. Lawvere hemimetric additive telescoping for verified linear/orthogonal budgets.
3. Calibration rank-identifiability gate (N_cal >= r) blocking under-determined
   nullspace certificates.
4. Watt-Maxwell 3rd-order Routh-Hurwitz and discrete RSS stability gates for
   runtime gain/damping composition schedules.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import hmac
import json
import re
from typing import Any, Mapping, Sequence

from .errors import CertificateError

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _require_int(value: Any, name: str, *, allow_zero: bool = True, allow_negative: bool = False) -> int:
    if type(value) is not int:
        raise CertificateError(f"{name} must be an exact integer (got {type(value).__name__})")
    if not allow_negative:
        if allow_zero and value < 0:
            raise CertificateError(f"{name} must be non-negative (got {value})")
        if not allow_zero and value <= 0:
            raise CertificateError(f"{name} must be positive (got {value})")
    return value


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_int_matrix(mat: Sequence[Sequence[int]], name: str) -> tuple[tuple[int, ...], ...]:
    if not isinstance(mat, Sequence) or isinstance(mat, (str, bytes)) or len(mat) == 0:
        raise CertificateError(f"{name} must be a non-empty square integer matrix")
    dim = len(mat)
    rows: list[tuple[int, ...]] = []
    for r_idx, row in enumerate(mat):
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != dim:
            raise CertificateError(f"{name}[{r_idx}] must have length {dim}")
        parsed = tuple(_require_int(val, f"{name}[{r_idx}][{c_idx}]", allow_negative=True) for c_idx, val in enumerate(row))
        rows.append(parsed)
    for i in range(dim):
        for j in range(i + 1, dim):
            if rows[i][j] != rows[j][i]:
                raise CertificateError(f"{name} must be symmetric ({name}[{i}][{j}] != {name}[{j}][{i}])")
    return tuple(rows)


def exact_matmul_int(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]) -> list[list[int]]:
    """Exact integer matrix multiplication with zero floating-point operations."""
    n = len(a)
    m = len(b[0])
    k = len(b)
    return [
        [sum(a[i][t] * b[t][j] for t in range(k)) for j in range(m)]
        for i in range(n)
    ]


def exact_trace_product_int(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]) -> int:
    """Compute exact integer trace(A @ B) for symmetric matrices A, B."""
    n = len(a)
    total = 0
    for i in range(n):
        row_a = a[i]
        row_b = b[i]
        for j in range(n):
            total += row_a[j] * row_b[j]
    return total


def exact_symmetric_psd_and_rank(mat: Sequence[Sequence[int | Fraction]]) -> tuple[bool, int]:
    """Decide positive semidefiniteness and exact rank of a symmetric rational matrix.

    Uses exact Sylvester diagonal congruence elimination over `fractions.Fraction`
    with zero floating-point rounding. Handles rank-deficient (singular) matrices
    soundly: a zero diagonal pivot is valid iff its entire active row/column is zero.
    """
    dim = len(mat)
    if dim == 0:
        raise CertificateError("matrix must be non-empty")
    work: list[list[Fraction]] = []
    for i in range(dim):
        if len(mat[i]) != dim:
            raise CertificateError("matrix must be square")
        work.append([v if isinstance(v, Fraction) else Fraction(_require_int(v, f"mat[{i}][{j}]", allow_negative=True), 1) for j, v in enumerate(mat[i])])
    for i in range(dim):
        for j in range(i + 1, dim):
            if work[i][j] != work[j][i]:
                raise CertificateError("matrix must be symmetric for exact PSD check")

    active = list(range(dim))
    rank = 0
    while active:
        neg_idx = next((idx for idx in active if work[idx][idx] < 0), None)
        if neg_idx is not None:
            return False, rank

        zero_idx = next((idx for idx in active if work[idx][idx] == 0), None)
        if zero_idx is not None:
            for other in active:
                if other != zero_idx and work[zero_idx][other] != 0:
                    return False, rank
            active.remove(zero_idx)
            continue

        pivot_idx = active[0]
        pivot = work[pivot_idx][pivot_idx]
        rank += 1
        active.remove(pivot_idx)
        for r in active:
            rp = work[r][pivot_idx]
            if rp == 0:
                continue
            scale = rp / pivot
            for c in active:
                if c < r:
                    continue
                updated = work[r][c] - scale * work[pivot_idx][c]
                work[r][c] = updated
                work[c][r] = updated

    return True, rank


def is_block_diagonal(mat: Sequence[Sequence[int]], block_sizes: Sequence[int]) -> bool:
    """Return True iff every entry outside the diagonal blocks is identically zero."""
    offsets: list[tuple[int, int]] = []
    pos = 0
    for size in block_sizes:
        offsets.append((pos, pos + size))
        pos += size
    for b_idx, (r0, r1) in enumerate(offsets):
        for c_idx, (c0, c1) in enumerate(offsets):
            if b_idx == c_idx:
                continue
            for r in range(r0, r1):
                for c in range(c0, c1):
                    if mat[r][c] != 0:
                        return False
    return True


def _extract_block(mat: Sequence[Sequence[int]], start: int, size: int) -> list[list[int]]:
    return [list(mat[r][start : start + size]) for r in range(start, start + size)]


@dataclass(frozen=True)
class ExactStackGramWitness:
    """Exact integer stacked factor-Gram witness (G_B, G_A) for a multi-adapter stack.

    For a composed low-rank update W = sum_i s_i B_i A_i with concatenated factors
    B = [s_1 B_1, ..., s_N B_N] and A = [A_1; ...; A_N] cleared onto integer scales
    R_B, R_A (combined scale `radix_scale = R_B * R_A`):
      - ||W||_F^2 = trace(G_B G_A) / radix_scale
      - ||W||_2^2 <= s  <=>  s * radix_scale * G_B - G_B G_A G_B >= 0 (PSD).
    """

    stack_sha256: str
    radix_scale: int
    adapter_ranks: tuple[int, ...]
    gram_b: tuple[tuple[int, ...], ...]
    gram_a: tuple[tuple[int, ...], ...]
    witness_sha256: str
    n_cal: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.stack_sha256, str) or not SHA256_RE.match(self.stack_sha256):
            raise CertificateError("gram witness stack_sha256 must be a 64-char lowercase hex digest")
        _require_int(self.radix_scale, "gram witness radix_scale", allow_zero=False)
        if not isinstance(self.adapter_ranks, tuple) or not self.adapter_ranks:
            raise CertificateError("gram witness adapter_ranks must be a non-empty tuple of positive ints")
        total_rank = 0
        for idx, r in enumerate(self.adapter_ranks):
            total_rank += _require_int(r, f"adapter_ranks[{idx}]", allow_zero=False)
        gb = _validate_int_matrix(self.gram_b, "gram_b")
        ga = _validate_int_matrix(self.gram_a, "gram_a")
        if len(gb) != total_rank or len(ga) != total_rank:
            raise CertificateError(
                f"gram matrix dimension mismatch: sum(adapter_ranks)={total_rank}, "
                f"len(gram_b)={len(gb)}, len(gram_a)={len(ga)}"
            )
        if self.n_cal is not None:
            _require_int(self.n_cal, "gram witness n_cal", allow_zero=True)
        if not isinstance(self.witness_sha256, str) or not SHA256_RE.match(self.witness_sha256):
            raise CertificateError("gram witness witness_sha256 must be a 64-char lowercase hex digest")

    def body_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "stack_sha256": self.stack_sha256,
            "radix_scale": self.radix_scale,
            "adapter_ranks": list(self.adapter_ranks),
            "gram_b": [list(row) for row in self.gram_b],
            "gram_a": [list(row) for row in self.gram_a],
        }
        if self.n_cal is not None:
            body["n_cal"] = self.n_cal
        return body

    def expected_witness_sha256(self) -> str:
        return _canonical_sha256(self.body_dict())

    @classmethod
    def create(
        cls,
        *,
        stack_sha256: str,
        radix_scale: int,
        adapter_ranks: Sequence[int],
        gram_b: Sequence[Sequence[int]],
        gram_a: Sequence[Sequence[int]],
        n_cal: int | None = None,
    ) -> ExactStackGramWitness:
        ranks = tuple(adapter_ranks)
        gb = _validate_int_matrix(gram_b, "gram_b")
        ga = _validate_int_matrix(gram_a, "gram_a")
        body: dict[str, Any] = {
            "stack_sha256": stack_sha256,
            "radix_scale": radix_scale,
            "adapter_ranks": list(ranks),
            "gram_b": [list(row) for row in gb],
            "gram_a": [list(row) for row in ga],
        }
        if n_cal is not None:
            body["n_cal"] = n_cal
        return cls(
            stack_sha256=stack_sha256,
            radix_scale=radix_scale,
            adapter_ranks=ranks,
            gram_b=gb,
            gram_a=ga,
            witness_sha256=_canonical_sha256(body),
            n_cal=n_cal,
        )


@dataclass(frozen=True)
class ExactGramCheckSummary:
    frobenius_sq_num: int
    radix_scale: int
    rank_b: int
    rank_a: int
    effective_rank: int
    block_orthogonal_b: bool


def verify_calibration_rank_gate(
    n_cal: int,
    rank: int,
    *,
    min_ratio_num: int = 1,
    min_ratio_den: int = 1,
) -> None:
    """Enforce exact N_cal >= (min_ratio_num / min_ratio_den) * rank identifiability gate.

    Blocks under-determined calibration regimes where nullspace projection or
    Gram conditioning is rank-deficient.
    """
    _require_int(n_cal, "n_cal", allow_zero=True)
    _require_int(rank, "rank", allow_zero=True)
    _require_int(min_ratio_num, "min_ratio_num", allow_zero=False)
    _require_int(min_ratio_den, "min_ratio_den", allow_zero=False)
    if n_cal * min_ratio_den < rank * min_ratio_num:
        raise CertificateError(
            f"calibration rank obstruction: n_cal ({n_cal}) < ({min_ratio_num}/{min_ratio_den}) * rank ({rank})"
        )


def verify_exact_stack_gram(
    witness: ExactStackGramWitness,
    *,
    expected_stack_sha256: str,
    adapter_frob_specs: Sequence[tuple[str, int, int, int, int]],
    adapter_spec_specs: Sequence[tuple[str, int, int, int, int]],
    joint_frob_num: int,
    joint_frob_den: int,
    joint_spec_num: int,
    joint_spec_den: int,
) -> ExactGramCheckSummary:
    """Verify exact stacked Gram bounds and diagonal-block certificate binding.

    `adapter_frob_specs` and `adapter_spec_specs` carry tuples:
      (adapter_id, metric_scaled, cert_radix_scale, scale_num, scale_den).
    """
    if not isinstance(witness, ExactStackGramWitness):
        raise CertificateError("gram_witness must be an ExactStackGramWitness instance")

    expected_digest = witness.expected_witness_sha256()
    if not hmac.compare_digest(witness.witness_sha256, expected_digest):
        raise CertificateError(
            f"forged gram witness digest: got {witness.witness_sha256}, expected {expected_digest}"
        )
    if not hmac.compare_digest(witness.stack_sha256, expected_stack_sha256):
        raise CertificateError(
            f"gram witness stack_sha256 mismatch: got {witness.stack_sha256}, expected {expected_stack_sha256}"
        )
    if len(witness.adapter_ranks) != len(adapter_frob_specs):
        raise CertificateError(
            f"gram witness adapter count ({len(witness.adapter_ranks)}) != stack size ({len(adapter_frob_specs)})"
        )

    psd_b, rank_b = exact_symmetric_psd_and_rank(witness.gram_b)
    if not psd_b:
        raise CertificateError("gram witness G_B is not positive semidefinite")
    psd_a, rank_a = exact_symmetric_psd_and_rank(witness.gram_a)
    if not psd_a:
        raise CertificateError("gram witness G_A is not positive semidefinite")

    effective_rank = max(rank_b, rank_a)
    if witness.n_cal is not None:
        verify_calibration_rank_gate(witness.n_cal, effective_rank)

    # Anti-forgery diagonal-block consistency: each adapter's exact Gram block
    # must match its certified scaled squared Frobenius norm and obey its spectral norm bound.
    offset = 0
    for block_rank, frob_spec, spec_spec in zip(witness.adapter_ranks, adapter_frob_specs, adapter_spec_specs):
        aid, frob_scaled, cert_radix, s_num, s_den = frob_spec
        _aid2, spec_scaled, cert_radix2, s_num2, s_den2 = spec_spec
        gb_ii = _extract_block(witness.gram_b, offset, block_rank)
        ga_ii = _extract_block(witness.gram_a, offset, block_rank)
        offset += block_rank

        block_frob_num = exact_trace_product_int(gb_ii, ga_ii)
        # Require block_frob_num / witness.radix_scale == (frob_scaled / cert_radix) * (s_num / s_den)^2
        lhs = block_frob_num * cert_radix * (s_den * s_den)
        rhs = frob_scaled * (s_num * s_num) * witness.radix_scale
        if lhs != rhs:
            raise CertificateError(
                f"gram witness diagonal block mismatch for {aid}: "
                f"trace(G_B,ii G_A,ii)/{witness.radix_scale} != certified scaled frobenius_sq "
                f"({block_frob_num}/{witness.radix_scale} vs ({frob_scaled}/{cert_radix})*({s_num}/{s_den})^2)"
            )

        # Require ||s_i Delta_i||_2^2 <= (spec_scaled / cert_radix2) * (s_num2 / s_den2)^2
        # via Q_ii = (spec_scaled * s_num2^2 * witness.radix_scale) * G_B,ii - (cert_radix2 * s_den2^2) * (G_B,ii G_A,ii G_B,ii) >= 0.
        gb_ga_ii = exact_matmul_int(gb_ii, ga_ii)
        gb_ga_gb_ii = exact_matmul_int(gb_ga_ii, gb_ii)
        coeff_s = spec_scaled * (s_num2 * s_num2) * witness.radix_scale
        coeff_d = cert_radix2 * (s_den2 * s_den2)
        q_block = [
            [coeff_s * gb_ii[r][c] - coeff_d * gb_ga_gb_ii[r][c] for c in range(block_rank)]
            for r in range(block_rank)
        ]
        block_psd, _ = exact_symmetric_psd_and_rank(q_block)
        if not block_psd:
            raise CertificateError(
                f"gram witness diagonal block spectral norm exceeds certified bound for {aid}"
            )

    # Exact composed Frobenius norm squared: trace(G_B G_A) / witness.radix_scale <= joint_frob_num / joint_frob_den.
    composed_frob_num = exact_trace_product_int(witness.gram_b, witness.gram_a)
    if composed_frob_num < 0:
        raise CertificateError("gram witness composed Frobenius trace is negative")
    if composed_frob_num * joint_frob_den > joint_frob_num * witness.radix_scale:
        raise CertificateError(
            f"composed stack exact frobenius_sq exceeds joint bound "
            f"({composed_frob_num}/{witness.radix_scale} > {joint_frob_num}/{joint_frob_den})"
        )

    # Exact composed spectral norm squared:
    # ||W||_2^2 <= joint_spec_num / joint_spec_den  <=>  Q_int = (joint_spec_num * R) G_B - joint_spec_den * (G_B G_A G_B) >= 0.
    dim = len(witness.gram_b)
    gb_ga = exact_matmul_int(witness.gram_b, witness.gram_a)
    gb_ga_gb = exact_matmul_int(gb_ga, witness.gram_b)
    scale_s = joint_spec_num * witness.radix_scale
    q_composed = [
        [scale_s * witness.gram_b[r][c] - joint_spec_den * gb_ga_gb[r][c] for c in range(dim)]
        for r in range(dim)
    ]
    spec_psd, _ = exact_symmetric_psd_and_rank(q_composed)
    if not spec_psd:
        raise CertificateError(
            f"composed stack exact spectral_norm_sq exceeds joint bound ({joint_spec_num}/{joint_spec_den})"
        )

    return ExactGramCheckSummary(
        frobenius_sq_num=composed_frob_num,
        radix_scale=witness.radix_scale,
        rank_b=rank_b,
        rank_a=rank_a,
        effective_rank=effective_rank,
        block_orthogonal_b=is_block_diagonal(witness.gram_b, witness.adapter_ranks),
    )


def verify_lawvere_additive_budget(
    step_drifts: Sequence[tuple[int, int]],
    max_total_drift: tuple[int, int],
) -> Fraction:
    """Verify exact Lawvere hemimetric telescoping sum_i d_i <= D_max with zero floats.

    Each drift is an exact non-negative rational pair (num, den) with den > 0.
    """
    max_num, max_den = max_total_drift
    _require_int(max_num, "max_total_drift.num", allow_zero=True)
    _require_int(max_den, "max_total_drift.den", allow_zero=False)
    limit = Fraction(max_num, max_den)
    total = Fraction(0, 1)
    for idx, (num, den) in enumerate(step_drifts):
        _require_int(num, f"step_drifts[{idx}].num", allow_zero=True)
        _require_int(den, f"step_drifts[{idx}].den", allow_zero=False)
        total += Fraction(num, den)
    if total > limit:
        raise CertificateError(f"Lawvere additive drift {total} exceeds budget {limit}")
    return total


def verify_routh_hurwitz_3rd_order(
    a0: tuple[int, int],
    a1: tuple[int, int],
    a2: tuple[int, int],
    a3: tuple[int, int],
) -> Fraction:
    """Verify exact 3rd-order Routh-Hurwitz stability: a_i > 0 and a1 * a2 > a0 * a3.

    Returns the exact positive Hurwitz margin `a1 * a2 - a0 * a3`, failing closed
    at or beyond the hunting boundary (e.g. Watt-Maxwell K_crit = 10 where margin == 0).
    """
    coeffs: list[Fraction] = []
    for name, (num, den) in (("a0", a0), ("a1", a1), ("a2", a2), ("a3", a3)):
        _require_int(num, f"{name}.num", allow_zero=False)
        _require_int(den, f"{name}.den", allow_zero=False)
        coeffs.append(Fraction(num, den))
    margin = coeffs[1] * coeffs[2] - coeffs[0] * coeffs[3]
    if margin <= 0:
        raise CertificateError(
            f"Routh-Hurwitz 3rd-order instability: a1*a2 - a0*a3 = {margin} <= 0"
        )
    return margin


def verify_discrete_rss_stability(
    step_h: tuple[int, int],
    pole_p: tuple[int, int],
    gain_bk: tuple[int, int],
) -> Fraction:
    """Verify exact discrete relaxed-static-stability (RSS) closed-loop contractivity.

    For x_{t+1} = (1 + h*p - h*b*k) * x_t with h > 0, p >= 0, b*k > 0:
      |1 + h*p - h*b*k| < 1  <=>  h*p < h*b*k < 2 + h*p.
    Fails closed on both the low-gain stall cliff (h*b*k <= h*p) and the discrete
    over-gain period-doubling cliff (h*b*k >= 2 + h*p).
    """
    h = Fraction(_require_int(step_h[0], "step_h.num", allow_zero=False), _require_int(step_h[1], "step_h.den", allow_zero=False))
    p = Fraction(_require_int(pole_p[0], "pole_p.num", allow_zero=True), _require_int(pole_p[1], "pole_p.den", allow_zero=False))
    bk = Fraction(_require_int(gain_bk[0], "gain_bk.num", allow_zero=False), _require_int(gain_bk[1], "gain_bk.den", allow_zero=False))
    hp = h * p
    hbk = h * bk
    low_margin = hbk - hp
    high_margin = Fraction(2, 1) + hp - hbk
    if low_margin <= 0:
        raise CertificateError(
            f"discrete RSS low-gain instability: h*b*k ({hbk}) <= h*p ({hp})"
        )
    if high_margin <= 0:
        raise CertificateError(
            f"discrete RSS over-gain instability: h*b*k ({hbk}) >= 2 + h*p ({2 + hp})"
        )
    return min(low_margin, high_margin)
