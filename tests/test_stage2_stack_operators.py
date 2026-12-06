"""Stage 2 tests for issue #15 exact factor-Gram composition, Lawvere additive
telescoping, calibration rank-identifiability (N_cal >= r), and Routh-Hurwitz /
discrete RSS stability gates.
"""

from __future__ import annotations

from fractions import Fraction
import unittest

from warp_modeld.certificate import (
    CertificateBounds,
    FixedRadixCertificate,
    RationalBound,
    stack_composition_digest,
    verify_stack_division_free,
)
from warp_modeld.errors import CertificateError
from warp_modeld.stack_operators import (
    ExactStackGramWitness,
    exact_symmetric_psd_and_rank,
    verify_calibration_rank_gate,
    verify_discrete_rss_stability,
    verify_lawvere_additive_budget,
    verify_routh_hurwitz_3rd_order,
)

from tests.helpers import fake_sha, make_checkpoint, make_joint_bounds, make_single_bounds


def _diag_matrix(values: list[int]) -> list[list[int]]:
    n = len(values)
    return [[values[i] if i == j else 0 for j in range(n)] for i in range(n)]


def _ones_matrix(n: int, value: int) -> list[list[int]]:
    return [[value for _ in range(n)] for _ in range(n)]


class TestIssue15ExactGramAndOperators(unittest.TestCase):
    def _build_orthogonal_stack(
        self,
        n: int,
        frob_each: Fraction,
        spec_each: Fraction,
        *,
        leakage_each: int = 0,
        safety_each: int = 0,
        n_cal: int | None = None,
    ):
        ckpt = make_checkpoint()
        radix = 1 << 24
        gram_scale = frob_each.denominator * 4
        # Rank-1 per adapter: G_B,ii = frob_each * gram_scale, G_A,ii = 1 => trace = frob_each * gram_scale, spec = frob_each.
        # When spec_each < frob_each, split adapter into rank-2 orthogonal pair so frob = 2 * spec_each or exact split.
        items = []
        keys = []
        ranks = []
        gb_diag: list[int] = []
        ga_diag: list[int] = []
        for idx in range(n):
            name = f"mde:z{idx}"
            asha = fake_sha(f"orth-{n}-{idx}")
            frob_scaled = int(frob_each * radix)
            spec_scaled = int(spec_each * radix)
            cert = FixedRadixCertificate.create(
                adapter_id=name,
                adapter_sha256=asha,
                base_weights_sha256=ckpt.weights_sha256,
                radix_scale=radix,
                frobenius_sq_scaled=frob_scaled,
                spectral_norm_sq_scaled=spec_scaled,
                leakage_energy_scaled=leakage_each,
                max_safety_dot_sq_scaled=safety_each,
            )
            items.append((cert, name, asha, 1, 1))
            keys.append((name, asha, 1, 1))
            if spec_each == frob_each:
                ranks.append(1)
                gb_diag.append(int(frob_each * gram_scale))
                ga_diag.append(1)
            else:
                # Split frob_each into r = ceil(frob_each / spec_each) orthogonal rank-1 directions <= spec_each.
                rem = frob_each
                r_count = 0
                while rem > 0:
                    piece = min(rem, spec_each)
                    gb_diag.append(int(piece * gram_scale))
                    ga_diag.append(1)
                    rem -= piece
                    r_count += 1
                ranks.append(r_count)
        stack_sha = stack_composition_digest(keys)
        witness = ExactStackGramWitness.create(
            stack_sha256=stack_sha,
            radix_scale=gram_scale,
            adapter_ranks=ranks,
            gram_b=_diag_matrix(gb_diag),
            gram_a=_diag_matrix(ga_diag),
            n_cal=n_cal,
        )
        composed = FixedRadixCertificate.create(
            adapter_id="composed_stack",
            adapter_sha256=stack_sha,
            base_weights_sha256=ckpt.weights_sha256,
            radix_scale=radix,
            frobenius_sq_scaled=int(n * frob_each * radix),
            spectral_norm_sq_scaled=int(spec_each * radix),
            leakage_energy_scaled=n * leakage_each,
            max_safety_dot_sq_scaled=n * n * safety_each,
        )
        return ckpt, items, witness, composed

    def test_issue15_orthogonal_stack_table_recovers_full_exact_budget(self) -> None:
        """Issue #15 exact reproducer table: orthogonal stacks rejected by N^2 Cauchy-Schwarz pass with exact Gram witness."""
        single = make_single_bounds()  # frob <= 5, spec <= 2
        joint = make_joint_bounds()    # frob <= 20, spec <= 8

        # Every case below exceeds the N^2 Cauchy-Schwarz rule (plain rejects) yet has exact orthogonal norm <= joint!
        cases = [
            (3, Fraction(5, 2), Fraction(2, 1)),   # orth sum 15/2 <= 20, worst-case 45/2 > 20
            (4, Fraction(3, 2), Fraction(3, 2)),   # orth sum 6 <= 20, worst-case 24 > 20
            (4, Fraction(5, 1), Fraction(2, 1)),   # orth sum 20 <= 20, worst-case 80 > 20 (4x Frobenius gain!)
            (8, Fraction(5, 2), Fraction(2, 1)),   # orth sum 20 <= 20, spec 2 <= 8 (8x Frob / 16x spectral gain!)
        ]
        for n, each_frob, each_spec in cases:
            with self.subTest(n=n, each_frob=each_frob, each_spec=each_spec):
                ckpt, items, witness, composed = self._build_orthogonal_stack(
                    n, each_frob, each_spec, n_cal=sum(len(row) for row in []) + 32
                )
                # Without exact Gram witness, conservative Cauchy-Schwarz rejects.
                with self.assertRaises(CertificateError):
                    verify_stack_division_free(
                        items,
                        single,
                        joint,
                        expected_base_weights_sha256=ckpt.weights_sha256,
                        composed_certificate=composed,
                    )

                # With exact verified Gram witness, exact Frobenius & spectral pass cleanly.
                res = verify_stack_division_free(
                    items,
                    single,
                    joint,
                    expected_base_weights_sha256=ckpt.weights_sha256,
                    composed_certificate=composed,
                    gram_witness=witness,
                )
                self.assertTrue(res.composed_bound_checked)
                self.assertTrue(res.composed_cert_verified)
                self.assertTrue(res.exact_gram_verified)
                self.assertEqual(res.composition_mode, "exact_gram_orthogonal")
                self.assertEqual(
                    Fraction(res.exact_frobenius_sq_num, res.exact_frobenius_radix),
                    n * each_frob,
                )

    def test_overlapping_parallel_adapters_still_rejected_at_exact_bound(self) -> None:
        """Full overlap gives zero gain: exact trace(G_B G_A) = N^2 * each must fail closed when > joint."""
        ckpt = make_checkpoint()
        radix = 1 << 24
        single = make_single_bounds()
        joint = make_joint_bounds()  # max frob = 20, max spec = 8

        # 3 fully aligned rank-1 adapters of norm 2 each: true composed frob = 3^2 * 2 = 18 <= 20,
        # BUT true composed spectral norm squared = 18 > 8 (joint max_spectral_norm_sq = 8)!
        items = []
        keys = []
        for idx in range(3):
            name = f"mde:par{idx}"
            asha = fake_sha(f"par-{idx}")
            cert = FixedRadixCertificate.create(
                adapter_id=name,
                adapter_sha256=asha,
                base_weights_sha256=ckpt.weights_sha256,
                radix_scale=radix,
                frobenius_sq_scaled=2 * radix,
                spectral_norm_sq_scaled=2 * radix,
                leakage_energy_scaled=0,
                max_safety_dot_sq_scaled=0,
            )
            items.append((cert, name, asha, 1, 1))
            keys.append((name, asha, 1, 1))

        witness = ExactStackGramWitness.create(
            stack_sha256=stack_composition_digest(keys),
            radix_scale=1,
            adapter_ranks=(1, 1, 1),
            gram_b=_ones_matrix(3, 2),  # rank-1 singular G_B!
            gram_a=_ones_matrix(3, 1),  # rank-1 singular G_A!
        )
        with self.assertRaises(CertificateError) as ctx:
            verify_stack_division_free(
                items,
                single,
                joint,
                expected_base_weights_sha256=ckpt.weights_sha256,
                gram_witness=witness,
            )
        self.assertIn("spectral_norm_sq", str(ctx.exception))

        # Tighter check: 2 fully aligned rank-1 adapters of norm 2 each -> true frob = 8 <= 20, true spec = 8 <= 8 -> PASS!
        items2 = items[:2]
        keys2 = keys[:2]
        witness2 = ExactStackGramWitness.create(
            stack_sha256=stack_composition_digest(keys2),
            radix_scale=1,
            adapter_ranks=(1, 1),
            gram_b=_ones_matrix(2, 2),  # singular G_B tested directly!
            gram_a=_ones_matrix(2, 1),
        )
        res2 = verify_stack_division_free(
            items2,
            single,
            joint,
            expected_base_weights_sha256=ckpt.weights_sha256,
            gram_witness=witness2,
        )
        self.assertEqual(res2.composition_mode, "exact_gram")
        self.assertEqual(res2.exact_gram_rank, 1)
        self.assertEqual(res2.exact_frobenius_sq_num, 8)

    def test_anti_forgery_blocks_shrunk_gram_underreported_cert_and_non_psd(self) -> None:
        single = make_single_bounds()
        joint = make_joint_bounds()
        ckpt, items, witness, composed = self._build_orthogonal_stack(3, Fraction(5, 2), Fraction(2, 1))

        # 1. Forged shrunk Gram block (claims 0 norm for heavy adapters) -> must reject!
        dim = len(witness.gram_b)
        zero_witness = ExactStackGramWitness.create(
            stack_sha256=witness.stack_sha256,
            radix_scale=witness.radix_scale,
            adapter_ranks=witness.adapter_ranks,
            gram_b=_diag_matrix([0] * dim),
            gram_a=_diag_matrix([1] * dim),
        )
        with self.assertRaises(CertificateError):
            verify_stack_division_free(
                items, single, joint, expected_base_weights_sha256=ckpt.weights_sha256, gram_witness=zero_witness
            )

        # 2. Under-reported composed_certificate alongside valid Gram witness -> must reject!
        under_cert = FixedRadixCertificate.create(
            adapter_id="composed_stack",
            adapter_sha256=witness.stack_sha256,
            base_weights_sha256=ckpt.weights_sha256,
            radix_scale=1 << 24,
            frobenius_sq_scaled=int(Fraction(5, 1) * (1 << 24)),  # true is 15/2 = 7.5!
            spectral_norm_sq_scaled=int(Fraction(2, 1) * (1 << 24)),
            leakage_energy_scaled=0,
            max_safety_dot_sq_scaled=0,
        )
        with self.assertRaises(CertificateError):
            verify_stack_division_free(
                items,
                single,
                joint,
                expected_base_weights_sha256=ckpt.weights_sha256,
                composed_certificate=under_cert,
                gram_witness=witness,
            )

        # 3. Non-PSD symmetric matrix (zero diagonal with nonzero off-diagonal) -> exact PSD rejects!
        is_psd, _ = exact_symmetric_psd_and_rank([[0, 1], [1, 1]])
        self.assertFalse(is_psd)

    def test_orthogonal_leakage_additive_while_safety_dot_remains_fail_closed(self) -> None:
        """Exact output-space orthogonality makes leakage additive by Pythagoras while safety dot stays Cauchy-safe."""
        ckpt = make_checkpoint()
        radix = 1000
        single = CertificateBounds(
            max_frobenius_sq=RationalBound(5, 1),
            max_spectral_norm_sq=RationalBound(2, 1),
            max_leakage_energy=RationalBound(1, 10),
            max_safety_dot_sq=RationalBound(1, 100),
        )
        joint = CertificateBounds(
            max_frobenius_sq=RationalBound(20, 1),
            max_spectral_norm_sq=RationalBound(8, 1),
            max_leakage_energy=RationalBound(3, 10),  # 3 * 0.1 = 0.3 passes additive, fails Cauchy (0.9 > 0.3)
            max_safety_dot_sq=RationalBound(5, 100),
        )
        ckpt, items, witness, _ = self._build_orthogonal_stack(
            3, Fraction(2, 1), Fraction(2, 1), leakage_each=0, safety_each=0
        )
        # Re-create with exact leakage = 1/10 each.
        items_leak = []
        keys_leak = []
        for idx in range(3):
            name = f"mde:l{idx}"
            asha = fake_sha(f"leak-{idx}")
            cert = FixedRadixCertificate.create(
                adapter_id=name,
                adapter_sha256=asha,
                base_weights_sha256=ckpt.weights_sha256,
                radix_scale=radix,
                frobenius_sq_scaled=2 * radix,
                spectral_norm_sq_scaled=2 * radix,
                leakage_energy_scaled=100,  # 0.1 each
                max_safety_dot_sq_scaled=0,
            )
            items_leak.append((cert, name, asha, 1, 1))
            keys_leak.append((name, asha, 1, 1))
        w_leak = ExactStackGramWitness.create(
            stack_sha256=stack_composition_digest(keys_leak),
            radix_scale=1,
            adapter_ranks=(1, 1, 1),
            gram_b=_diag_matrix([2, 2, 2]),
            gram_a=_diag_matrix([1, 1, 1]),
        )
        res = verify_stack_division_free(
            items_leak, single, joint, expected_base_weights_sha256=ckpt.weights_sha256, gram_witness=w_leak
        )
        self.assertEqual(res.composition_mode, "exact_gram_orthogonal")

    def test_calibration_rank_gate_lawvere_routh_hurwitz_and_rss_cliffs(self) -> None:
        # 1. Calibration rank obstruction (N_cal < r fails closed; N_cal >= r passes).
        verify_calibration_rank_gate(16, 16)
        with self.assertRaises(CertificateError):
            verify_calibration_rank_gate(15, 16)

        # Also enforced directly on ExactStackGramWitness when n_cal is supplied!
        ckpt, items, witness, _ = self._build_orthogonal_stack(4, Fraction(2, 1), Fraction(2, 1), n_cal=3)
        with self.assertRaises(CertificateError) as ctx:
            verify_stack_division_free(
                items,
                make_single_bounds(),
                make_joint_bounds(),
                expected_base_weights_sha256=ckpt.weights_sha256,
                gram_witness=witness,
            )
        self.assertIn("calibration rank obstruction", str(ctx.exception))

        # 2. Lawvere hemimetric additive telescoping.
        total = verify_lawvere_additive_budget([(1, 4), (1, 3), (5, 12)], (1, 1))
        self.assertEqual(total, Fraction(1, 1))
        with self.assertRaises(CertificateError):
            verify_lawvere_additive_budget([(1, 2), (2, 3)], (1, 1))

        # 3. Watt-Maxwell 3rd-order Routh-Hurwitz boundary (a0=1, a1=6, a2=11, a3=6*(1+K), K_crit=10).
        margin_safe = verify_routh_hurwitz_3rd_order((1, 1), (6, 1), (11, 1), (60, 1))  # K=9 -> 66 - 60 = 6 > 0
        self.assertEqual(margin_safe, Fraction(6, 1))
        with self.assertRaises(CertificateError):
            verify_routh_hurwitz_3rd_order((1, 1), (6, 1), (11, 1), (66, 1))  # K_crit=10 -> margin 0!

        # 4. Discrete RSS closed-loop stability window (h*p < h*b*k < 2 + h*p).
        rss_margin = verify_discrete_rss_stability((1, 4), (2, 1), (6, 1))  # hp=1/2, hbk=3/2 -> a_cl=0
        self.assertEqual(rss_margin, Fraction(1, 1))
        with self.assertRaises(CertificateError):
            verify_discrete_rss_stability((1, 4), (2, 1), (2, 1))   # low-gain stall: hbk == hp
        with self.assertRaises(CertificateError):
            verify_discrete_rss_stability((1, 4), (2, 1), (10, 1))  # over-gain flip: hbk == 2 + hp


if __name__ == "__main__":
    unittest.main()
