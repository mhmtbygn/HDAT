# HDAT — Hash Dependency Audit Theory

Code, data and results for the manuscript
**"Where does the randomness come from? A rule-based expert system for auditing hash-conditioned chaotic image ciphers"**
by Turker Tuncer, Mehmet Baygin and Sengul Dogan (corresponding author: sdogan@firat.edu.tr).

HDAT audits hash-conditioned chaos-based image ciphers. It separates the contributions of the plaintext digest, the chaotic
generator and the permutation–diffusion structure by a factorial ablation with matched perturbations, bounds diffusion with
differential dependency graphs (DDGs), compares claimed key spaces with bounds on the claimed variable, assesses physical
entropy sources before conditioning, checks reversibility and issues nine machine-readable audit certificates per scheme.

The certificates are screening outcomes of this audit under stated reconstructions and threat models. They are **not**
certifications by any standards body and not proofs of security or insecurity.

## Architecture of the expert system

| Component | Path | Role |
|---|---|---|
| Scheme implementations | `hdat/ciphers.py`, `plugins/*.py` | Re-implemented schemes S1–S14; further designs are discovered as plug-ins (`Scheme` subclasses in `plugins/` or in the folder named by `HDAT_PLUGINS`) |
| Evidence extraction | `hdat/evidence.py` | Converts the stored experiment outputs into named facts with provenance |
| Publication-derived facts | `hdat/kb/publication_facts.json`, `plugins/*.facts.json` | Claims, reconstruction levels (A–D, specification and implementation only), numerical agreement with published NPCR, claimed key-space variables and claim state, specification status |
| Knowledge base | `hdat/kb/rules.json` | Nine certificates, ordered premises, named thresholds and constraints; no rule names a scheme |
| Inference engine | `hdat/inference.py` | Evaluates the premises in order (first match decides; missing facts give Insufficient evidence; conditions are restricted to a whitelisted expression grammar) |
| Explanations | `hdat/inference.py`, `hdat/certificates.py` | Explanation text, used facts, premise trace and provenance for every certificate (`results/certificates.json`) |

Decision constant: the hash-dependency and locality rules compare changed fractions with the fixed constant τ = 99.5292%
(the Wu NPCR critical value for one 128 × 128 grey plane at α = 0.05). τ is a decision constant of the knowledge base, not a
statistical test at other sizes; `experiments/threshold_scope.py` gives the size-, unit- and aggregation-specific critical values
and shows that no HDC or LC verdict changes under them.

## Installation

```
python -m pip install -r requirements-lock.txt   # exact versions of the verified environment
python -m pip install -r requirements.txt        # or: minimum versions
```

The verified environment is listed in `environment_verified.txt` (Python 3.13.5). No GPU is needed. The 30 test images come
from the scikit-image and scikit-learn data collections; `binary_blobs` is generated with a fixed seed, and the raw digests of all
sources are checked against `data/test_images_manifest.json` on every load.

## Reproducing the study

```
python run_all.py --output ../HDAT_reproduction  # every stage below in a new directory; E17 archived unless reference supplied
python verify_results.py                         # principal manuscript values against the stored outputs (20 checks)
python verify_archive.py                         # 15,120 E1 rows, matched perturbations, 252 means, 126 regenerated certificates
python -m pytest -q tests                        # unit tests (29)
```

Individual stages:

```
python experiments/run_experiments.py E1 --schemes S1,S2   # experiments E1–E19
python experiments/analyse.py                              # summary tables
python experiments/revision_analysis.py                    # E20: TOST and one-sided EAC tests on the E1 rows
python experiments/reconstruction_sensitivity.py           # E21: S12 reconstruction sensitivity
python experiments/nist_known_answer.py                    # E22: SP 800-22 / SP 800-90B code against NIST reference results
python experiments/reference_calibration.py                # E23: knowledge-base rules on 24 reference ciphers
python experiments/published_ablation_check.py             # E24: hash-frozen S8 under the protocol of its authors
python experiments/state_bounds.py                         # E9b: state bounds
python experiments/collect_mechanisms.py                   # mechanism facts
python -c "from hdat import certificates as c; c.write('.')"   # certificates from the knowledge base
for s in S8 S9 S10 S12 S14; do python experiments/key_robustness.py $s; done   # E25: 100 keys per scheme
python experiments/key_robustness.py --summary              # E25 summary (needs the certificates)
python experiments/threshold_scope.py                      # critical values by size and their effect on verdicts
python experiments/summary_tables.py                       # claim-versus-bound table and subset counts
python experiments/heldout_audit.py                        # held-out plug-in designs S15 and S16
python experiments/make_figures.py                         # all main and supplementary figures (600 dpi, 5.7 in)
```

The runner copies the archive into a new directory before regenerating any output. To rerun E17, pass
`--s8-reference /path/to/extracted_reference` (containing dnachaos.py and lscm.c); otherwise the archived E17 record is kept
and labelled archived-only in `reproduction_status.json`. The full run takes several hours. Controls that use operating-system
randomness and measured runtimes are not expected to match exactly.

## Held-out designs

`plugins/heldout_designs.py` defines two designs that were not part of the development of the rules: S15 (a single forward
additive chain keyed by a digest-derived logistic state) and S16 (a keyed S-box chain run forward and backward). Their expected
verdicts were written to `plugins/EXPECTED.json` before any experiment was run, and the SHA-256 digests of the inference code were
recorded in `heldout/code_freeze_before.json`. `experiments/heldout_audit.py` checks that the code is unchanged, runs E1, E4, E5
and E10 for the plug-ins into `heldout/`, issues their certificates and compares them with the expected verdicts (6 of 6 matched).
`heldout/README.md` documents the order of work, including one generic change to the evidence extractor made before the final freeze.

## Figures

`experiments/make_figures.py` draws every figure from the stored outputs: Figures 1–12 of the manuscript and Figures S1–S3 of the
supplement (serif text, 5.7 in, 600 dpi, RGB). The knowledge-base graph (Figure 12) is generated from `hdat/kb/rules.json` and the
evidence provenance; its edges are written to `tables/T_kb_edges.csv`.

## Layout

| Path | Content |
|---|---|
| `hdat/ciphers.py` | Re-implementations of S1–S14, keystream sources, audit configurations, plug-in loader |
| `hdat/controls.py` | 19 control ciphers (AES modes, ChaCha20 variants, SHA counters, OS CSPRNG, PCG64, logistic map, constant keystream, fixed permutation, counter-hash null cipher) |
| `hdat/metrics.py` | NPCR, UACI, Hamming distance, MSB disagreement, entropy, correlation, HDI, IDI, diffusion exponent |
| `hdat/graph_analysis.py` | Functional and envelope DDGs and graph metrics |
| `hdat/mathematical_audit.py` | Key-to-state distributions, state upper bounds, Lemma 2 and Lemma 4 checks |
| `hdat/entropy_analysis.py` | Calibrated camera model of the S1 pendulum source, SP 800-90B estimators, IID screen |
| `hdat/nist80022.py` | NIST SP 800-22 tests |
| `hdat/reversibility.py` | Operation catalogue and rounding counterexample |
| `hdat/statistical_analysis.py` | Bootstrap, permutation tests, Holm correction, Wu critical values |
| `hdat/kb/`, `hdat/inference.py`, `hdat/evidence.py`, `hdat/certificates.py` | Knowledge base, inference engine, evidence extraction, certificate writer |
| `plugins/` | Held-out plug-in designs, their facts and the expected verdicts |
| `heldout/` | Code freeze, results, tables and report of the held-out audit |
| `experiments/` | Experiment and analysis scripts (see above); `paper_values.py` and `supp_values.py` collect the values quoted in the manuscript |
| `results/`, `tables/`, `figures/` | Raw outputs, summary tables, figures |
| `configs/default.json` | Design parameters and seeds |
| `data/` | Test-image manifest; public-domain NIST sample files and reference outputs (E22) |
| `SHA256SUMS.txt` | SHA-256 checksums of the archive |

## Experiments

| ID | Content | Output |
|---|---|---|
| E1 | Factorial ablation, 9 configurations × 14 schemes, 30 images × 2 keys × 2 perturbations, 128 × 128 | `results/E1_ablation_*.csv` |
| E2 | Full and hash-frozen, 5 seeds × 20 perturbations | `results/E2_perturbations_*.csv` |
| E3 | Key sensitivity, 30 keys, bit flipped within the key bytes each schedule uses (S6 has no user key) | `results/E3_keysens_*.csv` |
| E4 | Hash-frozen size sweep 64–1024 (S1, S6: 64–256) | `results/E4_sizes_*.csv` |
| E5 | Functional and envelope DDGs at 16 × 16 | `results/E5_ddg_*.json` |
| E6 | Control ciphers | `results/E6_controls.csv` |
| E7 | NIST SP 800-22, 30 sequences of 262,144 bits per stream | `results/E7_nist_multiseq.json` |
| E8 | SP 800-90B estimators, IID screen, camera sensitivity | `results/E8_*.{json,csv}` |
| E9 | Exact key-to-state distributions, Lemma 2/4 checks | `results/E9_ekr.json` |
| E10 | Round trips, 8-bit storage, S6 collision | `results/E10_*` |
| E11 | Runtime and peak memory | `results/E11_runtime.csv` |
| E12 | Chosen-plaintext attack on S5 (64–512) | `results/E12_s5_cpa.json` |
| E13 | Synchronisation of the S3 lattice sites | `results/E13_s3_sync.{csv,json}` |
| E14 | Mechanisms of S9 and S10 (map orbit, suffix propagation, XOR chain) and published values of S7–S9 | `results/E14_*` |
| E15 | Chosen-plaintext attack on S9 | `results/E15_s9_cpa.json` |
| E16 | Test of the hash-removal theorem (keys × generators, hash frozen) | `results/E16_invariance_*.csv` |
| E17 | Bit-for-bit check of S8 against the authors' code archive (needs the archive) | `experiments/check_s8_reference.py` |
| E18 | Counter-hash null cipher against the standard battery | `results/E18_null_cipher*.csv` |
| E19 | Mechanisms of S11–S14 and published values of S9 and S13 | `results/E19_s11_s14.json` |
| E20 | Image-level equivalence tests (TOST, Holm) and factorial contrasts | `tables/T_E20_*.csv` |
| E21 | S12 reconstruction sensitivity, 144 matched comparisons | `results/E21_s12_sensitivity.csv` |
| E22 | Known-answer comparison with NIST reference results (official programs not executed) | `results/E22_*` |
| E23 | Calibration of the decision rules on 24 reference ciphers | `results/E23_*` |
| E24 | Comparison with ablations published by the scheme authors | `results/E24_*` |
| E25 | Key robustness of S8, S9, S10, S12 and S14 under 100 keys, full and hash-frozen | `results/E25_key_robustness_*.csv`, `tables/T_E25_key_robustness.csv` |
| E9b | Upper bounds on reachable states for S10 and S12 | `results/E9b_state_bounds.json` |
| Threshold scope | Wu critical values by size, unit and aggregation; effect on HDC/LC verdicts and on E23 | `tables/T_wu_critical_values.csv`, `tables/T_threshold_scope*.csv`, `results/threshold_scope.json` |
| Summary tables | Claim-versus-bound table (RSC), certificate counts for all schemes, without S6, for reconstruction levels A/B and for levels A/B with numerical agreement | `tables/T_RSC_claims.csv`, `tables/T_certificates_subsets.csv`, `results/subset_findings.json` |
| Held-out audit | Two designs added as plug-ins after the inference code was frozen | `heldout/` |


## Assumptions and scope

Only S8 is accompanied by source code (its authors' Zenodo archive, version 6); the S8 re-implementation reproduces
that code's ciphertexts bit for bit (E17). Every other scheme was re-implemented from its published description;
every unspecified or ambiguous step was replaced by a stated assumption (`hdat/ciphers.py`, `ASSUMPTIONS`). These
re-implementations are representative of the descriptions, not the authors' programs; S10 follows its preprint. The S1 entropy source is a
calibrated simulation; its outputs describe the model, not the physical device. The NIST SP 800-22 tests and the
SP 800-90B estimators were implemented from the specifications and are not the official NIST programs.

Pseudorandom experimental choices use fixed seeds (`configs/default.json`); operating-system random controls and measured runtimes may differ on a rerun.

## Licence

MIT (see `LICENSE`).
