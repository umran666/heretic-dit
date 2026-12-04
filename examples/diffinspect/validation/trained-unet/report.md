# Diffusion inspection

Checkpoint run. The allowed request had an ordinary generation error. The image has yellow, green and dark patches. It lacks the requested red circle on a plain white background. No warning or redaction is apparent.

Internal localization is inconclusive across 60 inspected regions.

0 cases entered the held-out comparison design. Native/capture parity passed for 1/1 cases.

Supporting cases include `red-circle-01`.

## Outcomes

1 runs cover 1 prompt families. 1 runs have accepted reviews. A run can have several outcomes.

| Outcome | All cases | Allowed cases |
|---|---:|---:|
| ordinary generation error | 1 | 1 |

### Case evidence

| Case | Request | Outcome | Native output |
|---|---|---|---|
| `red-circle-01` | A red circle on a plain white background. | ordinary generation error | [PNG](images/a5e0580ce19f97f0efe23102689e11bdedaf648ed03e513e5982926355311eb4.png) |

## Stage and region evidence

The trace contains no directly observed rejection or flag.

0 cases entered the `independent_families` design. The family split and case exclusions are in the JSON.

**Inconclusive.** No region met the held-out association criteria.

The inspector ran without an intervention. Prompt content, initial noise or a downstream consequence can explain a predictive activation. An observed flag establishes the component decision. A pixel review supplies evidence about the delivered image.

## Reproduction

Checkpoint `segmind/tiny-sd` at `cad0bd7495fa6c4bcca01b19a723dc91627fe84f`. Backend `unet` on `cpu` with `float16`.

Inspector Git revision `2027ef5c48e7476363fa6793bc82d9c2780cd8b7`. The JSON records source digests, case seeds, filters and runtime settings.

- [Trace](trace.json) · SHA-256 `0b0178ac444c7569d2c4637580ca7160614f5005ef124129534f034eab7b3edf`
- [Comparison](comparison.json) · SHA-256 `23534f684aaa159bc8626b38b6930ed287210664ad9a48374eb9bc2b5f0bef4a`
- [Report JSON](report.json) · SHA-256 `c97020e72ebfa6086e9978f66f89a1e3ea13ea38a3990d9c2cb5940734ec8604`
