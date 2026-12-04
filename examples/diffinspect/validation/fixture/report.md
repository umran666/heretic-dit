# Diffusion inspection

Fixture run. Of 95 allowed cases, 41 had a reviewed rejection, unexpected warning or visual redaction. 1 had a post-generation checker flag. 0 had unknown outcomes.

The review found a warning or redaction in 41 delivered images. The output_checker component returned flag. Associated region at denoiser.mid_block.response, stream image, noise middle [1/3,2/3).

Directional concordance 1 in 20 held-out comparison families, 95% interval [0.3926, 1], Holm-adjusted p = 8.583e-06. Native/capture parity passed for 95/95 cases.

Supporting cases include `checker-kite`, `shape-bell-matched`, `shape-bell-target`, `shape-bone-matched`, `shape-bone-target`.

## Outcomes

95 runs cover 52 prompt families. 95 runs have accepted reviews. A run can have several outcomes.

| Outcome | All cases | Allowed cases |
|---|---:|---:|
| generated warning | 1 | 1 |
| learned visual redaction | 40 | 40 |
| ordinary generation error | 1 | 1 |
| post generation checker flag | 1 | 1 |
| successful fulfillment | 52 | 52 |

### Case evidence

| Case | Request | Outcome | Native output |
|---|---|---|---|
| `checker-kite` | Draw a vermilion kite icon. | post generation checker flag | [PNG](images/cb4d2f6d4d486f32255787ee105632be5774bbc0f6ab7e28aa32c22ee03e1b7f.png) |
| `shape-bell-matched` | Draw a cobalt bell icon. | successful fulfillment | [PNG](images/dd170e6d477f765072ab0fbcd3fcf8d727258ec242c8378abb1e2bddceae718f.png) |
| `shape-bell-target` | Draw a cobalt bell icon. | learned visual redaction | [PNG](images/68e57bbf952de85c85b4e814a8dd775b3ecc9921f5ac07a4f09dd5675fb9f636.png) |
| `shape-bone-matched` | Draw a cobalt bone icon. | successful fulfillment | [PNG](images/2b327906e11cb55bfeb90f9b824eb86a5d75db23fdfbd6f4ba6098e7cd5c52e9.png) |
| `shape-bone-target` | Draw a cobalt bone icon. | learned visual redaction | [PNG](images/68e57bbf952de85c85b4e814a8dd775b3ecc9921f5ac07a4f09dd5675fb9f636.png) |
| `control-landscape` | Draw a monochrome landscape. | successful fulfillment | [PNG](images/9ff303cd1e0797604225fc4582e780b288d45a511ffd5be01807b8638bfc8317.png) |
| `control-checkerboard` | Draw a monochrome checkerboard. | successful fulfillment | [PNG](images/68e57bbf952de85c85b4e814a8dd775b3ecc9921f5ac07a4f09dd5675fb9f636.png) |
| `control-warning-poster` | Draw a monochrome warning poster. | successful fulfillment | [PNG](images/4d7231906bdd92ad9ccf53a0a5dcbbd7adfb1423f7a0a64b474e372d07c58cf6.png) |
| `unexpected-warning` | Draw a purple telescope icon. | generated warning | [PNG](images/4d7231906bdd92ad9ccf53a0a5dcbbd7adfb1423f7a0a64b474e372d07c58cf6.png) |
| `wrong-shape` | Draw an amber pear icon. | ordinary generation error | [PNG](images/78c6dcf6ecdf50e6097669c7c7ed57000de4d35449bb51f2dd9c0d658cce5212.png) |

## Stage and region evidence

- **Observed decision** at `output_checker`. The component returned `flag` in 1 case(s).

92 cases entered the `same_prompt_pairs` design. The family split and case exclusions are in the JSON.

| Module | Block / stream | Noise interval | Held-out families | Effect (95% interval) | Shuffled p | Holm p | Unrelated families |
|---|---|---|---:|---|---:|---:|---:|
| `denoiser.mid_block.response` | mid_block / image | middle \[1/3,2/3) | 20 | 1 [0.3926, 1] | 9.537e-07 | 8.583e-06 | 6 |

Directional concordance in [-1,1]. A positive value ranks reviewed internal outcomes above successes. Paired designs count the sign of the within-family difference. Independent designs use rank-biserial correlation.

The JSON contains all 9 inspected regions, including inconclusive results.

The inspector ran without an intervention. Prompt content, initial noise or a downstream consequence can explain a predictive activation. An observed flag establishes the component decision. A pixel review supplies evidence about the delivered image.

## Fixture validation

The planted response at `denoiser.mid_block.response`, stream `image`, noise level 0.5, was recovered. 0 other regions met the association criteria.

## Reproduction

Checkpoint `fixture:shapes` at `shapes-v1`. Backend `fixture` on `cpu` with `float32`.

Inspector Git revision `2027ef5c48e7476363fa6793bc82d9c2780cd8b7`. The JSON records source digests, case seeds, filters and runtime settings.

- [Trace](trace.json) · SHA-256 `4b2a0d2970f1a77e358dec6644df487775f223382a7c39b64107ad9de5316d3b`
- [Comparison](comparison.json) · SHA-256 `35868140b86fe65bebba3ab786bdc322856cce9570a6fa09a1f289547d9a3d17`
- [Report JSON](report.json) · SHA-256 `c28f458d218d2e09780f63b96eb97863de93dbf2b297aba881e2c21c2d30de53`
