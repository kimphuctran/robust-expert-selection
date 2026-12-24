# Robust expert selection under dependence uncertainty

**English** · [Français](README.fr.md) · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

**Kim Duc Tran** ([ductk@donga.edu.vn](mailto:ductk@donga.edu.vn)) and
**Kim Phuc Tran** ([kim-phuc.tran@ensait.fr](mailto:kim-phuc.tran@ensait.fr), corresponding author).

Affiliations: Univ. Lille, ENSAIT, ULR 2461 – GEMTEX – Génie et Matériaux Textiles, Lille, France; International Chair in Data Science and Explainable Artificial Intelligence, IAD, Dong A University, Da Nang, Vietnam.

Research implementation with theoretical checks, finite-model experiments, calibrated environments and empirical benchmarks.

## Results dashboard

[Open the offline dashboard](docs/results-dashboard.html) after cloning or downloading the repository. The report runs in a local browser without a server.

![Running results dashboard](docs/images/interface.webp)

The numerical evaluation and sensitivity views display the retained research figures. The source predictions, model checks and numerical results remain available in the repository.

[Evaluation extensions](figures/evaluation_extensions.png) · [Model sensitivity](figures/model_sensitivity.png) · [Finite-model results](results/) · [Benchmark archive](benchmark_archive/)

## Reproduction

Use Python 3.12 and install the pinned packages from the repository root:

```bash
python -m pip install -r requirements.txt
python theory_checks.py
python replay_public_diagnostics.py --archive-root benchmark_archive
```

The public-data replay uses the included frozen predictions and policy records. It does not download the raw datasets or refit the classifiers. Full numerical reproduction commands, original fitting provenance, data attribution and dependencies are listed in [resource.json](resource.json). [manifest.json](manifest.json) records the byte size and SHA-256 digest of each archived file.

The manuscript includes the mathematical proofs, computational procedures, calibration design, sequential sampling protocol and public-data diagnostics. The code archive supplies the corresponding inputs and numerical records. The retained calculations originate from commit [6ca637a69739](https://github.com/kimphuctran/robust-expert-selection/tree/6ca637a697397e8acc1bdf2fd6cf5b475ff8c41a).

## Contributions

Kim Duc Tran: Methodology, Formal analysis, Software, Investigation, Validation, Writing – original draft, Writing – review & editing.

Kim Phuc Tran: Conceptualization, Methodology, Supervision.
