# Robuuste selectie van experts — Onzekerheid over afhankelijkheden en evaluatie op eindige modellen

[English](README.md) · [Français](README.fr.md) · **Nederlands** · [Tiếng Việt](README.vi.md)

**[Kim Duc Tran](mailto:ductk@donga.edu.vn)** · **[Kim Phuc Tran](mailto:kim-phuc.tran@ensait.fr)** (corresponderend auteur)

Univ. Lille, ENSAIT, ULR 2461 – GEMTEX – Génie et Matériaux Textiles, Lille, France; International Chair in Data Science and Explainable Artificial Intelligence, IAD, Dong A University, Da Nang, Vietnam.

De code toetst de theorie, vergelijkt eindige modellen en gekalibreerde omgevingen, en herhaalt de empirische evaluaties.

## Resultatendashboard

Download of kloon de repository en open het [dashboard](docs/results-dashboard.html) in een browser. Het werkt offline. Kies **Nederlands** in het menu bovenaan.

![Resultatendashboard](docs/images/interface.webp)

Figuur op basis van gearchiveerde numerieke resultaten. De conclusies gelden voor de beschreven eindige modellen en evaluatieprotocollen.

[Aanvullende evaluaties](figures/evaluation_extensions.png) · [Modelgevoeligheid](figures/model_sensitivity.png) · [Eindige modellen](results/) · [Archief](benchmark_archive/)

## Resultaten reproduceren

Gebruik Python 3.12 en de vastgelegde pakketversies vanuit de hoofdmap van de repository.

```bash
python -m pip install -r requirements.txt
python theory_checks.py
python replay_public_diagnostics.py --archive-root benchmark_archive
```

De evaluatie gebruikt de vastgelegde voorspellingen en strategieën. Er worden geen ruwe gegevens opgehaald of classificatiemodellen opnieuw getraind. [resource.json](resource.json) bevat opdrachten, bronvermeldingen en afhankelijkheden. In [manifest.json](manifest.json) staan de grootte en SHA-256-controlesom van elk archiefbestand.

Revisie voor de referentieberekeningen [6ca637a69739](https://github.com/kimphuctran/robust-expert-selection/tree/6ca637a697397e8acc1bdf2fd6cf5b475ff8c41a).

## Bijdragen

**Kim Duc Tran** droeg bij aan de methode, formele analyse, software, uitvoering, validatie, het eerste concept en de revisie. **Kim Phuc Tran** ontwikkelde het onderzoeksconcept, droeg bij aan de methode en begeleidde het onderzoek.
