# Sélection robuste d’experts — Incertitude sur les dépendances et évaluation sur des modèles finis

[English](README.md) · **Français** · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

**[Kim Duc Tran](mailto:ductk@donga.edu.vn)** · **[Kim Phuc Tran](mailto:kim-phuc.tran@ensait.fr)** (auteur correspondant)

Univ. Lille, ENSAIT, ULR 2461 – GEMTEX – Génie et Matériaux Textiles, Lille, France; International Chair in Data Science and Explainable Artificial Intelligence, IAD, Dong A University, Da Nang, Vietnam.

Cette implémentation permet de vérifier les résultats théoriques, de comparer des modèles finis et des environnements calibrés, puis de rejouer les évaluations empiriques.

## Tableau de bord des résultats

Après avoir téléchargé ou cloné le dépôt, ouvrez le [tableau de bord](docs/results-dashboard.html) dans votre navigateur. Il fonctionne hors ligne. Sélectionnez **Français** dans le menu en haut de la page.

![Tableau de bord des résultats](docs/images/interface.webp)

Figure de recherche issue des résultats numériques archivés. Les conclusions concernent les modèles finis et les protocoles d’évaluation indiqués.

[Évaluations complémentaires](figures/evaluation_extensions.png) · [Sensibilité du modèle](figures/model_sensitivity.png) · [Modèles finis](results/) · [Archives](benchmark_archive/)

## Reproduire les résultats

Depuis la racine du dépôt, utilisez Python 3.12 et les versions de paquets spécifiées.

```bash
python -m pip install -r requirements.txt
python theory_checks.py
python replay_public_diagnostics.py --archive-root benchmark_archive
```

La réévaluation réutilise les prédictions et les stratégies figées. Elle ne télécharge pas les données brutes et ne réentraîne pas les classificateurs. [resource.json](resource.json) détaille les commandes, les sources et les dépendances. [manifest.json](manifest.json) indique la taille et la somme SHA-256 de chaque fichier archivé.

Révision des calculs de référence [6ca637a69739](https://github.com/kimphuctran/robust-expert-selection/tree/6ca637a697397e8acc1bdf2fd6cf5b475ff8c41a).

## Contributions

**Kim Duc Tran** a contribué à la méthode, à l’analyse formelle, au logiciel, à l’enquête, à la validation, à la rédaction et à la révision. **Kim Phuc Tran** a conçu l’étude, contribué à la méthode et encadré les travaux.
