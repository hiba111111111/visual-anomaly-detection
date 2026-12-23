# tools/ — génération et exécution des notebooks

- `make_nbXX.py` : écrit le notebook XX (cellules de code + texte).
- `conclusions/XX.md` : cellule de conclusion ajoutée à la fin du notebook XX (à modifier ici, pas dans le script).
- `run_notebook.py` : exécute un ou plusieurs notebooks et enregistre leurs sorties.
- `notes/XX.md` : notes d'expert du notebook XX, une par cellule de code (rôle de la cellule et lecture de ses résultats), séparées par des lignes `<!-- code N -->`.
- `notes/XX_technologies.md` : dernière cellule du notebook XX, tableau des technologies et modèles utilisés par ce notebook seulement (explication brève et rôle).
- `notes.py` : insère ces notes après chaque cellule de code et ajoute la cellule des technologies à la fin. Les générateurs l'appellent ; pour mettre à jour un notebook déjà exécuté sans perdre ses sorties : `python tools\notes.py notebooks\04_apprentissage.ipynb`.

Depuis la racine du projet :

```
.venv\Scripts\python.exe tools\make_nb03.py notebooks\03_caracteristiques.ipynb
.venv\Scripts\python.exe tools\run_notebook.py notebooks\03_caracteristiques.ipynb
```
