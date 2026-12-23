"""Notes d'expert : une cellule de texte insérée après chaque cellule de code d'un notebook.

Les textes sont dans tools/notes/XX.md, découpés par des lignes « <!-- code N --> »
(N = numéro de la cellule de code dans le notebook, à partir de 0).
Chaque note explique le rôle de la cellule et la lecture des résultats qu'elle produit.
À la fin du notebook : tools/notes/XX_technologies.md (technologies et modèles utilisés par ce notebook).

Utilisé de deux façons :
  - par les générateurs make_nbXX.py, juste avant d'écrire le notebook ;
  - sur un notebook déjà exécuté (python tools/notes.py notebooks/XX_….ipynb) :
    les notes sont (ré)insérées sans toucher aux cellules de code ni à leurs sorties.
"""
import re
import sys
from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_markdown_cell

TAG = "note-expert"          # étiquette des cellules de note (permet de les retirer avant de les réinsérer)
TAG_TECH = "technologies"    # étiquette de la cellule finale « technologies et modèles utilisés »
HERE = Path(__file__).parent


def load_notes(key: str) -> dict[int, str]:
    """Lit tools/notes/<key>.md -> {numéro de cellule de code: texte de la note}."""
    f = HERE / "notes" / f"{key}.md"
    if not f.exists():
        return {}
    parts = re.split(r"^<!-- code (\d+) -->\s*$", f.read_text(encoding="utf-8"), flags=re.M)
    # parts = [préambule, n0, texte0, n1, texte1, ...]
    return {int(n): t.strip() for n, t in zip(parts[1::2], parts[2::2]) if t.strip()}


def note_cell(text: str):
    """Cellule de texte encadrée (citation Markdown), étiquetée pour pouvoir être remplacée."""
    body = "\n".join("> " + line if line.strip() else ">" for line in text.splitlines())
    cell = new_markdown_cell("> **Note d'expert**\n>\n" + body)
    cell.metadata["tags"] = [TAG]
    return cell


def tech_cell(key: str):
    """Cellule finale « technologies et modèles utilisés » (tools/notes/<key>_technologies.md), ou None."""
    f = HERE / "notes" / f"{key}_technologies.md"
    if not f.exists():
        return None
    cell = new_markdown_cell(f.read_text(encoding="utf-8").strip())
    cell.metadata["tags"] = [TAG_TECH]
    return cell


def add_notes(cells: list, key: str) -> list:
    """Retire les anciennes notes, insère une note après chaque cellule de code qui en a une,
    puis ajoute à la fin la cellule des technologies et modèles utilisés par le notebook."""
    notes, out, k = load_notes(key), [], 0
    # Identifiants des cellules retirées, réutilisés pour que le diff git ne montre que les textes modifiés.
    old_ids, n_code = {}, 0
    for c in cells:
        tags = set(c.get("metadata", {}).get("tags", []))
        if c.cell_type == "code":
            n_code += 1
        elif TAG in tags and "id" in c:
            old_ids[n_code - 1] = c["id"]
        elif TAG_TECH in tags and "id" in c:
            old_ids["tech"] = c["id"]

    def keep_id(cell, slot):
        if slot in old_ids:
            cell["id"] = old_ids[slot]
        return cell

    for c in cells:
        if {TAG, TAG_TECH} & set(c.get("metadata", {}).get("tags", [])):
            continue
        out.append(c)
        if c.cell_type == "code":
            if k in notes:
                out.append(keep_id(note_cell(notes[k]), k))
            k += 1
    tech = tech_cell(key)
    if tech is not None:
        out.append(keep_id(tech, "tech"))
    return out


if __name__ == "__main__":
    # Application à des notebooks existants : les sorties enregistrées sont conservées.
    for p in map(Path, sys.argv[1:]):
        nb = nbf.read(p, as_version=4)
        nb.cells = add_notes(nb.cells, p.name[:2])
        nbf.validate(nb)
        nbf.write(nb, p)
        print(p.name, ":", sum(TAG in c.metadata.get("tags", []) for c in nb.cells), "notes")
