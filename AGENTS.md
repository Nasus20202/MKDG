# AGENTS.md

Course project for "Metody klasyfikacji danych geoinformatycznych" (Gdańsk University of Technology, ETI, winter semester 2026/2027).
Topic no. 14: **Comparison of edge detection methods for different types of images**
("Porównanie różnych metod detekcji krawędzi w obrazach dla różnych rodzajów obrazów").
Supervisor: dr hab. inż. Zbigniew Łubniewski.

Authors:

- Krzysztof Nasuta, 193328 (team lead)
- Stanisław Nieradko, 193044
- Bartłomiej Krawisz, 193319
- Filip Dawidowski, 193433

## Stages

| Stage | Deadline   | Scope                                                   |
| ----- | ---------- | ------------------------------------------------------- |
| I     | 2026-12-16 | Assumptions and specification (document sent by e-mail) |
| II    | 2027-01-13 | Software and preliminary experiments                    |
| III   | 2027-01-27 | Full experiments, analysis, final report                |

Stage I is agreed with the user point by point. Do not go beyond what the specification states.
If something from the specification turns out to be infeasible in stages II/III, document it in the report instead of silently changing the scope.

## Language

- Documents for the supervisor (specification, report) are written in **Polish**, in **Typst**.
- Everything else is in **English**: code, identifiers, file names, comments, commit messages, README, internal notes.

## General rules

- Always use the latest stable versions of dependencies (check PyPI / Typst Universe, do not rely on memory).
- Python is managed with `uv` (`pyproject.toml` + `uv.lock`). No `requirements.txt`, no manual `pip install`.
- Results must be reproducible: fixed random seeds, scripts that regenerate every number and figure in the report.
- Every number in the report comes from result files produced by code. Never type values by hand.
- Never mention AI assistants or model names in any document, commit or project file.

## Writing style for the Polish documents (important)

This is student work. It should be solid and readable, not "rocket science", and not AI slop.

- Write concretely and plainly, like an engineering student, not like a marketing brochure.
- No filler phrases ("w dzisiejszym dynamicznym świecie", "kluczowe znaczenie", "kompleksowa analiza", "warto zauważyć", "podsumowując, można stwierdzić").
- Do not overuse bullet lists, bold text or emoji. Use continuous prose for descriptions and discussion.
- Every sentence in the results discussion must refer to a specific number, table or figure.
- Do not attribute properties to methods that we did not measure. Draw conclusions only from our data.
- Cite sources (original method papers, datasets) via a Typst bibliography (`.bib`).
- Do not invent sources, DOIs or results. If unsure, verify or ask.
- Clean layout, no logos, no title-page theatrics.

## Code style

- Short, readable modules. No excess abstraction, no frameworks "just in case".
- Comments only where something is not obvious from the code.
- Formatting and linting: `ruff`.
