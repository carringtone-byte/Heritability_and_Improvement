# Experiment map

Open [index.html](index.html) from a local clone. The page is standalone and can also be served from GitHub Pages. The graph first splits into Jancsi and GPT‑6.2 Sol (medium reasoning). Scroll or pinch to zoom, drag to pan, or use Fit to show both programs. Hover or focus a node to see findings beside it. Click, tap, or press Enter to keep the same annotation in place and reveal the source links. Select the same node again or press Escape to clear it. Search can fly directly to a matching experiment.

A line connects related research questions, not necessarily shared weights, datasets, or a direct successor. Matched arms of one experiment are grouped; failed gates and unfinished runs are retained.

## Make it the GitHub Pages landing page

The repository README displays a static preview because GitHub does not run custom JavaScript inside a README. After hosting the repo and reviewing the research material for release, select **Settings → Pages → Deploy from a branch → main → /docs → Save**. No build server is needed. Link the resulting Pages URL from the GitHub About box or README. This local snapshot does not configure or assume a remote.

On a standard github.io project site, report links point back to the repository. In a local clone they open the checked-out reports. Set the optional top-level repository URL in experiments.json before rebuilding for custom domains or nonstandard GitHub Pages layouts.

## Maintain it

Edit [experiments.json](experiments.json). Use repository-root-relative source references and keep held-out test, validation, and development runs clearly labeled. Rebuild and check from the Git root:

    python tools/build_experiment_map.py
    python tools/build_experiment_map.py --check

Commit data and generated HTML together. A proposal, incomplete run, or result from a different track is not a confirmation.
