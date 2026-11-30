# NeurIPS 2026 paper figures: where the sources are

The paper's final figure files are in the Overleaf repo under `figs/assets/`. This table lists
the editable source for each, for reuse in the poster or slides.

| Paper figure (label) | File in `figs/assets/` | Editable source |
|---|---|---|
| N-player scaling (`fig:scaling`) | `scaling.pdf` | `figures/n_player_scaling/` here: script and CSVs, vector output |
| Mouse-action histogram, App. B (`fig:mouse_act_histogram`) | `mouse_act_histogram.pdf` | `figures/mouse_act_histogram/` here: script and binned CSV, vector output |
| VLM query figure, App. D (`fig:queries`) | `query.pdf` | Figma; see `figures/query_figure/README.md` |
| Teaser (`fig:teaser`), qualitative comparison (`fig:qualitative`), capabilities (`fig:capabilities`), 3-player example (`fig:3-player-qualitative`) | `teaser.pdf`, `qualitative.pdf`, `capabilities.pdf`, `3_player_qualitative.pdf` | Slides in `new_teaser.pptx` (team OneDrive; not in this repo) |
| Pipeline (`fig:pipeline`), model and training stages (`fig:model_and_pipeline`), Self Forcing (`fig:self_forcing`), Solaris Engine (`fig:solaris-engine`), dataset demo and statistics (`fig:dataset-demo`, `fig:dataset-plots`), model-size scaling (`fig:model_scaling`), underwater filter (`fig:underwater_episode`, `fig:bubbles_gui`) | see the label's `\includegraphics` | Not tracked here; ask the figure's author |

To redraw the two plots:

```bash
python figures/n_player_scaling/plot_n_scaling.py
python figures/mouse_act_histogram/plot_mp_mouse_dx_histogram.py
```

Both write into a `plots/` folder next to the script (ignored by git). Both scripts set font
sizes and figure dimensions near the top, so a poster version is a matter of changing those.
