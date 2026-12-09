# VLM query figure (`fig:queries`, `figs/assets/query.pdf`)

Source: Figma, VisionX team, file "Solaris NeurIPS 2026 - VLM query figure",
<https://www.figma.com/design/FQ0UjvREJm77rK1rS0iGPp>.

| Frame | Node | What it is |
|---|---|---|
| Fig. 14 - VLM query figure | `3:2` | The editable figure: live text (Nunito Sans), screenshots at their original resolution |
| Source images | `13:2` | Every screenshot, grouped by panel, with the slot it fills |
| EXPORT - Fig. 14 (text outlined) | `24:91` | Copy with the text converted to outlines; the paper's PDF was exported from this |

Layout: each panel is 972 px wide (Consistency spans both columns, 1965 px); images are 192x108;
image columns start 86 px inside each panel and are 325 px apart; Q/A boxes sit 18 px from their
image; titles sit 8 px above their panel. Panel elements are not grouped, so to rearrange the
panels (e.g. for a poster), select a panel's elements together or group them first.

The paper PDF: export `24:91` as PDF, then downsample the screenshots, which are otherwise up to
2560x1440:

```bash
gs -q -dNOPAUSE -dBATCH -dSAFER -sDEVICE=pdfwrite -dCompatibilityLevel=1.5 \
   -dDetectDuplicateImages=true -dDownsampleColorImages=true \
   -dColorImageDownsampleType=/Bicubic -dColorImageResolution=300 \
   -dColorImageDownsampleThreshold=1.0 -dAutoFilterColorImages=false \
   -dColorImageFilter=/DCTEncode -dJPEGQ=92 -dDownsampleGrayImages=false \
   -sOutputFile=query.pdf export.pdf
```

After editing `3:2`, delete `24:91`, duplicate `3:2`, outline its text, and export the copy.
For a poster, export `3:2` directly at full resolution instead.

Resolution of the screenshots: the third-person views are 2560x1440 and the Co-Movement views
1280x720. Some first-person query frames from the original slide are only 640x360: Consistency
"same direction" (both) and Movement (all four). They look soft if shown much larger than in the
paper.

**Known issue (not fixed in the camera-ready or arXiv v3):** the Co-Movement panel's question, "Within the frame, did the other player move closer, farther, left, right, or show no motion?", paraphrases the screen-relative prompt of the unreported `coMovementEval` / `coMovementWithDividerEval` variants. The reported eval (`coMovementAlwaysRelativeMotionEval`, published as `coMovementEval`) asks Movement's question word for word (`MinecraftCoMovementAlwaysRelativeHandler.get_prompt`, and the paper's prompt table), so the panel should show the Movement panel's question. The Figma file carries the same note.

Where each frame comes from is in `docs/NEURIPS2026_PROVENANCE.md` ("Fig. 14").
