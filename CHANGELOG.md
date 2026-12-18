# Changelog

## 0.1.2

- Add `scene_diff` example comparing reference, modified candidate, and unchanged control frames with Magma heatmap output.
- Update README with flat light/dark visual output and alpha-channel handling notes.

## 0.1.1

- Documentation, packaging, and metadata cleanup.

## 0.1.0

- Compare tightly packed RGB8 and RGBA8 images using NVIDIA's LDR FLIP metric.
- Set viewing geometry and worker count through `CompareOptions`.
- Summarize per-pixel errors and render Magma heatmaps.
