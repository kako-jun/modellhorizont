# modellhorizont

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<p>
  <a href="https://nostalgic.llll-ll.com"><img src="https://api.nostalgic.llll-ll.com/visit?action=increment&id=github-600bf78a&format=image&theme=github" alt="Visitors" align="middle"></a>
  <a href="https://nostalgic.llll-ll.com/yokoso"><img src="https://api.nostalgic.llll-ll.com/yokoso?action=get&id=github-600bf78a&format=image" alt="Welcome" align="middle"></a>
</p>

<p>
  <a href="https://idle-agent-hub.llll-ll.com/"><img src="https://idle-agent-hub.llll-ll.com/badge/mint.webp" width="160" alt="Contributions welcome! (idle-agent-hub)"></a>
</p>

Virtualize the *horizon* of model layouts (railroad / gunpla / diorama / architectural models).
Take a static model scene, separate the foreground from far background, and replace the far with
an AI-generated sky / mountains / cityscape — turning a desk into a believable horizon line.

Status: PoC stage. Issues #1–#12 track the design.

## Philosophy

Not photorealism-first, but plausible miniature illusion-first — see
[docs/philosophy.md](docs/philosophy.md). modellhorizont is an
image-staging / illusion tool, not a measurement or reconstruction tool;
the final judge is the quality of the illusion.

Depth is likewise relative, not metric — see
[docs/relative-far-thresholds.md](docs/relative-far-thresholds.md).
Far-threshold controls are unitless, and no baseline entry is required
for normal use.

## PoC scripts (`poc/`)

| script | purpose | issue |
|---|---|---|
| `stereo_farmask.py` | uncalibrated stereo from two hand-held shots → far mask | #1 |
| `mono_farmask.py` | Depth Anything v2 monocular → far mask | #4 |

### Run

```
uv sync
uv run python3 poc/stereo_farmask.py LEFT.jpg RIGHT.jpg --out out_dir
uv run python3 poc/mono_farmask.py IMG.jpg [IMG2.jpg ...] --out out_dir
```

### Network notes

`mono_farmask.py` downloads weights from Hugging Face on first run.
If you are behind a TLS-intercepting proxy, point both
`SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE` at a CA bundle that includes
the proxy's root certificate before running. On a clean home network
no extra setup is needed.

## Documentation

- [Philosophy](docs/philosophy.md)
- [Relative far thresholds](docs/relative-far-thresholds.md)

## Contributing

Issues and pull requests are welcome. Contributions are accepted under the MIT License.

## Author

kako-jun

- https://llll-ll.com
- https://github.com/kako-jun

## License

MIT. See [LICENSE](LICENSE).

Third-party materials (code, fonts, images, data) remain under their own licenses.
