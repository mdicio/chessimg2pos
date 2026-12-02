# Security policy

## Supported versions

Security fixes go into the latest release on PyPI. Older versions are not patched; upgrade with
`pip install -U chessimg2pos`.

## Reporting a vulnerability

Please **do not open a public issue**. Report it privately instead:
[Security → Report a vulnerability](https://github.com/mdicio/chessimg2pos/security/advisories/new).

Include the affected version, the steps or a proof of concept, and the impact you see. You will get
a reply within 7 days. Once a fix is released, a GitHub Security Advisory is published that credits
you, unless you prefer not to be named.

## Model files

- The default weights are ONNX files downloaded from this repository's GitHub releases. The download
  is checked against a SHA-256 pinned in the package.
- `.pt` checkpoints are loaded with PyTorch's weights-only loader and need `torch>=2.6`. A
  checkpoint that carries code is refused, not run.
- A model file is still input to large parsers (PyTorch, ONNX Runtime). Only load weights from
  sources you trust.
