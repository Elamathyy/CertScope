# CertScope

A Windows research prototype for screening Tamil Nadu Community Certificate documents. The local application compares visual, OCR, and layout signals against a reference set and explains the score. Official verification is still required.

## View the interface

The GitHub Pages site in `docs/` is an interactive, fictional example of the interface. It displays illustrative values and does not analyze uploads. Run the local app for actual screening.

## Run locally

Install Python 3.12 on Windows and ensure the Python launcher (`py`) is available. Double-click `Start CertScope.cmd` to install dependencies and start the app. Alternatively, run `py -3.12 -m pip install -r requirements.txt` and `py -3.12 app.py` from this folder.

In the app, open Reference set and choose a ZIP of verified genuine documents you have permission to use. You can also start with `py -3.12 app.py --archive "path-to-reference.zip"`. Windows OCR must be available. The app assembles the included ONNX model from the 29 files in `resources/model-parts/` on first launch. The model is used locally. No certificate dataset is included.

## Method

A frozen Vision Transformer provides visual features. Windows OCR supplies text and positions. Visual, layout, text, authentication-cue, and reference distances are combined into an anomaly score. The explanation shows signal contributions and regions that differ from the reference layout. A score cannot establish authenticity. QR and signature presence checks do not validate them.

For evaluation, use independent labeled documents in `genuine/` and `altered/` folders inside a ZIP. Keep variants of the same original together and separate from the reference archive. Small reference sets produce uncertain cutoffs.

## Model

The included quantized model is based on [Google ViT-B/16](https://huggingface.co/google/vit-base-patch16-224) and the [Xenova ONNX conversion](https://huggingface.co/Xenova/vit-base-patch16-224). See the model cards for licensing and attribution.
