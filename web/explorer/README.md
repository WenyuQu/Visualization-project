# ULMvis | Microbubble explorer

This standalone teaching and research demo lets visitors inspect 3D rat-brain microbubble tracks over time. It does not process new scans or require the ULMvis desktop application. See [issue #15](https://github.com/WenyuQu/Visualization-project/issues/15).

## Run and download

[Open the live viewer](https://ulmvis.pages.dev/explorer) or visit the [illustrated guide](https://ulmvis.pages.dev/#guide). Choose **Download offline** on the homepage to save the standalone HTML file. Open it in a browser to use the viewer without a connection.

For a local copy, open **index.html** in a modern browser and choose **Open explorer**. No Python, server or GPU installation is required to view the data. Drag to rotate, scroll to zoom, Shift-drag to pan and click a bubble to pause and inspect its path. Use the Guide for touch controls and keyboard shortcuts.

## Integration

The demo runs independently of the team homepage and the desktop application. Cloudflare Pages serves the four files `index.html`, `explorer.html`, `flow.webp` and `tracks.webp`. The deployment uses direct upload. A Git push alone does not update the live site.

Edit `viewer.html`, `viewer.css` and `viewer.js` for interface changes, then rebuild and test before uploading the four files together. Keep the desktop release and the raw acquisition files out of this payload.

## Architecture and checks

With the project development dependencies installed, run `python -m pytest tests_modular/test_web_explorer.py` from the repository root. The Windows headless test job discovers this entry point. It runs the bundle checks and conversion tests without a browser, network or source MAT file.

For individual checks, run the following commands in `web/explorer/`. The ready-to-use explorer contains the processed data. Rebuilding extracts the data from that file unless a locally regenerated tracks.bin is present.

- **python3 build.py** rebuilds explorer.html from the viewer template, CSS and JavaScript. Use Python 3.13 or later.
- **python3 check.py** runs offline checks on the packaged site, links and embedded track records using the standard library.
- **python3 test_prepare.py** uses NumPy and SciPy to check XYZ ordering, interpolation and mean speed against a known path. It also tests invalid times, non-finite coordinates and values outside the binary format.
- With Node.js 24 and @napi-rs/canvas 0.1.100, run **node test.cjs** to exercise rendering and controls with a simulated DOM. Install the test dependency with **npm install --no-save --package-lock=false @napi-rs/canvas@0.1.100**. These checks do not replace testing on a phone and laptop.
- Optional data rebuild with NumPy 2.5.4 and SciPy 1.18.1: run **python3 prepare.py /path/to/tracks_001.mat** and then rebuild. Keep tracks.bin local.

## Review the demo

| Task | Expected result |
| --- | --- |
| In 4D Flow, pause at 148.0 ms with the speed filter at zero. | The counter shows 6,397 active tracks out of 58,188. |
| Advance one sample, then go back one. | The clock reads 150.0 ms, then 148.0 ms. |
| Select a bright point and choose Replay track. | The selected path is highlighted. Playback stops at its final timestamp. |
| Choose 3D Tracks, then Front and Side. | All timestamps are shown. Playback controls are disabled and the projection changes. |
| Open the downloaded HTML offline. | The same dataset loads and the controls work without a server. |

## Scientific scope and attribution

Arthur Chavignon, Baptiste Heiles, Vincent Hingot, Cyrille Orset, Denis Vivien and Olivier Couture (2023). *Deep and complex vascular anatomy in the rat brain described with Ultrasound Localization Microscopy in 3D.* [Zenodo v1](https://doi.org/10.5281/zenodo.10204813), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The first block contains 58,188 tracks. The converter reorders ZXY to XYZ, samples at 2 ms intervals and quantises coordinates to 0.0005 mm. Mean speed is the original path length divided by duration. The viewer interpolates between samples and projects the 3D volume onto a canvas. Time overlap does not establish synchronised physiological flow. Density depends on projection and display settings. The two images are renders of this data. [Aleph Neuro](https://github.com/alephneuro/microbubbles) inspired the preprocessing and interaction design.

## Use of AI

OpenAI Codex (GPT-6) generated and debugged the browser interface, projection and playback code, data preparation and build scripts, tests, website text and documentation in web/explorer. The illustrations were rendered from the cited data with the viewer code. The project team remains responsible for validating this work before release.
