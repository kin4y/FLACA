---
title: FLACA
emoji: 🎨
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---
# How to use FLACA (Installing Instructions follow)
After successfully installing FLACA and all dependencies locally on your computer you are able to run it from your console by running 
```bash
uvicorn app:app --reload
```
After the startup has been successful open your favorite browser and head to ttp://localhost:8000. You will be directed to the Homepage where you will have two choices to choose from: 
## Color Analysis
### Overview 
The color analysis tool is dedicated to Flaca. It provides you a breakdown of the used colors of an image by combining the collection of all pixels in a predefined ab-grid in CIELab space. For now pixels are stacked for their color values (a,b) only and the Lightness value L is ignored. This offers a more human-friendly visualization of the color palette in the image. Further the color palette is aurtomatically grouped into a number of colors using k-means. This number can be chosen by the user. You will be able to see the colorpalette and the groupings. For every group you can visualize which part of the image is categorized into this color group. Further you will be provided with a percentage number representing the ratio of pixels grouped into the chosen color group. It is important to mention that currently only rectangular 2D objects are supported and the percentage is only valid with respect to the whole picture. This means especially that background is taken into accound which needds to be taken into account. Nevertheless if the background is uniformly colored, simple mathematics will allow you to come up with a reasonable number anyway. More on this in the technical description.
### Uploading a picture
On the page for color analysis you see a **Choose File** Button where you can upload a picture. *HEIC Iphone pictures are to be converted to jpg or png formats. Generally it is not advised to use exotic formats. The error handling is not very extensive and hasn't been tested thoroughly. In the case an error followed by unexpected behaviour simply restart the program by shutting down the server completely and restart. 
### Select number of Colors (k)
This part is the most crucial part in this section. Look at the picture and come up with a number of colors you want to have your image grouped in. Since the grouping is performed automatically based on how "far" the colors are from each other try to come up with groupings where all the colors within a group look similar and the colors in the groups are distinct from each other. Sometimes it might help to run the analysis with an arbitrary number of color to see the palette and the initial groupings for getting a feeling of how the groups are done. 
####  IMPORTANT
In the case of using a picture with a Background, count the background as a color too and use a color which is as distant from the colors in th picture as possible. 

### Advanced Settings
#### Currently implemented 
1. pie_show_labels deactivate if you want to see the pie chart labels
2. show_input plots the input image
3. show_plots_initial lets you see the ungrouped color charts on the initial Lab grid for a finegrained color distinction without grouping. 
4. show_plots_final Shows the grouped colors.
5. random_seed determines the randomness for reproduction. Algorithms like K-Means for grouping use random seed pixels as starting points. If you want to have reproducable results use a number and pass it to the person verifying your results.
6. shrink_img shrinks the image by this factor for speed. Default is 0.1 which is a lot but sufficient for 4k images. If you have resolutions about 1000x1000 try with 1.0. If you have resulutions above 4k try with 0.1 to 0.05. This number heavily determines the speed of the program. Lower number -> Faster but lower precision. Higher Number (maximal 1.0) -> slower but higher precision.
7. ab_step defined how finegrained your initial Lab grid is. The bigger the number the more you force the colors into the predefined grid because the grid "tiles" are bigger. Around 1 has proven to be a good number. 
#### Under developement
These variables are active and have a change on the analysis
1. top_n_chroma limit the chromatic colors to an upper limit. This is experimental.
2. top_n_achro limit the achromatic colors to an upper limit. This is experimental
3. L_thres Threshold for what is considered as a color pixel vs dark pixel
4. C_thresh Threshold for what is considered as a color pixel vs achromatic pixel (white, grey, black etc.) In practise some brownish pixels usually are categorized in this too
5. point_size 
6. size_mode

## Polygon Cutting tool
For pictures which despict objects which are orthogonal to the camera, but not a rectangular object you can use the polygon cutting tool in order to cut out the desired area in any polygon and as many you want. From there you can head directly to the color analysis. 

# Screen Shots 
![](media/sc1.jpg "Home")
![](media/sc2.jpg "Polygon Cutter")
![](media/sc3.jpg "Settings")
![](media/sc4.jpg "Resuls")


# Hosting online (free, Hugging Face Spaces)
1. Create a Space at https://huggingface.co/new-space, choose **Docker** as SDK and the free CPU hardware.
2. In the Space under **Settings → Variables and secrets**, add a secret `FLACA_TOKENS` with comma-separated access tokens, e.g. `alice-7f3k2,bob-9x1p4`. Generate tokens with `python -c "import secrets; print(secrets.token_urlsafe(8))"`.
3. Push this repository to the Space: `git remote add space https://huggingface.co/spaces/<user>/<space>` and `git push space flaca_v2:main` (use an HF access token with write rights as password).
4. Hand out links like `https://<user>-<space>.hf.space/?token=alice-7f3k2`. The token is remembered in a cookie for 90 days. Remove a token from the secret to revoke access.

Optional variables: `FLACA_ENABLE_MESH` (`0` by default in Docker), `FLACA_MAX_AGE_MIN` (cleanup age for uploads and results, default 60), `FLACA_MAX_SESSIONS` (default 20). Without `FLACA_TOKENS` the app is open to everyone, which is also the default for local use.

# Development and testing

```bash
pip install -r requirements-dev.txt
pytest                 # golden tests + smoke tests for every route
python bench.py        # times a 12 MP photo through the analysis, stage by stage
```

## Golden tests

`tests/golden/golden.json` holds the cluster percentages and RGB centers that the
engine produced **before** the v2 redesign (frozen copy: `tests/legacy_engine.py`),
for 6 images in `tests/data/` and 6 parameter sets (36 cases). Regenerate with
`python tests/make_golden.py`. Acceptance rule: for the same parameters, after
matching clusters by Hungarian assignment on center distance, every cluster
percentage stays within ±0.5 percentage points and every center within ΔE₀₀ < 2.

## Benchmark

12 MP photo (4000×3000, procedural, `bench.py`), default web settings (k=5),
measured on an Apple M1 (8 cores, 16 GB). The Oracle Cloud Ampere A1 cores are
roughly half as fast, so expect about twice these v2 times there.

| Stage | before v2 | v2 |
|---|---:|---:|
| load | 196 ms | 61 ms |
| Lab conversion (v2: unique-color histogram + Lab) | 1283 ms | 180 ms |
| bins | 11843 ms | 3 ms |
| k-means | 87 ms | 53 ms |
| render (v2: label map + preview for the browser) | 3718 ms | 221 ms |
| **total** | **17.1 s** | **0.52 s** |
| upload → results page ready (HTTP) | 17.8 s | 0.55 s |
| same, with the v2 3-step flow and automatic object detection | – | 1.26 s |
| switching clusters on the results page | new PNG per cluster | instant (drawn in the browser) |
| peak memory, 12 MP | 2.4 GB | 0.72 GB |
| 24 MP: time / peak memory (HTTP) | 37.1 s / 3.3 GB | 0.93 s / 1.18 GB |

Annotator on a 1000×750 photo (server time, `Server-Timing` header): tolerance
change 33 ms, color change 40 ms, adjustment slider 67–77 ms, denoise 0.4 s once
per strength (cached afterwards; other sliders stay fast while it is on).

## Working-resolution study

Does analyzing a downscaled copy give the same clusters? `tests/resolution_study.py`
runs the pre-v2 engine on 12 MP photos at full resolution and on area-downscaled
copies (premultiplied alpha), then reports the largest difference after matching
clusters (percentage points / ΔE₀₀ of the centers):

| Image (12 MP) | Parameters | 1 MP | 2 MP | 4 MP |
|---|---|---|---|---|
| sherd on grey card (whole image) | web_default k=5 | 1.49 pp / 0.97 | 1.37 pp / 0.97 | 0.45 pp / 0.97 |
| sherd on grey card (whole image) | engine_default k=4 | 0.07 pp / 0.68 | 0.07 pp / 0.68 | 0.09 pp / 0.54 |
| sherd on grey card (whole image) | k=8, L+a+b | 0.54 pp / 0.69 | 0.22 pp / 0.69 | 0.18 pp / 0.69 |
| sherd cut out, transparent background | web_default k=5 | 1.57 pp / 1.55 | 0.58 pp / 1.55 | 1.55 pp / 1.55 |
| sherd cut out, transparent background | engine_default k=4 | 3.58 pp / 0.80 | 4.62 pp / 1.06 | 0.31 pp / 0.60 |
| sherd cut out, transparent background | k=8, L+a+b | 0.67 pp / 0.70 | 0.35 pp / 0.70 | 0.64 pp / 0.47 |
| sherd cut out, flat red background | web_default k=5 | 3.11 pp / 2.44 | 3.14 pp / 2.45 | 3.48 pp / 2.71 |
| sherd cut out, flat red background | engine_default k=4 | 1.97 pp / 5.82 | 1.99 pp / 5.82 | 1.95 pp / 5.82 |
| sherd cut out, flat red background | k=8, L+a+b | 6.89 pp / 17.57 | 6.88 pp / 17.15 | 6.89 pp / 17.62 |
| painted plaster (whole image) | web_default k=5 | 1.37 pp / 0.34 | 0.73 pp / 0.34 | 0.75 pp / 0.34 |
| painted plaster (whole image) | engine_default k=4 | 1.80 pp / 0.34 | 2.61 pp / 0.34 | 2.50 pp / 0.34 |
| painted plaster (whole image) | k=8, L+a+b | 9.53 pp / 7.90 | 8.38 pp / 32.89 | 8.67 pp / 31.46 |

Result: downscaling before the clustering does **not** keep the percentages within
±0.5 pp. Two effects add up: averaging changes the color histogram (on a flat
background the fill color bleeds into the object's edge pixels, as the user manual
warns), and k-means on the bins is sensitive to small histogram changes (it can
settle in a different local optimum; that is also why `n_init=10` cannot be
reduced: with `n_init="auto"` 22 of the 36 golden cases fail). v2 therefore keeps
computing the color statistics from every pixel at full resolution, which the new
unique-color engine makes cheap, and uses a ≤ 2 MP working resolution only for
previews, maps, shape detection and the spatial statistics.
