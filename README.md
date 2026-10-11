---
title: FLACA
emoji: 🎨
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---
# FLACA

FLACA measures the colors of photographed objects (pottery, plaster, stone, textiles) for archaeologists and
conservators. It finds the object in the photo, groups its colors, and reports how much of the surface each
color covers, with Munsell approximations, maps of where each color is, and reports you can file. It also
lets you mark colors by hand, cut objects out of photos, and measure the colors of textured 3D models with
real surface areas.

![Results of a color measurement](media/results.jpg)

**Contents:** [Getting started](#getting-started) · [User guide](#user-guide) ([Measure colors](#measure-colors) ·
[Mark colors by hand](#mark-colors-by-hand) · [Cut out an object](#cut-out-an-object) · [3D model](#3d-model)) ·
[Advanced: every parameter](#advanced-every-parameter) · [How FLACA measures colors](#how-flaca-measures-colors) ·
[What changed in v2](#what-changed-in-v2) · [Hosting](#hosting) · [Development](#development)

## Getting started

FLACA runs in your web browser. Someone may have given you a link to a FLACA server (with an access token
in it); then you only need the browser. To run it on your own computer you need Python 3.13 or 3.14:

```bash
pip install -r requirements.txt
uvicorn app:app
```

Then open <http://localhost:8000>. The home page leads to the four tools. Two switches in the top right
apply everywhere: **Advanced** shows the expert settings and the technical names of all parameters (it is
remembered in your browser), and **Theme** switches between automatic, light and dark colors.

![The home page](media/home.jpg)

## User guide

### Measure colors

Three steps: **1 Upload → 2 Check the outline → 3 Results.**

**1. Upload.** Drop a photo on the page or click to choose one: JPG, PNG, TIFF, WebP or iPhone HEIC, up to
40 MB (your server may allow a different size). For good results:

- photograph straight from above, with the whole object in view;
- use even light without harsh shadows or glare;
- use a plain background in a clearly different color (a grey card is ideal);
- put a scale bar next to the object if you want areas in cm².

Colors in a photo depend on the camera, the light and the white balance. Use the same setup (ideally with a
color checker or grey card in the picture) when you want to compare objects.

**2. Check the outline.** FLACA looks for the object and shows its outline; only the area inside is measured.
A badge tells you how sure it is (*good*, *please check*, *unsure*).

![Step 2: the outline FLACA found](media/color_check.jpg)

- **Looks good — measure colors** starts the measurement.
- **Adjust outline** opens the outline in the [cutting tool](#cut-out-an-object), where you can move,
  add and delete points, then come back.
- **Use the whole image** measures everything (when there is no background in the photo).
- **Several objects** keeps every object larger than 2 % of the image (several sherds in one photo).
- **Smart select…** (only if your server has it switched on): click on the object to select it; right-click
  (or Alt-click) on background to remove it. The first use downloads a small model (about 45 MB) once.
- **Set scale…**: click both ends of a scale bar (or anything of known length) and enter its length. Areas
  are then given in mm² or cm², and the object's size in mm.
- A photo with a transparent background (for example a PNG saved by the cutting tool) is already cut out:
  its transparent part is never measured.

On the right are the settings. **How many colors?** is preset to the number FLACA suggests ("We found about
N distinct colors"); you can change it. **Leave out of the measurement** can exclude shiny glare, deep
shadows, all dark and grey areas, or a band along the outline (edges often carry shadows); **Clean up
speckles** gives small specks the color of their surroundings; **Also group by texture** additionally sorts
the surface into smooth and rough areas. These options are off by default because they change the
percentages; when one is on, the page and the report say so. Switch on **Advanced** for every other setting
(see [Advanced: every parameter](#advanced-every-parameter)).

**3. Results.** The list on the right shows each color with its name, its approximate Munsell notation and
its share of the measured area (and its area, if you set a scale).

- **Click a color** (in the list or on the image) to see where it is. The views above the image show the
  photo, the selected color highlighted, the color isolated, the outlines of all colors, or a map of all
  colors. Pointing at the image shows which color is there. Hatched areas were left out on request.
- **Rename** a color: double-click its name (or press F2).
- **Hide** a color with the eye button: the views skip it; the numbers do not change.
- **Merge** two colors that are really one: drag one onto the other (or select it, press M, then press
  Enter on the other one). The percentages are added up exactly, nothing is measured again. **Split**
  undoes a merge, and the message after a merge has an Undo button.
- **Charts:** the share of each color (pie or bars), the colors in the a\*/b\* color plane, and the dark and
  grey colors by lightness and chroma; each can be downloaded as a PNG.
- **Shape:** area, length × width, perimeter, aspect ratio, circularity, solidity, convexity, equivalent
  diameter and orientation of the object (in mm with a scale).
- In Advanced mode, **Where each color sits** counts for each color its patches and specks, the largest
  patch, the mean patch size, and how spread out it is (one big stain or many small spots).
- **Download:** a PDF report (photos, outline, table, charts, color map, every parameter and a "Reproduce"
  section), the table as CSV, the full data as JSON, the color map as a PNG (one value per pixel, see
  `palette.json` in the ZIP), and one black-and-white mask per color as a ZIP. Renamed and merged colors are
  included.
- **Change settings and re-run** goes back to step 2 with the same photo and outline.

![Charts and statistics](media/results_charts.jpg)

**Repeating a measurement.** The JSON download contains everything needed to get the same result again: the
photo's fingerprint (SHA-256), the outline, every parameter (k-means uses a fixed random seed), and your
renames and merges. In step 2 with **Advanced** on, **Repeat an earlier analysis…** reads such a file and
produces the same result for the same photo. For another photo it can apply just the settings.

### Mark colors by hand

For marking colors yourself, for example every area of blue paint, or moss on a wall.

![Marking a color by hand](media/annotator.jpg)

1. **Open image.** Large photos are reduced to 1000 px on the longest side for marking. FLACA looks for the
   object; if it finds one, every share is given relative to the object and to the whole image.
2. **Color to find:** pick a color with the color field, type its code, or click **Pick from photo** (the
   eyedropper, key I) and click on the photo. The eyedropper takes the average of a square whose size you
   set; while you move it, a small box shows the color under it. Under **Suggest colors** FLACA can find the
   photo's main colors for you; click one to use it.
3. **How similar?** The tolerance sets how different a pixel may be and still count (as a color difference
   ΔE). The highlight follows the slider as you drag. In Advanced mode you can weight lightness, red–green
   and blue–yellow differences separately.
4. **Save the selection** under a category name. Saving under a name that exists adds the pixels to that
   category.

The **Categories** list shows each category's share of the object and of the image. Open a category to see
its selections: switch a selection off (it then does not count), rename it, or delete it. Categories can be
renamed and deleted too. **Undo** and **Redo** (Ctrl+Z, Ctrl+Shift+Z) work for every change to the categories.

The views show the photo, the selected pixels highlighted (with a white outline), a heat map of how similar
each pixel is, only the selected pixels, or all categories in color (keys 1 to 5). **Image adjustments**
(brightness, contrast, saturation, hue, gamma, sharpness, blur, temperature, tint, denoise) help to see
colors; each has its own reset button. They also change which pixels match, and they are recorded.

**Report…** shows a preview and downloads a PDF. **Save project** downloads a `.json` file with the photo and
every selection, so you can continue later with **Open project**; files saved by FLACA before version 2 can
be opened too. Keys: I eyedropper, Esc to stop it, \[ and \] eyedropper size, comma and period tolerance,
1–5 views, F fit, + and − zoom, arrow keys or dragging to move the photo.

### Cut out an object

For cutting an object out of its photo: to download it with a new background, or to measure exactly the
part you outline.

![The cutting tool with a detected outline](media/cutter.jpg)

Drop a photo, then click **Auto-detect** (tick **Several objects** for more than one), or draw yourself:
click to add points, click the first point (or press C or Enter) to close the outline, N starts another
outline. Drag a point to move it, click on a line to add a point, right-click a point to delete it, Delete
removes the selected outline, Esc stops drawing; Ctrl+Z and Ctrl+Shift+Z undo and redo. Scroll to zoom; move
the image with the middle mouse button, with Space + drag or with the arrow keys; F fits it.

Choose a background color and whether to crop to the outline (with a 10 px margin), then download a
**transparent PNG** or a **flat PNG**, or click **Measure colors** to continue with exactly this outline.

### 3D model

For textured 3D models, for example from photogrammetry (Agisoft Metashape, RealityCapture, Meshroom).

1. On **3D model**, choose the model as a Wavefront **.obj** file with texture coordinates, its **texture
   image**, and what one unit of the model is (meter, centimeter or millimeter). The .mtl file is not needed;
   a model with several textures has to be baked into one texture first. Both files together must fit the
   upload limit (ask your administrator to raise it for big models).
2. Step 2 shows the texture; only the parts the model uses are measured. Choose the settings as for a photo.
3. The results give each color's **area on the 3D surface** and its **share of the surface**. The 3D card
   shows the total surface and lets you change the unit later. **View the colors on the 3D model** opens a
   viewer: drag to turn the model, scroll to zoom, right-drag to move it; click a color to highlight it on
   the model; switch between the photo texture and the color map; **Exact colors** turns the shading off.

![A vase model with one color highlighted](media/mesh_viewer.jpg)

The parts of a texture image are usually not drawn at the same scale: a texture pixel on one part of the
model can cover much more surface than one on another part. FLACA therefore weights every texture pixel by
the surface it covers on the model, so the areas and surface shares are real. (The percentages in the
results list still count texture pixels; the surface shares next to them are the ones to use.)

## Advanced: every parameter

Switch on **Advanced** to see all of these, with their technical names. The names below are also the keys in
the JSON export and the API.

### Color measurement

| Setting (technical name) | Default | What it does |
|---|---|---|
| How many colors? (`k`) | suggested, else 5 | Number of color groups (1–50). The suggestion runs k-means for k = 2…10, finds the elbow of the within-group spread, and takes the best-separated grouping (pixel-weighted silhouette) at or next to it; Advanced mode shows both curves. If the image has fewer distinct colors than k, FLACA uses fewer and tells you. |
| Dark limit (`L_thresh`) | 10 | Pixels darker than this lightness (L\* < 10) count as "dark or grey" (achromatic). |
| Grey limit (`C_thresh`) | 6 | Pixels with less chroma than this (C\* = √(a\*² + b\*²) < 6) count as "dark or grey". |
| Detail level (`ab_step`) | 1.0 | Size of the color bins on the a\* and b\* axes, in Lab units. Larger bins merge more similar colors before the grouping. |
| Color features (`weight_L`, `weight_a`, `weight_b`, `weight_C`, `weight_h`) | a\* and b\* | Which bin properties the grouping uses: lightness, red–green, blue–yellow, chroma, hue angle. Any value above 0 switches a feature on. |
| Weights scale the features (`scaled_weights`) | off | When on, a feature's weight also scales its importance (e.g. a\* twice as important as b\*). Changes the numbers. |
| Random seed (`random_seed`) | 42 | Starting point of k-means; the same seed gives the same result. |
| Speed vs. precision (`shrink_img`) | 1.0 | Shrinks the image by this factor before measuring (0.5 = half width and height). Below 1 is faster but changes the percentages (see [the study](#working-resolution-study)); usually not needed. |

**Optional extras.** All are off by default because they change the percentages compared to the plain method;
when one is on, the results page, the PDF and the JSON list it.

| Setting (technical name) | Default | What it does |
|---|---|---|
| Shiny glare (`exclude_glare`, `glare_L`, `glare_C`) | off, 90, 10 | Leaves out pixels lighter than L\* 90 with chroma below 10 (reflections). |
| Deep shadows (`exclude_shadow`, `shadow_L`) | off, 12 | Leaves out pixels darker than L\* 12. |
| Dark and grey areas (`exclude_achromatic`) | off | Leaves out everything below the dark and grey limits above. |
| A band along the outline (`exclude_edge_px`) | 0 | Leaves out a band of this many pixels inside the outline. |
| Clean up speckles (`smooth_size`) | 0 (off) | Superpixels of about this size (Light 6, Medium 12, Strong 24 px; 3–200) each take the color of the majority of their pixels; percentages and color centers are recomputed. |
| Group by texture (`texture`, `texture_k`, `texture_size`) | off, 3, 16 | Also sorts the surface into this many texture groups (2–12), from smoothest to roughest, using patches of about this size (6–200 px). The results show which colors lie in which texture group. Does not change the color numbers. |

**Charts and report** (they change the pictures, not the numbers): point size (`point_size`, 12) and how it
grows with the number of pixels in a bin (`size_mode`: square root, count, log, same size); at most this many
chromatic and achromatic bins in the plots (`top_n_chroma`, `top_n_achro`; empty = all, the web page draws at
most 3,000 and 1,500); labels on the pie chart (`pie_show_labels`); the input image (`show_input`), the bins
before grouping (`show_plots_initial`) and the grouped bins (`show_plots_final`) in the report.

**Outline:** automatic detection (`detection: grabcut`, optionally `multi` for several objects), smart
selection (`smart`, optional), drawn by hand (`polygons`), the transparent background of the upload
(`alpha`), the outline of an earlier analysis (`mask`), or the whole image (`none`). **Scale:** a line on the
photo and its length in mm, cm, m or inches.

### Marking by hand

| Setting | Default | What it does |
|---|---|---|
| Tolerance (`thr`) | 10 | Largest color difference a pixel may have and still count, in steps of 0.1 (the slider: 0–25 in steps of 0.5). |
| Weights (`wl`, `wa`, `wb`) | 1, 1, 1 | Weights of the lightness, red–green and blue–yellow differences: ΔE = √(wL·ΔL\*² + wa·Δa\*² + wb·Δb\*²). 0 ignores a channel. |
| Eyedropper size | 15 px | The eyedropper averages a square of this size. |
| Adjustments | neutral | Brightness, contrast, saturation (0–3, neutral 1), hue shift (−180…180), gamma (0.1–3), sharpness (0–5), blur (0–10), temperature and tint (−100…100), denoise (0–20, slow). Denoising runs first, the others in this order. |
| Suggest colors (`k`, `L_thresh`, `C_thresh`, `ab_step`) | 5, 10, 6, 1 | The color measurement's grouping (on a\* and b\*) of the adjusted photo. |

## How FLACA measures colors

1. **Reading the image.** The photo is turned upright (EXIF orientation), iPhone HEIC files are supported,
   and transparent pixels are never measured. Colors are taken as sRGB.
2. **The measured area** is the outline from step 2 (detected, drawn or from the transparency).
3. **CIELab.** Every color is converted to CIELab (D65, the same formulas as scikit-image). FLACA converts
   each distinct color once, which gives exactly the same values as converting every pixel, many times faster.
4. **Dark and grey colors** (L\* below the dark limit or chroma below the grey limit) are kept apart from the
   chromatic ones.
5. **Bins.** Colors are grouped into small squares of the a\*/b\* plane (`ab_step` wide), dark and grey colors
   in their own bins. Each bin knows how many pixels it has and their mean color.
6. **Grouping.** k-means (scikit-learn, k-means++, 10 starts, fixed seed) groups the bins by the selected
   features, standardized, with every bin weighted by its number of pixels.
7. **Results.** Every pixel belongs to the group of its bin. A group's percentage is its share of the measured
   pixels, and its color is the mean of its pixels in Lab.
8. **Names.** Each group gets the nearest of 34 everyday color names and the nearest Munsell notation (both by
   CIEDE2000, see [Munsell notations](#munsell-notations)).

The color statistics come from every pixel at the photo's full resolution (unless you choose a smaller
`shrink_img`). Smaller working copies (at most 2 megapixels) are used only for what you see (views, maps),
for finding the object, and for the patch and shape statistics.

## What changed in v2

Version 2 is a rewrite of the engine and the interface. Every feature of version 1 is still there, and the
results for the same settings are the same as before (checked by the golden tests below), with these
deliberate exceptions:

- **Default dark and grey limits.** The web form used `L_thresh` 30 and `C_thresh` 0.1, so almost nothing
  counted as grey, and the engine itself used 10 and 6. Both now use 10 and 6, the values of the method
  documentation (`Documentation/Color_Classification.pdf`). Measured on the six golden test images with k = 5
  and the old form's other defaults, cluster percentages change by 0.11 percentage points (median of 27
  clusters), at most 1.42. With other settings k-means can settle on a noticeably different grouping (up to
  9.7 points in one of 18 cases, a noisy test image at half resolution). To reproduce old results, enter 30
  and 0.1 in Advanced mode.
- **3D areas** are now weighted by the surface each texture pixel covers, and the model's unit is chosen
  instead of assumed to be meters. Before, areas were the share of texture pixels times the total area,
  which is wrong whenever the texture is not evenly spread over the model.
- **Marking by hand** gives shares of the object as well as of the image, and its tolerance works in steps of
  0.1 (the old slider used whole numbers, which give the same pixels as before).
- **Automatic outlines** are reproducible: the same photo always gives the same outline.
- When an image has fewer distinct colors than the requested number, FLACA now says so instead of silently
  using fewer.

### Working-resolution study

Measuring a downscaled copy would be faster, but does it give the same groups? `tests/resolution_study.py` ran
the pre-v2 engine on 12 MP photos at full resolution and on area-downscaled copies (premultiplied alpha) and
reports the largest difference after matching groups (percentage points / ΔE₀₀ of the centers):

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

Downscaling before the grouping does **not** keep the percentages within ±0.5 points. Two effects add up:
averaging changes the color histogram (on a flat background, its color bleeds into the object's edge pixels),
and k-means on the bins is sensitive to small changes of the histogram (it can settle in a different local
optimum; for the same reason `n_init` stays 10: with `n_init="auto"` 22 of the 36 golden cases fail). FLACA
therefore keeps computing the color statistics from every pixel at full resolution, which the new engine
makes cheap, and uses the ≤ 2 MP working resolution only for previews, maps, outline detection and the
spatial statistics. This is a deliberate deviation from the redesign plan, which proposed analyzing at ≤ 2 MP.

### Munsell notations

The Munsell notation next to each color is the nearest chip (by CIEDE2000) of a table in
`flaca/data/munsell.csv`. It comes from the **Munsell renotation data**, "real" colors (Newhall, Nickerson &
Judd, 1943; Munsell Color Science Laboratory, RIT), as packaged by the colour-science library (BSD-3-Clause).
`tools/make_munsell_table.py` converts it: xyY under Illuminant C → XYZ → Bradford adaptation to D65 →
CIELab with the same white point as FLACA's own sRGB conversion. For soil-chart use it adds the neutrals N1 to
N9.5 (ASTM D1535 value function), chroma /1 (halfway between the neutral and chroma /2) and value 2.5
(halfway between values 2 and 3). A color on a screen cannot replace a physical Munsell chart under
controlled light: treat the notation as an approximation. The 34 everyday names are FLACA's own list of
colors common on archaeological surfaces (`flaca/names.py`). Nothing is fetched from the internet.

## Hosting

FLACA is a single Python process (sessions live in its memory), easiest to run with Docker. Every dependency
has prebuilt wheels for x86-64 and 64-bit ARM (checked for Python 3.13 with
`pip download --platform manylinux2014_aarch64 --platform manylinux_2_28_aarch64 --python-version 3.13 --only-binary=:all:`),
so the image builds on both without compiling anything.

### Oracle Cloud Always Free

Oracle's Always Free tier includes an ARM virtual machine with up to 4 cores and 24 GB of memory at no cost,
which is plenty for FLACA (a 24 MP photo needs about 1 GB while it is measured).

1. **Account.** Sign up at <https://www.oracle.com/cloud/free/>. Oracle asks for a credit card to verify
   your identity; Always Free resources are not charged. Choose your home region carefully: Always Free
   machines can only be created there.
2. **Machine.** In the console: *Compute → Instances → Create instance*. Image: **Canonical Ubuntu 24.04**;
   shape: **VM.Standard.A1.Flex** (Ampere) with **4 OCPUs and 24 GB** memory; add your SSH public key. If you
   get "Out of capacity", try another availability domain or try again later.
3. **Network.** In the instance's subnet, open the *Security list* and add ingress rules for TCP ports
   **80** and **443** from `0.0.0.0/0`. Oracle's Ubuntu images also block these ports in their own firewall;
   on the machine (`ssh ubuntu@<public IP>`) run:

   ```bash
   sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
   sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
   sudo netfilter-persistent save
   ```

4. **Docker and FLACA.**

   ```bash
   curl -fsSL https://get.docker.com | sudo sh
   sudo usermod -aG docker ubuntu && exit        # log in again afterwards
   git clone <your FLACA repository URL> flaca && cd flaca
   docker build -t flaca --build-arg WITH_SMART=1 --build-arg FLACA_GIT_HASH=$(git rev-parse --short HEAD) .
   docker run -d --name flaca --restart unless-stopped -p 127.0.0.1:7860:7860 \
     -e FLACA_TOKENS="alice-7f3k2,bob-9x1p4" -e FLACA_ENABLE_MESH=1 \
     -e FLACA_MAX_PARALLEL=3 -e FLACA_MAX_UPLOAD_MB=200 \
     -v flaca-models:/home/user/models flaca
   ```

   `WITH_SMART=1` adds the optional smart selection; its model is downloaded on first use into the
   `flaca-models` volume, so it survives updates. Make up your own tokens, for example with
   `python3 -c "import secrets; print(secrets.token_urlsafe(8))"`.
5. **HTTPS.** Point a domain name at the machine's public IP (a free subdomain from a dynamic-DNS service
   works), install [Caddy](https://caddyserver.com/docs/install#debian-ubuntu-raspbian), and put this into
   `/etc/caddy/Caddyfile`:

   ```
   flaca.example.org {
       reverse_proxy 127.0.0.1:7860
   }
   ```

   Then `sudo systemctl reload caddy`. Caddy gets and renews the certificate itself. (Without a domain you can
   publish the container directly with `-p 80:7860`, but then the access tokens travel unencrypted.)
6. **Hand out links** like `https://flaca.example.org/?token=alice-7f3k2`. The token is kept in a cookie for
   90 days; remove a token from `FLACA_TOKENS` (and restart the container) to revoke it.

**Updating:** `git pull`, build again, then `docker rm -f flaca` and the same `docker run` command. Nothing
needs a backup: uploads and results are deleted automatically after `FLACA_MAX_AGE_MIN` minutes of inactivity;
users keep their PDFs, JSON files and projects.

### Hugging Face Spaces

1. Create a Space at <https://huggingface.co/new-space> with **Docker** as SDK and the free CPU hardware.
2. Under **Settings → Variables and secrets**, add a secret `FLACA_TOKENS` with comma-separated access tokens.
3. Push this repository: `git remote add space https://huggingface.co/spaces/<user>/<space>` and
   `git push space flaca_v2:main` (with a Hugging Face access token with write rights as password).
4. Hand out links like `https://<user>-<space>.hf.space/?token=alice-7f3k2`.

The image hides the 3D tool by default (`FLACA_ENABLE_MESH=0`); set the variable to `1` to show it.

### Settings

Everything is configured with environment variables; without any, FLACA runs open for local use.

| Variable | Default | Meaning |
|---|---|---|
| `FLACA_TOKENS` | none (open) | Comma-separated access tokens. Without a valid token, every page asks for one. |
| `FLACA_ENABLE_MESH` | `1` (`0` in the Docker image) | `0` hides the 3D model tool. |
| `FLACA_MAX_AGE_MIN` | `60` | Minutes after the last use before uploads, results and sessions are deleted. |
| `FLACA_MAX_SESSIONS` | `20` | Sessions kept per tool; the least recently used go first. |
| `FLACA_MAX_PARALLEL` | `2` | Measurements, reports and other heavy work running at the same time; others wait. Pages stay responsive. |
| `FLACA_MAX_UPLOAD_MB` | `40` | Largest upload; bigger ones are refused before they are read. |
| `FLACA_MAX_MEGAPIXELS` | `150` | Largest image size accepted. |
| `FLACA_SMART` | `auto` | Smart selection: `auto` (download the model on first use), `local` (only use model files already there), `off`. Needs `onnxruntime` (`requirements-optional.txt`). |
| `FLACA_MODELS_DIR` | `models/` (Docker: `/home/user/models`) | Where the smart-selection model is stored. |
| `FLACA_GIT_HASH` | from git | Version shown in the footer and the reports (the Docker build argument of the same name sets it). |
| `PORT` | `7860` | Port inside the Docker container. |
| `FORWARDED_ALLOW_IPS` | `*` in Docker | Proxies whose `X-Forwarded-*` headers uvicorn trusts (so FLACA knows it is served over HTTPS). |

## Development

```bash
pip install -r requirements-dev.txt                # pytest, the test client and Playwright
python -m playwright install chromium              # the browser for tests/test_browser.py
pytest                                             # all tests (the browser tests are skipped without Playwright)
python bench.py                                    # times a 12 MP photo through the analysis, stage by stage
python bench.py --http                             # end to end: upload -> outline -> results page
python bench.py --mp 24 --http                     # a 24 MP photo
```

The tests cover the engine (`test_engine.py`, `test_golden.py`), outline detection and shape
(`test_shape.py`), every route (`test_routes.py`, `test_annotator.py`, `test_mesh.py`), reproducibility
(`test_reproduce.py`), speed targets (`test_speed.py`) and, in a real browser, every page including keyboard
use, text contrast (WCAG AA) and layout at 1280 and 768 px in both themes (`test_browser.py`). To run them in
the Linux/ARM image: `docker run --rm -v "$PWD":/src:ro --entrypoint sh flaca -c 'cp -r /src /tmp/a && cd /tmp/a && pip install -q --user pytest httpx2 && python -m pytest'`.

**Golden tests.** `tests/golden/golden.json` holds the cluster percentages and RGB centers that the engine
produced **before** the v2 redesign (frozen copy: `tests/legacy_engine.py`), for 6 images in `tests/data/` and
6 parameter sets (36 cases). Regenerate with `python tests/make_golden.py`. Acceptance rule: for the same
parameters, after matching clusters by Hungarian assignment on center distance, every cluster percentage stays
within ±0.5 percentage points and every center within ΔE₀₀ < 2.

**Tools.** `tools/make_screenshots.py` takes the screenshots in `media/`, `tools/make_home_images.py` the
pictures on the home page, `tools/make_munsell_table.py` builds the Munsell table. `media/wall_painting_source.jpg`
(a screenshot of the pre-v2 polygon cutter) is the source of the real wall-painting test photo.

**Layout.** `flaca/` is the engine (no web code): `color.py` (Lab, bins, k-means), `pipeline.py` (the
analysis), `shape.py` (outline detection, shape measurements), `regions.py` (exclusions, speckle cleanup,
patch statistics), `texture.py`, `suggest.py` (suggested k), `names.py` (color names, Munsell), `annotate.py`
(marking by hand), `mesh.py` (3D texel weights), `smart.py` (optional smart selection), `report.py` (PDF, CSV,
JSON), `sessions.py`, `io.py`. `routers/` holds the web endpoints, `templates/` the pages (Jinja2),
`static/` the CSS, the JavaScript modules (no build step) and the vendored three.js (`static/vendor/`).
`ColorClassifier_manual.py` keeps the pre-v2 Python API (`k_color_analysis`, `ColorSegmenter`, …) for scripts.

### Benchmark

A 12 MP photo (4000 × 3000, procedural, `bench.py`), default settings, k = 5. Times on an Apple M1 (8 cores,
16 GB; the median of 5 runs on a machine that was busy with other work), and in the Linux ARM Docker image on
the same machine limited to 4 CPUs, as on the Oracle VM:

| Stage | before v2 | v2 |
|---|---:|---:|
| load | 196 ms | 79 ms |
| Lab conversion (v2: distinct colors only) | 1283 ms | 202 ms |
| bins | 11843 ms | 3 ms |
| k-means | 87 ms | 51 ms |
| render (v2: label map and preview for the browser) | 3718 ms | 271 ms |
| **total** | **17.1 s** | **0.61 s** |
| upload → results page ready (HTTP; v2 with the outline step and automatic detection) | 17.8 s | 1.40 s |
| same, Linux ARM container, 4 CPUs | – | 1.7 s |
| switching colors on the results page | a new PNG from the server | instant (drawn in the browser) |
| peak memory, 12 MP | 2.4 GB | 0.68 GB (engine), 0.97 GB (HTTP) |
| 24 MP: upload → results / peak memory | 37.1 s / 3.3 GB | 2.0 s / 1.47 GB (macOS); 2.4 s / 1.0 GB (Linux ARM) |

The Oracle Ampere A1 cores are slower than the M1's (roughly half the speed per core), so expect about 3 s for
a 12 MP photo there; this was not measured on an actual Oracle VM.

Marking by hand, on a 1000 × 750 photo (server time, `Server-Timing` header): moving the tolerance slider needs
no server call (about 7 ms in the browser); a new color 61 ms; an adjustment slider 84 ms (the adjusted photo,
34 ms, is fetched at the same time); denoising 0.5 s, once per strength.
