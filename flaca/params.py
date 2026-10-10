"""Every analysis parameter and its default value, in one place.

The web forms, the JSON API, the annotator and the legacy wrappers all read
their defaults from here.
"""
from dataclasses import asdict, dataclass, fields
from typing import Optional

FEATURES = ("L", "a", "b", "C", "h")

# Chromatic/achromatic split: a pixel counts as achromatic (dark or grey) when
# L* < L_THRESH or chroma < C_THRESH. These are the values of the method
# documentation (Documentation/Color_Classification.pdf). Before v2 the web form
# used 30 / 0.1, where almost nothing counted as grey; enter those in Advanced
# mode to reproduce old results (see the README for how much this changes).
L_THRESH = 10.0
C_THRESH = 6.0

MAX_K = 50


class ParamError(ValueError):
    """A parameter value the user has to correct (the message is shown to them)."""


def _to_bool(v):
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _to_opt_int(v):
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    return int(float(v))


@dataclass
class ColorParams:
    """Parameters of one color analysis (see the README for what each one does)."""
    k: int = 5
    L_thresh: float = L_THRESH
    C_thresh: float = C_THRESH
    ab_step: float = 1.0
    weight_L: float = 0.0
    weight_a: float = 1.0
    weight_b: float = 1.0
    weight_C: float = 0.0
    weight_h: float = 0.0
    random_seed: int = 42
    shrink_img: float = 1.0
    # Chart options (they change the plots, not the numbers)
    point_size: int = 12
    size_mode: str = "sqrt"
    top_n_chroma: Optional[int] = None
    top_n_achro: Optional[int] = None
    pie_show_labels: bool = True
    show_input: bool = True
    show_plots_initial: bool = False
    show_plots_final: bool = True
    # Optional extras. All are off by default: they change the numbers on purpose.
    exclude_edge_px: int = 0          # leave out a band this wide (px) inside the object outline
    exclude_glare: bool = False       # leave out specular glare: L* > glare_L and chroma < glare_C
    glare_L: float = 90.0
    glare_C: float = 10.0
    exclude_shadow: bool = False      # leave out deep shadow: L* < shadow_L
    shadow_L: float = 12.0
    exclude_achromatic: bool = False  # leave out every dark or grey pixel (L_thresh / C_thresh)
    smooth_size: int = 0              # "clean up speckles": superpixel size in px (0 = off)
    scaled_weights: bool = False      # feature weights scale the standardized features
    texture: bool = False             # also group the surface by texture
    texture_k: int = 3
    texture_size: int = 16            # superpixel size for the texture features (px)

    @property
    def weights(self):
        return {f: float(getattr(self, f"weight_{f}")) for f in FEATURES}

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        """Builds validated parameters from form fields or JSON (unknown keys are ignored)."""
        out = {}
        for f in fields(cls):
            if f.name not in data or data[f.name] is None:
                continue
            raw = data[f.name]
            try:
                if f.name in ("top_n_chroma", "top_n_achro"):
                    out[f.name] = _to_opt_int(raw)
                elif f.type in (int, "int"):
                    out[f.name] = int(float(raw))
                elif f.type in (float, "float"):
                    out[f.name] = float(raw)
                elif f.type in (bool, "bool"):
                    out[f.name] = _to_bool(raw)
                else:
                    out[f.name] = str(raw)
            except (TypeError, ValueError):
                raise ParamError(f"'{raw}' is not a valid value for {f.name}.")
        p = cls(**out)
        p.validate()
        return p

    def validate(self):
        if not 1 <= self.k <= MAX_K:
            raise ParamError(f"The number of colors must be between 1 and {MAX_K}.")
        if not 0 < self.shrink_img <= 1:
            raise ParamError("shrink_img must be greater than 0 and at most 1.")
        if all(w <= 0 for w in self.weights.values()):
            raise ParamError("At least one feature weight (L*, a*, b*, C or hue) must be above 0.")
        if self.size_mode not in ("sqrt", "linear", "log", "const"):
            raise ParamError("size_mode must be one of sqrt, linear, log, const.")
        if self.exclude_edge_px < 0 or self.smooth_size < 0:
            raise ParamError("Edge band and speckle cleanup sizes cannot be negative.")
        if self.smooth_size and not 3 <= self.smooth_size <= 200:
            raise ParamError("The speckle cleanup size must be between 3 and 200 px.")
        if not 2 <= self.texture_k <= 12:
            raise ParamError("The number of texture groups must be between 2 and 12.")
        if not 6 <= self.texture_size <= 200:
            raise ParamError("The texture patch size must be between 6 and 200 px.")
        return self

    @property
    def changes_numbers(self):
        """Names of the enabled options that change percentages compared to the plain method."""
        on = []
        if self.exclude_edge_px:
            on.append("edge ring excluded")
        if self.exclude_glare:
            on.append("glare excluded")
        if self.exclude_shadow:
            on.append("deep shadow excluded")
        if self.exclude_achromatic:
            on.append("dark and grey areas excluded")
        if self.smooth_size:
            on.append("speckles cleaned up")
        if self.scaled_weights:
            on.append("scaled feature weights")
        return on


DEFAULTS = ColorParams()
