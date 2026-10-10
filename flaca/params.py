"""Every analysis parameter and its default value, in one place.

The web forms, the JSON API, the annotator and the legacy wrappers all read
their defaults from here.
"""
from dataclasses import asdict, dataclass, fields
from typing import Optional

FEATURES = ("L", "a", "b", "C", "h")

# Chromatic/achromatic split: a pixel counts as achromatic (dark or grey) when
# L* < L_THRESH or chroma < C_THRESH.
L_THRESH = 30.0
C_THRESH = 0.1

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
        return self


DEFAULTS = ColorParams()
