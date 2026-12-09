"""Independent raw-edge identifiability audit and spatial background validation.

No Otsu segmentation, regional paper/ink medians or contrast-CV model selection.
Coordinates are zero based; x is column, y is row. All calculations are float64.
"""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import least_squares


PARAMETERS = {"constant": 1, "plane": 3, "quadratic": 6, "gaussian": 5,
              "offset_gaussian_radial": 5, "offset_gaussian_elliptic": 6}


def coordinates(x, y, shape):
    h, w = shape
    return (np.asarray(x) - w / 2) / (w / 2), (np.asarray(y) - h / 2) / (w / 2)


def spatial_fold(x, y, config):
    return ((np.asarray(x) // config["block_size"] +
             2 * (np.asarray(y) // config["block_size"])) % config["folds"]).astype(int)


def design(u, v, name):
    cols = [np.ones_like(u)]
    if name != "constant":
        cols += [u, v]
    if name == "quadratic":
        cols += [u * u, u * v, v * v]
    return np.column_stack(cols)


def predict(name, p, x, y, shape):
    u, v = coordinates(x, y, shape)
    if name in ("constant", "plane", "quadratic"):
        # Also supports 2-D image grids.
        return (design(u.ravel(), v.ravel(), name) @ p).reshape(u.shape)
    if name == "offset_gaussian_radial":
        amplitude, k, cx, cy, offset = p
        return amplitude * np.exp(-k * ((u - cx) ** 2 + (v - cy) ** 2)) + offset
    amplitude, kx, ky, cx, cy = p[:5]
    offset = p[5] if name == "offset_gaussian_elliptic" else 0
    return amplitude * np.exp(-kx * (u - cx) ** 2 - ky * (v - cy) ** 2) + offset


def fit(name, x, y, z, shape):
    u, v = coordinates(x, y, shape)
    if name in ("constant", "plane", "quadratic"):
        return np.linalg.lstsq(design(u, v, name), z, rcond=None)[0]
    if name == "offset_gaussian_radial":
        initial = [330, .6, 0, 0, -75]
        lower, upper = [1, .001, -.5, -.5, -1000], [2000, 10, .5, .5, 255]
    else:
        initial = [260, .8, .8, 0, 0]
        lower, upper = [1, .001, .001, -.5, -.5], [2000, 10, 10, .5, .5]
        if name == "offset_gaussian_elliptic":
            initial = [330, .6, .6, 0, 0, -75]
            lower += [-1000]
            upper += [255]
    result = least_squares(lambda p: predict(name, p, x, y, shape) - z,
                           initial, bounds=(lower, upper), max_nfev=500,
                           ftol=1e-10, xtol=1e-10, gtol=1e-10)
    if not result.success:
        raise RuntimeError(f"{name}: {result.message}")
    return result.x


def sample_paper(image, config):
    """Smooth, nonzero, unsaturated patch interiors; not a truth segmentation."""
    size = config["patch_size"]
    low = ndi.minimum_filter(image, size=size)
    span = ndi.maximum_filter(image, size=size) - low
    valid = (low > 0) & (image < 255) & (span <= config["patch_max_span"])
    margin = size // 2
    yy, xx = np.mgrid[margin:image.shape[0]-margin:config["sample_stride"],
                      margin:image.shape[1]-margin:config["sample_stride"]]
    keep = valid[yy, xx]
    x, y = xx[keep], yy[keep]
    return pd.DataFrame({"x": x, "y": y, "gray": image[y, x],
                         "fold": spatial_fold(x, y, config)})


def compare_fields(image, config):
    samples = sample_paper(image, config)
    if len(samples) < 100 or samples.fold.nunique() != config["folds"]:
        raise ValueError("Insufficient spatially distributed paper samples")
    rows, parameters = [], {}
    for name in config["models"]:
        for fold in range(config["folds"]):
            train, test = samples[samples.fold != fold], samples[samples.fold == fold]
            p = fit(name, train.x.to_numpy(), train.y.to_numpy(), train.gray.to_numpy(), image.shape)
            parameters[(name, fold)] = p
            error = predict(name, p, test.x.to_numpy(), test.y.to_numpy(), image.shape) - test.gray.to_numpy()
            rows.append({"model": name, "fold": fold, "parameters": PARAMETERS[name],
                         "n_train": len(train), "n_test": len(test),
                         "mae": np.mean(abs(error)), "rmse": np.sqrt(np.mean(error**2)),
                         "p95_abs": np.quantile(abs(error), .95)})
    scores = pd.DataFrame(rows)
    summary = scores.groupby("model", sort=False).agg(parameters=("parameters", "first"),
                cv_mae=("mae", "mean"), fold_mae_sd=("mae", "std"),
                worst_fold_mae=("mae", "max")).reset_index()
    eligible = summary[summary.cv_mae <= summary.cv_mae.min() + config["simplicity_tolerance_mae"]]
    selected = eligible.sort_values(["parameters", "cv_mae"]).iloc[0].model
    yy, xx = np.indices(image.shape)
    folds = spatial_fold(xx, yy, config)
    oof = np.empty_like(image, dtype=float)
    for fold in range(config["folds"]):
        mask = folds == fold
        oof[mask] = predict(selected, parameters[(selected, fold)], xx[mask], yy[mask], image.shape)
    p_all = fit(selected, samples.x.to_numpy(), samples.y.to_numpy(), samples.gray.to_numpy(), image.shape)
    return samples, scores, summary, selected, p_all, oof


def extract_profiles(image, config):
    """Axis-aligned raw samples across zero/nonzero edges; never interpolate.

    Selected orientation approximates the normal using the binary silhouette.
    Narrow/crossed strokes are excluded from profile plots, but the all-boundary
    audit below still checks their pixels. Selection cannot establish blur absence.
    """
    zero = image == 0
    smooth = ndi.gaussian_filter(zero.astype(float), .8)
    gx, gy = ndi.sobel(smooth, axis=1), ndi.sobel(smooth, axis=0)
    radius = config["profile_half_width"]
    offsets = np.arange(-radius, radius + 2)
    rows, profiles, xs, ys, occupied = [], [], [], [], set()
    for axis in [1, 0]:
        difference = np.diff(zero.astype(int), axis=axis)
        for y, x in zip(*np.where(difference != 0)):
            normal, tangent = (gx[y, x], gy[y, x]) if axis == 1 else (gy[y, x], gx[y, x])
            if abs(normal) < 2 * abs(tangent):
                continue
            xx = x + offsets if axis == 1 else np.full_like(offsets, x)
            yy = y + offsets if axis == 0 else np.full_like(offsets, y)
            if xx.min() < 0 or yy.min() < 0 or xx.max() >= image.shape[1] or yy.max() >= image.shape[0]:
                continue
            values = image[yy, xx]
            if not zero[y, x]:
                xx, yy, values = xx[::-1], yy[::-1], values[::-1]
            if not (np.all(values[:radius+1] == 0) and np.all(values[radius+1:] > 0)):
                continue
            # Keep profiles entirely within one spatial validation block.
            if len(np.unique(xx // config["block_size"])) > 1 or len(np.unique(yy // config["block_size"])) > 1:
                continue
            group = (y // config["profile_spacing"], x // config["profile_spacing"])
            if group in occupied:
                continue
            occupied.add(group)
            rows.append({"profile_id": len(rows), "x": x, "y": y, "axis": axis,
                         "fold": int(spatial_fold(x, y, config))})
            profiles.append(values); xs.append(xx); ys.append(yy)
    if not rows:
        raise ValueError("No eligible profiles; inspect input rather than fabricating curves")
    return pd.DataFrame(rows), np.asarray(profiles), np.asarray(xs), np.asarray(ys)


def audit_edges(image, field, table, values, xs, ys, config):
    ratio = image / np.maximum(field, 1e-9)
    boundary = ndi.binary_dilation(image == 0) & (image > 0)
    low, high = config["intermediate_ratio"]
    profile_ratio = values / np.maximum(field[ys, xs], 1e-9)
    counts = np.sum((profile_ratio > low) & (profile_ratio < high), axis=1)
    table = table.copy()
    table["paper_gray"] = np.median(field[ys[:, -3:], xs[:, -3:]], axis=1)
    table["intermediate_pixels"] = counts
    table["brightness_group"] = pd.cut(table.paper_gray, [0, 100, 180, 256], labels=["dark", "middle", "bright"])
    table["field_prediction_mae"] = np.mean(abs(values - np.where(values > 0, field[ys, xs], 0)), axis=1)
    informative = int(np.sum(counts >= 2))
    stats = {"positive_boundary_pixels": int(boundary.sum()),
             "intermediate_boundary_pixels": int(np.sum(boundary & (ratio > low) & (ratio < high))),
             "profiles": len(table), "informative_profiles": informative,
             "edge_model_gate_passed": informative >= config["minimum_informative_profiles"],
             "boundary_ratio_min": float(ratio[boundary].min()),
             "boundary_ratio_max": float(ratio[boundary].max())}
    return table, profile_ratio, boundary, stats


def equivalent_predictions(field, silhouette):
    """Construct observationally equivalent mechanisms for a binary latent image.

    This CONDITIONS ON observed geometry; it does not recover true ink shapes.
    """
    background = np.clip(field, 0, 255)
    latent = 255 * np.asarray(silhouette, dtype=float)
    multiplicative = latent * (background / 255)
    additive_clipped = np.clip(latent + background - 255, 0, 255)
    return multiplicative, additive_clipped
