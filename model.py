"""由配置构建完整 Pipeline；不读取数据文件、不执行训练。"""
import numpy as np
from math import factorial
from itertools import permutations
from numpy.lib.stride_tricks import sliding_window_view
from skimage.feature import hog, local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.svm import SVC


def normalize(X):
    return X.astype(np.float32) / 255


def pixels(X):
    return X.reshape(len(X), -1)


def digits_projection(X, weight=1.0):
    # 将 64 维原始像素与 16 维行列投影组合。
    images = np.asarray(X).reshape(-1, 8, 8)
    horizontal = images.mean(axis=2)
    vertical = images.mean(axis=1)
    return np.hstack((images.reshape(-1, 64), weight * horizontal, weight * vertical))


def hog_features(X, orientations=9, pixels_per_cell=(4, 4),
                 cells_per_block=(2, 2), block_norm="L2-Hys"):
    return np.asarray([hog(im, orientations=orientations, pixels_per_cell=tuple(pixels_per_cell),
        cells_per_block=tuple(cells_per_block), block_norm=block_norm) for im in X])


def fashion_projection(X):
    horizontal = X.mean(axis=2)
    vertical = X.mean(axis=1)
    return np.hstack((horizontal, vertical))


def fashion_contour_projection(X, threshold=0.1):
    mask = X > threshold
    # 灰度投影
    projection = fashion_projection(X)
    # 前景投影
    row_occupancy = mask.mean(axis=2)
    col_occupancy = mask.mean(axis=1)
    # 轮廓宽度与高度
    row_width = np.zeros((len(X), 28))
    col_height = np.zeros((len(X), 28))
    for i, img in enumerate(mask):
        for j in range(28):
            row = np.flatnonzero(img[j, :])
            col = np.flatnonzero(img[:, j])
            if row.size > 0:
                row_width[i, j] = row[-1] - row[0] + 1
            if col.size > 0:
                col_height[i, j] = col[-1] - col[0] + 1
    return np.hstack((projection, row_occupancy, col_occupancy, row_width / 28, col_height / 28))


def fashion_region_statistics(X, threshold=0.1):
    mask = X > threshold
    # 计算垂直和水平方向梯度
    gy, gx = np.gradient(X, axis=(1, 2))
    magnitude = np.sqrt(gx**2 + gy**2)
    parts = []
    for i in range(0, 28, 7):
        for j in range(0, 28, 7):
            region = X[:, i:i+7, j:j+7]
            region_grad = magnitude[:, i:i+7, j:j+7]
            region_mask = mask[:, i:i+7, j:j+7]
            parts.extend((region.mean(axis=(1, 2)), region.std(axis=(1, 2)),
                          region_grad.mean(axis=(1, 2)), region_mask.mean(axis=(1, 2))))
    return np.column_stack(parts)


def fashion_lbp(X, regional=False, P=8, R=1):
    images = np.rint(np.clip(X, 0, 1) * 255).astype(np.uint8)
    features = []
    for img in images:
        lbp = local_binary_pattern(img, P=P, R=R, method="uniform").astype(np.int32)
        if regional:
            regions = [lbp[i:i+7, j:j+7]
                       for i in range(0, 28, 7)
                       for j in range(0, 28, 7)]
        else:
            regions = [lbp]
        parts = [np.bincount(region.ravel(), minlength=P+2) / region.size
                 for region in regions]
        features.append(np.concatenate(parts))
    return np.asarray(features, dtype=np.float32)


def adjacent_correlation(A):
    a = A[:, :-1, :]
    b = A[:, 1:, :]
    a = a - a.mean(axis=2, keepdims=True)
    b = b - b.mean(axis=2, keepdims=True)
    numerator = (a * b).sum(axis=2)
    denominator = np.sqrt((a**2).sum(axis=2) * (b**2).sum(axis=2))
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-8)


def fashion_correlation(X):
    row_corr = adjacent_correlation(X)
    col_corr = adjacent_correlation(X.transpose(0, 2, 1))
    return np.hstack((row_corr, col_corr))


def fashion_symmetry(X):
    left = X[:, :, :14]
    right = X[:, :, 14:][:, :, ::-1]
    difference = np.abs(left - right)
    return difference.mean(axis=2)


def permutation_entropy(x, m=3, tau=1):
    if m < 2 or tau < 1:
        raise ValueError("m 必须 >= 2，tau 必须 >= 1")
    x = np.asarray(x)
    window_size = (m - 1) * tau + 1
    if x.shape[-1] < window_size:
        return np.zeros(x.shape[:-1])
    windows = sliding_window_view(x, window_size, axis=-1)[..., ::tau]
    patterns = np.argsort(windows, axis=-1, kind="stable")
    H = np.zeros(x.shape[:-1], dtype=np.float64)
    for pattern in permutations(range(m)):
        p = np.all(patterns == pattern, axis=-1).mean(axis=-1)
        log_p = np.log2(
            p,
            out=np.zeros_like(p),
            where=p > 0
        )
        H -= p * log_p
    return H / np.log2(factorial(m))


def fashion_permutation_entropy(X, batch_size=128):
    parts = []
    for start in range(0, len(X), batch_size):
        images = X[start:start+batch_size]
        # 1. 行排列熵：28 维
        rows = np.sqrt(permutation_entropy(images) * permutation_entropy(images[..., ::-1]))
        # 2. 列排列熵：28 维
        cols = images.transpose(0, 2, 1)
        cols = np.sqrt(permutation_entropy(cols) * permutation_entropy(cols[..., ::-1]))
        # 3. 对角线和反对角线排列熵：42 维
        diagonals = []
        for A in (images, images[:, :, ::-1]):
            for k in range(-10, 11):
                d = np.diagonal(A, offset=k, axis1=1, axis2=2)
                pe = (permutation_entropy(d) + permutation_entropy(d[..., ::-1])) / 2
                diagonals.append(pe)
        # 4. 局部滑窗排列熵：169 维
        patches = sliding_window_view(images, (4, 4), axis=(1, 2))[:, ::2, ::2]
        patches = patches.reshape(len(images), 169, 16)
        patch_pe = permutation_entropy(patches)

        # 拼接全部 267 维排列熵特征
        parts.append(np.column_stack((rows, cols, *diagonals, patch_pe)))
    return np.concatenate(parts, axis=0)


def fashion_features(X, feature, hog_settings, coarse_pixels_per_cell=(7, 7),
                     extra_feature=None, lbp_settings=None):

    parts = []
    if feature in ("pixels", "pixels_hog", "pixels_hog_multiscale"):
        parts.append(pixels(X))
    if feature in ("hog", "hog_multiscale", "pixels_hog", "pixels_hog_multiscale"):
        parts.append(hog_features(X, **hog_settings))
    if feature in ("hog_coarse", "hog_multiscale", "pixels_hog_multiscale"):
        coarse_settings = {**hog_settings, "pixels_per_cell": coarse_pixels_per_cell}
        parts.append(hog_features(X, **coarse_settings))
    if not parts:
        raise ValueError(f"未知特征：{feature}")

    if lbp_settings is None:
        lbp_settings = {}
    if extra_feature is None:
        extra_feature = []
    elif isinstance(extra_feature, str):
        extra_feature = [extra_feature]
    for extra in extra_feature:
        if extra == "projection":
            parts.append(fashion_projection(X))
        elif extra == "contour_projection":
            parts.append(fashion_contour_projection(X))
        elif extra == "region_statistics":
            parts.append(fashion_region_statistics(X))
        elif extra == "lbp_global":
            parts.append(fashion_lbp(X, **lbp_settings))
        elif extra == "lbp_regional":
            parts.append(fashion_lbp(X, regional=True, **lbp_settings))
        elif extra == "correlation":
            parts.append(fashion_correlation(X))
        elif extra == "symmetry":
            parts.append(fashion_symmetry(X))
        elif extra == "permutation_entropy":
            parts.append(fashion_permutation_entropy(X))
        else:
            raise ValueError(f"未知扩展特征：{extra}")
    return np.hstack(parts)


def build_pipeline(parameters, settings):
    steps = []
    if settings["dataset"] == "fashion":
        steps.append(FunctionTransformer(normalize))
        steps.append(FunctionTransformer(
            fashion_features,
            kw_args={
                "feature": parameters["feature"],
                # "hog_settings": settings["hog"],
                "hog_settings": {**settings["hog"], **parameters.get("hog_settings", {})},
                "coarse_pixels_per_cell": parameters.get("coarse_pixels_per_cell", (7, 7)),
                "extra_feature": parameters.get("extra_feature"),
                "lbp_settings": parameters.get("lbp_settings")
            }
        ))
    """if settings["dataset"] == "fashion":
        steps.append(FunctionTransformer(normalize))
        feature = parameters["feature"]
        if feature == "pixels":
            steps.append(FunctionTransformer(pixels))
        elif feature == "hog":
            steps.append(FunctionTransformer(hog_features, kw_args=settings["hog"]))
        elif feature in ("hog_coarse", "hog_multiscale", "pixels_hog", "pixels_hog_multiscale"):
            steps.append(FunctionTransformer(
                fashion_features,
                kw_args={
                    "feature": feature,
                    "hog_settings": settings["hog"],
                    "coarse_pixels_per_cell": parameters.get("coarse_pixels_per_cell", (7, 7)),
                    "extra_feature": parameters.get("extra_feature")
                }
            ))
        else:
            raise ValueError(f"未知特征：{feature}")"""
    if parameters.get("standardize", False):
        steps.append(StandardScaler())
    if settings["dataset"] == "digits" and parameters.get("feature") == "projection":
        steps.append(FunctionTransformer(
            digits_projection,
            kw_args={
                "weight": parameters.get("projection_weight", 1.0)
            }
        ))
    if parameters.get("pca") is not None:
        steps.append(PCA(n_components=parameters["pca"], svd_solver="full"))
    steps.append(SVC(kernel=parameters["kernel"], C=parameters["C"],
                     gamma=parameters.get("gamma", "scale")))
    return make_pipeline(*steps)
