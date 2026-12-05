"""由配置构建完整 Pipeline；不读取数据文件、不执行训练。"""
import numpy as np
from skimage.feature import hog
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

    return np.hstack((
        images.reshape(-1, 64),
        weight * horizontal,
        weight * vertical
    ))


def hog_features(X, orientations=9, pixels_per_cell=(4, 4),
                 cells_per_block=(2, 2), block_norm="L2-Hys"):
    return np.asarray([hog(im, orientations=orientations, pixels_per_cell=tuple(pixels_per_cell),
        cells_per_block=tuple(cells_per_block), block_norm=block_norm) for im in X])


def fashion_features(X, feature, hog_settings, coarse_pixels_per_cell=(7, 7)):
    parts = []
    if feature in ("pixels_hog", "pixels_hog_multiscale"):
        parts.append(pixels(X))
    if feature in ("hog_multiscale", "pixels_hog", "pixels_hog_multiscale"):
        parts.append(hog_features(X, **hog_settings))
    if feature in ("hog_coarse", "hog_multiscale", "pixels_hog_multiscale"):
        coarse_settings = {**hog_settings, "pixels_per_cell": coarse_pixels_per_cell}
        parts.append(hog_features(X, **coarse_settings))
    if not parts:
        raise ValueError(f"未知特征：{feature}")
    return np.hstack(parts)


def build_pipeline(parameters, settings):
    steps = []
    if settings["dataset"] == "fashion":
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
                    "coarse_pixels_per_cell": parameters.get("coarse_pixels_per_cell", (7, 7))
                }
            ))
        else:
            raise ValueError(f"未知特征：{feature}")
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
