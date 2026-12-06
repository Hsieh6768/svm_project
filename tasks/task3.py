"""Task 3：像素与 HOG 对照、候选选参和服装错误分析。"""
from itertools import product
from config import FASHION_EXTENDED_C, FASHION_EXTENDED_GAMMA
from data import load_dataset
from train import freeze_selection, refit_final_models, search_parameters_with_prediction, run_comparisons_with_prediction
from test import evaluate_test
from utils import save_table
from visualize import data_summary, write_evaluation


EXTENDED_FEATURES = ["pixels", "hog", "hog_coarse", "hog_multiscale", "pixels_hog", "pixels_hog_multiscale"]
COARSE_FEATURES = {"hog_coarse", "hog_multiscale", "pixels_hog_multiscale"}
EXTENDED_PCA = [None, .95]


def validate(cfg, data):
    baseline = {"feature": "pixels", "kernel": "linear", "C": 1}
    hog_baseline = {**baseline, "feature": "hog"}
    # 前两行固定 C=1，体现只改变特征的公平对照。
    candidates = [baseline, hog_baseline]
    candidates += [{"feature": f, "kernel": "linear", "C": c}
                   for f, c in product(["pixels", "hog"], [c for c in cfg.c_values if c != 1])]
    if cfg.extended:
        for f, c, gamma, pca in product(EXTENDED_FEATURES, FASHION_EXTENDED_C,
                FASHION_EXTENDED_GAMMA,EXTENDED_PCA):
            candidate = {"feature": f, "kernel": "rbf", "C": c,
                "gamma": gamma, "standardize": True, "pca": pca}
            if f in COARSE_FEATURES:
                candidate["coarse_pixels_per_cell"] = [7, 7]
            candidates.append(candidate)
    prediction, rows, winner = search_parameters_with_prediction(candidates, {"dataset": cfg.dataset, "hog": cfg.hog},
                                     data.train, data.validation, cfg.selection_metric)
    write_evaluation(cfg.output, "selected_validation", prediction, *data.validation, data.names, cfg.error_count)
    save_table(cfg.output / "feature_comparison.csv", rows[:2])
    save_table(cfg.output / "search_validation.csv", rows)
    freeze_selection(cfg, data, candidates, rows, winner,
                     {"baseline": baseline, "hog_reference": hog_baseline})


def validate_handcrafted(cfg, data):
    base = {"kernel": "rbf", "C": 10, "gamma": "scale", "standardize": True, "pca": None}
    fusion = {**base, "feature": "pixels_hog_multiscale", "coarse_pixels_per_cell": [7, 7]}
    paper = {**base, "feature": "hog", "gamma": 0.001, "hog_settings": {"cells_per_block": [1, 1]}, "lbp_settings": {"P": 16, "R": 2}}
    experiments = {"F0": fusion,
                   "F1": {**fusion, "extra_feature": "projection"},
                   "F2": {**fusion, "extra_feature": "contour_projection"},
                   "F3": {**fusion, "extra_feature": "region_statistics"},
                   "F4": {**base, "feature": "pixels", "extra_feature": "contour_projection"},
                   "F5": {**base, "feature": "pixels", "extra_feature": "region_statistics"},
                   "F6": {**base, "feature": "hog", "extra_feature": "contour_projection"},
                   "F7": {**base, "feature": "hog", "extra_feature": "region_statistics"},
                   "F8": {**fusion, "extra_feature": "lbp_global"},
                   "F9": {**fusion, "extra_feature": "lbp_regional"},
                   "F10": {**fusion, "extra_feature": "correlation"},
                   "F11": {**fusion, "extra_feature": "symmetry"},
                   "F12": {**fusion, "extra_feature": ["lbp_regional", "region_statistics"]},
                   "F13": {**fusion, "extra_feature": ["lbp_regional", "correlation"]},
                   "F14": {**fusion, "extra_feature": ["region_statistics", "correlation"]},
                   "F15": {**fusion, "extra_feature": ["lbp_regional", "region_statistics", "correlation"]},
                   "R0": {**paper, "extra_feature": ["lbp_global", "correlation"]},
                   "R1": {**paper, "extra_feature": ["lbp_global", "correlation", "permutation_entropy"]},
                   "R2": {**paper, "extra_feature": ["lbp_global", "correlation", "permutation_entropy"], "gamma": "scale"},
                   "R3": {**fusion, "extra_feature": "permutation_entropy"},
                   "R4": {**fusion, "extra_feature": ["lbp_regional", "permutation_entropy"]}
                   }
    settings = {"dataset": cfg.dataset, "hog": cfg.hog}
    predictions, rows = run_comparisons_with_prediction(experiments, settings, data.train, data.validation)
    save_table(cfg.output / "handcrafted_validation.csv", rows)
    for name, prediction in predictions.items():
        write_evaluation(cfg.output, f"{name}_validation", prediction, *data.validation,
                         data.names, cfg.error_count)
    winner = max(range(len(rows)), key=lambda i: rows[i][cfg.selection_metric])
    baseline = {"feature": "pixels", "kernel": "linear", "C": 1}
    hog_baseline = {**baseline, "feature": "hog"}
    freeze_selection(cfg, data, list(experiments.values()), rows, winner,
                     {"baseline": baseline, "hog_reference": hog_baseline})


def run(cfg, stage):
    data = load_dataset(cfg)
    if stage == "validate":
        data_summary(cfg.output, [data.train, data.validation, data.test], data.names)
        if cfg.handcrafted:
            validate_handcrafted(cfg, data)
        else:
            validate(cfg, data)
    elif stage == "refit":
        refit_final_models(cfg, data)
    else:
        evaluate_test(cfg, data)
