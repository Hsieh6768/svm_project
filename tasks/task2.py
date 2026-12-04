"""Task 2：定义数字对照关系，调用公共训练与测试模块。"""
from itertools import product
from data import load_dataset
from train import run_comparisons, search_parameters, freeze_selection, refit_final_models, validation_candidate, validate_soft_vote
from test import evaluate_test
from utils import save_table
from visualize import write_evaluation


def validate(cfg, data):
    X, _ = data.train
    # 固定条件对照使用同一个数值 gamma，避免标准化/PCA 时自动改变核参数。
    g = float(1 / (X.shape[1] * X.var()))
    baseline = {"kernel": "linear", "C": 1}
    rbf = {"kernel": "rbf", "C": 1, "gamma": g}
    experiments = {"D0": baseline, "D1": rbf,
                   "D2": {**rbf, "standardize": True},
                   "D3": {**rbf, "standardize": True, "pca": .95}}
    settings = {"dataset": cfg.dataset, "hog": cfg.hog}
    ablation_rows = run_comparisons(experiments, settings, data.train, data.validation)
    save_table(cfg.output / "ablation_validation.csv", ablation_rows)

    # 搜索与单变量对照分开：不能把搜索后的总提升归因于其中某个因素。
    candidates = [baseline]
    candidates += [{"kernel": "linear", "C": c} for c in cfg.c_values if c != 1]
    candidates += [{"kernel": "rbf", "C": c, "gamma": gamma,
                    "standardize": True, "pca": pca}
                   for c, gamma, pca in product(cfg.c_values, cfg.gamma_values, cfg.pca_values)]
    search_rows, winner = search_parameters(candidates, settings, data.train, data.validation,
                                     cfg.selection_metric)
    save_table(cfg.output / "search_validation.csv", search_rows)

    # 将 D1 纳入最终模型候选，按验证集 Macro-F1 选优
    final_candidates = candidates + [rbf]
    final_rows = search_rows + [{**ablation_rows[1], "model": "D1"}]
    final_winner = max(range(len(final_rows)), key=lambda i: final_rows[i][cfg.selection_metric])
    freeze_selection(cfg, data, final_candidates, final_rows, final_winner, {"baseline": baseline})
    # freeze_selection(cfg, data, candidates, search_rows, winner, {"baseline": baseline})
    for name, params in [("D1", rbf), ("search_winner", candidates[winner])]:
        _, prediction, _ = validation_candidate(
            params, settings, data.train, data.validation, name
        )
        write_evaluation(
            cfg.output, f"{name}_validation",
            prediction, *data.validation, data.names, cfg.error_count
        )

    # 自主策略：比较 D1、winner 在加入投影特征前后的性能
    projection_bases = [
        ("D1", rbf, ablation_rows[1]),
        ("winner", candidates[winner], search_rows[winner])
    ]
    projection_rows = []
    for base_name, base_params, base_row in projection_bases:
        # P0：原始模型，无投影特征
        projection_rows.append({
            **base_row,
            "model": f"{base_name}_P0",
            "base_model": base_name,
            "projection_weight": 0.0
        })
        # P1～P4：不同投影权重
        for i, weight in enumerate((0.25, 0.5, 1.0, 2.0), start=1):
            name = f"{base_name}_P{i}"
            params = {
                **base_params,
                "feature": "projection",
                "projection_weight": weight
            }
            _, prediction, row = validation_candidate(
                params, settings,
                data.train, data.validation, name
            )
            projection_rows.append({
                **row,
                "base_model": base_name,
                "projection_weight": weight
            })
            write_evaluation(
                cfg.output, f"{name}_validation",
                prediction, *data.validation, data.names, cfg.error_count
            )
    save_table(cfg.output / "projection_validation.csv", projection_rows)

    # 扩展实验：两个 SVM 的概率融合
    validate_soft_vote(
        cfg, data, settings,
        d1_params=rbf,
        search_winner_params=candidates[winner],
        weight_d1=0.5
    )


def run(cfg, stage):
    data = load_dataset(cfg)
    if stage == "validate":
        validate(cfg, data)
    elif stage == "refit":
        refit_final_models(cfg, data)
    else:
        evaluate_test(cfg, data)
