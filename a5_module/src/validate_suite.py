"""静态验证正式实验表中的每个组合都有数据、方法和启动脚本路由。"""

from __future__ import annotations

from pathlib import Path

from common import MODULE_ROOT, dataset_spec, load_yaml


PYTHON_METHODS = {
    "direct", "reflexion", "best_of_n", "self_consistency", "tree_of_thoughts",
    "adaptive", "star_cg_v1", "star_cg_v2", "star_cg_v21",
}
ANSWER_METHODS = PYTHON_METHODS
JAVA_METHODS = PYTHON_METHODS
TASK_METHODS = {
    "python_code_generation": PYTHON_METHODS,
    "answer_reasoning": ANSWER_METHODS,
    "java_code_generation": JAVA_METHODS,
}


def main() -> None:
    """遍历实验清单并拒绝缺失 launcher、数据文件或不支持的方法组合。"""
    manifest = load_yaml(MODULE_ROOT / "configs/experiment_manifest.yaml")
    checked = 0
    for table_id, table in manifest["tables"].items():
        launcher = Path(table["launcher"])
        if not (MODULE_ROOT.parent / launcher).exists():
            raise FileNotFoundError(f"{table_id}: missing launcher {launcher}")
        # 消融由 STAR-CG v2 内部 mode 处理，不经过通用“任务类型 -> 方法”路由。
        if table_id == "simpo_v2_ablation":
            count = len(table["models"]) * len(table["datasets"]) * len(table["methods"])
            checked += count
            print(f"OK {table_id}: {count} combinations")
            continue
        count = 0
        for dataset in table["datasets"]:
            spec = dataset_spec(dataset, MODULE_ROOT / "configs/datasets.yaml")
            if not spec["resolved_path"].exists():
                raise FileNotFoundError(f"{table_id}: missing dataset {spec['resolved_path']}")
            supported = TASK_METHODS[spec["task_type"]]
            missing = set(table["methods"]) - supported
            if missing:
                raise ValueError(f"{table_id}/{dataset}: unsupported methods {sorted(missing)}")
            count += len(table["models"]) * len(table["methods"])
        checked += count
        print(f"OK {table_id}: {count} combinations")
    print(f"Formal suite coverage OK: {checked} table combinations have executable routes.")


if __name__ == "__main__":
    main()
