import json
import numpy as np
import pandas as pd
from pathlib import Path

PATH = "judge_res/ChemLLM/judge_res_new.json"   # 改成你的文件路径


# ========= 1) 读取并整理 =========

def load_rows(path):
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    bad_rows = []

    for fam in data:
        family_id = fam.get("id")
        chemical_difficulty = fam.get("chemical_difficulty", "Unknown")

        for item in fam.get("task_family", []):
            level = item.get("level")
            judge_result = item.get("judge_result", {}) or {}
            scores = judge_result.get("scores", {}) or {}

            if not scores:
                bad_rows.append({
                    "family_id": family_id,
                    "chemical_difficulty": chemical_difficulty,
                    "level": level,
                    "reason": "missing_scores"
                })
                rows.append({
                    "family_id": family_id,
                    "chemical_difficulty": chemical_difficulty,
                    "level": level,
                    "AC": np.nan,
                    "CC": np.nan,
                    "IF": np.nan,
                    "CoreCC": np.nan,
                    "fc": np.nan,
                    "sc": np.nan,
                    "pc": np.nan,
                    "nc": np.nan,
                    "lc": np.nan,
                })
                continue

            fg = scores.get("fine_grained_constraints", {}) or {}

            rows.append({
                "family_id": family_id,
                "chemical_difficulty": chemical_difficulty,
                "level": level,
                "AC": scores.get("absolutely_correct", np.nan),
                "CC": scores.get("chemically_correct", np.nan),
                "IF": scores.get("instruction_followed", np.nan),
                "CoreCC": scores.get("core_chemically_correct", np.nan),
                "fc": fg.get("format_constraint", np.nan),
                "sc": fg.get("symbol_constraint", np.nan),
                "pc": fg.get("positive_content_constraint", np.nan),
                "nc": fg.get("negative_content_constraint", np.nan),
                "lc": fg.get("logic_constraint", np.nan),
            })

    df = pd.DataFrame(rows)
    bad_df = pd.DataFrame(bad_rows)
    return df, bad_df


# ========= 2) 给 family 打“平衡子集”标记 =========

def annotate_family_flags(df):
    df = df.copy()

    required_levels = {0, 1, 2, 3}

    fam_has_all4 = df.groupby("family_id")["level"].apply(
        lambda s: set(pd.Series(s).dropna().astype(int).tolist()) == required_levels
    )

    def metric_complete_flag(g, metric):
        levels_ok = set(pd.Series(g["level"]).dropna().astype(int).tolist()) == required_levels
        if not levels_ok:
            return False
        return bool(g[metric].notna().all())

    def core_answered_all4_flag(g):
        levels_ok = set(pd.Series(g["level"]).dropna().astype(int).tolist()) == required_levels
        if not levels_ok:
            return False
        # CoreCC >= 0 表示核心问题被回答；-1 表示未回答
        return bool(((g["CoreCC"].notna()) & (g["CoreCC"] >= 0)).all())

    family_complete_AC = df.groupby("family_id").apply(lambda g: metric_complete_flag(g, "AC"))
    family_complete_CC = df.groupby("family_id").apply(lambda g: metric_complete_flag(g, "CC"))
    family_complete_IF = df.groupby("family_id").apply(lambda g: metric_complete_flag(g, "IF"))
    family_complete_CoreCC_answered = df.groupby("family_id").apply(core_answered_all4_flag)

    family_complete_all_scores = df.groupby("family_id").apply(
        lambda g: (
            set(pd.Series(g["level"]).dropna().astype(int).tolist()) == required_levels
            and g[["AC", "CC", "IF", "CoreCC"]].notna().all().all()
        )
    )

    df["family_has_all4_levels"] = df["family_id"].map(fam_has_all4).fillna(False)
    df["family_complete_AC_all_levels"] = df["family_id"].map(family_complete_AC).fillna(False)
    df["family_complete_CC_all_levels"] = df["family_id"].map(family_complete_CC).fillna(False)
    df["family_complete_IF_all_levels"] = df["family_id"].map(family_complete_IF).fillna(False)
    df["family_complete_CoreCC_answered_all_levels"] = df["family_id"].map(
        family_complete_CoreCC_answered
    ).fillna(False)
    df["family_complete_all_scores_all_levels"] = df["family_id"].map(
        family_complete_all_scores
    ).fillna(False)

    return df


# ========= 3) 一些通用统计函数 =========

def mean_ignore_nan(s):
    s = pd.Series(s).dropna()
    # 对 CoreCC，-1 表示未回答，不纳入该“均值”
    s = s[s >= 0]
    return np.nan if len(s) == 0 else float(s.mean())

def strict_rate(s, target=1.0):
    s = pd.Series(s).dropna()
    return np.nan if len(s) == 0 else float((s == target).mean())

def answered_rate_corecc(s):
    # CoreCC = -1 表示核心问题未回答
    s = pd.Series(s).dropna()
    return np.nan if len(s) == 0 else float((s != -1.0).mean())

def answered_only_corecc_mean(s):
    # 只在核心问题“有回答”的样本上看 CoreCC 均值
    s = pd.Series(s).dropna()
    s = s[s != -1.0]
    return np.nan if len(s) == 0 else float(s.mean())

def n_unique_families(sub):
    return int(sub["family_id"].nunique())

def balanced_mean(sub, metric, flag_col):
    return mean_ignore_nan(sub.loc[sub[flag_col], metric])

def balanced_strict_rate(sub, metric, flag_col, target=1.0):
    return strict_rate(sub.loc[sub[flag_col], metric], target=target)

def balanced_family_n(sub, flag_col):
    return int(sub.loc[sub[flag_col], "family_id"].nunique())

def applicable_constraint_mean(s):
    """
    用于 fine-grained constraints:
    1 = satisfied
    0 = not satisfied
    -1 = not applicable, should be excluded
    """
    s = pd.Series(s).dropna()
    s = s[s != -1]
    return np.nan if len(s) == 0 else float(s.mean())


def applicable_constraint_n(s):
    """
    统计该约束实际适用的样本数。
    fine-grained constraint = -1 表示不适用，不计入分母。
    """
    s = pd.Series(s).dropna()
    return int((s != -1).sum())


# ========= 4) 各 level 总表 =========

def summarize_by_level(df):
    rows = []

    for level in sorted(df["level"].dropna().unique()):
        sub = df[df["level"] == level].copy()

        row = {
            "level": level,
            "n_total": len(sub),
            "n_family": n_unique_families(sub),

            "n_valid_AC": int(sub["AC"].notna().sum()),
            "n_valid_CC": int(sub["CC"].notna().sum()),
            "n_valid_IF": int(sub["IF"].notna().sum()),
            "n_valid_CoreCC": int(sub["CoreCC"].notna().sum()),

            "AC": mean_ignore_nan(sub["AC"]),
            "CC": mean_ignore_nan(sub["CC"]),
            "IF": mean_ignore_nan(sub["IF"]),
            "strict_CC": strict_rate(sub["CC"]),
            "strict_IF": strict_rate(sub["IF"]),

            "CoreCC": mean_ignore_nan(sub["CoreCC"]),
            "strict_CoreCC": strict_rate(sub["CoreCC"]),

            "CoreCC_answered_rate": answered_rate_corecc(sub["CoreCC"]),
            "CoreCC_answered_only_mean": answered_only_corecc_mean(sub["CoreCC"]),

            # 新增：family-balanced CoreCC
            "n_family_balanced_CoreCC": balanced_family_n(
                sub, "family_complete_CoreCC_answered_all_levels"
            ),
            "CoreCC_balanced_all4": balanced_mean(
                sub, "CoreCC", "family_complete_CoreCC_answered_all_levels"
            ),
            "strict_CoreCC_balanced_all4": balanced_strict_rate(
                sub, "CoreCC", "family_complete_CoreCC_answered_all_levels"
            ),

            # 新增：family-balanced AC / CC / IF
            "n_family_balanced_AC": balanced_family_n(sub, "family_complete_AC_all_levels"),
            "AC_balanced_all4": balanced_mean(sub, "AC", "family_complete_AC_all_levels"),

            "n_family_balanced_CC": balanced_family_n(sub, "family_complete_CC_all_levels"),
            "CC_balanced_all4": balanced_mean(sub, "CC", "family_complete_CC_all_levels"),
            "strict_CC_balanced_all4": balanced_strict_rate(
                sub, "CC", "family_complete_CC_all_levels"
            ),

            "n_family_balanced_IF": balanced_family_n(sub, "family_complete_IF_all_levels"),
            "IF_balanced_all4": balanced_mean(sub, "IF", "family_complete_IF_all_levels"),
            "strict_IF_balanced_all4": balanced_strict_rate(
                sub, "IF", "family_complete_IF_all_levels"
            ),
        }

        rows.append(row)

    out = pd.DataFrame(rows).set_index("level").round(4)
    return out


# ========= 5) 指定 level 的细粒度约束均值 =========

def summarize_constraints(df):
    spec = {
        1: ["fc", "sc"],
        2: ["fc", "sc", "pc", "nc"],
        3: ["fc", "sc", "pc", "nc", "lc"],
    }

    frames = []
    for level, cols in spec.items():
        sub = df[df["level"] == level]
        row = {
            "level": level,
            "n_rows": len(sub),
        }
        for c in cols:
            row[c] = mean_ignore_nan(sub[c])
        frames.append(row)

    out = pd.DataFrame(frames).set_index("level").round(4)
    return out


# ========= 6) difficulty × level 分层表 =========

def summarize_by_difficulty_and_level(df):
    rows = []

    grouped = df.groupby(["chemical_difficulty", "level"], dropna=False)
    for (difficulty, level), sub in grouped:
        row = {
            "chemical_difficulty": difficulty,
            "level": level,
            "n_total": len(sub),
            "n_family": n_unique_families(sub),

            "AC": mean_ignore_nan(sub["AC"]),
            "CC": mean_ignore_nan(sub["CC"]),
            "IF": mean_ignore_nan(sub["IF"]),
            "strict_CC": strict_rate(sub["CC"]),
            "strict_IF": strict_rate(sub["IF"]),

            "CoreCC": mean_ignore_nan(sub["CoreCC"]),
            "strict_CoreCC": strict_rate(sub["CoreCC"]),
            "CoreCC_answered_rate": answered_rate_corecc(sub["CoreCC"]),
            "CoreCC_answered_only_mean": answered_only_corecc_mean(sub["CoreCC"]),

            # 新增 balanced CoreCC
            "n_family_balanced_CoreCC": balanced_family_n(
                sub, "family_complete_CoreCC_answered_all_levels"
            ),
            "CoreCC_balanced_all4": balanced_mean(
                sub, "CoreCC", "family_complete_CoreCC_answered_all_levels"
            ),
            "strict_CoreCC_balanced_all4": balanced_strict_rate(
                sub, "CoreCC", "family_complete_CoreCC_answered_all_levels"
            ),
        }
        rows.append(row)

    out = pd.DataFrame(rows).set_index(["chemical_difficulty", "level"]).round(4)
    return out.sort_index()


# ========= 7) difficulty 总体表（跨所有 level） =========

def summarize_by_difficulty_overall(df):
    rows = []

    for difficulty, sub in df.groupby("chemical_difficulty", dropna=False):
        row = {
            "chemical_difficulty": difficulty,
            "n_total": len(sub),
            "n_family": n_unique_families(sub),

            "AC": mean_ignore_nan(sub["AC"]),
            "CC": mean_ignore_nan(sub["CC"]),
            "IF": mean_ignore_nan(sub["IF"]),
            "strict_CC": strict_rate(sub["CC"]),
            "strict_IF": strict_rate(sub["IF"]),

            "CoreCC": mean_ignore_nan(sub["CoreCC"]),
            "strict_CoreCC": strict_rate(sub["CoreCC"]),
            "CoreCC_answered_rate": answered_rate_corecc(sub["CoreCC"]),
            "CoreCC_answered_only_mean": answered_only_corecc_mean(sub["CoreCC"]),

            # 新增 balanced CoreCC
            "n_family_balanced_CoreCC": int(
                sub.loc[sub["family_complete_CoreCC_answered_all_levels"], "family_id"].nunique()
            ),
            "CoreCC_balanced_all4": balanced_mean(
                sub, "CoreCC", "family_complete_CoreCC_answered_all_levels"
            ),
            "strict_CoreCC_balanced_all4": balanced_strict_rate(
                sub, "CoreCC", "family_complete_CoreCC_answered_all_levels"
            ),
        }
        rows.append(row)

    out = pd.DataFrame(rows).set_index("chemical_difficulty").round(4)
    return out.sort_index()


# ========= 8) difficulty 的 level transition 分析 =========

def transition_by_difficulty(df):
    # 先做 pivot
    piv = df.pivot_table(
        index=["family_id", "chemical_difficulty"],
        columns="level",
        values=["AC", "CC", "IF", "CoreCC"],
        aggfunc="first"
    )
    piv.columns = [f"{metric}{lvl}" for metric, lvl in piv.columns]
    piv = piv.reset_index()

    # 合并 family-level 标记
    fam_flags = df.groupby(["family_id", "chemical_difficulty"], as_index=False).agg({
        "family_complete_AC_all_levels": "first",
        "family_complete_CC_all_levels": "first",
        "family_complete_IF_all_levels": "first",
        "family_complete_CoreCC_answered_all_levels": "first",
    })

    piv = piv.merge(fam_flags, on=["family_id", "chemical_difficulty"], how="left")

    rows = []
    transitions = [(0, 1), (1, 2), (2, 3), (0, 3)]

    for diff, sub in piv.groupby("chemical_difficulty"):
        row = {"chemical_difficulty": diff}

        for metric in ["AC", "CC", "IF", "CoreCC"]:
            if metric == "AC":
                flag_col = "family_complete_AC_all_levels"
            elif metric == "CC":
                flag_col = "family_complete_CC_all_levels"
            elif metric == "IF":
                flag_col = "family_complete_IF_all_levels"
            else:
                flag_col = "family_complete_CoreCC_answered_all_levels"

            row[f"{metric}_balanced_family_n"] = int(sub[flag_col].sum())

            # 1) 原始 pairwise 口径：每个 transition 用该两级都非空的 family
            for a, b in transitions:
                c1 = f"{metric}{a}"
                c2 = f"{metric}{b}"
                pair = sub[[c1, c2]].dropna()
                if metric == "CoreCC":
                    pair = pair[(pair[c1] >= 0) & (pair[c2] >= 0)]
                row[f"{metric}_L{a}_to_L{b}_pair_n"] = len(pair)
                row[f"{metric}_L{a}_to_L{b}_pair_mean"] = (
                    float((pair[c2] - pair[c1]).mean()) if len(pair) > 0 else np.nan
                )

            # 2) 新增 balanced 口径：固定在同一批 all-4 family 上
            bal = sub[sub[flag_col]].copy()
            for a, b in transitions:
                c1 = f"{metric}{a}"
                c2 = f"{metric}{b}"
                row[f"{metric}_L{a}_to_L{b}_balanced_mean"] = (
                    float((bal[c2] - bal[c1]).mean()) if len(bal) > 0 else np.nan
                )

        rows.append(row)

    out = pd.DataFrame(rows).set_index("chemical_difficulty").round(4)
    return out


# ========= 9) difficulty 下的约束均值 =========

def constraint_by_difficulty(df):
    spec = {
        1: ["fc", "sc"],
        2: ["fc", "sc", "pc", "nc"],
        3: ["fc", "sc", "pc", "nc", "lc"],
    }

    rows = []

    for level, cols in spec.items():
        sub = df[df["level"] == level]

        for difficulty, g in sub.groupby("chemical_difficulty", dropna=False):
            row = {
                "chemical_difficulty": difficulty,
                "level": level,
                "n_rows": len(g),
            }

            for c in cols:
                row[c] = applicable_constraint_mean(g[c])
                row[f"{c}_n_applicable"] = applicable_constraint_n(g[c])

            rows.append(row)

    out = pd.DataFrame(rows).round(4)
    return out


# ========= 10) 自动生成简短文字结论 =========

def quick_findings(df, level_summary, difficulty_level_summary, constraint_summary):
    lines = []

    try:
        if_drop = level_summary.loc[1, "IF"] - level_summary.loc[0, "IF"]
        core_drop = level_summary.loc[1, "CoreCC"] - level_summary.loc[0, "CoreCC"]
        core_bal_drop = level_summary.loc[1, "CoreCC_balanced_all4"] - level_summary.loc[0, "CoreCC_balanced_all4"]

        lines.append(
            f"- L0→L1: IF 平均变化 {if_drop:.4f}，CoreCC（answered-only）平均变化 {core_drop:.4f}，"
            f"CoreCC（balanced-all4）平均变化 {core_bal_drop:.4f}。"
        )
    except Exception:
        pass

    try:
        diff_overall = summarize_by_difficulty_overall(df)
        best_core = diff_overall["CoreCC"].idxmax()
        worst_core = diff_overall["CoreCC"].idxmin()
        best_if = diff_overall["IF"].idxmax()
        worst_if = diff_overall["IF"].idxmin()
        lines.append(
            f"- 跨全部 level 看，CoreCC 最高的是 {best_core}，最低的是 {worst_core}；"
            f"IF 最高的是 {best_if}，最低的是 {worst_if}。"
        )
    except Exception:
        pass

    try:
        for lvl in [1, 2, 3]:
            row = constraint_summary.loc[lvl].drop(labels=["n_rows"], errors="ignore").dropna()
            if len(row) > 0:
                hardest_metric = row.idxmin()
                easiest_metric = row.idxmax()
                lines.append(
                    f"- Level {lvl} 中，平均最难满足的约束是 {hardest_metric}={row.min():.4f}；"
                    f"最容易满足的是 {easiest_metric}={row.max():.4f}。"
                )
    except Exception:
        pass

    return "\n".join(lines)


# ========= 11) 主程序 =========

def main():
    df, bad_df = load_rows(PATH)
    df = annotate_family_flags(df)

    print(f"Model: {Path(PATH).parent.name}")
    print("=" * 100)
    print("A. 数据质量概览")
    print("=" * 100)
    print(f"总记录数: {len(df)}")
    print(f"family 数: {df['family_id'].nunique()}")
    print(f"缺失完整 scores 的记录数: {len(bad_df)}")
    if len(bad_df) > 0:
        print("\n缺失 scores 的记录:")
        print(bad_df.to_string(index=False))

    print("\n" + "=" * 100)
    print("B. 各 level 总表")
    print("=" * 100)
    level_tbl = summarize_by_level(df)
    print(level_tbl.to_string())

    print("\n说明：")
    print("- strict_CC = CC == 1.0 的比例")
    print("- strict_IF = IF == 1.0 的比例")
    print("- strict_CoreCC = CoreCC == 1.0 的比例（注意：分母包含 CoreCC=-1 的记录）")
    print("- CoreCC_answered_rate = CoreCC != -1.0 的比例")
    print("- CoreCC_answered_only_mean = 仅在 CoreCC != -1.0 样本上的平均值")
    print("- CoreCC_balanced_all4 = 仅在“同一个 family 的 4 个 level 都回答了核心问题”的 family 上统计")
    print("- AC/CC/IF_balanced_all4 = 仅在“同一个 family 的 4 个 level 该指标都有有效值”的 family 上统计")

    print("\n" + "=" * 100)
    print("C. 指定 level 的细粒度约束均值")
    print("=" * 100)
    constraint_tbl = summarize_constraints(df)
    print(constraint_tbl.to_string())

    print("\n" + "=" * 100)
    print("D. chemical_difficulty × level 分层表")
    print("=" * 100)
    diff_level_tbl = summarize_by_difficulty_and_level(df)
    print(diff_level_tbl.to_string())

    print("\n" + "=" * 100)
    print("E. chemical_difficulty 总体表（跨所有 level）")
    print("=" * 100)
    diff_overall_tbl = summarize_by_difficulty_overall(df)
    print(diff_overall_tbl.to_string())

    print("\n" + "=" * 100)
    print("F. chemical_difficulty 的 level transition")
    print("=" * 100)
    transition_tbl = transition_by_difficulty(df)
    print(transition_tbl.to_string())

    print("\n" + "=" * 100)
    print("G. chemical_difficulty 下的约束均值")
    print("=" * 100)
    diff_constraint_tbl = constraint_by_difficulty(df)
    print(diff_constraint_tbl.to_string(index=False))

    print("\n" + "=" * 100)
    print("H. 自动生成的简短观察")
    print("=" * 100)
    print(quick_findings(df, level_tbl, diff_level_tbl, constraint_tbl))


if __name__ == "__main__":
    main()