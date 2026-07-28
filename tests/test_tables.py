from auncs_aae.tables import main_table2_relative_gain, table_s9_method_ablation


def test_relative_gain_contains_logistic_improvement():
    table = main_table2_relative_gain()
    logistic = table[table["model"] == "Logistic"].iloc[0]
    assert logistic["F1_absolute_gain"] > 0
    assert logistic["MCC_absolute_gain"] > 0


def test_table_s9_is_merged_by_analysis():
    table = table_s9_method_ablation()
    assert table["analysis"].nunique() >= 5
    assert {"analysis", "setting", "ACC", "F1", "MCC"}.issubset(table.columns)
