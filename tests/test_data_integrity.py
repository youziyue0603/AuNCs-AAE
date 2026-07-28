from auncs_aae.checks import run_all_checks


def test_all_manuscript_checks_pass():
    checks = run_all_checks()
    assert checks["passed"].all(), checks.to_string(index=False)
