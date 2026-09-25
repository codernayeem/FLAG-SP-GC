from flag import config


def test_rule_switch_defaults():
    assert config.TRANSDUCTIVE_TIER_B is False
    assert config.ALLOW_BENGALI_PRETRAINED is False
    assert config.TRANSDUCTIVE_TIER_A is False


def test_submission_names():
    assert config.submission_filename("English") == "sub_score_v4_English_heard.txt"
    assert config.submission_filename("Bangla") == "sub_score_v4_Bangla_unheard.txt"
