from sidang.config import load_settings


def test_defaults_load():
    s = load_settings(env={})
    assert s.audio.sample_rate == 16000
    assert s.asr.language == "id"


def test_env_override_casts_types():
    s = load_settings(env={"SIDANG_ASR__STEP_S": "2", "SIDANG_TEXT__REMOVE_FILLERS": "true"})
    assert s.asr.step_s == 2.0 and isinstance(s.asr.step_s, float)
    assert s.text.remove_fillers is True


def test_overrides_dict_wins():
    s = load_settings(overrides={"asr": {"engine": "fake"}}, env={})
    assert s.asr.engine == "fake"
