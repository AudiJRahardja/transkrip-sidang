from sidang.data.youtube import parse_shards, read_pairs, strip_filler_hai, video_of


def test_parse_shards():
    assert parse_shards("0-2,5") == [0, 1, 2, 5]


def test_video_of_keeps_dashes_in_video_id():
    assert video_of("a-b_c-00003-00001779-00002424") == "a-b_c"


def test_strip_filler_hai_only_when_not_heard():
    assert strip_filler_hai("hai hai semuanya selamat datang", "semuanya selamat datang") == "semuanya selamat datang"
    assert strip_filler_hai("hai semuanya", "hai semuanya") == "hai semuanya"


def test_read_pairs_allows_empty_text(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("seg1 halo dunia\nseg2 \n", encoding="utf-8")
    assert read_pairs(p) == {"seg1": "halo dunia", "seg2": ""}
