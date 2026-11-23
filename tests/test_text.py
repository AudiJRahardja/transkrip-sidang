import pytest

from sidang.text import extract_legal_refs, normalize_text, parse_number


@pytest.mark.parametrize("words,value", [
    ("tiga ratus empat puluh", 340),
    ("dua ribu dua puluh lima", 2025),
    ("seribu sembilan ratus sembilan puluh sembilan", 1999),
    ("dua belas", 12),
    ("sebelas", 11),
    ("seratus dua belas", 112),
    ("lima ratus juta", 500_000_000),
    ("satu miliar dua ratus lima puluh juta", 1_250_000_000),
    ("dua juta tiga ratus ribu", 2_300_000),
    ("sepuluh", 10),
    ("340", 340),
])
def test_parse_number(words, value):
    assert parse_number(words.split())[0] == value


def test_counting_is_not_one_number():
    assert parse_number("satu dua tiga".split()) == (1, 1)


@pytest.mark.parametrize("raw,expected", [
    ("terdakwa didakwa pasal tiga ratus empat puluh KUHP",
     "Terdakwa didakwa Pasal 340 KUHP"),
    ("melanggar pasal dua ayat satu undang undang nomor tiga puluh satu tahun seribu sembilan ratus sembilan puluh sembilan",
     "Melanggar Pasal 2 ayat (1) Undang-Undang Nomor 31 Tahun 1999"),
    ("kerugian negara sebesar lima ratus juta rupiah.",
     "Kerugian negara sebesar Rp500.000.000."),
    ("sidang dilanjutkan tanggal dua belas januari pukul sembilan tiga puluh",
     "Sidang dilanjutkan tanggal 12 Januari pukul 09.30"),
    ("kami penasehat hukum terdakwa mengajukan eksepsie, yang mulya",
     "Kami Penasihat Hukum terdakwa mengajukan eksepsi, Yang Mulia"),
    ("sesuai kuhap pasal 256 ayat 1", "Sesuai KUHAP Pasal 256 ayat (1)"),
    ("pasal tiga, ayat dua", "Pasal 3, ayat (2)"),
    ("saya melihat satu dua orang", "Saya melihat satu dua orang"),
])
def test_normalize_text(raw, expected):
    assert normalize_text(raw) == expected


def test_fillers_removed_only_when_asked():
    raw = "eee saya saya melihat emm terdakwa"
    assert normalize_text(raw, fillers=True) == "Saya melihat terdakwa"
    assert "eee" in normalize_text(raw).lower()


def test_extract_legal_refs():
    text = ("Penuntut Umum mendakwa dengan Pasal 2 ayat (1) Undang-Undang Nomor 31 Tahun 1999 dan Pasal 55 KUHP "
            "atas kerugian Rp500.000.000 dalam perkara 123/Pid.Sus-TPK/2025/PN Jkt.Pst, sidang 12 Januari 2026.")
    refs = extract_legal_refs(text)
    assert "Pasal 2 ayat (1) Undang-Undang Nomor 31 Tahun 1999" in refs["pasal"]
    assert "Pasal 55 KUHP" in refs["pasal"]
    assert refs["uang"] == ["Rp500.000.000"]
    assert refs["nomor_perkara"][0].startswith("123/Pid.Sus-TPK/2025/PN")
    assert refs["tanggal"] == ["12 Januari 2026"]
