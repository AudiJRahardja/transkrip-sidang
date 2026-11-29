from sidang.eval import cer, der, legal_entity_recall, parse_risalah, reference_speaker_turns, rouge_l, wer

RISALAH = """
                                    1
    1. KETUA: BUDI CONTOH [00:05]

          Sidang untuk Perkara Nomor 10/PUU-XXIV/2026 dibuka dan terbuka untuk
          umum.

    2. KUASA HUKUM PEMOHON: SITI CONTOH [00:20]

          Terima kasih, Yang Mulia. Kami menguji Pasal 2 ayat (1) Undang-
          Undang Nomor 31 Tahun 1999.

Risalah persidangan ini adalah bentuk tertulis dari rekaman suara pada persidangan
                                    2
    3. HAKIM ANGGOTA: ANI CONTOH [01:02]

          Baik, permohonan sudah kami terima.

                          SIDANG DITUTUP PUKUL 10.15 WIB
"""


def test_wer_counts():
    r = wer("saksi kenal dengan terdakwa", "saksi kenal terdakwa itu")
    assert (r["sub"], r["del"], r["ins"]) in [(1, 1, 0), (0, 1, 1)] and r["errors"] == 2
    assert abs(r["wer"] - 0.5) < 1e-9
    assert wer("Pasal 2, ayat (1).", "pasal 2 ayat 1")["wer"] == 0
    assert cer("abc", "abd") > 0


def test_legal_recall_uses_normalization():
    ref = "melanggar Pasal 340 KUHP dengan kerugian Rp500.000.000"
    hyp = "melanggar pasal tiga ratus empat puluh KUHP dengan kerugian lima ratus juta rupiah"
    assert legal_entity_recall(ref, hyp)["recall"] == 1.0
    assert legal_entity_recall(ref, "melanggar pasal 34 KUHP")["recall"] == 0.0


def test_der_perfect_and_swapped_labels():
    ref = [(0, 5, "hakim"), (5, 10, "jaksa")]
    assert der(ref, [(0, 5, "S2"), (5, 10, "S1")])["der"] < 1e-6
    bad = der(ref, [(0, 10, "S1")])
    assert abs(bad["confusion"] - 0.5) < 0.01


def test_rouge_l():
    assert rouge_l("sidang ditunda minggu depan", "sidang ditunda minggu depan")["f1"] == 1.0
    assert rouge_l("a b c", "x y z")["f1"] == 0.0


def test_parse_risalah():
    turns = parse_risalah(RISALAH)
    assert [t.role for t in turns] == ["Hakim Ketua", "Lainnya", "Hakim Anggota"]
    assert turns[0].name == "Budi Contoh" and turns[0].start == 5 and turns[0].end == 20
    assert turns[1].text.endswith("Undang-Undang Nomor 31 Tahun 1999.")
    assert "Risalah persidangan" not in turns[1].text
    assert "SIDANG DITUTUP" in turns[2].text
    spk = reference_speaker_turns(turns, last_end=70)
    assert spk[-1] == (62, 70, "HAKIM ANGGOTA:Ani Contoh")


def test_risalah_header_without_number_or_role():
    from sidang.eval.risalah import parse_risalah

    text = "1. KETUA: SALDI ISRA [00:00]\nSidang dibuka.\nSYAMSUL JAHIDIN [00:44]\nTerima kasih, Yang Mulia.\n"
    turns = parse_risalah(text)
    assert [(t.start, t.role_raw, t.text) for t in turns] == [
        (0, "KETUA", "Sidang dibuka."), (44, "SYAMSUL JAHIDIN", "Terima kasih, Yang Mulia.")]
