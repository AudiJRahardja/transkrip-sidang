"""Legal vocabulary used in Indonesian hearings.

Used in two places:
* as hotwords for our CTC beam-search decoder (a small score bonus for legal terms, Phase 12);
* by the text clean-up step to fix common misspellings (phase 4).
"""

# Canonical spelling of terms (lower-case key -> correct form)
TERMS = {
    "majelis hakim": "Majelis Hakim",
    "hakim ketua": "Hakim Ketua",
    "hakim anggota": "Hakim Anggota",
    "ketua majelis": "Ketua Majelis",
    "yang mulia": "Yang Mulia",
    "penuntut umum": "Penuntut Umum",
    "jaksa penuntut umum": "Jaksa Penuntut Umum",
    "penasihat hukum": "Penasihat Hukum",
    "panitera pengganti": "Panitera Pengganti",
    "berita acara sidang": "Berita Acara Sidang",
    "berita acara pemeriksaan": "Berita Acara Pemeriksaan",
    "surat dakwaan": "surat dakwaan",
    "terdakwa": "terdakwa",
    "saksi": "saksi",
    "eksepsi": "eksepsi",
    "pledoi": "pledoi",
    "replik": "replik",
    "duplik": "duplik",
    "tuntutan": "tuntutan",
    "putusan": "putusan",
    "barang bukti": "barang bukti",
    "kuhp": "KUHP",
    "kuhap": "KUHAP",
    "tipikor": "Tipikor",
    "mahkamah agung": "Mahkamah Agung",
    "mahkamah konstitusi": "Mahkamah Konstitusi",
    "pengadilan negeri": "Pengadilan Negeri",
    "pengadilan tinggi": "Pengadilan Tinggi",
    "undang-undang": "Undang-Undang",
    "undang undang": "Undang-Undang",
    "hari senin": "hari Senin",
    "hari selasa": "hari Selasa",
    "hari rabu": "hari Rabu",
    "hari kamis": "hari Kamis",
    "hari jumat": "hari Jumat",
    "hari sabtu": "hari Sabtu",
    "hari minggu": "hari Minggu",
    "in casu": "in casu",
    "a quo": "a quo",
}

TERMS.update({"allah": "Allah", "tuhan yang maha esa": "Tuhan Yang Maha Esa"})
TERMS.update({m: m.capitalize() for m in ["januari", "februari", "maret", "april", "juni", "juli", "agustus",
                                          "september", "oktober", "november", "desember"]})
TERMS["bulan mei"] = "bulan Mei"   # "mei" alone is too short to fix safely

# Frequent misspellings / mishearings -> correct form
MISSPELLINGS = {
    "penasehat hukum": "Penasihat Hukum",
    "penasehat": "penasihat",
    "jaksa penuntut": "Jaksa Penuntut",
    "pledoy": "pledoi",
    "pleidoi": "pledoi",
    "eksepsie": "eksepsi",
    "exepsi": "eksepsi",
    "duplic": "duplik",
    "replic": "replik",
    "ka u ha pe": "KUHP",
    "ka u ha a pe": "KUHAP",
    "kuh ap": "KUHAP",
    "terdakwah": "terdakwa",
    "saksih": "saksi",
    "yang mulya": "Yang Mulia",
    "majlis hakim": "Majelis Hakim",
    "majelis hakin": "Majelis Hakim",
    "tipi kor": "Tipikor",
    "in kasu": "in casu",
}

FILLERS = {"eee", "ee", "emm", "em", "hmm", "eh", "anu", "ehm", "mmm"}

HOTWORDS = "Majelis Hakim Penuntut Umum Penasihat Hukum terdakwa saksi Yang Mulia eksepsi pledoi replik duplik KUHP KUHAP Pasal ayat"
