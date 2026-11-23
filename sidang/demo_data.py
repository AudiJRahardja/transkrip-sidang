"""A short FICTIONAL hearing used by tests and the demo.

Names, case and events are invented. Text is written the way a speech model outputs it
(lower case, numbers as words) so the clean-up step has real work to do.
Speaker letters match the synthetic voices in sidang/audio/synth.py.
"""

# (voice, true role, spoken text)
MOCK_HEARING: list[tuple[str, str, str]] = [
    ("A", "Hakim Ketua", "sidang perkara pidana nomor seratus dua puluh tiga atas nama terdakwa Andi Pratama "
                         "dibuka dan dinyatakan terbuka untuk umum."),
    ("A", "Hakim Ketua", "saudara terdakwa, apakah saudara dalam keadaan sehat dan siap mengikuti persidangan "
                         "hari ini?"),
    ("E", "Terdakwa", "sehat, yang mulia. saya sudah didampingi penasihat hukum."),
    ("A", "Hakim Ketua", "baik. agenda hari ini adalah pemeriksaan saksi. silakan penuntut umum menghadirkan saksi."),
    ("B", "Penuntut Umum", "terima kasih yang mulia. kami penuntut umum menghadirkan satu orang saksi, yaitu "
                           "saudari Rina Wulandari, bendahara dinas."),
    ("A", "Hakim Ketua", "saudara saksi, silakan mengucapkan sumpah sesuai agama saudara."),
    ("D", "Saksi", "demi allah saya bersumpah akan menerangkan yang sebenarnya dan tidak lain dari yang sebenarnya."),
    ("B", "Penuntut Umum", "saudara saksi, apakah saudara kenal dengan terdakwa dan apa hubungan saudara dengan "
                           "dana proyek tersebut?"),
    ("D", "Saksi", "saya kenal dengan terdakwa sebagai atasan saya. pada bulan maret terdakwa meminta saya "
                   "mencairkan dana sebesar lima ratus juta rupiah tanpa dokumen pertanggungjawaban."),
    ("D", "Saksi", "uang tersebut saya serahkan langsung kepada terdakwa di ruang kerjanya pada tanggal dua belas "
                   "maret dua ribu dua puluh lima."),
    ("C", "Penasihat Hukum", "keberatan, yang mulia. pertanyaan penuntut umum tadi bersifat menggiring saksi."),
    ("A", "Hakim Ketua", "keberatan ditolak. saksi silakan melanjutkan keterangan."),
    ("B", "Penuntut Umum", "kami mencatat perbuatan tersebut sesuai dakwaan pasal dua ayat satu undang undang nomor "
                           "tiga puluh satu tahun seribu sembilan ratus sembilan puluh sembilan."),
    ("C", "Penasihat Hukum", "kami selaku penasehat hukum mohon agar majelis mencatat bahwa saksi tidak memiliki bukti "
                             "tanda terima atas penyerahan uang tersebut."),
    ("A", "Hakim Ketua", "baik, dicatat. karena penuntut umum masih akan menghadirkan dua orang saksi lagi, sidang "
                         "ditunda dan dilanjutkan pada hari senin tanggal sembilan belas januari dua ribu dua puluh "
                         "enam pukul sembilan tiga puluh."),
    ("A", "Hakim Ketua", "dengan demikian sidang hari ini dinyatakan ditutup."),
]

SECONDS_PER_WORD = 0.32
