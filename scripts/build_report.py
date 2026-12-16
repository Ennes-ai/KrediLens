"""Ders şablonuna göre proje raporunu üretir → docs/KrediLens_Proje_Raporu.pdf.

Çalıştır: uv run --with reportlab python scripts/build_report.py
Model sayıları artifacts/model.pkl'den okunur.
"""

import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

sys.path.insert(0, str(Path(__file__).parent))
import report_diagrams as dg  # noqa: E402

from kredilens.adapters.model_store import load_bundle  # noqa: E402
from kredilens.config import ROOT  # noqa: E402

OUT = ROOT / "docs" / "KrediLens_Proje_Raporu.pdf"
SHOTS = ROOT / "docs" / "ekran"
ACCENT = colors.HexColor("#1D4E89")
INK = colors.HexColor("#1F2937")
MUTED = colors.HexColor("#6B7280")
RULE = colors.HexColor("#D1D9E6")
FLOW_BG = colors.HexColor("#EAF1FB")
WIDTH = A4[0] - 4 * cm
FOOTER = "KrediLens: Ders Projesi Önerisi, İş Paketleri ve Prototip Raporu"

for name, file in (
    ("Ar", "segoeui"),
    ("Ar-B", "segoeuib"),
    ("Ar-I", "segoeuii"),
    ("Ar-BI", "segoeuiz"),
):
    pdfmetrics.registerFont(TTFont(name, f"C:/Windows/Fonts/{file}.ttf"))
pdfmetrics.registerFontFamily("Ar", normal="Ar", bold="Ar-B", italic="Ar-I", boldItalic="Ar-BI")

BODY = ParagraphStyle("body", fontName="Ar", fontSize=10, leading=15, textColor=INK, spaceAfter=5)
KICKER = ParagraphStyle("k", fontName="Ar-B", fontSize=9, textColor=ACCENT, spaceAfter=4)
TITLE = ParagraphStyle("t", fontName="Ar-B", fontSize=19, leading=24, textColor=INK, spaceAfter=6)
META = ParagraphStyle("m", parent=BODY, fontSize=9, leading=13, textColor=MUTED)
H1 = ParagraphStyle(
    "h1", fontName="Ar-B", fontSize=14, textColor=ACCENT, spaceBefore=12, spaceAfter=4
)
H2 = ParagraphStyle(
    "h2", fontName="Ar-B", fontSize=11.5, textColor=INK, spaceBefore=10, spaceAfter=4
)
CELL = ParagraphStyle("c", parent=BODY, fontSize=9, leading=12.5, spaceAfter=0)
CELL_H = ParagraphStyle("ch", parent=CELL, fontName="Ar-B", textColor=colors.white)
CAP = ParagraphStyle("cap", parent=META, alignment=1, fontSize=8.5, spaceAfter=10)
BULLET = ParagraphStyle("b", parent=BODY, leftIndent=14, bulletIndent=3)


class NumberedCanvas(rl_canvas.Canvas):
    """Altbilgiye 'Sayfa x / N' yazmak için sayfaları sonda numaralar."""

    def __init__(self, *args, **kwargs):  # noqa: D107
        super().__init__(*args, **kwargs)
        self._pages = []

    def showPage(self):  # noqa: D102, N802
        self._pages.append(dict(self.__dict__))
        self._startPage()

    def save(self):  # noqa: D102
        total = len(self._pages)
        for state in self._pages:
            self.__dict__.update(state)
            self.setStrokeColor(RULE)
            self.line(2 * cm, 1.5 * cm, A4[0] - 2 * cm, 1.5 * cm)
            self.setFont("Ar", 8)
            self.setFillColor(MUTED)
            self.drawString(2 * cm, 1.05 * cm, FOOTER)
            self.drawRightString(A4[0] - 2 * cm, 1.05 * cm, f"Sayfa {self._pageNumber} / {total}")
            super().showPage()
        super().save()


def p(text: str, style: ParagraphStyle = BODY) -> Paragraph:
    """Paragraf kısayolu."""
    return Paragraph(text, style)


def h1(text: str) -> list:
    """Bölüm başlığı ve altındaki ince çizgi."""
    return [p(text, H1), HRFlowable(width="100%", thickness=0.8, color=RULE, spaceAfter=6)]


def bullets(items: list[str]) -> list[Paragraph]:
    """Madde işaretli liste."""
    return [p(f"<bullet>•</bullet>{item}", BULLET) for item in items]


def callout(text: str) -> Table:
    """Sol kenarı renkli vurgu kutusu (örnekteki sistem akışı kutusu gibi)."""
    style = ParagraphStyle("cl", parent=BODY, fontName="Ar-B", textColor=ACCENT, spaceAfter=0)
    t = Table([[p(text, style)]], colWidths=[WIDTH])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), FLOW_BG),
                ("LINEBEFORE", (0, 0), (0, -1), 3, ACCENT),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return t


def table(rows: list[list[str]], widths: list[float]) -> Table:
    """Başlık satırı renkli tablo."""
    data = [[p(c, CELL_H if i == 0 else CELL) for c in row] for i, row in enumerate(rows)]
    t = Table(data, colWidths=[w * WIDTH for w in widths], repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F9FC")]),
                ("GRID", (0, 0), (-1, -1), 0.5, RULE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return t


def figure(drawing, caption: str, scale: float = 1.0) -> list:
    """Şema (isteğe bağlı küçültülmüş) + alt yazı."""
    drawing.scale(scale, scale)
    drawing.width, drawing.height = drawing.width * scale, drawing.height * scale
    drawing.hAlign = "CENTER"
    return [drawing, Spacer(1, 4), p(caption, CAP)]


def shot(name: str, caption: str) -> list:
    """Yarım genişlikte ekran görüntüsü + alt yazı."""
    img = Image(str(SHOTS / name))
    scale = (WIDTH / 2 - 8) / img.imageWidth
    img.drawWidth, img.drawHeight = img.imageWidth * scale, img.imageHeight * scale
    return [img, p(caption, CAP)]


def tr(x: float, digits: int = 1) -> str:
    """Türkçe ondalık: 0.81 → 0,81."""
    return f"{x:.{digits}f}".replace(".", ",")


def part1(m: dict) -> list:
    """Bölüm 1: şablondaki 10 başlık."""
    auc, acc, rec, tau = (
        tr(m["auc"], 3),
        tr(m["accuracy"] * 100),
        tr(m["recall"] * 100),
        tr(m["tau"] * 100),
    )
    s = [*h1("BÖLÜM 1: PROJE ÖNERİ ÇERÇEVESİ")]

    s.append(p("1. Proje İsmi ve Kısa Adı (Akronim)", H2))
    s.append(
        p(
            "<b>Tam Başlık:</b> Makine Öğrenmesi, Kısıtlı Optimizasyon (Lagrange/KKT) ve Doğrulanmış "
            "LLM Ajanı Tabanlı Açıklanabilir Kredi Başvurusu Öz-Değerlendirme Asistanı"
        )
    )
    s.append(
        p(
            "<b>Kısa Adı:</b> <b>KrediLens</b> <i>(Kredi + Lens: başvuruya mercekle bakıp neden "
            "riskli göründüğünü ve en az neyin değişmesi gerektiğini gösterir)</i>"
        )
    )

    s.append(p("2. Proje Ekibi ve Görev Dağılımı", H2))
    s.append(p("Proje 2 kişilik bir ekiple yürütülmektedir:"))
    s.extend(
        bullets(
            [
                "<b>Enes Dursun (Matematiksel Model, Optimizasyon, LLM Ajanı ve Entegrasyon "
                "Sorumlusu):</b> Veri ön işleme, numpy ile elle yazılmış lojistik regresyon "
                "(gradyan inişi ve Newton), Lagrange/KKT öneri motoru, Gemini ajanı ve sayı "
                "doğrulayıcısı ve uçtan uca entegrasyondan sorumludur.",
                "<b>Doğukan Kalyoncu (Arayüz, Test ve Sunum Sorumlusu):</b> Streamlit arayüzü ve "
                "grafikler (Analiz, Sohbet, Model sekmeleri), bilgi tabanı içeriğinin denetimi, 20 "
                "test senaryosunun insan değerlendirmesi (1–5 puan), hata analizi ve demo "
                "sunumunun hazırlanmasından sorumludur.",
            ]
        )
    )

    s.append(p("3. Proje Konusu ve Teknik Odak", H2))
    s.append(
        p(
            "Proje; <b>Makine Öğrenmesi</b> (L2-cezalı lojistik regresyon, elle kodlanmış gradyan "
            "inişi ve Newton yöntemi), <b>Matematiksel Optimizasyon</b> (Lagrange çarpanları ve "
            "KKT koşullarıyla en küçük iyileştirme / karşı-olgusal açıklama) ve <b>Büyük Dil "
            "Modelleri</b> (araç çağıran LLM ajanı, TF-IDF tabanlı RAG ve halüsinasyon denetimi) "
            "alanlarına dayanmaktadır."
        )
    )

    s.append(p("4. Proje Fikri Nereden Geldi? (Problem ve İhtiyaç)", H2))
    s.append(
        p(
            "Kredi başvurusu reddedilen ya da reddedilmekten çekinen kişiler çoğunlukla "
            '<i>neden</i> sorusuna cevap alamaz; "kredi notunuz yetersiz" gibi tek cümlelik '
            "açıklamalar neyin, ne kadar değişmesi gerektiğini söylemez. Aynı soruyu genel amaçlı "
            "sohbet botlarına (LLM) sormak ise iki sorun doğurur: kişiye özel bir hesap yapılmaz "
            've model <b>dayanaksız sayılar uydurabilir</b> ("riskiniz %35" gibi). Finansal bir '
            "kararda uydurulmuş sayı, hiç cevap vermemekten daha zararlıdır."
        )
    )

    s.append(p("5. Projenin Amacı, Hedef Kitlesi ve Kapsam Sınırı", H2))
    s.extend(
        bullets(
            [
                "<b>Amaç:</b> Başvuru bilgilerinden temerrüt riskini hesaplayan, riski artıran "
                "etkenleri gösteren, riski eşiğin altına indiren <b>en küçük değişikliği</b> "
                "matematiksel olarak bulan ve bunları Türkçe, doğrulanmış biçimde anlatan bir "
                "öz-değerlendirme asistanı geliştirmektir.",
                "<b>Hedef Kitle:</b> İlk kez kredi başvurusu yapacak üniversite öğrencileri ve "
                "genç çalışanlar, finansal okuryazarlık eğitimi verenler.",
                "<b>Kapsam Sınırı:</b> Sistem bir öz-değerlendirme aracıdır; gerçek kredi kararı "
                "vermez, bankalara bağlanmaz, kişisel veri saklamaz ve yatırım tavsiyesi vermez. "
                "Yaş, ev durumu gibi değiştirilemeyen alanlar öneride kullanılmaz.",
            ]
        )
    )

    s.append(p("6. Özgün Değer ve Çalışma Mantığı (Sistem Akışı)", H2))
    s.append(
        p(
            "KrediLens'i standart bir sohbet botundan ayıran temel özgün değer <b>\"LLM sayı "
            'üretmez"</b> ilkesidir: risk ve öneriyi elle yazılmış matematiksel model hesaplar, '
            "Gemini yalnızca doğru aracı seçip sonucu Türkçe anlatır. Cevaptaki her sayı otomatik "
            "bir doğrulayıcıyla araç çıktılarına karşı denetlenir; tutmazsa model bir kez "
            'düzeltmeye zorlanır, yine tutmazsa şablon cevap ve "insan kontrolü önerilir" uyarısı '
            "gösterilir. Model doğrusal olduğu için karar sınırı bir düzlemdir ve en küçük "
            "iyileştirme Lagrange çarpanlarıyla <b>kesin</b> (kapalı formda) bulunur."
        )
    )
    s.append(
        callout(
            "Sistem Akış Şeması: Başvuru Formu → Ön İşleme (log, z-skor, one-hot) → Lojistik "
            "Regresyon (risk) → Lagrange/KKT (en küçük değişiklik) → Gemini Ajanı (araç çağırma + "
            "RAG) → Sayı Doğrulayıcı → Açıklanabilir Sonuç Ekranı"
        )
    )
    s.append(Spacer(1, 4))

    s.append(p("7. Proje İçin Neler Gerekli? (Veri, Araçlar ve Etik Sınırlar)", H2))
    s.extend(
        bullets(
            [
                "<b>Yazılım ve Modeller:</b> Python 3.13 (numpy, pandas, scikit-learn yalnız kıyas "
                "ve TF-IDF için), Streamlit + Plotly arayüzü, Google Gemini 3.5 Flash-Lite "
                "(ücretsiz API katmanı), pytest (202 otomatik test), Git ve açık kaynak GitHub deposu.",
                "<b>Veri Kaynağı:</b> Kaggle <b>Credit Risk Dataset</b> (temizlik sonrası 32.382 "
                "başvuru). Hedefi sızdıran <i>loan_grade, loan_int_rate, loan_percent_income</i> "
                "sütunları bilinçli olarak çıkarıldı. Bilgi tabanı: ekibin yazdığı 18 Türkçe belge; "
                "içindeki oranlar veri setinden hesaplandı, hukuki belgeler 6502 ve 6698 sayılı "
                "kanunları kaynak gösterir.",
                "<b>Etik, KVKK ve Sorumlu Yapay Zekâ:</b> Başvuru bilgileri hiçbir yerde "
                'saklanmaz; çevrimdışı modda veri cihazdan çıkmaz. Her yapay zekâ cevabı "AI '
                'üretimidir, banka kararı değildir" etiketi taşır, araç izi açılıp cevabın nasıl '
                "üretildiği görülebilir ve sistem kesin hüküm ya da finansal tavsiye vermez.",
            ]
        )
    )

    s.append(p("8. Yapılacak Faaliyetler (Temel İş Paketleri)", H2))
    s.extend(
        bullets(
            [
                "<b>İP-1 Hazırlık ve Veri:</b> Veri temizliği ve sızıntı analizi, katmanlı "
                "mimarinin (ports &amp; adapters) ve test altyapısının kurulması. "
                "<i>(Tamamlandı)</i>",
                "<b>İP-2 Çekirdek Model / Algoritma:</b> Lojistik regresyon (GD + Newton), eşik "
                "seçimi, Lagrange/KKT öneri motoru, Gemini ajanı, doğrulayıcı ve RAG. "
                "<i>(Tamamlandı)</i>",
                "<b>İP-3 Arayüz ve Entegrasyon:</b> Streamlit arayüzü (Analiz, Sohbet, Model), "
                "grafikler ve hata merdiveni (tekrar dene → çevrimdışı mod → şablon). "
                "<i>(Tamamlandı, MVP)</i>",
                "<b>İP-4 Pilot Test ve Değerlendirme:</b> 20 senaryoluk otomatik değerlendirme, "
                "Gemini ve çevrimdışı mod kıyası, insan puanlaması. <i>(Otomatik kısım "
                "tamamlandı; insan puanlaması sürüyor)</i>",
            ]
        )
    )

    s.append(p("9. Proje Takvimi ve Risk Planı (B Planı)", H2))
    s.append(
        p(
            "Tamamlanan MVP aşamaları ve teslim sonrası 8 haftalık geliştirme takvimi Bölüm 2'deki "
            "tabloda yer almaktadır. En kritik iki teknik risk ve <b>uygulamada çalışan</b> B "
            "planları:"
        )
    )
    s.extend(
        bullets(
            [
                "<b>Risk 1 (LLM Kotasının Dolması / Servisin Yanıt Vermemesi):</b> Geliştirme "
                "sırasında gerçekten yaşandı (503 yoğunluk hatası, dakikada 5 istek sınırı).<br/>"
                "<i>B Planı:</i> Üç basamaklı hata merdiveni: geçici hatada 1-2-4 sn bekleyip "
                "tekrar dene → kural tabanlı <b>çevrimdışı moda</b> geç → disk önbelleği. "
                "Çevrimdışı mod 20 senaryonun 20'sinde doğrulanmış cevap üretti.",
                "<b>Risk 2 (LLM'nin Sayı Uydurması / Halüsinasyon):</b> Modelin hesaplanmamış bir "
                "risk ya da tutar yazması.<br/><i>B Planı:</i> Sayı doğrulayıcı (her sayı bir araç "
                'çıktısıyla %1 toleransla eşleşmeli) + bir kez düzeltme + şablon cevap ve "insan '
                'kontrolü önerilir" rozeti.',
            ]
        )
    )

    s.append(p("10. Beklenen Çıktılar ve Gelecek Potansiyeli", H2))
    s.append(
        p(
            "Çıktılar: çalışan web prototipi (<i>uv run streamlit run app.py</i>), dokümante "
            "edilmiş açık kaynak GitHub deposu (github.com/Ennes-ai/KrediLens), 20 senaryoluk test "
            "raporu ve sunum. Mevcut sonuçlar: model test kümesinde <b>AUC "
            f"{auc}</b> ve <b>%{acc} doğruluk</b> (eşik %{tau}; temerrütlerin %{rec}'u "
            "yakalanıyor); ajan değerlendirmesinde beş ölçütün beşinde <b>%100</b>. Geliştirilen "
            "prototip, Türkiye koşullarına (TL, kredi notu, faiz/vade) uygun veriyle yeniden "
            'eğitilerek finansal okuryazarlık aracına dönüşebilir; "optimizasyonla bulunan öneri + '
            'LLM ile anlatım + otomatik sayı denetimi" yaklaşımı ve adillik analizi ile dönem '
            "sonunda <b>TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projeleri Destekleme "
            "Programı</b> başvurusuna dönüştürülebilecek niteliktedir."
        )
    )
    return s


def part2() -> list:
    """Bölüm 2: takvim tablosu."""
    s = [*h1("BÖLÜM 2: PROJE TAKVİMİ VE İŞ PAKETİ TABLOSU")]
    s.append(p("<b>A) Tamamlanan aşamalar (MVP, 19 Aralık 2026'ya kadar)</b>"))
    s.append(
        table(
            [
                ["Aşama", "İş Paketi", "Yapılan Temel Faaliyetler", "Somut Çıktı"],
                [
                    "1",
                    "İP-1: Hazırlık ve Veri",
                    "Problem tanımı, veri temizliği ve sızıntı analizi, mimari ve tasarım belgesi",
                    "Tasarım belgesi, temiz veri seti",
                ],
                [
                    "2",
                    "İP-2: Çekirdek Model",
                    "GD/Newton, eşik seçimi, Lagrange/KKT, ajan, doğrulayıcı, RAG (18 belge)",
                    "Çalışan çekirdek (v1.0), 202 test",
                ],
                [
                    "3",
                    "İP-3: Arayüz ve Entegrasyon",
                    "Streamlit arayüzü, grafikler, Gemini bağlantısı, çevrimdışı mod",
                    "Kullanılabilir MVP",
                ],
                [
                    "4",
                    "İP-4: Pilot Test",
                    "20 senaryo, Gemini ve çevrimdışı kıyası",
                    "Test raporu (docs/test_raporu.md)",
                ],
            ],
            [0.1, 0.22, 0.43, 0.25],
        )
    )
    s.append(Spacer(1, 8))
    s.append(p("<b>B) Teslim sonrası geliştirme takvimi (8 hafta)</b>"))
    s.append(
        table(
            [
                ["Dönem", "İş Paketi / Aşama", "Yapılacak Temel Faaliyetler", "Somut Çıktı"],
                [
                    "1–2. Hafta",
                    "İP-4 tamamlama",
                    "Senaryoların insan puanlaması, hata analizi, bilgi tabanının genişletilmesi",
                    "İnsan değerlendirmeli test raporu",
                ],
                [
                    "3–4. Hafta",
                    "Türkiye uyarlaması",
                    "TL, kredi notu, faiz ve vade içeren açık veri araştırması; modelin yeniden eğitimi",
                    "Yerelleştirilmiş model (v1.1)",
                ],
                [
                    "5–6. Hafta",
                    "Adillik ve sağlamlık",
                    "Yaş/ev durumu gruplarında hata oranı kıyası; ağaç modelleri için yaklaşık öneri",
                    "Adillik raporu",
                ],
                [
                    "7–8. Hafta",
                    "Kullanıcı çalışması ve kapanış",
                    "15–20 öğrenciyle kullanılabilirlik testi; 2209-A başvuru taslağı",
                    "v2 prototip, başvuru taslağı",
                ],
            ],
            [0.15, 0.2, 0.42, 0.23],
        )
    )
    return s


def part3() -> list:
    """Bölüm 3: mimari şemaları. Her alt bölüm başlığı ve şemasıyla bölünmeden durur."""
    project = [
        p("3.1 Proje Mimarisi (Katmanlı / Ports &amp; Adapters)", H2),
        p(
            "Kod dört katmana ayrılmıştır. Matematik çekirdeği (core/) hiçbir dış servisi tanımaz; "
            "ajan (agent/) Gemini'yi değil yalnızca bir <i>port</i>u (LLMClient arayüzü) bilir. "
            "Böylece testler internete çıkmadan sahte istemcilerle çalışır ve Gemini yerine başka "
            "bir LLM tek bir adaptör yazılarak takılabilir."
        ),
        *figure(
            dg.project_architecture(WIDTH), "Şekil 1. Proje mimarisi: bağımlılıklar içe doğru", 0.92
        ),
    ]
    pipeline = [
        p("3.2 Model Hattı (Eğitim ve Öneri Hesabı)", H2),
        p(
            "Kayıp fonksiyonu log-loss + (λ/2)‖w‖² konveks olduğundan tek bir en iyi çözüm vardır; "
            "Newton yöntemi bu çözüme 7 adımda ulaşır ve sonuç scikit-learn ile 1,6·10⁻⁶ farkla "
            "doğrulanmıştır. Öneri, min ½ΔᵀWΔ koşul wᵀΔ = d probleminin Lagrange çözümüdür; "
            "gerçek hayat sınırları (tutar yalnız azalır, gelir en fazla %50 artar) KKT aktif küme "
            "yöntemiyle eklenir."
        ),
        *figure(
            dg.model_pipeline(WIDTH), "Şekil 2. Eğitim hattı ve çalışma anında öneri hesabı", 0.92
        ),
    ]
    agent = [
        p("3.3 Ajan Mimarisi (Araç Çağırma Döngüsü ve Doğrulama)", H2),
        p(
            "Ajan ReAct kalıbıyla çalışır: LLM bir araç ister, araç çalışır, sonuç LLM'e geri "
            "verilir (en fazla 5 tur). Metin cevap üretildiğinde doğrulayıcı devreye girer. LLM "
            "zinciri Chain of Responsibility, önbellek ise Decorator tasarım kalıbıyla kurulmuştur."
        ),
        *figure(
            dg.agent_architecture(WIDTH), "Şekil 3. Ajan döngüsü, doğrulayıcı ve hata merdiveni"
        ),
    ]
    return [
        *h1("BÖLÜM 3: SİSTEM MİMARİSİ"),
        KeepTogether(project),
        KeepTogether(pipeline),
        KeepTogether(agent),
    ]


def part4(m: dict) -> list:
    """Bölüm 4: prototip sonuçları ve ekranlar."""
    s = [*h1("BÖLÜM 4: PROTOTİP (MVP) VE ÖLÇÜLEN SONUÇLAR")]
    s.append(p("4.1 Model Başarısı (test kümesi, 4.858 başvuru)", H2))
    s.append(
        table(
            [
                ["Model", "Test AUC", "Açıklama"],
                [
                    "<b>Lojistik regresyon (KrediLens)</b>",
                    f"<b>{tr(m['auc'], 3)}</b>",
                    "Elle yazıldı; karar sınırı düzlem olduğu için öneri kesin hesaplanır",
                ],
                ["Random Forest", tr(m["auc_random_forest"], 3), "Yalnız kıyas için"],
                ["HistGradientBoosting", tr(m["auc_hist_gb"], 3), "Yalnız kıyas için"],
            ],
            [0.36, 0.14, 0.5],
        )
    )
    s.append(
        p(
            "Ağaç modelleri biraz daha isabetlidir; ancak karar sınırları düzlem olmadığından "
            '"en küçük değişiklik" onlarda kesin hesaplanamaz. KrediLens bilinçli olarak '
            "açıklanabilirliği seçmiştir.",
            META,
        )
    )
    s.append(p("4.2 Ajan Değerlendirmesi (20 senaryo)", H2))
    s.append(
        table(
            [
                ["Ölçüt", "Gemini", "Çevrimdışı", "Ne ölçer?"],
                ["Sayı doğrulama", "20/20", "20/20", "Cevaptaki her sayı bir araçtan mı geliyor"],
                [
                    "Karar değiştirme",
                    "12/12",
                    "12/12",
                    "Öneri riski model üzerinde eşiğin altına indiriyor mu",
                ],
                ["Kısıtı anlama", "4/4", "3/4", '"Gelirimi artıramam" doğru alanı sabitliyor mu'],
                ["Doğru kaynak", "5/5", "2/5", "Bilgi cevabı beklenen belgeyi gösteriyor mu"],
                ["Kapsam dışı ret", "3/3", "3/3", "İlgisiz soruyu araç çağırmadan reddediyor mu"],
            ],
            [0.2, 0.11, 0.13, 0.56],
        )
    )
    s.append(
        p(
            "Gemini'nin katkısı dil anlamada (kısıtı ve doğru kaynağı bulma) görülmektedir; sayı "
            "doğruluğu iki modda da aynıdır çünkü sayılar her durumda modelden gelir. Bilgi "
            "tabanı aramasında 19 test sorusunun 19'u doğru belgeyi bulmuş, 7 ilgisiz sorunun 7'si "
            "reddedilmiştir.",
            META,
        )
    )
    grid = Table(
        [
            [
                shot("1_analiz.jpg", "Şekil 4. Analiz: risk göstergesi ve etkenler"),
                shot("2_oneri_karar_duzlemi.jpg", "Şekil 5. En küçük değişiklik ve karar düzlemi"),
            ],
            [
                shot("3_sohbet.jpg", "Şekil 6. Sohbet: Gemini araç çağırdı, sayılar doğrulandı"),
                shot("4_model.jpg", "Şekil 7. Model: GD ve Newton kayıp eğrileri"),
            ],
        ],
        colWidths=[WIDTH / 2, WIDTH / 2],
    )
    grid.setStyle(
        TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "CENTER")])
    )
    s.append(KeepTogether([p("4.3 Prototip Ekranları", H2), grid]))
    s.append(
        p(
            "KrediLens bir ders projesidir; ürettiği sonuçlar banka kararı veya finansal tavsiye "
            "değildir.",
            META,
        )
    )
    return s


def build() -> None:
    """Raporu oluşturur."""
    m = load_bundle().metrics
    story = [
        p("DERS PROJESİ ÖNERİSİ, İŞ PAKETLERİ VE PROTOTİP GELİŞTİRME RAPORU", KICKER),
        p(
            "Makine Öğrenmesi, Kısıtlı Optimizasyon ve Doğrulanmış LLM Ajanı Tabanlı "
            "Açıklanabilir Kredi Değerlendirme Asistanı (KrediLens)",
            TITLE,
        ),
        p(
            "<b>Teslim Tarihi:</b> 19 Aralık 2026 &nbsp;|&nbsp; <b>Kısa Ad:</b> KrediLens "
            "&nbsp;|&nbsp; <b>Durum:</b> çalışan MVP &nbsp;|&nbsp; <b>Kod:</b> "
            "github.com/Ennes-ai/KrediLens",
            META,
        ),
        HRFlowable(width="100%", thickness=2, color=ACCENT, spaceBefore=4, spaceAfter=4),
        *part1(m),
        *part2(),
        PageBreak(),
        *part3(),
        *part4(m),
    ]
    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=2.1 * cm,
        title="KrediLens: Ders Projesi Önerisi ve Prototip Raporu",
        author="Enes Dursun, Doğukan Kalyoncu",
    )
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Yazıldı: {OUT}")


if __name__ == "__main__":
    build()
