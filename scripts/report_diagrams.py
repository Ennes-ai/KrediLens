"""Rapor için vektörel mimari şemaları (reportlab.graphics)."""

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors

FONT, BOLD = "Ar", "Ar-B"
INK = colors.HexColor("#1F2937")
BLUE = colors.HexColor("#1D4E89")
C_UI = (colors.HexColor("#E8F0FB"), colors.HexColor("#1D4E89"))
C_AGENT = (colors.HexColor("#FFF4E0"), colors.HexColor("#B26A00"))
C_CORE = (colors.HexColor("#E6F4EA"), colors.HexColor("#1E7B3A"))
C_ADAPT = (colors.HexColor("#F1EAFB"), colors.HexColor("#6B3FA0"))
C_EXT = (colors.HexColor("#F3F4F6"), colors.HexColor("#6B7280"))
C_OK = (colors.HexColor("#E6F4EA"), colors.HexColor("#1E7B3A"))
C_BAD = (colors.HexColor("#FDECEC"), colors.HexColor("#B42318"))


def box(d: Drawing, x, y, w, h, title, lines=(), palette=C_UI, size=7.6) -> None:
    """Başlıklı kutu; satırlar ortalı."""
    fill, stroke = palette
    d.add(Rect(x, y, w, h, rx=5, ry=5, fillColor=fill, strokeColor=stroke, strokeWidth=1))
    total = 1 + len(lines)
    line_h = size + 2.6
    top = y + h / 2 + (total * line_h) / 2 - size
    d.add(
        String(
            x + w / 2,
            top,
            title,
            fontName=BOLD,
            fontSize=size + 0.6,
            fillColor=stroke,
            textAnchor="middle",
        )
    )
    for i, text in enumerate(lines, start=1):
        d.add(
            String(
                x + w / 2,
                top - i * line_h,
                text,
                fontName=FONT,
                fontSize=size,
                fillColor=INK,
                textAnchor="middle",
            )
        )


def arrow(d: Drawing, x1, y1, x2, y2, label="", color=INK, dash=None, label_dx=0, label_dy=3):
    """Ok çizgisi ve isteğe bağlı etiket."""
    d.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=1.1, strokeDashArray=dash))
    import math

    ang = math.atan2(y2 - y1, x2 - x1)
    s = 5.5
    p1 = (x2 - s * math.cos(ang - 0.4), y2 - s * math.sin(ang - 0.4))
    p2 = (x2 - s * math.cos(ang + 0.4), y2 - s * math.sin(ang + 0.4))
    d.add(Polygon([x2, y2, *p1, *p2], fillColor=color, strokeColor=color, strokeWidth=0.5))
    if label:
        d.add(
            String(
                (x1 + x2) / 2 + label_dx,
                (y1 + y2) / 2 + label_dy,
                label,
                fontName=FONT,
                fontSize=6.8,
                fillColor=colors.HexColor("#4B5563"),
                textAnchor="middle",
            )
        )


def project_architecture(width: float) -> Drawing:
    """Katmanlı (ports & adapters) proje mimarisi."""
    w = width
    d = Drawing(w, 300)
    box(
        d,
        0,
        262,
        w,
        34,
        "Arayüz: app.py (Streamlit)",
        ["Analiz · Sohbet · Model sekmeleri, plots.py grafikleri"],
        C_UI,
    )
    box(
        d,
        0,
        222,
        w,
        28,
        "bootstrap.py: composition root",
        ["Tüm parçaları kurar ve birbirine takar (bağımlılık enjeksiyonu)"],
        C_EXT,
    )
    col = (w - 24) / 3
    xa, xc, xd = 0, col + 12, 2 * (col + 12)
    box(
        d,
        xa,
        92,
        col,
        116,
        "agent/  (uygulama katmanı)",
        [
            "Agent: ReAct araç döngüsü",
            "Toolbox: 4 araç",
            "Validator: sayı denetimi",
            "Prompts + Templates",
            "Portlar: LLMClient, Retriever",
        ],
        C_AGENT,
    )
    box(
        d,
        xc,
        92,
        col,
        116,
        "core/  (saf matematik)",
        [
            "data.py: FeatureSpace",
            "model.py: LogReg (GD + Newton)",
            "counterfactual.py: Lagrange/KKT",
            "rag.py: bilgi tabanı okuma",
            "yalnız numpy/pandas/sklearn",
        ],
        C_CORE,
    )
    box(
        d,
        xd,
        92,
        col,
        116,
        "adapters/  (dış dünya)",
        [
            "GeminiClient (retry)",
            "CachingClient (Decorator)",
            "FallbackClient (Zincir)",
            "OfflineClient (kural tabanlı)",
            "TfidfRetriever · model_store",
        ],
        C_ADAPT,
    )
    ext = (w - 36) / 4
    names = [
        ("Gemini API", "gemini-3.5-flash-lite"),
        ("kb/", "18 Türkçe belge"),
        ("artifacts/model.pkl", "eğitilmiş model"),
        ("data/ CSV", "Kaggle veri seti"),
    ]
    for i, (t, s) in enumerate(names):
        box(d, i * (ext + 12), 8, ext, 40, t, [s], C_EXT)
    arrow(d, w / 2, 262, w / 2, 250)
    arrow(d, xa + col / 2, 222, xa + col / 2, 208, "kurar", label_dx=14)
    arrow(d, xd + col / 2, 222, xd + col / 2, 208, "kurar", label_dx=14)
    arrow(d, xa + col, 198, xc, 198)  # agent → core
    d.add(String(xa + col + 6, 201, "kullanır", fontName=FONT, fontSize=6.5, fillColor=INK))
    gray = colors.HexColor("#6B7280")
    d.add(Line(xd + col / 2, 92, xd + col / 2, 80, strokeColor=gray, strokeDashArray=(3, 2)))
    d.add(Line(xd + col / 2, 80, xa + col / 2, 80, strokeColor=gray, strokeDashArray=(3, 2)))
    arrow(d, xa + col / 2, 80, xa + col / 2, 92, color=gray, dash=(3, 2))
    d.add(
        String(
            xc + col / 2,
            83,
            "adapters, agent'ın portlarını uygular (LLMClient, Retriever)",
            fontName=FONT,
            fontSize=6.6,
            fillColor=gray,
            textAnchor="middle",
        )
    )
    d.add(
        String(
            w / 2,
            58,
            "Dış kaynaklar (yalnız adapters/ erişir) · Bağımlılık içe doğru: core "
            "hiçbir katmanı tanımaz",
            fontName=FONT,
            fontSize=6.8,
            fillColor=colors.HexColor("#4B5563"),
            textAnchor="middle",
        )
    )
    return d


def agent_architecture(width: float) -> Drawing:
    """Ajan döngüsü, doğrulayıcı ve hata merdiveni."""
    w = width
    d = Drawing(w, 268)
    bw, xa, aw = 84, 118, 120  # sol sütun genişliği, ajan sütunu x ve genişliği
    xr = xa + aw + 64
    wr = w - xr
    box(d, 0, 206, bw, 46, "Kullanıcı sorusu", ["+ başvuru özeti", "+ son 6 mesaj"], C_UI)
    box(
        d,
        xa,
        206,
        aw,
        46,
        "Ajan (ReAct)",
        ["düşün → araç çağır →", "sonucu oku → cevapla"],
        C_AGENT,
    )
    box(
        d,
        xr,
        186,
        wr,
        78,
        "LLM zinciri (FallbackClient)",
        [
            "1) CachingClient → GeminiClient",
            "geçici hata: 1-2-4 sn bekle",
            "429 kota: hemen 2. basamak",
            "2) OfflineClient: kural tabanlı",
        ],
        C_ADAPT,
    )
    box(
        d,
        xr,
        50,
        wr,
        104,
        "Toolbox: 4 araç",
        [
            "(tüm sayılar buradan gelir)",
            "get_risk_score → model",
            "compute_changes → Lagrange/KKT",
            "try_scenario → model",
            "search_knowledge → TF-IDF RAG",
            "hatalı argüman → JSON hata",
        ],
        C_CORE,
    )
    box(
        d,
        xa,
        104,
        aw,
        70,
        "Doğrulayıcı",
        ["sayılar araçtan mı?", "kaynak id gerçek mi?", "yasaklı ifade var mı?", "(%1 tolerans)"],
        C_AGENT,
    )
    box(d, 0, 124, bw, 34, "Cevap + rozet", ["sayılar doğrulandı"], C_OK)
    box(d, xa, 30, aw, 44, "Düzeltme (1 kez)", ["hatalar LLM'e verilir"], C_EXT)
    box(
        d,
        0,
        24,
        bw,
        56,
        "Şablon cevap",
        ["araç sonuçlarından", '+ "insan kontrolü', 'önerilir"'],
        C_BAD,
    )
    arrow(d, bw, 229, xa, 229)
    arrow(d, xa + aw, 238, xr, 238, "istek", label_dy=4)
    arrow(d, xr + wr / 2, 186, xr + wr / 2, 154, "araç çağrısı", label_dx=26)
    arrow(d, xr, 146, xa + aw, 214, "sonuç (≤5 tur)", label_dx=-26, label_dy=-10)
    arrow(d, xa + aw / 2, 206, xa + aw / 2, 174, "metin cevap", label_dx=26)
    arrow(d, xa, 141, bw, 141, "geçti", label_dy=4)
    arrow(d, xa + aw / 2, 104, xa + aw / 2, 74, "kaldı", label_dx=14)
    arrow(d, xa, 52, bw, 52, "yine", label_dy=4)
    return d


def model_pipeline(width: float) -> Drawing:
    """Eğitim hattı ve çalışma anındaki öneri hesabı."""
    w = width
    d = Drawing(w, 214)
    n, gap = 4, 16
    bw = (w - (n - 1) * gap) / n
    d.add(String(0, 204, "Eğitim (scripts/train.py)", fontName=BOLD, fontSize=8.4, fillColor=BLUE))
    row1 = [
        (
            "Veri temizliği",
            ["sızıntı sütunları atıldı", "aykırı + tekrar kayıt", "→ 32.382 başvuru"],
        ),
        ("Tabakalı bölme", ["%70 eğitim", "%15 doğrulama", "%15 test"]),
        ("FeatureSpace", ["log(gelir), log(tutar)", "z-skor + one-hot", "→ 14 özellik"]),
        ("Lojistik regresyon", ["GD (2000 adım)", "Newton (7 adım)", "λ doğrulamada seçildi"]),
    ]
    for i, (t, lines) in enumerate(row1):
        x = i * (bw + gap)
        box(d, x, 138, bw, 58, t, lines, C_CORE)
        if i:
            arrow(d, x - gap, 167, x, 167)
    box(
        d, 3 * (bw + gap), 72, bw, 48, "Eşik seçimi", ["F1'i en büyük yapan τ", "τ = %38,2"], C_CORE
    )
    box(
        d,
        2 * (bw + gap),
        72,
        bw,
        48,
        "artifacts/model.pkl",
        ["model + dönüşüm + τ", "+ metrikler"],
        C_EXT,
    )
    arrow(d, 3 * (bw + gap) + bw / 2, 138, 3 * (bw + gap) + bw / 2, 120)
    arrow(d, 3 * (bw + gap), 96, 2 * (bw + gap) + bw, 96)
    d.add(String(0, 60, "Çalışma anı (her tıklamada)", fontName=BOLD, fontSize=8.4, fillColor=BLUE))
    row3 = [
        ("Başvuru formu", ["8 alan → x (14)"]),
        ("Risk", ["p = σ(w·x + b)", "etken katkıları (w·x)"]),
        ("Lagrange / KKT", ["Δ* = d·W⁻¹w / (wᵀW⁻¹w)", "kutu kısıtları, aktif küme"]),
        ("Doğrulama", ["yuvarla (iyileşme yönü)", "modelden tekrar geçir"]),
    ]
    for i, (t, lines) in enumerate(row3):
        x = i * (bw + gap)
        box(d, x, 0, bw, 50, t, lines, C_UI)
        if i:
            arrow(d, x - gap, 25, x, 25)
    arrow(
        d,
        2 * (bw + gap) + bw / 2,
        72,
        1 * (bw + gap) + bw / 2,
        50,
        "w, b, τ",
        dash=(3, 2),
        label_dx=-14,
    )
    return d
