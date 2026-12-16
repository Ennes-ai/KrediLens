# Değişiklik Önerisi Nasıl Bulunur?
kaynak: KrediLens model raporu (scripts/train.py, test kümesi 4.858 başvuru)

## Nedir?
"Ne yapabilirim?" sorusuna KrediLens, riski eşiğin altına indiren en küçük değişikliği önerir. Buna karşı-olgusal açıklama denir: "Şu değişseydi sonuç farklı olurdu."

## Nasıl hesaplanır?
Model doğrusal olduğu için riskli ile risksiz başvuruları ayıran sınır bir düzlemdir. Öneri, başvurudan bu düzleme giden en kısa yoldur. Bu yol Lagrange çarpanları yöntemiyle kapalı formda bulunur. Gerçek hayattaki kısıtlar KKT koşullarıyla eklenir: kredi tutarı yalnız azalabilir (en fazla %80), gelir yalnız artabilir (en fazla %50), çalışma süresi ve kredi geçmişi en fazla 5 yıl uzayabilir. Yaş, ev durumu, kredi amacı ve temerrüt kaydı değiştirilmez.

Bulunan öneri modelin kendisinden geçirilerek doğrulanır. Kullanıcı bir alanı değiştiremeyeceğini söylerse ("gelirimi artıramam") o alan sabitlenir ve çözüm kalan alanlarla yeniden bulunur. Sınırlar yetmezse KrediLens bunu açıkça söyler.

## Önemli not
Öneri bir tavsiye değil, modelin nasıl çalıştığını gösteren bir açıklamadır. Gerçek bir başvurunun sonucu bankanın kendi değerlendirmesine bağlıdır.
