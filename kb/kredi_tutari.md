# Kredi Tutarı
kaynak: KrediLens veri analizi (Kaggle Credit Risk Dataset, temizlenmiş 32.382 kayıt; tutarlar ABD doları)

## Nedir?
Başvuruda istenen kredinin miktarıdır. Veri setinde ortanca tutar 8.000$'dır.

## Kredi riskini nasıl etkiler?
Tutar büyüdükçe temerrüt oranı artar: 5.000$ ve altında %20,5, 5.000–10.000$ arasında %18,1, 10.000–15.000$ arasında %23,1, 15.000–20.000$ arasında %30,5, 20.000$ üstünde %34,9. Tutarın asıl etkisi gelirle birlikte ortaya çıkar: aynı tutar yüksek gelirli biri için küçük, düşük gelirli biri için ağır bir yüktür (bkz. borç/gelir oranı).

KrediLens'te kredi tutarı, kullanıcının değiştirebileceği alanlardan biridir. "Ne yapabilirim?" sorusunda model, tutarı en fazla %80 azaltarak riski eşiğin altına indirmeyi dener; tutarı artırmayı önermez.

## Nasıl iyileştirilir?
- İhtiyacı yeniden hesaplayıp daha küçük bir tutar istemek
- Büyük bir harcamayı parçalara bölmek ya da bir kısmını birikimle karşılamak
