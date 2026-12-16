# Ev Durumu (Konut Sahipliği)
kaynak: KrediLens veri analizi (Kaggle Credit Risk Dataset, temizlenmiş 32.382 kayıt; tutarlar ABD doları)

## Nedir?
Başvuru sahibinin oturduğu konutla ilişkisidir: kirada (RENT), ev sahibi (OWN), ipotekli/konut kredisi ödeyen (MORTGAGE) ya da diğer (OTHER).

## Kredi riskini nasıl etkiler?
Veri setinde temerrüt oranları belirgin biçimde farklıdır: ev sahiplerinde %7,5, ipoteklilerde %12,6, kiracılarda %31,6, diğerlerinde %31,1. Kira her ay düzenli bir gider olduğu için kiracıların geri ödeme kapasitesi daha dardır; ev sahipliği ise birikim ve istikrar göstergesidir.

Bu alan kısa vadede değiştirilemeyeceği için KrediLens önerilerinde yer almaz. Model bu alanı riski açıklarken gösterir ("Ev durumu: kirada").

## Nasıl iyileştirilir?
- Kısa vadede değiştirilemez; diğer alanlara (tutar, gelir) odaklanmak daha etkilidir
